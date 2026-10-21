"""AI 交易板块（AI trading）：策略族 + API 的契约测试（2026-10-19）。

覆盖：
1. 5 个策略已注册、schema/default 自洽；
2. 指标口径归一化（回测序列 vs 实时快照）；
3. 网格/马丁的**动态止损**确实会在破位/熔断时离场（这是本板块的核心诉求）；
4. 趋势策略入场后按吊灯止损离场；
5. API：catalog / takeover / backtest / decide 的契约与错误分支。
"""

import pytest

from strategies import get_strategy
from strategies.ai_trading import _ind_vals


def _ctx(price, ind=None, position=0.0, symbol="BTC/USDT"):
    return {"symbol": symbol, "price": price, "position": position,
            "cash": 10000.0, "timeframe": "1h", "indicators": ind or {}}


# ---------------- 注册与 schema ----------------

@pytest.mark.parametrize("name", ["ai_light", "ai_trend", "ai_grid", "ai_martin", "ai_trader"])
def test_ai_strategies_registered_with_schema(name):
    st = get_strategy(name)
    assert st.name == name
    assert st.param_schema, "AI 策略必须有 param_schema（面板可调）"
    for k, v in st.default_params.items():
        assert k in st.param_schema, f"{k} 缺 schema"
        spec = st.param_schema[k]
        if spec.get("min") is not None:
            assert float(v) >= float(spec["min"]), f"{name}.{k} 默认值低于下限"
        if spec.get("max") is not None:
            assert float(v) <= float(spec["max"]), f"{name}.{k} 默认值高于上限"


def test_ind_vals_normalizes_both_sources():
    # 回测序列口径：只有绝对 atr，没有 atr_pct/ma_slope/bb_width
    v = _ind_vals(_ctx(100.0, {"ma_fast": 101.0, "ma_slow": 99.0, "atr": 1.0,
                               "rsi": 55.0, "bb_upper": 102.0, "bb_lower": 98.0,
                               "bb_mid": 100.0}))
    assert v["atr"] == pytest.approx(1.0)
    assert v["slope"] == pytest.approx(2.0)          # (101-99)/1
    assert v["bb_width"] == pytest.approx(0.04)
    # 实时快照口径：atr_pct + ma_slope + 百分数 bb_width
    v2 = _ind_vals(_ctx(100.0, {"ma_fast": 101.0, "ma_slow": 99.0, "atr_pct": 1.0,
                                "ma_slope": 0.9, "bb_width": 4.0, "rsi": 55.0}))
    assert v2["atr"] == pytest.approx(1.0)
    assert v2["bb_width"] == pytest.approx(0.04)     # 4.0% → 0.04


# ---------------- 动态止损（核心诉求） ----------------

def _feed(strategy, prices, ind=None, position=0.0):
    sigs = []
    for i, p in enumerate(prices):
        sig = strategy.on_candle(_ctx(p, ind, position))
        if sig is not None:
            sigs.append(sig)
            # 模拟成交：让策略维护成本/方向
            strategy.on_fill(sig.symbol, sig.side, p)
            position = 1.0 if sig.side == "buy" else 0.0
    return sigs


def test_ai_grid_dynamic_stop_closes_on_breakdown():
    """网格 AI：一路下跌必须触发动态止损离场（原版网格会无限抗单）。"""
    st = get_strategy("ai_grid")
    prices = [100.0, 99.0, 98.0, 96.0, 94.0, 92.0, 90.0, 88.0]
    sigs = _feed(st, prices, {"atr": 1.0, "rsi": 40.0})
    assert any(s.side == "sell" and "止损" in s.reason for s in sigs), \
        f"应触发动态止损，实际信号: {[(s.side, s.reason) for s in sigs]}"
    # 止损后不会无限抗单：下跌过程中买入次数受 max_grids 约束
    buys = [x for x in sigs if x.side == "buy"]
    assert len(buys) <= int(st.params["max_grids"]) + 1


def test_ai_martin_circuit_breaker_on_drawdown():
    """AI 马丁：自首单起回撤超限必须熔断离场（而不是继续倍投）。"""
    st = get_strategy("ai_martin")
    prices = [100.0, 97.0, 95.5, 95.0, 94.6, 94.0]
    sigs = _feed(st, prices, {"rsi": 30.0, "atr": 1.0}, position=0.0)
    assert any(s.side == "sell" and "熔断" in s.reason for s in sigs), \
        f"应触发回撤熔断，实际信号: {[(s.side, s.reason) for s in sigs]}"


def test_ai_martin_blocks_add_in_strong_adverse_trend():
    """强逆势（slope <= slope_block）时禁止加仓。"""
    st = get_strategy("ai_martin")
    st.on_fill("BTC/USDT", "buy", 100.0)          # 已有首单
    st._entry_px = 100.0
    ind = {"rsi": 30.0, "atr": 1.0, "ma_fast": 90.0, "ma_slow": 100.0}  # slope=-10
    sig = st.on_candle(_ctx(97.0, ind, position=1.0))
    assert not (sig is not None and sig.side == "buy"), "强逆势不应加仓"


def test_ai_trend_trailing_stop_exits_after_peak():
    """趋势 AI：入场后价格从峰值回落超过 atr_mult×ATR → 离场。"""
    st = get_strategy("ai_trend")
    up_ind = {"ma_fast": 101.0, "ma_slow": 99.0, "atr": 1.0, "rsi": 55.0}
    entry = st.on_candle(_ctx(101.2, up_ind))
    assert entry is not None and entry.side == "buy"
    st.on_fill("BTC/USDT", "buy", 101.2)
    # 峰值抬到 110，然后跌到 105（atr_mult=2 ⇒ 止损 108）
    st._peak = 110.0
    sig = st.on_candle(_ctx(105.0, up_ind))
    assert sig is not None and sig.side == "sell" and "止损" in sig.reason


def test_ai_light_breakdown_stop():
    """轻度进取型：跌出区间下沿 → 动态止损离场。"""
    st = get_strategy("ai_light")
    sigs = _feed(st, [100.0, 98.5, 97.0, 96.0, 95.0, 90.0], {"atr": 1.0})
    assert any(s.side == "sell" and "止损" in s.reason for s in sigs)


def test_ai_trader_delegates_and_never_switches_in_position():
    st = get_strategy("ai_trader")
    st.update_params({"mode": "grid"})
    st.on_candle(_ctx(100.0, {"atr": 1.0, "rsi": 50.0}))
    assert st._sub_mode == "grid"
    # 持仓中改 mode：不应立即切换
    st.params["mode"] = "trend"
    st.on_candle(_ctx(100.2, {"atr": 1.0, "rsi": 50.0}, position=1.0))
    assert st._sub_mode == "grid"


# ---------------- API 契约 ----------------

class _FakeDB:
    def __init__(self):
        self.kv = {}

    async def kv_json_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_json_set(self, key, value, is_secret=False):
        self.kv[key] = value


class _FakeEngine:
    def __init__(self):
        self.strategy = get_strategy("dual_ma")
        self.exchange_id = "binance"
        self.symbol = "BTC/USDT"
        self.timeframe = "1h"
        self.running = True
        self.calls = []

    async def select_strategy(self, name):
        self.calls.append(("select", name))
        self.strategy = get_strategy(name)
        return {"strategy": name}

    async def update_strategy_params(self, params):
        self.calls.append(("params", dict(params)))
        self.strategy.update_params(dict(params))
        return {"params": dict(self.strategy.params)}


def _client(engine, db):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from web.api import ai_trading
    app = FastAPI()
    app.include_router(ai_trading.router)
    app.dependency_overrides[ai_trading.get_engine] = lambda: engine
    app.dependency_overrides[ai_trading.get_db] = lambda: db
    return TestClient(app)


def test_catalog_lists_five_strategies():
    c = _client(_FakeEngine(), _FakeDB())
    r = c.get("/api/ai-trading/catalog")
    assert r.status_code == 200
    body = r.json()
    names = {s["name"] for s in body["strategies"]}
    assert names == {"ai_light", "ai_trend", "ai_grid", "ai_martin", "ai_trader"}
    for s in body["strategies"]:
        assert s["default_params"] and s["param_schema"]


def test_takeover_switch_and_state():
    db, eng = _FakeDB(), _FakeEngine()
    c = _client(eng, db)
    r = c.post("/api/ai-trading/takeover", json={"enabled": True, "mode": "grid"})
    assert r.status_code == 200
    assert any(call[0] == "select" and call[1] == "ai_trader" for call in eng.calls)
    st = c.get("/api/ai-trading/state").json()
    assert st["state"]["enabled"] is True
    assert st["state"]["mode"] == "grid"
    # 非法模式 → 400
    assert c.post("/api/ai-trading/takeover",
                  json={"enabled": True, "mode": "bogus"}).status_code == 400


def test_decide_dry_run_returns_mode_and_keeps_state(monkeypatch):
    db, eng = _FakeDB(), _FakeEngine()

    async def _snap(symbol=None, timeframe=None):
        return {"price": 100.0, "symbol": symbol,
                "indicators": {"ma_fast": 101.0, "ma_slow": 99.0, "atr": 1.0,
                               "rsi": 55.0, "bb_width": 0.02}}
    eng._current_snapshot = _snap
    eng.analyst = None            # 强制走确定性降级分支
    c = _client(eng, db)
    r = c.post("/api/ai-trading/decide", json={"dry_run": True})
    assert r.status_code == 200
    d = r.json()["decision"]
    assert d["mode"] in ("trend", "light", "grid", "martin")
    assert d["dry_run"] is True
    assert not eng.calls, "dry_run 不应改动引擎"


def test_backtest_endpoint_uses_loaded_df(monkeypatch):
    import pandas as pd

    n = 400
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    px = [100.0 + (i % 20) * 0.5 for i in range(n)]
    df = pd.DataFrame({"open": px, "high": [p * 1.004 for p in px],
                       "low": [p * 0.996 for p in px], "close": px,
                       "volume": [1000.0] * n}, index=idx)

    import backtest.data_loader as dl

    async def _load(source, symbol, timeframe, limit=None, **kw):
        return df
    monkeypatch.setattr(dl, "load_klines_cached", _load)
    c = _client(_FakeEngine(), _FakeDB())
    r = c.post("/api/ai-trading/backtest",
               json={"name": "ai_grid", "symbol": "BTC/USDT", "timeframe": "1h",
                     "limit": 400})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["bars"] == n
    assert "metrics" in body and body["metrics"]["total_trades"] is not None
    # 未知策略 → 400
    assert c.post("/api/ai-trading/backtest",
                  json={"name": "nope"}).status_code == 400


# ---------------- 2026-10-19 自省修复回归 ----------------

def test_ind_vals_narrow_band_percent_not_inflated():
    """窄带（<1%）的实时 bb_width 是百分数，不能被当成小数（100× 偏差）。"""
    assert _ind_vals(_ctx(100.0, {"bb_width": 0.8}))["bb_width"] == pytest.approx(0.008)
    v = _ind_vals(_ctx(100.0, {"bb_width": 0.8, "bb_upper": 100.4,
                               "bb_mid": 100.0, "bb_lower": 99.6}))
    assert v["bb_width"] == pytest.approx(0.008)


def _feed_ctx(strategy, prices, ind, position=0.0):
    """逐根喂 on_candle（等价实盘链路：不消费 protective_levels）。"""
    out = []
    for i, p in enumerate(prices):
        sig = strategy.on_candle(_ctx(p, ind, position=position))
        if sig is not None:
            out.append((i, sig))
            strategy.on_fill(sig.symbol, sig.side, p)
            position = 1.0 if sig.side == "buy" else 0.0
    return out


def test_ai_light_breakdown_resets_anchor_and_cools_down():
    """-2%×20 根：不能"止损→下一根立刻回补→再止损"（旧实现 20 根内 8 次止损）。"""
    st = get_strategy("ai_light")
    prices = [100.0]
    for _ in range(20):
        prices.append(prices[-1] * 0.98)
    events = _feed_ctx(st, prices, {"atr": 1.0})
    stops = [(i, s) for i, s in events if s.side == "sell"]
    assert stops, "单边下跌必须止损离场"
    assert len(stops) <= 3, f"止损次数过多: {[(i, s.reason) for i, s in stops]}"
    assert "区间破位" in stops[0][1].reason
    assert not [s for i, s in events if i == stops[0][0] + 1 and s.side == "buy"], \
        "止损后必须冷却，不得下一根就回补"


def test_ai_light_protective_matches_on_candle_stop():
    """盘中触价必须与收盘规则同价（锚定区间破位价，而非 entry-3%）。"""
    st = get_strategy("ai_light")
    st._anchor = 100.0
    st.on_fill("BTC/USDT", "buy", 98.0)
    lv = st.protective_levels(_ctx(98.0, {"atr": 1.0}))
    assert lv["stop"] == pytest.approx(91.0)      # 100×(1-6%-3%)
    sig = st.on_candle(_ctx(90.9, {"atr": 1.0}))
    assert sig is not None and sig.side == "sell" and "区间破位" in sig.reason


def test_ai_grid_counts_only_filled_orders_and_resets_ladder_on_stop():
    st = get_strategy("ai_grid")
    st.on_candle(_ctx(100.0, {"atr": 1.0}))
    sig = st.on_candle(_ctx(99.0, {"atr": 1.0}))
    assert sig is not None and sig.side == "buy"
    assert st._grids == 0, "信号未成交前不得虚增网格"
    st.on_fill("BTC/USDT", "buy", 99.0)
    assert st._grids == 1 and st._last_buy == pytest.approx(99.0)
    # 止盈平仓不重置阶梯（同一价位不重复买，直到锚点重置）
    st.on_fill("BTC/USDT", "sell", 100.0)
    assert st._grids == 1
    # 破位止损 → 新锚点，阶梯必须归零（否则第二轮只有 max_grids-旧档 可用）
    st._side, st._entry_px = "long", 99.0
    st._grids, st._last_buy = 3, 96.0
    sig = st.on_candle(_ctx(94.9, {"atr": 1.0}))
    assert sig is not None and "止损" in sig.reason
    assert st._grids == 0 and st._last_buy is None



def test_ai_grid_tp_signal_is_full_close():
    st = get_strategy("ai_grid")
    st._side, st._entry_px = "long", 94.0
    st._last_buy, st._grids, st._anchor = 95.0, 2, 100.0
    sig = st.on_candle(_ctx(96.6, {"atr": 1.0}))
    assert sig is not None and sig.side == "sell"
    assert sig.size_pct == pytest.approx(1.0)
    assert "全平" in sig.reason


def test_ai_grid_protective_stop_never_above_entry():
    """内核按 stop 价直接成交、不检查 stop 是否高于市价：保护位不得高于成本价。"""
    st = get_strategy("ai_grid")
    st._anchor, st._side = 100.0, "long"
    st.on_fill("BTC/USDT", "buy", 92.0)      # 已跌破 anchor×(1-stop)
    lv = st.protective_levels(_ctx(92.0, {"atr": 1.0}))
    assert lv["stop"] <= 92.0, "高于市价的止损会变成无风险套利成交"



def test_ai_trend_exposes_use_short_and_protective_trails_peak():
    st = get_strategy("ai_trend")
    st.update_params({"use_short": True})
    assert st.params["use_short"] is True
    assert not st.param_warnings, st.param_warnings
    st.on_fill("BTC/USDT", "buy", 100.0)
    st._peak = 120.0
    lv = st.protective_levels(_ctx(120.0, {"atr": 1.0}))
    assert lv["stop"] == pytest.approx(118.0)     # 峰值 120 - 2×ATR


def test_ai_martin_protective_uses_first_entry():
    st = get_strategy("ai_martin")
    st.on_fill("BTC/USDT", "buy", 100.0)
    st.on_fill("BTC/USDT", "buy", 90.0)
    assert st._entry_px == pytest.approx(95.0)
    lv = st.protective_levels(_ctx(92.0, {"atr": 1.0}))
    assert lv["stop"] == pytest.approx(95.0), "熔断基准应是首单价，而不是均价"


def test_ai_trader_unified_params_apply_to_sub_and_martin_size_key():
    st = get_strategy("ai_trader")
    st.update_params({"mode": "grid", "stop_pct": 0.02,
                      "size_pct": 0.05, "tp_pct": 0.01})
    st.on_candle(_ctx(100.0, {"atr": 1.0}))
    sub = st._sub
    assert sub is not None and sub.params["stop_pct"] == pytest.approx(0.02)
    assert sub.params["size_pct"] == pytest.approx(0.05)
    assert sub.params["tp_pct"] == pytest.approx(0.01)
    st.update_params({"stop_pct": 0.03})
    assert st._sub.params["stop_pct"] == pytest.approx(0.03)
    st.update_params({"mode": "martin"})
    st.on_candle(_ctx(100.0, {"atr": 1.0}))
    assert st._sub_mode == "martin"
    assert st._sub.params["base_size_pct"] == pytest.approx(0.05)


def test_ai_trader_restores_entry_for_existing_position():
    """实盘重启回填：引擎只写 _entry ⇒ AI 策略必须认账且止损立刻可用。"""
    st = get_strategy("ai_trader")
    st._entry = 100.0
    st.on_candle(_ctx(100.0, {"atr": 1.0}, position=1.0))   # 建子策略、锚点=入场价
    assert st._sub is not None and st._sub._side == "long"
    assert st._sub._entry_px == pytest.approx(100.0)
    lv = st.protective_levels(_ctx(100.0, {"atr": 1.0}))
    assert lv is not None and lv["stop"] == pytest.approx(91.0)
    sig = st.on_candle(_ctx(90.0, {"atr": 1.0}, position=1.0))
    assert sig is not None and sig.side == "sell" and "止损" in sig.reason


class _SnapEngine(_FakeEngine):
    def __init__(self, snap):
        super().__init__()
        self._snap_data = snap

    async def _current_snapshot(self, symbol=None, timeframe=None):
        return self._snap_data


class _BoomSelectEngine(_FakeEngine):
    async def select_strategy(self, name):
        raise RuntimeError("select boom")


class _ApplyParamsEngine(_FakeEngine):
    def __init__(self):
        super().__init__()
        self.applied_calls = []

    async def apply_strategy_params(self, name, params):
        self.applied_calls.append((name, dict(params)))
        self.strategy.update_params(dict(params))
        return {"params": dict(self.strategy.params)}


class _FakeAnalyst:
    def __init__(self, result):
        self.result = result

    async def analyze(self, snap, position=0.0, recent_trades=None):
        return self.result


def _snap_payload():
    return {"price": 100.0, "symbol": "BTC/USDT",
            "indicators": {"ma_fast": 101.0, "ma_slow": 99.0, "atr": 1.0,
                           "rsi": 55.0, "bb_width": 0.02}}


def test_decide_reads_bias_key_from_real_analyst():
    """真实 MarketAnalyst 输出键是 bias（不是 direction）——旧代码永远走不到 AI 分支。"""
    eng = _SnapEngine(_snap_payload())
    eng.analyst = _FakeAnalyst({"bias": "long", "confidence": 0.8})
    d = _client(eng, _FakeDB()).post(
        "/api/ai-trading/decide", json={"dry_run": True}).json()["decision"]
    assert d["mode"] == "trend" and d["source"] == "ai"
    assert "bias=long" in d["reason"] and not d["degraded"]


def test_decide_neutral_ai_labels_source_ai_but_rule_mode():
    eng = _SnapEngine(_snap_payload())
    eng.analyst = _FakeAnalyst({"bias": "neutral", "confidence": 0.4})
    d = _client(eng, _FakeDB()).post(
        "/api/ai-trading/decide", json={"dry_run": True}).json()["decision"]
    assert d["source"] == "ai" and "规则选模式" in d["reason"]
    # slope=(101-99)/1=2 < 2.5；带宽 0.02 → light（与 ai_trader auto 同一判据）
    assert d["mode"] == "light"


def test_decide_without_snapshot_returns_502():
    eng = _SnapEngine(None)
    eng.analyst = None
    r = _client(eng, _FakeDB()).post("/api/ai-trading/decide", json={"dry_run": True})
    assert r.status_code == 502


def test_takeover_failure_does_not_persist_enabled():
    db = _FakeDB()
    r = _client(_BoomSelectEngine(), db).post(
        "/api/ai-trading/takeover", json={"enabled": True, "mode": "grid"})
    assert r.status_code == 400
    assert db.kv == {}, "切换失败时不得先落 enabled=True（/state 会谎报已接管）"


def test_takeover_uses_name_checked_apply_strategy_params():
    eng = _ApplyParamsEngine()
    r = _client(eng, _FakeDB()).post(
        "/api/ai-trading/takeover", json={"enabled": True, "mode": "trend"})
    assert r.status_code == 200
    assert eng.applied_calls == [("ai_trader", {"mode": "trend"})]
    assert not any(call[0] == "params" for call in eng.calls)


def test_takeover_reports_symbol_mismatch():
    eng = _FakeEngine()
    eng.symbol = "BTC/USDT"
    body = _client(eng, _FakeDB()).post(
        "/api/ai-trading/takeover",
        json={"enabled": True, "mode": "grid", "symbol": "ETH/USDT"}).json()
    assert any("不会切换标的" in w for w in body["warnings"])


def test_decide_apply_failure_does_not_mark_enabled():
    db = _FakeDB()
    eng = _SnapEngine(_snap_payload())
    eng.analyst = None
    eng.select_strategy = _BoomSelectEngine().select_strategy
    d = _client(eng, db).post(
        "/api/ai-trading/decide", json={"dry_run": False}).json()["decision"]
    assert d["applied"] is False
    st = db.kv.get("ai_trading_state") or {}
    assert st.get("enabled") is not True


def test_catalog_exposes_ai_trader_unified_params():
    body = _client(_FakeEngine(), _FakeDB()).get("/api/ai-trading/catalog").json()
    trader = next(s for s in body["strategies"] if s["name"] == "ai_trader")
    for key in ("stop_pct", "tp_pct", "size_pct"):
        assert key in trader["param_schema"]



# ---------------- 2026-10-20：AI regime/_math 真正参与决策 ----------------

def _client_with_analyst(res):
    import types
    db, eng = _FakeDB(), _FakeEngine()

    async def _snap(symbol=None, timeframe=None):
        return {"price": 100.0, "symbol": symbol,
                "indicators": {"ma_fast": 100.5, "ma_slow": 100.0, "atr": 1.0,
                                "rsi": 55.0, "bb_width": 0.05}}

    async def _analyze(snap):
        return res
    eng._current_snapshot = _snap
    eng.analyst = types.SimpleNamespace(analyze=_analyze)
    return _client(eng, db)


def test_decide_uses_ai_regime_range():
    c = _client_with_analyst({"regime": "range", "confidence": 0.7})
    d = c.post("/api/ai-trading/decide", json={"dry_run": True}).json()["decision"]
    assert d["mode"] == "light" and d["source"] == "ai"
    assert d["ai_evidence"]["regime"] == "range"


def test_decide_vetoes_trend_when_ev_negative():
    c = _client_with_analyst({"regime": "trend", "confidence": 0.7,
                              "_math": {"expected_value_pct": -0.01}})
    d = c.post("/api/ai-trading/decide", json={"dry_run": True}).json()["decision"]
    assert d["mode"] == "grid", "EV<0 必须否决趋势策略"
    assert "否决" in d["reason"] and d["ai_evidence"]["ev"] < 0


def test_decide_allows_trend_when_ev_positive():
    c = _client_with_analyst({"regime": "trend", "confidence": 0.7,
                              "_math": {"expected_value_pct": 0.02},
                              "trade_plan": {"entry": 100.0}})
    d = c.post("/api/ai-trading/decide", json={"dry_run": True}).json()["decision"]
    assert d["mode"] == "trend"
    assert d["ai_evidence"]["trade_plan"] == {"entry": 100.0}
