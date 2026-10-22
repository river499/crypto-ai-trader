"""模块 B：回测内核合约化契约测试（强平 / 资金费 / 保证金 / 现货逐位兼容）。

背景（2026-10 全局做空+合约改造）：`core/contract.py` 是保证金/强平价/资金费的
**单一真源**。回测内核只允许**调用**它，不得自行维护第二套公式（历史上杠杆/做空
口径漂移过多次）。本文件把以下行为锁死：

1. 强平建模：每根K线（成交后）用 `liquidation_price` 算强平价，本根 high/low 触及
   即以强平价强制平仓，成交 reason="liquidation"，计数进 metrics["liquidations"]；
   `liquidate_on_break=False` 可关闭（对照组实验）。
2. 资金费：每 8h（或 funding_series 给的结算点）按 `funding_payment` 从 cash 扣/收，
   metrics["funding_paid"] 正=付出、负=收取。
3. 保证金占用：开仓/加仓时初始保证金 > 可用权益 → 拒绝该笔（metrics["rejected_margin"]），
   负可用权益一律禁止开仓；metrics["margin_used_peak"] 记录峰值占用。
4. **向后兼容硬要求**：leverage==1 且 contract_short==False（现货语义）时输出必须与
   改造前**逐位一致**——用改造前截获的硬编码基准（final_equity / 逐笔成交 md5 /
   权益曲线 md5）锁死；新增指标键只允许是 0 值，既有键名一个都不许变。

基准（2026-10-19 改造前截获，非本次改动生成）：
  final_equity=10017.5335 / total_return=0.001753 / total_trades=7 / total_costs=69.9493
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from backtest._matching import _execute_fill, run_matching_loop
from backtest.engine import BacktestConfig, run_backtest
from core.contract import MarginSpec, initial_margin, liquidation_price
from indicators.vectorized import precompute_indicator_series
from strategies.base import Signal, Strategy

# ---------------------------------------------------------------------------
# 改造前截获的现货基准（逐位比较用；任何撮合/成本改动都会让它变红）
# ---------------------------------------------------------------------------
_SPOT_GOLDEN = {
    "final_equity": 10017.5335,
    "total_return": 0.001753,
    "total_trades": 7,
    "total_costs": 69.9493,
}
_SPOT_EQUITY_MD5 = "7c169d72267183a25a11a7a66070611c"
_SPOT_TRADES_MD5 = "36e0b4f101b2da5796188d22a47f8fe1"

#: 改造前 metrics 的全部键（metrics.py 的既有键，不得改名/丢失）
_LEGACY_METRIC_KEYS = {
    "annual_return", "avg_holding_bars", "avg_loss", "avg_slippage", "avg_win",
    "benchmark", "calmar_ratio", "cost_drag", "final_equity", "max_drawdown",
    "payoff_ratio", "profit_factor", "sharpe", "sortino", "total_costs",
    "total_return", "total_trades", "turnover", "win_rate",
}
#: 本模块新增的合约统计键（现货语义下必须全为 0，属于纯增量）
_CONTRACT_METRIC_KEYS = {"liquidations", "rejected_margin", "margin_used_peak", "funding_paid"}

#: 2026-10-22（item 2）：成交质量统计键。
#: 与上面不同类：它是**信息键**而非"合约行为增量"——现货语义下照样有成交、
#: 照样要统计 maker/taker 占比，因此**允许非 0**；但要求：
#:   ① 两个引擎都必须有；② 结构一致（同样的子键）。
_INFO_METRIC_KEYS = {"fill_quality"}


# ---------------------------------------------------------------------------
# 测试用固定策略（不注册进全局 registry，避免污染其它用例）
# ---------------------------------------------------------------------------
class _OpenLongThenHold(Strategy):
    """第 3 根K线收盘产生买入信号（下一根开盘成交），之后一直持有。"""

    name = "t_open_long"
    default_params = {}

    def __init__(self):
        super().__init__()
        self._n = 0

    def reset(self):
        super().reset()
        self._n = 0

    def on_candle(self, ctx):
        self._n += 1
        if self._n == 3 and ctx.get("position", 0.0) == 0:
            return Signal(ctx["symbol"], "buy", size_pct=1.0, strategy=self.name,
                          reason="open_long")
        return None


class _OpenShortThenHold(Strategy):
    """第 3 根收盘产生卖出信号 → contract_short 下开空并持有。"""

    name = "t_open_short"
    default_params = {}

    def __init__(self):
        super().__init__()
        self._n = 0

    def reset(self):
        super().reset()
        self._n = 0

    def on_candle(self, ctx):
        self._n += 1
        if self._n == 3 and ctx.get("position", 0.0) == 0:
            return Signal(ctx["symbol"], "sell", size_pct=1.0, strategy=self.name,
                          reason="open_short")
        return None


class _BigQtyLong(Strategy):
    """第 3 根收盘要求一个明显超出保证金能力的多头数量（用于拒单测试）。"""

    name = "t_big_qty_long"
    default_params = {}

    def __init__(self):
        super().__init__()
        self._n = 0

    def reset(self):
        super().reset()
        self._n = 0

    def on_candle(self, ctx):
        self._n += 1
        if self._n == 3 and ctx.get("position", 0.0) == 0:
            return Signal(ctx["symbol"], "buy", qty=1000.0, strategy=self.name,
                          reason="open_big")
        return None


# ---------------------------------------------------------------------------
# 数据/运行辅助
# ---------------------------------------------------------------------------
def _flat_df(n: int = 20, price: float = 100.0, freq: str = "1h",
             low_at=None, high_at=None) -> pd.DataFrame:
    """全平盘 OHLCV；可选在某根K线上打一个极值（用于触发/不触发强平）。"""
    idx = pd.date_range("2026-01-01", periods=n, freq=freq)
    px = np.full(n, float(price))
    highs = px * 1.001
    lows = px * 0.999
    if low_at:
        for i, v in low_at.items():
            lows[i] = float(v)
    if high_at:
        for i, v in high_at.items():
            highs[i] = float(v)
    return pd.DataFrame({
        "open": px, "high": highs, "low": lows, "close": px,
        "volume": np.full(n, 1000.0),
    }, index=idx)


def _run(st: Strategy, cfg: BacktestConfig, df: pd.DataFrame) -> dict:
    """直接驱动共享撮合内核（不经过策略注册表/数据清洗），返回内核结果。"""
    closes = df["close"].to_numpy(float)
    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    vols = df["volume"].to_numpy(float)
    series = precompute_indicator_series(closes, opens, highs, lows, vols,
                                         ma_fast_period=2, ma_slow_period=5)
    st.reset()
    return run_matching_loop(
        data=df, cfg=cfg, strategy=st, closes=closes, opens=opens,
        highs=highs, lows=lows, series=series, need_sr=False,
        sr_series=None, pa_series=None, volumes=vols, record_buy_trades=True)


def _cfg(**kw) -> BacktestConfig:
    base = dict(symbol="BTC/USDT", timeframe="1h", strategy_name="t", strategy_params={},
                start_cash=10000.0, fee_rate=0.0, slippage=0.0,
                leverage=5.0, contract_short=False, funding_rate=0.0)
    base.update(kw)
    return BacktestConfig(**base)


def _spec(leverage: float = 5.0, margin_mode: str = "cross",
          maint_margin_rate: float = 0.005) -> MarginSpec:
    return MarginSpec(leverage=leverage, margin_mode=margin_mode,
                      maint_margin_rate=maint_margin_rate)


# ---------------------------------------------------------------------------
# 0. 配置字段契约
# ---------------------------------------------------------------------------
def test_config_exposes_margin_fields_with_safe_defaults():
    """新增字段的默认值必须是现货语义（cross / 0.5% 维持保证金 / 开启强平）。"""
    cfg = BacktestConfig()
    assert cfg.margin_mode == "cross"
    assert cfg.maint_margin_rate == 0.005
    assert cfg.liquidate_on_break is True
    # 既有字段保持不变
    assert cfg.leverage == 1.0 and cfg.contract_short is False


# ---------------------------------------------------------------------------
# 1. 强平建模
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("margin_mode", ["cross", "isolated"])
def test_long_liquidation_triggers_at_contract_price(margin_mode):
    """多头：K线 low 触及强平价 → 以强平价强平（reason=liquidation）+ 计数。

    leverage=5、size_pct=1.0、entry=100 → 名义 50000，qty=500：
      cross 强平价 ≈ 80.402（用账户权益-维持保证金解出）
      isolated 强平价 = 100×(1-1/5+0.005) = 90.5
    两者都由 core.contract 计算，这里直接比对其返回值（禁止内核自写公式）。
    """
    cfg = _cfg(leverage=5.0, margin_mode=margin_mode)
    df = _flat_df(low_at={5: 75.0})
    r = _run(_OpenLongThenHold(), cfg, df)

    expected_liq = liquidation_price(100.0, 500.0, 10000.0, _spec(5.0, margin_mode))
    assert expected_liq is not None and expected_liq > 0
    assert expected_liq > 75.0, "测试数据的 low 必须真的击穿强平价（low=75 <= liq）"

    liqs = [t for t in r["trades"] if t.get("reason") == "liquidation"]
    assert len(liqs) == 1, f"应恰好强平一次: {r['trades']}"
    assert r["liquidations"] == 1
    assert r["position"] == 0.0
    assert liqs[0]["side"] == "sell"
    assert liqs[0]["price"] == pytest.approx(expected_liq, rel=1e-6)
    # 强平后权益=现金，且已亏掉相当一部分本金（5x 全仓）
    assert r["equity_curve"][-1] < 10000.0
    assert r["margin_used_peak"] == pytest.approx(initial_margin(500.0 * 100.0, _spec(5.0)), rel=1e-9)


@pytest.mark.parametrize("margin_mode", ["cross", "isolated"])
def test_short_liquidation_triggers_at_contract_price(margin_mode):
    """空头：K线 high 触及强平价 → 以强平价买入回补强平（close_short 标记）。

    leverage=5、size_pct=1.0、entry=100、qty=-500：
      isolated 强平价 = 100×(1+1/5-0.005) = 119.5
      cross 强平价 = entry×(lev+1)/(lev×(1+mmr)) ≈ 119.403（账户权益口径）
    """
    cfg = _cfg(leverage=5.0, contract_short=True, margin_mode=margin_mode)
    df = _flat_df(high_at={5: 125.0})
    r = _run(_OpenShortThenHold(), cfg, df)

    expected_liq = liquidation_price(100.0, -500.0, 10000.0, _spec(5.0, margin_mode))
    assert expected_liq is not None and expected_liq > 100.0
    assert expected_liq < 125.0, "测试数据必须真的击穿强平价"

    liqs = [t for t in r["trades"] if t.get("reason") == "liquidation"]
    assert len(liqs) == 1, f"应恰好强平一次: {r['trades']}"
    assert r["liquidations"] == 1
    assert r["position"] == 0.0
    assert liqs[0]["side"] == "buy"
    assert liqs[0].get("close_short") is True
    assert liqs[0]["price"] == pytest.approx(expected_liq, rel=1e-6)
    assert r["equity_curve"][-1] < 10000.0, "空头被强平必须亏钱"


def test_no_liquidation_when_price_stays_inside():
    """未触及强平价：不强平、仓位保留、liquidations=0（不得把正常回撤当爆仓）。"""
    # low=95 高于两种口径的强平价（cross≈80.4 / isolated=90.5）
    df = _flat_df(low_at={5: 95.0})
    for margin_mode in ("cross", "isolated"):
        r = _run(_OpenLongThenHold(), _cfg(margin_mode=margin_mode), df)
        assert r["liquidations"] == 0
        assert not [t for t in r["trades"] if t.get("reason") == "liquidation"]
        assert r["position"] == pytest.approx(500.0)


def test_liquidate_on_break_false_disables_model():
    """liquidate_on_break=False：对照组实验——击穿强平价也不强平。"""
    cfg = _cfg(liquidate_on_break=False)
    r = _run(_OpenLongThenHold(), cfg, _flat_df(low_at={5: 75.0}))
    assert r["liquidations"] == 0
    assert not [t for t in r["trades"] if t.get("reason") == "liquidation"]
    assert r["position"] == pytest.approx(500.0)


def test_liquidation_price_delegates_to_contract_module(monkeypatch):
    """内核必须**调用** core.contract.liquidation_price，而不是自己再算一套。

    把共享函数替换成哨兵（返回 entry×1.01）——若不发生"强平"，说明内核走了私有公式。
    """
    import backtest._matching as matching

    calls = []

    def _sentinel(entry, qty, cash, spec):
        calls.append((entry, qty, cash, spec))
        return float(entry) * 1.01

    monkeypatch.setattr(matching, "liquidation_price", _sentinel)
    r = _run(_OpenLongThenHold(), _cfg(), _flat_df())

    assert calls, "内核未调用 core.contract.liquidation_price（疑似自写强平公式）"
    assert r["liquidations"] == 1, "哨兵给出的强平价 101 应被当根 low=99.9 击穿"
    liqs = [t for t in r["trades"] if t.get("reason") == "liquidation"]
    assert len(liqs) == 1
    assert liqs[0]["price"] == pytest.approx(101.0, rel=1e-6)
    # 传入的 cash 必须是"建仓时点权益"（core.contract 的公式口径：cash+qty*(p-entry)）
    assert calls[0][2] == pytest.approx(10000.0)


# ---------------------------------------------------------------------------
# 2. 资金费
# ---------------------------------------------------------------------------
def test_funding_paid_long_pays_positive_rate():
    """正资金费 + 多头：funding_paid 为正（付出），每 8h 结算一次。"""
    cfg = _cfg(leverage=1.0, funding_rate=0.0001)
    r = _run(_OpenLongThenHold(), cfg, _flat_df(n=20))
    # 持仓后 20 根 1h 内只有 2 次 8h 结算；每次 = |100|×100×0.0001 = 1.0
    assert r["funding_paid"] == pytest.approx(2.0)
    # 全仓买入后 cash≈0（10000-100×100），资金费再付出 2.0
    assert r["cash"] == pytest.approx(-2.0)


def test_funding_paid_short_receives_positive_rate():
    """正资金费 + 空头：funding_paid 为负（收取）——方向与 core.contract 一致。"""
    cfg = _cfg(leverage=1.0, contract_short=True, funding_rate=0.0001)
    r = _run(_OpenShortThenHold(), cfg, _flat_df(n=20))
    assert r["funding_paid"] == pytest.approx(-2.0)
    # 开空收 proceeds 10000 + 资金费收取 2.0
    assert r["cash"] == pytest.approx(20000.0 + 2.0)


def test_funding_payment_delegates_to_contract_module(monkeypatch):
    """资金费必须走 core.contract.funding_payment（哨兵验证调用与方向）。"""
    import backtest._matching as matching

    calls = []

    def _sentinel(notional, rate, qty):
        calls.append((notional, rate, qty))
        return -3.0

    monkeypatch.setattr(matching, "funding_payment", _sentinel)
    r = _run(_OpenLongThenHold(), _cfg(leverage=1.0, funding_rate=0.0001), _flat_df(n=20))
    assert len(calls) == 2, f"应结算 2 次（每 8h 一次）: {calls}"
    assert r["funding_paid"] == pytest.approx(-6.0)
    # 全仓买入后 cash≈0，哨兵每次返回 -3（=收取），现金应为 +6
    assert r["cash"] == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# 3. 保证金占用 / 拒绝开仓
# ---------------------------------------------------------------------------
def test_margin_insufficient_order_is_rejected():
    """初始保证金 > 可用权益 → 拒绝该笔（rejected_margin 计数，不得产生成交）。"""
    # qty=1000 @100 → 名义 100000，5x 初始保证金 20000 > 权益 10000
    r = _run(_BigQtyLong(), _cfg(leverage=5.0), _flat_df())
    assert r["rejected_margin"] == 1
    assert r["position"] == 0.0
    assert r["cash"] == pytest.approx(10000.0), "被拒单不得改变现金"
    assert not r["trades"], f"被拒单不应产生成交记录: {r['trades']}"


def test_negative_equity_cannot_open():
    """负可用权益一律禁止开仓（即使数量很小）。"""
    counters: dict = {"rejected_margin": 0}
    # 显式 qty 才进入"杠杆加仓"分支（无 qty 且 cash<=0 时本来就买不进）
    sig = Signal("BTC/USDT", "buy", qty=1.0, strategy="t", reason="open")
    filled, cash, position, trade = _execute_fill(
        _cfg(leverage=5.0), sig, fill_price=100.0, symbol="BTC/USDT", ts="2026-01-01T00:00:00+00:00",
        cash=-100.0, position=0.0, lots=[], trades=[], strategy=None,
        record_buy_trade=True, bar_volume=0.0, entry_i=0, exit_i=0, counters=counters)
    assert filled is False and trade is None
    assert position == 0.0 and cash == -100.0
    assert counters["rejected_margin"] == 1


def test_margin_sufficient_order_fills_and_records_peak():
    """保证金够用：成交并记录峰值保证金占用（初始保证金口径）。"""
    r = _run(_OpenLongThenHold(), _cfg(leverage=5.0), _flat_df())
    assert r["rejected_margin"] == 0
    assert r["position"] == pytest.approx(500.0)
    assert r["margin_used_peak"] == pytest.approx(10000.0)


def test_spot_mode_imposes_no_margin_gate():
    """现货语义（lev=1、contract_short=False）：不启用保证金门/强平/占用统计。"""
    r = _run(_OpenLongThenHold(), _cfg(leverage=1.0), _flat_df())
    assert r["rejected_margin"] == 0 and r["liquidations"] == 0
    assert r["margin_used_peak"] == 0.0
    assert r["position"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 4. 向后兼容：现货语义逐位一致（硬要求）
# ---------------------------------------------------------------------------
def _spot_df(n: int = 320) -> pd.DataFrame:
    """确定性固定数据（seed=42、时间戳固定），与改造前基准截获时完全一致。"""
    ts = 1700000000000 + np.arange(n) * 300000
    rng = np.random.default_rng(42)
    rets = np.concatenate([np.full(n // 2 - 40, 0.0005),
                           np.full(40, -0.0012),
                           np.full(n - n // 2, 0.0002)])
    rets = rets + rng.normal(0, 0.0015, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    high = np.maximum(close, open_) * 1.002
    low = np.minimum(close, open_) * 0.998
    vol = 10.0 + rng.random(n) * 5.0
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": vol},
                        index=pd.to_datetime(ts, unit="ms", utc=True))


def _spot_cfg() -> BacktestConfig:
    return BacktestConfig(
        symbol="ETH/USDT", timeframe="5m", strategy_name="dual_ma",
        strategy_params={"fast_period": 5, "slow_period": 20, "size_pct": 0.5},
        start_cash=10000.0, fee_rate=0.001, slippage=0.0005)


def test_spot_outputs_bit_identical_to_pre_change_baseline():
    """leverage==1 且 contract_short==False：末权益/逐笔成交/权益曲线与改造前逐位一致。"""
    r = run_backtest(_spot_df(), _spot_cfg(), bootstrap=False)
    m = r["metrics"]
    assert m["final_equity"] == _SPOT_GOLDEN["final_equity"]
    assert float(m["total_return"]) == _SPOT_GOLDEN["total_return"]
    assert m["total_trades"] == _SPOT_GOLDEN["total_trades"]
    assert m["total_costs"] == _SPOT_GOLDEN["total_costs"]
    assert hashlib.md5(json.dumps(r["equity_curve"]).encode()).hexdigest() == _SPOT_EQUITY_MD5
    assert hashlib.md5(json.dumps(r["trades"], default=str, sort_keys=True)
                       .encode()).hexdigest() == _SPOT_TRADES_MD5


def test_spot_metrics_add_only_zero_valued_contract_keys():
    """现货语义下：既有 metrics 键名一个不少，新增键只允许是全 0 增量。"""
    m = run_backtest(_spot_df(), _spot_cfg(), bootstrap=False)["metrics"]
    assert set(m) - _CONTRACT_METRIC_KEYS - _INFO_METRIC_KEYS == _LEGACY_METRIC_KEYS, \
        f"metrics 键集漂移: 多={set(m) - _CONTRACT_METRIC_KEYS - _INFO_METRIC_KEYS - _LEGACY_METRIC_KEYS} " \
        f"少={_LEGACY_METRIC_KEYS - set(m)}"
    for k in _CONTRACT_METRIC_KEYS:
        assert m[k] == 0, f"现货语义下 {k} 必须为 0（不得引入行为差异）: {m[k]}"


def test_fast_engine_exposes_same_contract_metrics():
    """向量引擎与事件引擎同口径：合约统计键必须同样存在于 metrics。"""
    from backtest.fast_engine import run_backtest_fast
    m = run_backtest_fast(_spot_df(), _spot_cfg(), bootstrap=False)["metrics"]
    for k in _CONTRACT_METRIC_KEYS:
        assert k in m, f"fast_engine metrics 缺 {k}"
        assert m[k] == 0


def test_fill_quality_key_present_and_consistent_across_engines():
    """成交质量统计（2026-10-22 item 2）是**信息键**：
    现货语义下也有成交 ⇒ 允许非 0，但两个引擎都必须有、结构一致。"""
    from backtest.fast_engine import run_backtest_fast
    m_evt = run_backtest(_spot_df(), _spot_cfg(), bootstrap=False)["metrics"]
    m_fast = run_backtest_fast(_spot_df(), _spot_cfg(), bootstrap=False)["metrics"]
    for k in _INFO_METRIC_KEYS:
        assert k in m_evt, f"事件引擎 metrics 缺 {k}"
        assert k in m_fast, f"向量引擎 metrics 缺 {k}"
        assert set(m_evt[k]) == set(m_fast[k]), \
            f"{k} 两个引擎子键不一致: {set(m_evt[k]) ^ set(m_fast[k])}"
    # 口径声明必须随结果返回（回测 ≠ 实盘实测）
    assert m_evt["fill_quality"].get("source") == "backtest"
    assert m_evt["fill_quality"].get("caveat")
