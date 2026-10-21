"""阶段二 P1 修复回归测试（2026-10-19）。

覆盖：
- P1-1 /backtest/portfolio 恒 500（_load_source_df 对无 csv_path 的 body 解包）
- P1-2 math_ev 缓存键含 symbol（多标的不同标的不得互吃缓存）
- P1-3 math_analysis 做空 expected_value_pct 符号
- P1-4 /ai/analyze 指定品种拉取失败不得静默回退成引擎当前品种
"""
from types import SimpleNamespace

import pytest

import web.api.ai as ai_api
from ai.math_analysis import math_analysis
from web.api.backtest import _load_source_df


# ---------- P1-1: portfolio 恒 500 ----------

def _portfolio_like_body():
    """模拟 PortfolioRequest：有 csv_paths、没有 csv_path 字段。"""
    return SimpleNamespace(data_source="demo", csv_paths={}, exchange="binance",
                           symbol="BTC/USDT", timeframe="1h", limit=100)


@pytest.mark.asyncio
async def test_p1_load_source_df_accepts_body_without_csv_path():
    """无 csv_path 字段的 body（组合回测）不再 AttributeError→500。"""
    df = await _load_source_df(_portfolio_like_body())
    assert df is not None and len(df) > 0


@pytest.mark.asyncio
async def test_p1_load_source_df_csv_without_path_raises_400():
    """csv 数据源但缺路径：明确 400，而不是 500/静默。"""
    from fastapi import HTTPException
    body = _portfolio_like_body()
    body.data_source = "csv"
    with pytest.raises(HTTPException) as ei:
        await _load_source_df(body)
    assert ei.value.status_code == 400


# ---------- P1-2: math_ev 缓存键含 symbol ----------

def _snap(symbol: str, ts: int):
    return {"symbol": symbol, "timeframe": "5m",
            "candles": [[ts, 100.0, 101.0, 99.0, 100.5, 1000.0]]}


def test_p1_math_ev_cache_key_includes_symbol():
    from ai.math_gate import math_ev_cached
    cache: dict = {}
    calls = {"n": 0}

    def compute(snap):
        calls["n"] += 1
        return {"expected_value_pct": (snap or {}).get("symbol", "?").upper() == "AAA" and 0.01 or -0.01}

    ev1, hit1 = math_ev_cached(_snap("AAA", 1000), compute, cache)
    ev2, hit2 = math_ev_cached(_snap("BBB", 1000), compute, cache)   # 同一时间戳不同标的
    assert ev1 == 0.01 and ev2 == -0.01
    assert hit2 is False, "不同标的不得命中主标的缓存（P1-2）"
    assert calls["n"] == 2


# ---------- P1-3: 做空 EV 符号 ----------

def test_p1_math_analysis_short_ev_sign(monkeypatch):
    """做空 EV 必须为正（止盈在下方）；旧公式恒取反。"""
    def fake_direction(candles):
        return {"direction": "short", "score": 2, "confidence": 0.8}

    # math_analysis 在函数内 import compute_direction → 打源模块的补丁
    monkeypatch.setattr("ai.direction_engine.compute_direction", fake_direction)
    rows = [[1700000000000 + i * 300000, 100.0, 101.0, 99.0, 100.0 + i * 0.01, 1000.0]
            for i in range(60)]
    snap = {"symbol": "BTC/USDT", "timeframe": "5m", "candles": rows,
            "closes": [c[4] for c in rows],
            "indicators": {"close": rows[-1][4], "atr_pct": 1.0,
                           "sr": {"support": 95.0, "resistance": 105.0}}}
    out = math_analysis(snap)
    assert out, "数学分析不应为空"
    assert out["direction"] == "short"
    entry = out["entry"]
    stop = out["stop_loss"]
    tp = out["take_profit"]
    assert stop is not None and entry is not None and tp is not None
    # short 契约：stop > entry > tp
    assert stop > entry > tp
    wr = out["win_rate"]
    expected = round(wr * (entry - tp) / entry - (1 - wr) * (stop - entry) / entry, 5)
    assert out["expected_value_pct"] == pytest.approx(expected, abs=1e-4)
    assert out["expected_value_pct"] > 0, "该构造下做空 EV 应为正"


# ---------- P1-4: analyze 指定品种失败不得回退 ----------

class _FakeEngine:
    def __init__(self):
        self.symbol = "ETH/USDT"
        self.timeframe = "5m"
        self.analyst = _Analyst()

    async def _current_snapshot(self, symbol=None, timeframe=None):
        return {"symbol": self.symbol, "timeframe": self.timeframe,
                "candles": [[1700000000000, 2000.0, 2010.0, 1990.0, 2005.0, 1000.0]],
                "closes": [2005.0], "indicators": {"close": 2005.0}}

    async def _fetch_vision_ohlcv(self, limit=150, symbol=None, timeframe=None):
        raise TimeoutError("network down")

    async def _analysis_context(self, snap):
        return 0.0, []


class _Analyst:
    async def analyze(self, snap, position=0.0, recent_trades=None):
        return {"bias": "neutral", "confidence": 0.3, "summary": "x"}


@pytest.mark.asyncio
async def test_p1_analyze_custom_symbol_failure_raises_502(monkeypatch):
    """指定不同品种但行情拉取失败：502 明确报错，绝不静默给出 ETH 的解读。"""
    from fastapi import HTTPException
    monkeypatch.setattr(ai_api, "_ANALYZE_SNAPSHOT_TIMEOUT", 2.0)
    monkeypatch.setattr(ai_api, "_ANALYZE_FETCH_TIMEOUT", 2.0)
    monkeypatch.setattr(ai_api, "_ANALYZE_CONTEXT_TIMEOUT", 2.0)
    with pytest.raises(HTTPException) as ei:
        await ai_api.analyze_now({"symbol": "BTC/USDT"}, engine=_FakeEngine())
    assert ei.value.status_code == 502
    assert "BTC/USDT" in str(ei.value.detail)


# ---------- P1-7: protective.release() 失败必须中止卖单 ----------

class _FailReleaseProtective:
    def __init__(self):
        self.calls = 0

    async def release(self, symbol):
        self.calls += 1
        return False        # 撤单失败（交易所侧兜底止损仍在）


class _BalExchange:
    has_private = True

    async def fetch_balance(self):
        return {"USDT": {"free": 1000.0, "total": 1000.0},
                "BTC": {"free": 1.0, "total": 1.0}}


@pytest.mark.asyncio
async def test_p1_sell_aborted_when_protective_release_fails():
    """P1-7：兜底止损撤单失败时不得继续下卖单（否则同一持仓被卖两次）。"""
    from core.bus import EventBus
    from engine.order_manager import OrderManager
    from strategies.base import Signal
    from tests.test_reconcile import FakeDB

    om = OrderManager(FakeDB(), EventBus(), paper=False, paper_account=None)
    om.exchange = _BalExchange()
    om.protective = _FailReleaseProtective()
    om._monitor = None
    res = await om._place_live_inner(
        Signal("BTC/USDT", "sell", size_pct=1.0, strategy="t", reason="x"), 100.0, "t")
    assert res is None, "release 失败必须中止本次卖单"
    assert om.protective.calls == 1
