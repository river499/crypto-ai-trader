"""AI 行情解读延迟治理测试（2026-10）。

背景：实测链路 = 快照抓取(0.3~1.2s，隧道抖动可到 10s+) + 持仓上下文(冷缓存可能请求交易所，
超时 20s+) + LLM 单次 5.7s。无护栏时最坏累积到分钟级、且重复点击每次都要等完整链路。
本测试覆盖：同K线结果缓存（点击秒回）、LLM 超时明确报错(504)、上下文失败降级、
`_perf` 分段耗时字段齐备、缓存按品种/周期隔离。
"""
import asyncio
import time

import pytest
from fastapi import HTTPException

import web.api.ai as ai_api


class _FakeAnalyst:
    def __init__(self, delay: float = 0.0, boom: bool = False):
        self.calls = 0
        self.delay = delay
        self.boom = boom

    async def analyze(self, snap, position=0.0, recent_trades=None):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.boom:
            raise RuntimeError("boom")
        return {"bias": "bullish", "confidence": 0.6}


class _FakeEngine:
    def __init__(self, analyst, snap=None, ctx_boom=False, ctx_delay=0.0):
        self.symbol = "BTC/USDT"
        self.timeframe = "1h"
        self.analyst = analyst
        self.ctx_calls = 0
        self.ctx_boom = ctx_boom
        self.ctx_delay = ctx_delay
        self.snap = snap or _snap()

    async def _current_snapshot(self):
        return self.snap

    async def _fetch_vision_ohlcv(self, limit=150, symbol=None, timeframe=None):
        return [[int(c[0]), c[1], c[2], c[3], c[4], c[5]] for c in self.snap["candles"]]

    async def _analysis_context(self, snap):
        self.ctx_calls += 1
        if self.ctx_delay:
            await asyncio.sleep(self.ctx_delay)
        if self.ctx_boom:
            raise RuntimeError("exchange down")
        return 0.25, [{"pnl": 1.0}]


def _snap(last_open_ms: int = 1791800000000, symbol: str = "BTC/USDT",
          timeframe: str = "1h") -> dict:
    base = last_open_ms - 150 * 3600_000
    candles = [[base + i * 3600_000, 100.0, 101.0, 99.0, 100.0 + i * 0.1, 10.0] for i in range(150)]
    return {"symbol": symbol, "timeframe": timeframe, "candles": candles,
            "closes": [c[4] for c in candles], "indicators": {"rsi": 55.0}}


@pytest.fixture(autouse=True)
def _clean():
    ai_api._ANALYZE_CACHE.clear()
    yield
    ai_api._ANALYZE_CACHE.clear()


@pytest.fixture(autouse=True)
def _stub_math(monkeypatch):
    monkeypatch.setattr(ai_api, "_math_analysis", lambda snap: {"trend": "up"})


@pytest.mark.asyncio
async def test_second_call_hits_cache_and_skips_llm():
    an = _FakeAnalyst()
    eng = _FakeEngine(an)
    r1 = await ai_api.analyze_now({}, engine=eng)
    r2 = await ai_api.analyze_now({}, engine=eng)
    assert an.calls == 1                                  # 第二次未再调 LLM
    assert r1["result"]["_perf"]["cached"] is False
    assert r2["result"]["_perf"]["cached"] is True
    assert r2["result"]["_perf"]["cache_age_sec"] >= 0
    assert r1["result"]["bias"] == r2["result"]["bias"]


@pytest.mark.asyncio
async def test_perf_fields_present():
    eng = _FakeEngine(_FakeAnalyst())
    r = await ai_api.analyze_now({}, engine=eng)
    perf = r["result"]["_perf"]
    for k in ("elapsed_ms", "snapshot_ms", "context_ms", "llm_ms", "data_time", "data_age_sec"):
        assert k in perf, k
    assert perf["elapsed_ms"] >= perf["llm_ms"]


@pytest.mark.asyncio
async def test_llm_timeout_returns_504(monkeypatch):
    monkeypatch.setattr(ai_api, "_ANALYZE_LLM_TIMEOUT", 0.15)
    eng = _FakeEngine(_FakeAnalyst(delay=1.0))
    with pytest.raises(HTTPException) as ei:
        await ai_api.analyze_now({}, engine=eng)
    assert ei.value.status_code == 504
    assert "超时" in str(ei.value.detail)


@pytest.mark.asyncio
async def test_context_failure_degrades_not_fails():
    eng = _FakeEngine(_FakeAnalyst(), ctx_boom=True)
    r = await ai_api.analyze_now({}, engine=eng)
    assert r["ok"] is True and eng.analyst.calls == 1


@pytest.mark.asyncio
async def test_context_timeout_degrades(monkeypatch):
    monkeypatch.setattr(ai_api, "_ANALYZE_CONTEXT_TIMEOUT", 0.1)
    eng = _FakeEngine(_FakeAnalyst(), ctx_delay=1.0)
    t0 = time.perf_counter()
    r = await ai_api.analyze_now({}, engine=eng)
    assert r["ok"] is True
    assert time.perf_counter() - t0 < 1.0            # 未被上下文拖到 1s 以上


@pytest.mark.asyncio
async def test_snapshot_timeout_returns_504(monkeypatch):
    class _Slow:
        symbol = "BTC/USDT"
        timeframe = "1h"
        analyst = _FakeAnalyst()

        async def _current_snapshot(self):
            await asyncio.sleep(1.0)
            return _snap()

    monkeypatch.setattr(ai_api, "_ANALYZE_SNAPSHOT_TIMEOUT", 0.1)
    with pytest.raises(HTTPException) as ei:
        await ai_api.analyze_now({}, engine=_Slow())
    assert ei.value.status_code == 504


@pytest.mark.asyncio
async def test_cache_key_isolated_per_symbol_timeframe():
    an = _FakeAnalyst()
    eng = _FakeEngine(an)
    await ai_api.analyze_now({}, engine=eng)
    eng.snap = _snap(symbol="ETH/USDT")
    await ai_api.analyze_now({}, engine=eng)
    assert an.calls == 2                             # 不同品种不得复用

    eng.snap = _snap(last_open_ms=1791803600000, symbol="BTC/USDT")   # 新K线 → 重新解读
    await ai_api.analyze_now({}, engine=eng)
    assert an.calls == 3


@pytest.mark.asyncio
async def test_stale_snapshot_is_refreshed_before_analysis():
    """快照滞后超过 ~2.5 根K线时必须先刷新，避免"解读滞后于行情"。

    2026-10：analyze 现另拉一次**大一级周期**关键位（_attach_htf_sr，本假引擎
    timeframe=1h → 2h），抓取计数需按周期区分 —— 刷新是 (本周期,150) 一次，
    大周期是 (2h,200) 一次，两者独立计数。
    """
    old = _snap(last_open_ms=int((time.time() - 6 * 3600) * 1000))     # 落后 6 小时
    fresh = _snap(last_open_ms=int(time.time() * 1000))
    eng = _FakeEngine(_FakeAnalyst(), snap=old)
    eng.snap = old
    calls = {"n": 0, "tfs": []}

    async def _fetch(limit=150, symbol=None, timeframe=None):
        calls["n"] += 1
        calls["tfs"].append((timeframe, limit))
        return fresh["candles"]

    eng._fetch_vision_ohlcv = _fetch
    r = await ai_api.analyze_now({}, engine=eng)
    perf = r["result"]["_perf"]
    assert calls["tfs"].count(("1h", 150)) == 1, "必须有一次本周期刷新"
    assert perf["refreshed"] is True
    # 刷新后数据年龄应降到"一根K线以内"（_snap 构造的最后一根开盘时间即 last_open_ms）
    assert perf["data_age_sec"] < 2 * 3600


@pytest.mark.asyncio
async def test_fresh_snapshot_not_refreshed():
    eng = _FakeEngine(_FakeAnalyst(), snap=_snap(last_open_ms=int(time.time() * 1000)))
    calls = {"n": 0, "tfs": []}

    async def _fetch(limit=150, symbol=None, timeframe=None):
        calls["n"] += 1
        calls["tfs"].append((timeframe, limit))
        return eng.snap["candles"]

    eng._fetch_vision_ohlcv = _fetch
    r = await ai_api.analyze_now({}, engine=eng)
    assert ("1h", 150) not in calls["tfs"], "新鲜快照不得触发本周期刷新"
    assert r["result"]["_perf"]["refreshed"] is False
