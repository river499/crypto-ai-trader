"""Round 3 回归：设计通道的行情新鲜度闸门。

修复前：`engine.design_strategy` 在同品种/周期时直接用 hub 的缓存缓冲，
**从不校验新鲜度** —— 行情断流时会把几天前的K线当"当前行情"喂给 AI
（实测 5 天前的K线直接进 AI、刷新次数 0，而 /analyze 有 1 次刷新）。

事实源与交易侧 `_check_market_stale` 一致：`hub.last_kline_age()` + `_stale_threshold()`
（`settings.max_stale_seconds` 为 None → 按周期 2 根；0 → 显式关闭）。
"""
from __future__ import annotations

import time

import pytest

from config.settings import settings
from core.bus import EventBus
from core.database import Database
from engine.trading_engine import TradingEngine

FIVE_DAYS = 5 * 86400


def _candles(age_sec: float, n: int = 200) -> list:
    """`n` 根K线，最后一根开盘于 now-age（模拟缓冲停更）。"""
    now_ms = int(time.time() * 1000)
    step = 3_600_000
    last_open = now_ms - int(age_sec * 1000)
    first_open = last_open - (n - 1) * step
    return [[first_open + i * step, 100.0, 101.0, 99.0, 100.5, 1000.0] for i in range(n)]


class _FakeHub:
    def __init__(self, snap: dict, age: float):
        self._snap, self._age = snap, age

    def snapshot(self, symbol, timeframe):
        return self._snap

    def last_kline_age(self, symbol, timeframe):
        return self._age


class _SpyDesigner:
    def __init__(self):
        self.calls = 0
        self.snap = None

    async def design(self, snap, *a, **kw):
        self.calls += 1
        self.snap = snap
        return {"name": "probe_design", "params": {}}


async def _engine(db, snap: dict, age: float) -> tuple[TradingEngine, _SpyDesigner]:
    eng = TradingEngine(db, EventBus())
    eng.symbol, eng.timeframe = "BTC/USDT", "1h"
    eng.hub = _FakeHub(snap, age)
    spy = _SpyDesigner()
    eng.designer = spy                      # type: ignore[assignment]

    async def _fake_history(target, symbol=None, timeframe=None):
        return list(snap.get("candles") or [])

    eng._fetch_history_ohlcv = _fake_history   # type: ignore[assignment]
    return eng, spy


def _snap(age_sec: float) -> dict:
    return {"symbol": "BTC/USDT", "timeframe": "1h",
            "candles": _candles(age_sec), "indicators": {"close": 100.5}}


@pytest.fixture
async def db():
    d = Database("sqlite+aiosqlite:///:memory:")
    await d.init()
    try:
        yield d
    finally:
        await d.close()


@pytest.mark.asyncio
async def test_stale_market_is_rejected_before_ai_is_called(db, monkeypatch):
    monkeypatch.setattr(settings, "max_stale_seconds", None)   # 默认：按周期 2 根 = 7200s
    eng, spy = await _engine(db, _snap(FIVE_DAYS), FIVE_DAYS)
    assert eng._stale_threshold() == 7200
    with pytest.raises(RuntimeError) as ei:
        await eng.design_strategy()
    assert "秒" in str(ei.value) and "设计" in str(ei.value)
    assert spy.calls == 0, "陈旧行情绝不能进入 AI"


@pytest.mark.asyncio
async def test_fresh_market_passes_and_reaches_designer(db, monkeypatch):
    monkeypatch.setattr(settings, "max_stale_seconds", None)
    snap = _snap(60)
    eng, spy = await _engine(db, snap, 60.0)
    await eng.design_strategy()
    assert spy.calls == 1
    assert (spy.snap or {}).get("candles") is snap["candles"]


@pytest.mark.asyncio
async def test_candle_time_fallback_when_hub_has_no_record(db, monkeypatch):
    """hub 未记录 last_klines_ts（inf）时，用快照K线时间兜底。"""
    monkeypatch.setattr(settings, "max_stale_seconds", None)
    eng, spy = await _engine(db, _snap(FIVE_DAYS), float("inf"))
    with pytest.raises(RuntimeError):
        await eng.design_strategy()
    assert spy.calls == 0

    eng, spy = await _engine(db, _snap(30), float("inf"))
    await eng.design_strategy()
    assert spy.calls == 1


@pytest.mark.asyncio
async def test_explicitly_disabled_threshold_does_not_block(db, monkeypatch):
    """`max_stale_seconds=0` = 显式关闭：与交易侧 `_check_market_stale` 语义一致。"""
    monkeypatch.setattr(settings, "max_stale_seconds", 0)
    eng, spy = await _engine(db, _snap(FIVE_DAYS), FIVE_DAYS)
    assert eng._stale_threshold() == 0
    await eng.design_strategy()
    assert spy.calls == 1


@pytest.mark.asyncio
async def test_undeterminable_freshness_fails_open(db, monkeypatch):
    """无 hub、无K线 ⇒ 无法判定：不拦截（与密度门 fail-open 的口径一致）。"""
    monkeypatch.setattr(settings, "max_stale_seconds", None)
    eng = TradingEngine(db, EventBus())
    eng.symbol, eng.timeframe = "BTC/USDT", "1h"
    eng.hub = None
    eng._ensure_snapshot_fresh("BTC/USDT", "1h", {"candles": []})   # 不抛
