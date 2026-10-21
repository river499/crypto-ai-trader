"""引擎 ↔ 策略保护位互联测试（2026-10-20）。

背景：`protective_levels()` 此前**只有回测**消费，实盘/纸面引擎从不调用，
导致同一策略在回测（盘中触价）与实盘（收盘价判定）之间止损精度不一致。
本文件锁死新链路：引擎在每根 K 线按上一根收盘给出的保护位做**触价**判定，
触发即以触价位平仓（bypass_risk，避免被冷却/频率闸门拦住）。
"""
import pytest

from core.bus import EventBus
from engine.trading_engine import TradingEngine


class _FakeDB:
    def __init__(self):
        self.kv = {}

    async def kv_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value):
        self.kv[key] = value

    async def kv_json_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_json_set(self, key, value, is_secret=False):
        self.kv[key] = value


def _bar(open_, high, low, close):
    return [[1700000000000, open_, high, low, close, 1000.0]]


@pytest.fixture()
def eng():
    e = TradingEngine(_FakeDB(), EventBus())
    e.paper = True
    closed = []

    async def _fake_close(symbol, qty, level, reason):
        closed.append((symbol, qty, level, reason))
        e.paper_account.positions.pop(symbol, None)
        e._prot_levels.pop(symbol, None)

    e._close_at_protective = _fake_close
    e._closed = closed
    return e


def _set_pos(eng, symbol, qty, avg=100.0):
    eng.paper_account.positions[symbol] = {"qty": qty, "avg_price": avg}


@pytest.mark.asyncio
async def test_long_stop_triggers_intrabar(eng):
    _set_pos(eng, "BTC/USDT", 1.0)
    eng._prot_levels["BTC/USDT"] = {"stop": 95.0, "take_profit": None}
    ok = await eng._try_protective_exit("BTC/USDT", {"candles": _bar(100, 101, 94, 96)}, 96.0)
    assert ok is True
    assert eng._closed and eng._closed[-1][2] == pytest.approx(95.0)
    assert "止损" in eng._closed[-1][3]


@pytest.mark.asyncio
async def test_long_stop_not_hit_keeps_position(eng):
    _set_pos(eng, "BTC/USDT", 1.0)
    eng._prot_levels["BTC/USDT"] = {"stop": 95.0, "take_profit": None}
    ok = await eng._try_protective_exit("BTC/USDT", {"candles": _bar(100, 101, 96, 99)}, 99.0)
    assert ok is False and not eng._closed


@pytest.mark.asyncio
async def test_long_take_profit_triggers_intrabar(eng):
    _set_pos(eng, "BTC/USDT", 1.0)
    eng._prot_levels["BTC/USDT"] = {"stop": 95.0, "take_profit": 105.0}
    ok = await eng._try_protective_exit("BTC/USDT", {"candles": _bar(100, 106, 99, 104)}, 104.0)
    assert ok is True
    assert eng._closed and eng._closed[-1][2] == pytest.approx(105.0)
    assert "止盈" in eng._closed[-1][3]


@pytest.mark.asyncio
async def test_short_stop_and_tp_are_mirrored(eng):
    _set_pos(eng, "BTC/USDT", -1.0)
    eng._prot_levels["BTC/USDT"] = {"stop": 105.0, "take_profit": None}
    assert await eng._try_protective_exit("BTC/USDT", {"candles": _bar(100, 106, 99, 104)}, 104.0) is True
    assert eng._closed[-1][1] == pytest.approx(-1.0), "空头平仓数量应为负（buy 回补）"

    eng._closed.clear()
    _set_pos(eng, "BTC/USDT", -1.0)
    eng._prot_levels["BTC/USDT"] = {"stop": 105.0, "take_profit": 92.0}
    assert await eng._try_protective_exit("BTC/USDT", {"candles": _bar(100, 101, 91, 93)}, 93.0) is True
    assert eng._closed[-1][2] == pytest.approx(92.0)


@pytest.mark.asyncio
async def test_flat_position_clears_levels_and_does_nothing(eng):
    eng._prot_levels["BTC/USDT"] = {"stop": 95.0, "take_profit": None}
    assert await eng._try_protective_exit("BTC/USDT", {"candles": _bar(100, 101, 90, 91)}, 91.0) is False
    assert "BTC/USDT" not in eng._prot_levels


@pytest.mark.asyncio
async def test_missing_candles_or_levels_is_noop(eng):
    _set_pos(eng, "BTC/USDT", 1.0)
    assert await eng._try_protective_exit("BTC/USDT", {}, 100.0) is False
    eng._prot_levels["BTC/USDT"] = {"stop": 95.0}
    assert await eng._try_protective_exit("BTC/USDT", {"candles": []}, 100.0) is False
