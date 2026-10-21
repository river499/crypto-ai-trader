"""空头服务端兜底止损回归测试（2026-10-20，审计 B#15 补完）。

修复前 `protective_stop.sync()` 只会挂 **sell** 方向，且 `_position_book` 对空头
返回 0 ⇒ 空头永远没有交易所侧兜底止损（策略/引擎一挂就裸奔）。
本文件锁死：空头挂 **buy**、触发价在现价**上方**、方向守卫镜像、reduceOnly。
"""
import pytest

from core.bus import EventBus
from engine.protective_stop import ProtectiveStopManager


class _FakeExchange:
    def __init__(self):
        self.orders = []

    def price_to_precision(self, symbol, price):
        return f"{price:.2f}"

    def market(self, symbol):
        return {"contract": ":" in symbol}

    async def create_order(self, symbol, otype, side, amount, price, params):
        self.orders.append({"symbol": symbol, "side": side, "amount": amount,
                            "params": dict(params or {})})
        return {"id": "stop-1", "amount": amount}

    async def cancel_order(self, oid, symbol):
        return {"id": oid}

    async def fetch_open_orders(self, symbol):
        return []


def _mgr(**kw):
    ex = _FakeExchange()
    mgr = ProtectiveStopManager(ex, EventBus(), default_stop_pct=0.05, buffer_pct=0.0, **kw)
    return mgr, ex


@pytest.mark.asyncio
async def test_short_stop_places_buy_above_price():
    mgr, ex = _mgr()
    rec = await mgr.sync("BTC/USDT:USDT", 0.5, 100.0, ref_price=100.0, side="short")
    assert rec is not None
    sent = ex.orders[-1]
    assert sent["side"] == "buy", "空头兜底单必须是 buy 方向"
    assert float(sent["params"]["triggerPrice"]) > 100.0, "空头触发价必须在开仓价上方"
    assert sent["params"].get("reduceOnly") is True
    assert rec["side"] == "buy"


@pytest.mark.asyncio
async def test_long_stop_still_places_sell_below_price():
    mgr, ex = _mgr()
    await mgr.sync("BTC/USDT:USDT", 0.5, 100.0, ref_price=100.0, side="long")
    sent = ex.orders[-1]
    assert sent["side"] == "sell"
    assert float(sent["params"]["triggerPrice"]) < 100.0


@pytest.mark.asyncio
async def test_short_direction_guard_skips_when_trigger_below_price():
    """空头触发价若已低于现价（价格已大涨），挂出去会立刻成交 → 必须跳过。"""
    mgr, ex = _mgr()
    rec = await mgr.sync("BTC/USDT:USDT", 0.5, 100.0, ref_price=120.0, side="short")
    assert rec is None and ex.orders == []


@pytest.mark.asyncio
async def test_side_change_forces_replacement():
    """同标的从多头翻空头：旧 sell 单必须被替换成 buy 单。"""
    mgr, ex = _mgr()
    await mgr.sync("BTC/USDT:USDT", 0.5, 100.0, ref_price=100.0, side="long")
    await mgr.sync("BTC/USDT:USDT", 0.5, 101.0, ref_price=101.0, side="short")
    assert ex.orders[-1]["side"] == "buy"
    assert len(ex.orders) == 2, "方向变了必须重挂（不能复用旧 sell 单）"
