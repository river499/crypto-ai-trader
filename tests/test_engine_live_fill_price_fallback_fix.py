"""实盘即时成交"交易所未回传价格"兜底回归（2026-10 bug 搜查 R2）。

缺陷：engine/order_manager.py::_place_live_inner 用
`price = float(order.get("average") or order.get("price") or 0.0)` 直接落库——
部分交易所/部分时刻市价单不回传 average/price（ccxt 为 None）时按 0 价落库：
Trade.price/value=0、ORDER_FILL 事件 price=0，引擎 _record_fill 把卖出 PnL 算成
-(成本×数量)，污染每日盈亏与连亏冷却。对账回灌路径 _backfill_fill 早有 P2-7 兜底，
即时路径漏了。

复现脚本：.optim/bughunt/r2_engine_live_zero_price.py
（修复前：Trade id=1/2 price=0.0 value=0.0）
"""
import pytest
from sqlalchemy import select

from core.bus import EventBus
from core.database import Database, Trade
from core.events import Event, EventType
from engine.order_manager import OrderManager
from strategies.base import Signal


class _CollectingBus(EventBus):
    """收集所有已发布事件（总线分发循环未启动也能断言）。"""

    def __init__(self):
        super().__init__()
        self.events: list[Event] = []

    async def publish(self, event: Event) -> bool:
        self.events.append(event)
        return await super().publish(event)


class _NoPriceExchange:
    """ccxt 兼容替身：订单立即全成，但不回传 average/price。"""

    has_private = True

    def __init__(self):
        self.calls: list[tuple] = []

    async def create_order(self, symbol, otype, side, amount, price, params):
        self.calls.append((symbol, otype, side, amount, price))
        return {"id": f"oid-{len(self.calls)}", "status": "closed", "filled": amount,
                "amount": amount, "average": None, "price": None,
                "fee": {"cost": 1.0}}

    def market(self, symbol):
        return {"limits": {"amount": {"min": 0.0}, "cost": {"min": 0.0}}}

    def amount_to_precision(self, symbol, amount):
        return f"{amount:.8f}"

    def price_to_precision(self, symbol, price):
        return f"{price:.6f}"


async def _trades(db) -> list[Trade]:
    async with db.session() as s:
        return list((await s.execute(select(Trade).order_by(Trade.id))).scalars().all())


@pytest.mark.asyncio
async def test_market_fill_falls_back_to_reference_price(tmp_path):
    """市价单无价格回传 → 用引擎参考价落库，而不是 0。"""
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'np.db'}")
    await db.init()
    try:
        om = OrderManager(db, EventBus(), False, None)
        om.exchange = _NoPriceExchange()
        fill = await om.place(Signal("BTC/USDT", "buy", qty=1.0, strategy="dual_ma"),
                              60000.0, "dual_ma")
        assert fill["price"] == pytest.approx(60000.0), f"成交价应兜底为参考价，实际 {fill['price']}"
        rows = await _trades(db)
        assert rows[0].price == pytest.approx(60000.0), "Trade.price 不得为 0"
        assert rows[0].value == pytest.approx(60000.0)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_sell_pnl_not_fabricated_from_zero_price(tmp_path):
    """买卖两笔都无价格回传时，FIFO 成本与成交价仍正确（PnL 不再被算成 -成本×数量）。"""
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'np2.db'}")
    await db.init()
    try:
        om = OrderManager(db, EventBus(), False, None)
        om.exchange = _NoPriceExchange()
        await om.place(Signal("BTC/USDT", "buy", qty=1.0, strategy="dual_ma"), 60000.0, "dual_ma")
        fill = await om.place(Signal("BTC/USDT", "sell", qty=1.0, strategy="dual_ma",
                                     reason="止损"), 59000.0, "dual_ma")
        assert fill["price"] == pytest.approx(59000.0)
        assert fill["cost_price"] == pytest.approx(60000.0), "FIFO 成本应来自买入成交价"
        rows = await _trades(db)
        assert [r.price for r in rows] == [pytest.approx(60000.0), pytest.approx(59000.0)]
        # 引擎按 (fill.price - cost_price)*qty - fee 记 PnL：-1000 - 1，而不是 -60001
        pnl = (fill["price"] - fill["cost_price"]) * fill["qty"] - fill["fee"]
        assert pnl == pytest.approx(-1001.0)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_limit_order_prefers_limit_price(tmp_path):
    """限价单无价格回传时优先用限价兜底（而非引擎参考价）。"""
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'np3.db'}")
    await db.init()
    try:
        ex = _NoPriceExchange()

        async def _closed_limit(symbol, otype, side, amount, price, params):
            ex.calls.append((symbol, otype, side, amount, price))
            return {"id": "oid-lim", "status": "closed", "filled": amount, "amount": amount,
                    "average": None, "price": None, "fee": {"cost": 0.0}}

        ex.create_order = _closed_limit  # type: ignore[method-assign]
        om = OrderManager(db, EventBus(), False, None)
        om.exchange = ex
        fill = await om.place(Signal("BTC/USDT", "buy", qty=1.0, strategy="dual_ma",
                                     order_type="limit", limit_price=58000.0),
                              60000.0, "dual_ma")
        assert fill["price"] == pytest.approx(58000.0), f"限价单应用限价兜底，实际 {fill['price']}"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_order_fill_event_carries_fallback_price(tmp_path):
    """ORDER_FILL 事件（on_fill/记账用）也必须带兜底价，不能是 0。"""
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'np4.db'}")
    await db.init()
    try:
        bus = _CollectingBus()
        om = OrderManager(db, bus, False, None)
        om.exchange = _NoPriceExchange()
        await om.place(Signal("BTC/USDT", "buy", qty=1.0, strategy="dual_ma"), 60000.0, "dual_ma")
        fills = [e.payload for e in bus.events if e.type == EventType.ORDER_FILL]
        assert fills and fills[0]["price"] == pytest.approx(60000.0), fills
    finally:
        await db.close()
