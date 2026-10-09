"""simulated（模拟实盘）模式成交价回归（2026-10 bug 搜查 R2）。

缺陷：SimulatedExchange.create_order 的市价单按 `self._last_price or price or 50000.0`
撮合，而 _last_price 只由 set_last_price() 赋值——生产路径从不喂价（仅测试调用），
市价单又不传 price（OrderManager 传的是 limit_price=None）→ 恒按硬编码 50000 成交。
真实参考价 60000 也记 50000：成交价/现金/持仓/PnL 与行情脱节，策略 _entry 记错。

修复：OrderManager._place_live_inner 在下单前把引擎参考价喂给本地撮合交易所
（仅 is_local_matching 生效，真实交易所行为不变）。

复现脚本：.optim/bughunt/r2_engine_sim_fill_price.py
"""
import pytest

from core.bus import EventBus
from core.database import Database
from engine.order_manager import OrderManager
from exchange.simulated import SimulatedExchange
from strategies.base import Signal


@pytest.mark.asyncio
async def test_simulated_market_fill_uses_reference_price(tmp_path):
    """市价买 0.1 @ 参考价 60000 → 成交价 60000、现金 4000（修复前 50000/5000）。"""
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'sim.db'}")
    await db.init()
    try:
        ex = SimulatedExchange(start_cash=10000.0, fee_rate=0.0, slippage=0.0)
        om = OrderManager(db, EventBus(), False, None)
        om.attach_exchange(ex)
        fill = await om.place(Signal("BTC/USDT", "buy", qty=0.1, strategy="dual_ma"),
                              60000.0, "dual_ma")
        assert fill is not None and fill["price"] == pytest.approx(60000.0), \
            f"模拟成交价应为引擎参考价 60000，实际 {fill and fill['price']}"
        assert ex._cash == pytest.approx(4000.0), f"现金应为 4000，实际 {ex._cash}"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_simulated_fill_price_tracks_market_moves(tmp_path):
    """成交价必须跟随真实参考价：30000 的一笔不得仍按 50000 成交。"""
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'sim2.db'}")
    await db.init()
    try:
        ex = SimulatedExchange(start_cash=100000.0, fee_rate=0.0, slippage=0.0)
        om = OrderManager(db, EventBus(), False, None)
        om.attach_exchange(ex)
        f1 = await om.place(Signal("BTC/USDT", "buy", qty=1.0, strategy="s"), 30000.0, "s")
        f2 = await om.place(Signal("BTC/USDT", "sell", qty=1.0, strategy="s"), 45000.0, "s")
        assert f1["price"] == pytest.approx(30000.0), f"买入价 {f1['price']}"
        assert f2["price"] == pytest.approx(45000.0), f"卖出价 {f2['price']}"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_limit_order_does_not_poison_last_price(tmp_path):
    """限价单不得把限价当成"最新价"喂给本地撮合交易所。

    否则一笔远离市价的限价挂单会把 _last_price 拉过去，后续市价单按一个
    并不存在的价格成交（喂价只接受引擎的市场参考价 last_price）。
    """
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'sim3.db'}")
    await db.init()
    try:
        class _LocalEx:
            is_local_matching = True

            def __init__(self):
                self.last = 60000.0
                self.fed: list[float] = []

            def set_last_price(self, price):
                self.last = float(price)
                self.fed.append(float(price))

            async def create_order(self, symbol, otype, side, amount, price, params):
                return {"id": "l1", "status": "closed", "filled": amount, "amount": amount,
                        "average": None, "price": None, "fee": {"cost": 0.0}}

            def market(self, symbol):
                return {"limits": {"amount": {"min": 0.0}, "cost": {"min": 0.0}}}

            def amount_to_precision(self, symbol, amount):
                return f"{amount:.8f}"

            def price_to_precision(self, symbol, price):
                return f"{price:.6f}"

        ex = _LocalEx()
        om = OrderManager(db, EventBus(), False, None)
        om.attach_exchange(ex)
        # last_price=0（无市场参考价）+ 限价 40000 → 不得把 40000 当最新价
        om.exchange = ex
        await om.place(Signal("BTC/USDT", "buy", qty=0.1, order_type="limit",
                              limit_price=40000.0, strategy="s"), 0.0, "s")
        assert ex.fed == [], f"无市场参考价时不应喂价，实际喂了 {ex.fed}"
        assert ex.last == pytest.approx(60000.0), "限价不得覆盖最新价"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_live_exchange_without_local_matching_untouched(tmp_path):
    """真实交易所（无 is_local_matching）不受影响：不得被注入本地喂价调用。"""
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'live.db'}")
    await db.init()
    try:
        calls = {}

        class _FakeLive:
            has_private = True

            async def create_order(self, symbol, otype, side, amount, price, params):
                calls["price"] = price
                return {"id": "1", "status": "closed", "filled": amount,
                        "average": 123.0, "amount": amount, "fee": {"cost": 0.0}}

            def market(self, symbol):
                return {"limits": {"amount": {"min": 0.0}, "cost": {"min": 0.0}}}

            def amount_to_precision(self, symbol, amount):
                return f"{amount:.8f}"

            def price_to_precision(self, symbol, price):
                return f"{price:.6f}"

        om = OrderManager(db, EventBus(), False, None)
        om.exchange = _FakeLive()
        fill = await om.place(Signal("BTC/USDT", "buy", qty=0.1, strategy="s"), 60000.0, "s")
        assert fill["price"] == pytest.approx(123.0)
        assert calls["price"] is None, "市价单不得给真实交易所传价格参数"
    finally:
        await db.close()
