"""多标的成交回报路由回归（2026-10 bug 搜查 R2）。

缺陷：engine/trading_engine.py::_record_fill 用 self.strategy.on_fill(...)（主标的实例），
而信号生成走 _strategy_for(symbol)（每标的独立实例）。副标的成交价于是覆盖主标的
_entry/_entry_price → 主标的持仓的止损止盈判据用错成本基，下一根 K 线被误判成
"止盈/止损"错误清仓；副标的自己的 _entry 永远为 None（其止损也不存在）。

复现脚本：.optim/bughunt/r2_engine_onfill_routing.py
（真实输出：ETH 成交后主策略 _entry 60000 → 3000，BTC 持仓在 60000→60000 零盈亏被清仓）
"""
import pytest

from core.bus import EventBus
from core.database import Database
from core.events import Event, EventType
from engine.order_manager import OrderManager
from engine.portfolio import PortfolioManager
from engine.trading_engine import TradingEngine
from exchange.paper import PaperAccount
from strategies.base import Signal
from strategies.price_action import PriceActionStrategy

from tests.conftest import make_async

SNAP = {"symbol": "BTC/USDT", "timeframe": "1h",
        "candles": [[1000, 60000.0, 60000.0, 60000.0, 60000.0, 100]],
        "closes": [60000.0],
        "indicators": {"close": 60000.0, "vol_ratio": 1.0}}


def _candle(symbol: str, price: float) -> Event:
    return Event(EventType.MARKET_CANDLE, {
        "symbol": symbol,
        "snapshot": {"symbol": symbol, "timeframe": "1h",
                     "candles": [[1000, price, price, price, price, 100]],
                     "indicators": {"close": price, "vol_ratio": 1.0,
                                    "candles_count": 100, "rsi": 50.0,
                                    "sr": {}, "pa": {}}},
    }, source="test")


async def _make_engine(tmp_path) -> TradingEngine:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'route.db'}")
    await db.init()
    eng = TradingEngine(db, EventBus())
    eng._db_for_test = db
    eng._current_snapshot = make_async(SNAP)
    eng.monitor.repoint_log_dir(str(tmp_path / "alerts"))
    eng.symbols = ["BTC/USDT", "ETH/USDT"]
    eng.symbol = "BTC/USDT"
    btc_st, eth_st = PriceActionStrategy(), PriceActionStrategy()
    eng.strategies = {"BTC/USDT": btc_st, "ETH/USDT": eth_st}
    eng.strategy = btc_st
    eng.paper = True
    eng.trade_on_open = False
    eng.running = True
    acc = PaperAccount(start_cash=100000.0, fee_rate=0.0, slippage=0.0)
    eng.paper_account = acc
    eng.order_manager = OrderManager(db, eng.bus, True, acc)
    eng.portfolio = PortfolioManager(db, eng.bus, True, acc, None)
    return eng


@pytest.mark.asyncio
async def test_on_fill_routed_to_own_symbol_strategy(tmp_path):
    """副标的成交只能更新副标的策略的入场价，主标的不受影响。"""
    eng = await _make_engine(tmp_path)
    try:
        acc = eng.paper_account
        acc.apply_fill("BTC/USDT", "buy", 0.1, 60000.0, 0.0)
        eng.strategy.on_fill("BTC/USDT", "buy", 60000.0)  # 主标的真实入场价

        await eng._execute_signal(
            Signal("ETH/USDT", "buy", qty=1.0, strategy="price_action", reason="副标的信号"),
            3000.0, 1.0)

        assert eng.strategy._entry == pytest.approx(60000.0), \
            f"主标的 _entry 被副标的成交价污染: {eng.strategy._entry}"
        assert eng.strategies["ETH/USDT"]._entry == pytest.approx(3000.0), \
            "副标的策略应收到自己的成交回报"
    finally:
        await eng._db_for_test.close()


@pytest.mark.asyncio
async def test_main_symbol_not_liquidated_by_other_symbol_fill(tmp_path):
    """零盈亏的 BTC 持仓不得因副标的成交价而被误判"止盈"清仓。"""
    eng = await _make_engine(tmp_path)
    try:
        acc = eng.paper_account
        acc.apply_fill("BTC/USDT", "buy", 0.1, 60000.0, 0.0)
        eng.strategy.on_fill("BTC/USDT", "buy", 60000.0)
        await eng._execute_signal(
            Signal("ETH/USDT", "buy", qty=1.0, strategy="price_action", reason="副标的信号"),
            3000.0, 1.0)

        await eng._on_candle(_candle("BTC/USDT", 60000.0))
        qty = acc.positions.get("BTC/USDT", {}).get("qty", 0.0)
        assert qty == pytest.approx(0.1), \
            f"BTC 在 60000→60000（零盈亏）被错误清仓，剩余 {qty}"
    finally:
        await eng._db_for_test.close()


@pytest.mark.asyncio
async def test_late_fill_entry_price_uses_own_symbol(tmp_path):
    """对账回灌（late=True）的卖出也要用该 symbol 自己的策略入场价。"""
    eng = await _make_engine(tmp_path)
    try:
        eng.strategy._entry = 60000.0
        eng.strategies["ETH/USDT"]._entry = 3000.0
        captured = {}

        async def _fake_record_fill(symbol, side, fill, strategy_name, entry_price=None,
                                    reason="", signal_dict=None):
            captured["entry_price"] = entry_price

        eng._record_fill = _fake_record_fill
        await eng._on_order_fill(Event(EventType.ORDER_FILL, {
            "symbol": "ETH/USDT", "side": "sell", "price": 3100.0, "qty": 1.0,
            "late": True, "strategy_name": "price_action"}, source="order_manager"))
        assert captured["entry_price"] == pytest.approx(3000.0), \
            f"回灌路径应取副标的入场价，实际 {captured['entry_price']}"
    finally:
        await eng._db_for_test.close()


@pytest.mark.asyncio
async def test_single_symbol_behaviour_unchanged(tmp_path):
    """单标的（向后兼容）：_strategy_for 返回 self.strategy，行为与旧版一致。"""
    eng = await _make_engine(tmp_path)
    try:
        assert eng._strategy_for("BTC/USDT") is eng.strategy
        eng.paper_account.apply_fill("BTC/USDT", "buy", 0.1, 60000.0, 0.0)
        eng.strategy.on_fill("BTC/USDT", "buy", 60000.0)
        await eng._on_candle(_candle("BTC/USDT", 61000.0))  # +1.67% < 4% 止盈
        assert eng.strategy._entry == pytest.approx(60000.0), "正常入场价不应被清掉"
    finally:
        await eng._db_for_test.close()
