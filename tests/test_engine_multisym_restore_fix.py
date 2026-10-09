"""多标的实盘重启状态回放回归（2026-10 bug 搜查 R2）。

缺陷：engine/trading_engine.py::_restore_live_position_state 只回放/只回填
主标的（restore_live_state(self.symbol) + setattr(self.strategy, ...)），
多标的实盘重启后副标的策略 _entry 恒为 None → 策略止损判据
`position > 0 and self._entry` 失效 → 交易所里的副标的真实持仓再无止损。

复现脚本：.optim/bughunt/r2_engine_multisym_restore.py
（修复前：回放只查 BTC/USDT，ETH _entry=None，ETH -50% 时无任何卖出信号）
"""
import pytest

from engine.trading_engine import TradingEngine
from strategies.price_action import PriceActionStrategy

from tests.test_reconcile import CollectingBus, FakeDB


class _LedgerOrderManager:
    """按 symbol 返回 Trade 表回放结果（模拟交易所里的真实持仓）。"""

    def __init__(self, state: dict):
        self._state = state
        self.queried: list[str] = []

    async def restore_live_state(self, symbol: str) -> dict:
        self.queried.append(symbol)
        return self._state.get(symbol, {"qty": 0.0, "entry": 0.0, "trades": 0})


def _make_engine(bus=None) -> TradingEngine:
    eng = TradingEngine(FakeDB(), bus or CollectingBus())
    eng.symbols = ["BTC/USDT", "ETH/USDT"]
    eng.symbol = "BTC/USDT"
    btc_st, eth_st = PriceActionStrategy(), PriceActionStrategy()
    eng.strategies = {"BTC/USDT": btc_st, "ETH/USDT": eth_st}
    eng.strategy = btc_st
    eng.order_manager = _LedgerOrderManager({
        "BTC/USDT": {"qty": 0.5, "entry": 48000.0, "trades": 3},
        "ETH/USDT": {"qty": 2.0, "entry": 3000.0, "trades": 5},
    })
    return eng


@pytest.mark.asyncio
async def test_all_symbols_restored_on_restart():
    """每个 symbol 都要回放并回填各自策略实例的入场价。"""
    eng = _make_engine()
    await eng._restore_live_position_state()
    assert eng.order_manager.queried == ["BTC/USDT", "ETH/USDT"], eng.order_manager.queried
    assert eng.strategy._entry == pytest.approx(48000.0)
    assert eng.strategies["ETH/USDT"]._entry == pytest.approx(3000.0), \
        "副标的入场价必须回填（否则重启后无止损）"


@pytest.mark.asyncio
async def test_secondary_symbol_stop_loss_works_after_restart():
    """回填后副标的止损判据生效：ETH 从 3000 跌到 1500 必须给出止损卖出信号。"""
    eng = _make_engine()
    await eng._restore_live_position_state()
    eth_st = eng.strategies["ETH/USDT"]
    sig = eth_st.on_candle({
        "symbol": "ETH/USDT", "price": 1500.0, "position": 2.0, "cash": 0.0,
        "indicators": {"candles_count": 100, "rsi": 50.0, "sr": {}, "pa": {}}})
    assert sig is not None and sig.side == "sell", "副标的持仓腰斩却无止损信号"


@pytest.mark.asyncio
async def test_restore_events_per_symbol():
    """每个有持仓的 symbol 各发一条 position_state_restored 事件。"""
    bus = CollectingBus()
    eng = _make_engine(bus)
    await eng._restore_live_position_state()
    syms = [e.payload["symbol"] for e in bus.events
            if e.payload.get("kind") == "position_state_restored"]
    assert syms == ["BTC/USDT", "ETH/USDT"], syms


@pytest.mark.asyncio
async def test_single_symbol_restore_unchanged():
    """单标的（向后兼容）：只回放主标的，行为与旧版一致。"""
    eng = _make_engine()
    eng.symbols = ["BTC/USDT"]
    await eng._restore_live_position_state()
    assert eng.order_manager.queried == ["BTC/USDT"]
    assert eng.strategy._entry == pytest.approx(48000.0)


@pytest.mark.asyncio
async def test_restore_failure_on_one_symbol_does_not_block_others():
    """单标的回放异常不影响其它标的（原语义：异常降级为兜底成本）。"""
    class _Boom:
        def __init__(self):
            self.queried = []

        async def restore_live_state(self, symbol: str) -> dict:
            self.queried.append(symbol)
            if symbol == "BTC/USDT":
                raise RuntimeError("DB 不可用")
            return {"qty": 2.0, "entry": 3000.0, "trades": 1}

    eng = _make_engine()
    eng.order_manager = _Boom()
    await eng._restore_live_position_state()
    assert eng.order_manager.queried == ["BTC/USDT", "ETH/USDT"]
    assert eng.strategy._entry is None
    assert eng.strategies["ETH/USDT"]._entry == pytest.approx(3000.0)
