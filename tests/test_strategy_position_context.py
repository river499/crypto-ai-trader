"""持仓上下文回灌（BACKLOG C-01，P0）：切策略/重启后策略必须认已有仓位。

修复前：`select_strategy` 用全新克隆，策略内部 `_entry/_side/_last_px` 全空，而引擎
仍持着仓 ⇒ 新策略当自己空仓：既不为既有仓位止损/止盈，还可能再开一笔（双倍敞口）。
本文件锁死"用接口方法 on_fill 回灌"的行为（不碰任何私有字段，对所有策略成立）。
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


class _RecStrategy:
    """最小策略桩：只实现接口里的 on_fill，记录收到的回灌。"""

    name = "rec"
    params: dict = {}

    def __init__(self):
        self.calls = []

    def on_fill(self, symbol, side, price):
        self.calls.append((symbol, side, float(price)))


@pytest.fixture()
def eng():
    e = TradingEngine(_FakeDB(), EventBus())
    e.paper = True
    e.symbols = ["BTC/USDT", "ETH/USDT"]
    e.symbol = "BTC/USDT"
    e.strategies = {s: _RecStrategy() for s in e.symbols}
    e.strategy = e.strategies["BTC/USDT"]
    return e


@pytest.mark.asyncio
async def test_restores_long_and_short_context(eng):
    eng.paper_account.positions["BTC/USDT"] = {
        "qty": 1.0, "lots": [(1.0, 100.0)], "short_lots": [], "avg_price": 100.0}
    eng.paper_account.positions["ETH/USDT"] = {
        "qty": -2.0, "lots": [], "short_lots": [(2.0, 3000.0)], "avg_price": 3000.0}
    n = await eng._restore_strategy_position_context()
    assert n == 2
    assert eng.strategies["BTC/USDT"].calls == [("BTC/USDT", "buy", 100.0)]
    assert eng.strategies["ETH/USDT"].calls == [("ETH/USDT", "sell", 3000.0)], \
        "空头必须按 sell 回灌（修复前空头读不到、直接当空仓）"


@pytest.mark.asyncio
async def test_flat_symbol_not_touched(eng):
    """空仓不得回灌假成交（否则策略会以为自己有仓、误触发止损）。"""
    eng.paper_account.positions["BTC/USDT"] = {
        "qty": 0.0, "lots": [], "short_lots": [], "avg_price": 0.0}
    n = await eng._restore_strategy_position_context()
    assert n == 0
    assert eng.strategies["BTC/USDT"].calls == []


@pytest.mark.asyncio
async def test_on_fill_exception_does_not_break_switch(eng):
    """某个策略的 on_fill 抛异常不得中断切换流程。"""
    class _Bad(_RecStrategy):
        def on_fill(self, symbol, side, price):
            raise RuntimeError("boom")

    eng.strategies["BTC/USDT"] = _Bad()
    eng.paper_account.positions["BTC/USDT"] = {
        "qty": 1.0, "lots": [(1.0, 100.0)], "short_lots": [], "avg_price": 100.0}
    n = await eng._restore_strategy_position_context()
    assert n == 0                       # 失败不计入，但不抛
