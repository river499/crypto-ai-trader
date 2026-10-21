"""纸面账户的强平与资金费接入引擎（2026-10-20，审计 B#25）。

修复前 `PaperAccount.mark_price()` / `settle_funding()` **只有测试调用**：
纸面/模拟永不强平、永不收资金费，而回测在合约语义下两者都发生 —— 于是
"纸面比回测好看"，同一策略在两条路径上的风险画像不一致。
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


@pytest.fixture()
def eng():
    e = TradingEngine(_FakeDB(), EventBus())
    e.paper = True
    e.paper_account.leverage = 10.0
    e.paper_account.margin_mode = "isolated"
    e.paper_account.maint_margin_rate = 0.005
    e.paper_account.short_enabled = True
    e.paper_account.positions["BTC/USDT"] = {
        "qty": 1.0, "lots": [(1.0, 100.0)], "short_lots": [], "avg_price": 100.0}
    e.paper_account.cash = 1000.0
    return e


@pytest.mark.asyncio
async def test_paper_long_liquidation_on_crash(eng):
    """10x 逐仓多头：价格击穿强平价（100×(1-1/10+0.005)=90.5）→ 必须强平。"""
    hit = await eng._paper_mark_and_funding("BTC/USDT", 90.0)
    assert hit is True
    assert eng.paper_account.position_qty("BTC/USDT") == pytest.approx(0.0)
    assert eng.paper_account.liquidation_count == 1


@pytest.mark.asyncio
async def test_paper_no_liquidation_above_line(eng):
    hit = await eng._paper_mark_and_funding("BTC/USDT", 95.0)
    assert hit is False
    assert eng.paper_account.position_qty("BTC/USDT") == pytest.approx(1.0)
    assert eng.paper_account.liquidation_count == 0


@pytest.mark.asyncio
async def test_paper_spot_never_liquidates(eng):
    eng.paper_account.leverage = 1.0
    hit = await eng._paper_mark_and_funding("BTC/USDT", 10.0)
    assert hit is False
    assert eng.paper_account.liquidation_count == 0


@pytest.mark.asyncio
async def test_paper_funding_settled_after_interval(restore_funding=None):
    """资金费：首次调用只立基准，满 8h 后按方向结算（正费率多头支付）。"""
    e = TradingEngine(_FakeDB(), EventBus())
    e.paper = True
    e.paper_account.positions["BTC/USDT"] = {
        "qty": 1.0, "lots": [(1.0, 100.0)], "short_lots": [], "avg_price": 100.0}
    e.paper_account.marks["BTC/USDT"] = 100.0
    rate = 0.0001
    assert e.paper_account.settle_funding(rate, {"BTC/USDT": 100.0}, ts=1000.0) == 0.0
    paid = e.paper_account.settle_funding(rate, {"BTC/USDT": 100.0}, ts=1000.0 + 8 * 3600 + 1)
    assert paid == pytest.approx(100.0 * rate), "正费率多头应支付 notional×rate"
