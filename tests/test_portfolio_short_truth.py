"""持仓展示口径（BACKLOG B-14 follow-up）：空头成本与未实现盈亏必须是真值。

修复前：
- 纸面：成本取 `PaperAccount.avg_price()`，而它**只读多头 lots** ⇒ 空头成本恒 0，
  `unrealized_pnl = (price - 0) * qty` 符号与量级全错（0.1 BTC 空头 @50000、现价 45000
  真值 +500，旧口径给 -4500）。
- 实盘：`unrealized_pnl` 硬编码 0.0，且持仓只从现货钱包 `total` 推导 ⇒ 空头（钱包里
  没有负余额）整体不出现。
"""
import pytest

from core.bus import EventBus
from engine.portfolio import PortfolioManager
from exchange.paper import PaperAccount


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

    async def save_equity_snapshot(self, *a, **k):
        return None


@pytest.fixture()
def paper_mgr():
    acct = PaperAccount(start_cash=10000.0, fee_rate=0.0)
    acct.positions["BTC/USDT"] = {
        "qty": -0.1, "lots": [], "short_lots": [(0.1, 50000.0)], "avg_price": 50000.0}
    mgr = PortfolioManager(_FakeDB(), EventBus(), True, acct, None)
    mgr._last_prices = {"BTC/USDT": 45000.0}
    return mgr, acct


@pytest.mark.asyncio
async def test_paper_short_cost_and_pnl_are_truthful(paper_mgr):
    mgr, acct = paper_mgr
    snap = await mgr.snapshot(persist=False)
    row = snap["positions"][0]
    assert row["qty"] == pytest.approx(-0.1)
    assert row["avg_price"] == pytest.approx(50000.0), "空头成本必须来自 short_lots（修复前为 0）"
    assert row["unrealized_pnl"] == pytest.approx(500.0), \
        "0.1 BTC 空 @50000、现价 45000 ⇒ 浮盈 +500（修复前给 -4500）"
    # 权益口径不变：cash + Σqty×price
    assert snap["equity"] == pytest.approx(10000.0 + (-0.1) * 45000.0)


@pytest.mark.asyncio
async def test_paper_short_pnl_sign_flips_above_entry(paper_mgr):
    mgr, acct = paper_mgr
    mgr._last_prices = {"BTC/USDT": 55000.0}
    snap = await mgr.snapshot(persist=False)
    assert snap["positions"][0]["unrealized_pnl"] == pytest.approx(-500.0)


@pytest.mark.asyncio
async def test_paper_positions_value_falls_back_to_short_cost():
    """缺价时不得按 0 估值：兜底成本必须取空头 short_lots 成本。"""
    acct = PaperAccount(start_cash=0.0, fee_rate=0.0)
    acct.positions["BTC/USDT"] = {
        "qty": -2.0, "lots": [], "short_lots": [(2.0, 100.0)], "avg_price": 100.0}
    assert acct.positions_value({}) == pytest.approx(-200.0)


@pytest.mark.asyncio
async def test_live_short_row_comes_from_ledger():
    """实盘：钱包里没有空头（base total=0），必须由注入的带符号账本补出该行。"""
    class _Ex:
        has_private = True

        async def fetch_balance(self):
            return {"total": {"USDT": 1000.0}, "free": {"USDT": 1000.0}, "used": {}}

    mgr = PortfolioManager(_FakeDB(), EventBus(), False, None, _Ex())
    mgr._last_prices = {"BTC/USDT": 45000.0}
    mgr.symbols = ["BTC/USDT"]
    mgr.position_source = lambda sym: (-0.1, 50000.0)     # 带符号账本：0.1 BTC 空头
    snap = await mgr.snapshot(persist=False)
    row = next(x for x in snap["positions"] if x["symbol"] == "BTC/USDT")
    assert row["side"] == "short"
    assert row["avg_price"] == pytest.approx(50000.0)
    assert row["unrealized_pnl"] == pytest.approx(500.0), "修复前恒 0"
