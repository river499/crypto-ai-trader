"""合约纸面 / 实盘路由契约测试（模块 C，2026-10-19）。

锁定四件事：
1. PaperAccount 合约化：做空开/平、逐仓 vs 全仓强平价、mark_price 触及强平后强平、
   8h 资金费方向（正费率：多头付、空头收）。
2. OrderManager 统一做空门：`allow_short(settings, strategy)` 的全局 / 策略 / 纸面
   账户三层，且纸面仍尊重 `PaperAccount.short_enabled`。
3. 实盘路由：合约模式（leverage>1 或 contract_short）走 create_contract_order
   （swap symbol、tdMode、平仓 reduceOnly=True）；现货模式保持 create_order 不变；
   合约模式却没有合约下单接口时打 error 并返回 None（绝不静默落到现货路径）。
4. 向后兼容：leverage=1 且 contract_short=False 时纸面记账与旧版逐位一致。

口径一律来自 core/contract.py；测试里的期望值只用于验证接线，不复制实现公式。
"""
from types import SimpleNamespace

import pytest

from config.settings import settings
from core.bus import EventBus
from core.contract import CROSS, DEFAULT_MAINT_MARGIN_RATE, ISOLATED
from engine.order_manager import OrderManager
from exchange.paper import PaperAccount
from strategies.base import Signal


@pytest.fixture(autouse=True)
def _spot_defaults(monkeypatch):
    """每条用例从现货默认值起步（settings 是进程级单例，必须隔离）。"""
    monkeypatch.setattr(settings, "contract_enabled", True, raising=False)
    monkeypatch.setattr(settings, "contract_short", False, raising=False)
    monkeypatch.setattr(settings, "strategy_short_enabled", False, raising=False)
    monkeypatch.setattr(settings, "contract_leverage", 1.0, raising=False)
    monkeypatch.setattr(settings, "contract_margin_mode", CROSS, raising=False)
    monkeypatch.setattr(settings, "contract_maint_margin_rate",
                        DEFAULT_MAINT_MARGIN_RATE, raising=False)


def _fake_record(*_args, **_kwargs):
    async def _record(*_a, **_k):
        return 1
    return _record


# ---------------------------------------------------------------------------
# PaperAccount：做空开/平 + 保证金口径
# ---------------------------------------------------------------------------

def test_paper_short_open_and_close():
    """做空开仓（负仓位、收 proceeds）→ 回补平空（FIFO 反向摊销）。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0, short_enabled=True)
    opened = pa.apply_fill("BTC/USDT", "sell", 2.0, 100.0)

    assert opened["position"]["qty"] == -2.0
    assert opened["closed_qty"] == 0.0
    assert opened["opened_qty"] == 2.0
    assert pa.cash == pytest.approx(10200.0)
    assert pa.avg_entry("BTC/USDT") == pytest.approx(100.0)

    closed = pa.apply_fill("BTC/USDT", "buy", 2.0, 90.0)
    assert closed["position"]["qty"] == 0.0
    assert closed["closed_qty"] == 2.0
    assert closed["opened_qty"] == 0.0
    assert pa.cash == pytest.approx(10200.0 - 180.0)


def test_paper_margin_and_liquidation_price_isolated_vs_cross():
    """逐仓强平价只看 entry/leverage/mmr；全仓用账户权益（现金+浮盈）。"""
    iso = PaperAccount(start_cash=10000.0, fee_rate=0.0, short_enabled=True,
                       leverage=10.0, margin_mode=ISOLATED)
    cross = PaperAccount(start_cash=10000.0, fee_rate=0.0, short_enabled=True,
                         leverage=10.0, margin_mode=CROSS)
    for acc in (iso, cross):
        acc.apply_fill("BTC/USDT", "sell", 1.0, 100.0)   # 名义 100，现金 10100

    # 逐仓空头：entry*(1 + 1/lev - mmr) = 100*(1+0.1-0.005)
    assert iso.liquidation_price("BTC/USDT") == pytest.approx(109.5)
    # 全仓空头：(q*entry - cash)/(q*(1+mmr))，q=-1、cash=10100
    assert cross.liquidation_price("BTC/USDT") == pytest.approx(10200.0 / 1.005)
    assert cross.liquidation_price("BTC/USDT") > iso.liquidation_price("BTC/USDT")

    # 保证金口径接线：初始 100/10、维持 100*0.005
    assert iso.initial_margin("BTC/USDT", 100.0) == pytest.approx(10.0)
    assert iso.maintenance_margin("BTC/USDT", 100.0) == pytest.approx(0.5)
    assert iso.spec.margin_mode == ISOLATED
    assert iso.spec.leverage == 10.0


# ---------------------------------------------------------------------------
# PaperAccount：强平触发
# ---------------------------------------------------------------------------

def test_paper_short_liquidation_triggered_at_mark_price():
    """逐仓空头 mark_price 触及强平价 → 强制回补，记录 liquidation_count。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0, short_enabled=True,
                      leverage=10.0, margin_mode=ISOLATED)
    pa.apply_fill("BTC/USDT", "sell", 1.0, 100.0)

    # 强平价 109.5：未触及不动作
    assert pa.mark_price("BTC/USDT", 109.49) is None
    assert pa.positions["BTC/USDT"]["qty"] == pytest.approx(-1.0)
    assert pa.liquidation_count == 0

    # 触及即强平（>= 强平价），按 mark 价回补
    res = pa.mark_price("BTC/USDT", 109.5)
    assert res is not None
    assert res["symbol"] == "BTC/USDT"
    assert res["side"] == "buy"
    assert res["qty"] == pytest.approx(1.0)
    assert res["price"] == pytest.approx(109.5)
    assert pa.positions["BTC/USDT"]["qty"] == 0.0
    assert pa.liquidation_count == 1
    assert pa.cash == pytest.approx(10000.0 + 100.0 - 109.5)

    # 已平仓后再次 mark 不重复计数
    assert pa.mark_price("BTC/USDT", 120.0) is None
    assert pa.liquidation_count == 1


def test_paper_long_liquidation_triggered_at_mark_price():
    """逐仓多头同样按强平价强平（合约口径对双向生效）。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0,
                      leverage=10.0, margin_mode=ISOLATED)
    pa.apply_fill("BTC/USDT", "buy", 1.0, 100.0)

    assert pa.liquidation_price("BTC/USDT") == pytest.approx(90.5)
    assert pa.mark_price("BTC/USDT", 90.6) is None
    res = pa.mark_price("BTC/USDT", 90.0)
    assert res is not None and res["side"] == "sell"
    assert pa.positions["BTC/USDT"]["qty"] == 0.0
    assert pa.liquidation_count == 1


# ---------------------------------------------------------------------------
# PaperAccount：8h 资金费方向
# ---------------------------------------------------------------------------

def test_paper_funding_settles_every_8h_for_long_pays_short_receives():
    """正费率：多头支付、空头收取；且只按 8h 结算一次。"""
    t0 = 1_000_000.0
    long_acc = PaperAccount(start_cash=10000.0, fee_rate=0.0)
    long_acc.apply_fill("BTC/USDT", "buy", 1.0, 100.0)      # cash 9900

    # 首次调用只建立结算基准，不收费
    assert long_acc.settle_funding(0.0001, {"BTC/USDT": 100.0}, ts=t0) == 0.0
    assert long_acc.settle_funding(0.0001, {"BTC/USDT": 100.0}, ts=t0 + 7 * 3600) == 0.0
    assert long_acc.funding_paid == 0.0

    # 满 8h：名义 100 × 0.0001 = 0.01，多头支付
    paid = long_acc.settle_funding(0.0001, {"BTC/USDT": 100.0}, ts=t0 + 8 * 3600)
    assert paid == pytest.approx(0.01)
    assert long_acc.cash == pytest.approx(9900.0 - 0.01)
    assert long_acc.funding_paid == pytest.approx(0.01)

    short_acc = PaperAccount(start_cash=10000.0, fee_rate=0.0, short_enabled=True)
    short_acc.apply_fill("BTC/USDT", "sell", 1.0, 100.0)    # cash 10100
    assert short_acc.settle_funding(0.0001, {"BTC/USDT": 100.0}, ts=t0) == 0.0
    received = short_acc.settle_funding(0.0001, {"BTC/USDT": 100.0}, ts=t0 + 8 * 3600)
    assert received == pytest.approx(-0.01)                 # 负数=收取
    assert short_acc.cash == pytest.approx(10100.0 + 0.01)
    assert short_acc.funding_paid == pytest.approx(-0.01)


def test_paper_funding_negative_rate_reverses_direction():
    """负费率：多头收取（funding_payment 为负 → 现金增加）。"""
    t0 = 1_000_000.0
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0)
    pa.apply_fill("BTC/USDT", "buy", 1.0, 100.0)
    pa.settle_funding(-0.0002, {"BTC/USDT": 100.0}, ts=t0)
    paid = pa.settle_funding(-0.0002, {"BTC/USDT": 100.0}, ts=t0 + 8 * 3600)
    assert paid == pytest.approx(-0.02)
    assert pa.cash == pytest.approx(9900.0 + 0.02)


# ---------------------------------------------------------------------------
# OrderManager：统一做空门
# ---------------------------------------------------------------------------

def test_short_gate_matrix_global_strategy_and_paper_flag(monkeypatch):
    """allow_short 三态 × 纸面账户开关：全部满足才允许开空。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0, short_enabled=True)
    om = OrderManager(None, EventBus(), paper=True, paper_account=pa)

    # 1) 全局关：策略再开也不允许
    om.set_strategy(SimpleNamespace(params={"use_short": True}))
    assert om._short_ok() is False

    # 2) 全局开 + 策略未表态（缺省允许）
    monkeypatch.setattr(settings, "contract_short", True)
    om.set_strategy(SimpleNamespace(params={}))
    assert om._short_ok() is True
    assert om._short_ok() is True                     # 无策略对象同样允许

    # 3) 全局开 + 单策略显式关闭
    om.set_strategy(SimpleNamespace(params={"use_short": False}))
    assert om._short_ok() is False
    om.set_strategy(SimpleNamespace(params={"short_enabled": False}))
    assert om._short_ok() is False

    # 4) 纸面账户本身关闭做空 → 即便全局/策略都开也不允许
    om.set_strategy(SimpleNamespace(params={}))
    pa.short_enabled = False
    assert om._short_ok() is False

    # 5) 旧字段 strategy_short_enabled 仍兼容（contract_short=False）
    monkeypatch.setattr(settings, "contract_short", False)
    monkeypatch.setattr(settings, "strategy_short_enabled", True)
    pa.short_enabled = True
    assert om._short_ok() is True


def test_order_manager_spec_resolved_from_settings_and_legacy_leverage(monkeypatch):
    """杠杆/保证金模式从 resolve_spec 取；显式 leverage 仅作旧调用覆盖。"""
    monkeypatch.setattr(settings, "contract_leverage", 5.0)
    monkeypatch.setattr(settings, "contract_margin_mode", ISOLATED)
    monkeypatch.setattr(settings, "contract_maint_margin_rate", 0.01)

    om = OrderManager(None, EventBus(), paper=True, paper_account=None, leverage=5.0)
    assert om.leverage == pytest.approx(5.0)
    assert om.margin_mode == ISOLATED
    assert om.spec.leverage == pytest.approx(5.0)
    assert om.spec.margin_mode == ISOLATED
    assert om.spec.maint_margin_rate == pytest.approx(0.01)

    # settings 仍是现货默认时，允许旧式构造参数显式给杠杆（兼容既有测试/调用）
    monkeypatch.setattr(settings, "contract_leverage", 1.0)
    monkeypatch.setattr(settings, "contract_margin_mode", CROSS)
    om2 = OrderManager(None, EventBus(), paper=True, paper_account=None, leverage=2.0)
    assert om2.leverage == pytest.approx(2.0)
    assert om2.margin_mode == CROSS


@pytest.mark.asyncio
async def test_paper_order_manager_opens_and_covers_short(monkeypatch):
    """纸面撮合链路：全局允许 + PaperAccount.short_enabled → sell 开空、buy 回补。"""
    monkeypatch.setattr(settings, "contract_short", True)
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0, slippage=0.0,
                      short_enabled=True, leverage=2.0, margin_mode=ISOLATED)
    om = OrderManager(None, EventBus(), paper=True, paper_account=pa, leverage=2.0)
    om._record_trade = _fake_record()

    opened = await om.place(Signal("BTC/USDT", "sell", size_pct=0.5), 100.0, "dual_ma")
    assert opened is not None
    assert pa.positions["BTC/USDT"]["qty"] < 0
    assert opened["opened_qty"] > 0

    cover = await om.place(Signal("BTC/USDT", "buy", qty=100.0), 100.0, "dual_ma")
    assert cover is not None
    assert pa.positions["BTC/USDT"]["qty"] == 0.0
    assert cover["closed_qty"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# 实盘路由：spot → create_order；contract → create_contract_order
# ---------------------------------------------------------------------------

class RouteExchange:
    """最小 ccxt 兼容假交易所，记录两条下单路径的调用。"""

    is_local_matching = False

    def __init__(self):
        self.spot_calls: list[dict] = []
        self.contract_calls: list[dict] = []

    @staticmethod
    def _closed(amount: float, price: float) -> dict:
        return {"id": "oid1", "status": "closed", "filled": amount, "amount": amount,
                "average": price, "fee": {"cost": 0.0}}

    async def create_order(self, symbol, otype, side, amount, price=None, params=None):
        self.spot_calls.append({"symbol": symbol, "type": otype, "side": side,
                                "amount": amount, "price": price, "params": params or {}})
        return self._closed(amount, price or 100.0)

    async def create_contract_order(self, symbol, otype, side, amount, price=None,
                                    reduce_only=False, params=None):
        self.contract_calls.append({"symbol": symbol, "type": otype, "side": side,
                                    "amount": amount, "price": price,
                                    "reduce_only": reduce_only, "params": params or {}})
        return self._closed(amount, price or 100.0)

    def market(self, symbol):
        return {"symbol": symbol, "contract": ":" in symbol,
                "precision": {}, "limits": {}}

    def amount_to_precision(self, _symbol, amount):
        return f"{float(amount):.8f}"

    def price_to_precision(self, _symbol, price):
        return f"{float(price):.8f}"


class SpotOnlyExchange:
    """只有现货 create_order 的假交易所（用于验证合约模式选错路径）。"""

    is_local_matching = False

    def __init__(self):
        self.spot_calls: list[dict] = []

    async def create_order(self, symbol, otype, side, amount, price=None, params=None):
        self.spot_calls.append({"symbol": symbol, "side": side, "amount": amount,
                                "params": params or {}})
        return {"id": "oid1", "status": "closed", "filled": amount, "amount": amount,
                "average": price or 100.0, "fee": {"cost": 0.0}}

    def market(self, symbol):
        return {"symbol": symbol, "contract": ":" in symbol,
                "precision": {}, "limits": {}}

    def amount_to_precision(self, _symbol, amount):
        return f"{float(amount):.8f}"

    def price_to_precision(self, _symbol, price):
        return f"{float(price):.8f}"


def _live_om(exchange) -> OrderManager:
    om = OrderManager(None, EventBus(), paper=False, paper_account=None)
    om.exchange = exchange
    om.protective = None
    om._record_trade = _fake_record()
    om._ensure_reconcile = lambda: None    # 测试里不启动 30s 对账循环
    return om


@pytest.mark.asyncio
async def test_live_spot_route_keeps_create_order():
    """leverage=1 且 contract_short=False：仍走原现货 create_order 路径。"""
    ex = RouteExchange()
    om = _live_om(ex)

    fill = await om.place(Signal("BTC/USDT", "buy", qty=0.1), 100.0, "dual_ma")
    assert fill is not None and fill["qty"] == pytest.approx(0.1)
    assert len(ex.spot_calls) == 1
    assert ex.contract_calls == []

    call = ex.spot_calls[0]
    assert call["symbol"] == "BTC/USDT"
    assert call["side"] == "buy"
    assert call["params"].get("clientOrderId", "").startswith("tr")
    assert "tdMode" not in call["params"]


@pytest.mark.asyncio
async def test_live_contract_route_uses_create_contract_order(monkeypatch):
    """contract_short=True：走 create_contract_order（swap symbol + tdMode=cross）。"""
    monkeypatch.setattr(settings, "contract_short", True)
    ex = RouteExchange()
    om = _live_om(ex)

    fill = await om.place(Signal("BTC/USDT", "buy", qty=0.1), 100.0, "dual_ma")
    assert fill is not None and fill["qty"] == pytest.approx(0.1)
    assert ex.spot_calls == []
    assert len(ex.contract_calls) == 1

    call = ex.contract_calls[0]
    assert call["symbol"] == "BTC/USDT:USDT"      # swap 统一代码
    assert call["side"] == "buy"
    assert call["params"].get("tdMode") == CROSS   # 默认全仓必须显式传
    assert call["reduce_only"] is False            # 开仓不带 reduceOnly
    assert call["params"].get("clientOrderId", "").startswith("tr")


@pytest.mark.asyncio
async def test_live_contract_close_sets_reduce_only_and_margin_mode(monkeypatch):
    """合约平仓（sell 冲抵多头 / buy 回补空头）必须 reduceOnly=True。"""
    monkeypatch.setattr(settings, "contract_short", True)
    monkeypatch.setattr(settings, "contract_margin_mode", ISOLATED)
    ex = RouteExchange()
    om = _live_om(ex)
    om._live_signed["BTC/USDT"] = 0.1

    fill = await om.place(Signal("BTC/USDT", "sell", qty=0.1), 100.0, "dual_ma")
    assert fill is not None
    call = ex.contract_calls[0]
    assert call["side"] == "sell"
    assert call["reduce_only"] is True
    assert call["params"].get("tdMode") == ISOLATED

    # 平空回补（buy 冲抵负仓位）同样是平仓腿
    om2 = _live_om(ex)
    om2._live_signed["BTC/USDT"] = -0.2
    await om2.place(Signal("BTC/USDT", "buy", qty=0.2), 100.0, "dual_ma")
    assert ex.contract_calls[-1]["side"] == "buy"
    assert ex.contract_calls[-1]["reduce_only"] is True


@pytest.mark.asyncio
async def test_live_contract_mode_without_contract_api_errors(monkeypatch, caplog):
    """合约模式但交易所没有 create_contract_order：打 error 并返回 None，绝不落现货路径。"""
    monkeypatch.setattr(settings, "contract_short", True)
    ex = SpotOnlyExchange()
    om = _live_om(ex)

    with caplog.at_level("ERROR", logger="engine.order_manager"):
        fill = await om.place(Signal("BTC/USDT", "buy", qty=0.1), 100.0, "dual_ma")

    assert fill is None
    assert ex.spot_calls == []
    assert any("合约" in rec.message and "create_contract_order" in rec.message
               for rec in caplog.records)


# ---------------------------------------------------------------------------
# 向后兼容：leverage=1 且 contract_short=False 逐位一致
# ---------------------------------------------------------------------------

def test_spot_backward_compat_accounting_is_unchanged():
    """现货默认：余额/手续费/FIFO 成本/仓位与改造前一致，且无强平概念。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.001, slippage=0.0)

    buy = pa.apply_fill("BTC/USDT", "buy", 1.0, 100.0)
    assert buy["cash"] == pytest.approx(10000.0 - 100.0 - 0.1)
    assert buy["closed_qty"] == 0.0 and buy["opened_qty"] == 1.0
    assert buy["cost_price"] is None

    sell = pa.apply_fill("BTC/USDT", "sell", 0.5, 110.0)
    assert sell["cost_price"] == pytest.approx(100.0)
    assert sell["closed_qty"] == 0.5 and sell["opened_qty"] == 0.0
    assert sell["cash"] == pytest.approx(9899.9 + 55.0 - 0.055)
    assert pa.positions["BTC/USDT"]["qty"] == pytest.approx(0.5)
    assert pa.positions["BTC/USDT"]["lots"] == [(0.5, 100.0)]

    # 现货语义下强平/资金费不产生副作用
    assert pa.spec.leverage == 1.0
    assert pa.liquidation_price("BTC/USDT") is None
    assert pa.mark_price("BTC/USDT", 1.0) is None
    assert pa.liquidation_count == 0
    assert pa.settle_funding(0.001, {"BTC/USDT": 110.0}, ts=1_000_000.0) == 0.0
