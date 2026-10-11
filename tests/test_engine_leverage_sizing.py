"""实盘杠杆口径修复回归测试（逻辑审查结论 1/2）。

1. OrderManager._resolve_qty：leverage>1 参与 qty 放大且不再被现货现金上限钳制
   （此前实盘/纸面下单恒按现货口径，回测/纸面与实盘不一致）。
2. RiskManager 比例下单 order_value 估算乘 leverage（此前 pos-cap 按未放大金额判定，
   杠杆下单仓位上限最多可被突破 lev×）。
"""
import asyncio

from engine.order_manager import OrderManager
from engine.risk import RiskManager
from strategies.base import Signal


class _StubAccount:
    """_resolve_qty 只消费 cash/fee_rate/positions。"""
    cash = 10000.0
    fee_rate = 0.001
    positions = {}


def _om(leverage: float) -> OrderManager:
    om = OrderManager(None, None, True, _StubAccount(), leverage=leverage)
    om.exchange = object()  # _resolve_qty 不触碰 exchange
    return om


def test_resolve_qty_leverage_scales_and_no_cap():
    """leverage=2：买入 qty = cash×size×2/price，且不再钳制到 cash/price。"""
    om = _om(2.0)
    sig = Signal("BTC/USDT", "buy", size_pct=0.5, strategy="dual_ma")
    qty = om._resolve_qty(sig, price=100.0)
    assert abs(qty - (10000.0 * 0.5 * 2.0 / 100.0)) < 1e-9, qty  # 100（非 50）
    assert qty >= 100.0 - 1e-9, "杠杆路径不应被现货现金上限钳制"


def test_resolve_qty_spot_still_capped():
    """leverage=1（默认）：维持现货口径（含手续费现金钳制）。"""
    om = _om(1.0)
    sig = Signal("BTC/USDT", "buy", size_pct=0.5, strategy="dual_ma")
    qty = om._resolve_qty(sig, price=100.0)
    # 现货：qty = min(cash×0.5/100, cash/(100×1.001)) = 50
    assert abs(qty - 50.0) < 1e-9, qty


class _DB:
    def __init__(self, rules):
        self.kv = {"risk_rules": rules}

    async def kv_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value, is_secret=False):
        self.kv[key] = value

    async def kv_json_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_json_set(self, key, value):
        self.kv[key] = value


def _rules(**over):
    base = {"min_order_value_usd": 0.0, "max_daily_loss_usd": 1_000_000.0,
            "max_trades_per_hour": 1000, "max_position_pct": 0.9,
            "max_loss_per_trade_usd": 1_000_000.0, "cooldown_minutes": 0.0,
            "flash_cooldown_minutes": 0.0, "max_vol_ratio": 100.0,
            "flash_crash_5min_drop_pct": 1.0, "flash_crash_24h_drop_pct": 1.0,
            "flash_rally_5min_rise_pct": 2.0}
    base.update(over)
    return base


def _check(rm, side="buy", size=0.5):
    sig = Signal("BTC/USDT", side, size_pct=size, strategy="dual_ma")
    return asyncio.run(rm.check(sig, price=100.0, cash=1000.0,
                                position_value=0.0, daily_pnl=0.0,
                                trade_times=[], entry_price=None, vol_ratio=1.0))


def test_risk_order_value_scaled_by_leverage():
    """leverage=2 时比例下单 order_value=1000×0.5×2=1000 > 1000×0.9 → 拦截
    （此前按 500 估算放行 → 实际名义仓位突破上限）。"""
    rm = RiskManager(_DB(_rules(max_position_pct=0.9)), leverage=2.0)
    ok, reason = _check(rm)
    assert not ok and "仓位比例" in reason


def test_risk_order_value_spot_unchanged():
    """leverage=1（默认）：行为与旧版一致（500 < 900 放行）。"""
    rm = RiskManager(_DB(_rules(max_position_pct=0.9)))
    ok, reason = _check(rm)
    assert ok, reason
