"""全局做空 S5：风控层做空对等回归测试（closing 豁免 + 开空仓位上限）。"""
import asyncio
import time

from engine.risk import RiskManager
from strategies.base import Signal

_SYNC = asyncio.Lock()


class _DB:
    def __init__(self, rules=None):
        self.kv = {"risk_rules": rules} if rules else {}

    async def kv_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value, is_secret=False):
        self.kv[key] = value

    async def kv_json_get(self, key, default=None):
        import json
        raw = self.kv.get(key)
        if raw is None:
            return default
        return json.loads(raw) if isinstance(raw, str) else raw

    async def kv_json_set(self, key, value):
        import json
        self.kv[key] = json.dumps(value, ensure_ascii=False)


def _rules(**over):
    base = {"min_order_value_usd": 0.0, "max_daily_loss_usd": 1_000_000.0,
            "max_trades_per_hour": 1000, "max_position_pct": 0.9,
            "max_loss_per_trade_usd": 1_000_000.0, "cooldown_minutes": 0.0,
            "flash_cooldown_minutes": 0.0, "max_vol_ratio": 100.0,
            "flash_crash_5min_drop_pct": 1.0, "flash_crash_24h_drop_pct": 1.0,
            "flash_rally_5min_rise_pct": 2.0}
    base.update(over)
    return base


def _check(rm, side, reason="", qty=None, pv=0.0, cash=10000.0, price=100.0,
           trades=(), entry=None):
    sig = Signal("BTC/USDT", side, qty=qty if qty is not None else 0.5,
                 strategy="dual_ma", reason=reason)
    return asyncio.run(rm.check(sig, price=price, cash=cash,
                                position_value=pv, daily_pnl=0.0,
                                trade_times=list(trades), entry_price=entry,
                                vol_ratio=1.0))


def test_short_open_respects_position_cap():
    """开空（sell, 空仓）超过仓位上限 → 拦截（此前 sell 开空绕过 pos-cap）。"""
    rm = RiskManager(_DB(_rules(max_position_pct=0.5)))
    ok, reason = _check(rm, "sell", qty=10, pv=0.0, cash=1000.0, price=100.0)
    assert not ok and "开空" in reason  # 名义 1000 > 1000×0.5


def test_short_open_within_cap_allowed():
    rm = RiskManager(_DB(_rules(max_position_pct=0.9)))
    ok, reason = _check(rm, "sell", qty=5, pv=0.0, cash=10000.0, price=100.0)
    assert ok, reason  # 名义 500 < 10000×0.9


def test_short_cover_exempt_from_frequency_cooldown():
    """空头止损回补（buy, position<0）豁免频率冷却（镜像平多豁免）。"""
    rm = RiskManager(_DB(_rules(max_trades_per_hour=1)))
    now = time.time()
    ok, reason = _check(rm, "buy", reason="空头止损 4.00%", qty=1.0, pv=-100.0,
                        cash=5000.0, trades=[now], entry=100.0)
    assert ok, f"空头平仓应豁免频率冷却: {reason}"


def test_long_new_buy_still_blocked_by_frequency():
    """多头新开仓仍受频率限制（豁免只给平仓方向）。"""
    rm = RiskManager(_DB(_rules(max_trades_per_hour=1)))
    now = time.time()
    ok, reason = _check(rm, "buy", reason="快线上穿", qty=1.0, pv=0.0,
                        cash=5000.0, trades=[now])
    assert not ok and "交易次数" in reason
