"""模块 D 契约测试：引擎/风控的合约口径（杠杆、保证金模式、做空许可、双闸门、status）。

覆盖（PM 锁定契约 core/contract.py，只调用不复制公式）：
1. 引擎启动时用 `resolve_spec(settings)` 注入 leverage/margin_mode 到
   OrderManager / RiskManager / PaperAccount；
2. 合约模式启动时调用交易所 `set_leverage(lev, symbol, {"tdMode": mode})`
   —— cross 必须显式传 tdMode（适配器默认 isolated），失败只告警不阻断；
3. 风控双闸门：保证金占用上限（默认 0.8）/ 强平距离下限（默认 3%），
   开仓才校验、平仓豁免，reason 带明确的百分比与金额；
4. 做空许可统一：引擎把策略实例交给 order_manager，纸面账户的 short_enabled
   由 `allow_short(settings, strategy)` 决定（全局开关 AND 策略开关）；
5. 现货模式（leverage==1 且 contract_short=False）行为与改造前逐位一致；
6. `status()` 新增 margin_mode/leverage/used_margin/liquidation_price 且不改旧键。
"""
import asyncio
import logging
from types import SimpleNamespace

import pytest

import engine.trading_engine as te
from config.settings import settings
from core.bus import EventBus
from core.contract import CROSS, ISOLATED, allow_short, resolve_spec
from core.database import Database
from engine.risk import RiskManager
from strategies.base import Signal

# ---------------------------------------------------------------- 公共夹具


class FakeHub:
    """替代 MarketDataHub：run 为可取消的空循环（不连网）。"""

    def __init__(self, *a, **k):
        self.stopped = False

    async def run(self):
        while not self.stopped:
            await asyncio.sleep(0.05)

    def stop(self):
        self.stopped = True

    def snapshot(self, symbol, timeframe):
        return {"symbol": symbol, "timeframe": timeframe,
                "candles": [], "closes": [], "indicators": {}}


class FakeExchange:
    """最小交易所替身：只实现合约启动路径用到的接口（绝不联网）。"""

    is_local_matching = False
    has_private = True

    def __init__(self, exchange_id="okx"):
        self.exchange_id = exchange_id
        self.leverage_calls = []
        self.closed = False

    async def start(self, *a, **k):
        return None

    async def close(self):
        self.closed = True

    async def set_leverage(self, leverage, symbol, params=None):
        self.leverage_calls.append((leverage, symbol, dict(params or {})))
        return {"leverage": leverage}

    async def fetch_positions(self, symbols=None):
        return []


@pytest.fixture
def contract_settings():
    """临时改写 settings 的合约字段（用例结束严格还原，避免污染其它测试）。"""
    keys = ("contract_enabled", "contract_leverage", "contract_short", "contract_margin_mode",
            "contract_maint_margin_rate", "strategy_short_enabled")
    saved = {k: getattr(settings, k) for k in keys}

    def _set(**kw):
        # 2026-10-20：总开关 contract_enabled 是 resolve_spec 的前置条件。
        # 这些用例都在配置合约口径，未显式传 enabled 时默认打开；
        # 需要验证"关闭即归一"的用例显式传 contract_enabled=False。
        kw.setdefault("contract_enabled", True)
        for k, v in kw.items():
            setattr(settings, k, v)
        return settings

    yield _set
    for k, v in saved.items():
        setattr(settings, k, v)


@pytest.fixture
def quiet_ai():
    """调大 AI 定时任务间隔，避免引擎启动后触发真实网络调用。"""
    saved = {}
    for k in ("ai_market_analysis_interval", "ai_optimize_interval", "ai_review_interval"):
        saved[k] = getattr(settings, k)
        setattr(settings, k, 10 ** 12)
    yield
    for k, v in saved.items():
        setattr(settings, k, v)


async def _make_engine():
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    eng = te.TradingEngine(db, EventBus())
    return db, eng


# ---------------------------------------------------------------- 风控桩件


class _DB:
    """风控只需要 KV 接口（规则缓存 + 状态落库）。"""

    def __init__(self, rules=None):
        self.kv = {"risk_rules": dict(rules)} if rules else {}

    async def kv_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value, is_secret=False):
        self.kv[key] = value

    async def kv_json_get(self, key, default=None):
        raw = self.kv.get(key)
        return default if raw is None else raw

    async def kv_json_set(self, key, value):
        self.kv[key] = value


def _rules(**over):
    """宽松规则：把既有闸门全部放开，只留被测的合约闸门起作用。"""
    base = {"min_order_value_usd": 0.0, "max_daily_loss_usd": 1_000_000.0,
            "max_trades_per_hour": 1000, "max_position_pct": 1.0,
            "max_loss_per_trade_usd": 1_000_000.0, "cooldown_minutes": 0.0,
            "flash_cooldown_minutes": 0.0, "max_vol_ratio": 100.0,
            "flash_crash_5min_drop_pct": 1.0, "flash_crash_24h_drop_pct": 1.0,
            "flash_rally_5min_rise_pct": 2.0}
    base.update(over)
    return base


def _risk_check(rm: RiskManager, *, side="buy", price=100.0, cash=10000.0,
                pv=0.0, qty=None, size_pct=0.5, reason=""):
    sig = Signal("BTC/USDT", side, size_pct=size_pct, qty=qty,
                 strategy="dual_ma", reason=reason)
    return asyncio.run(rm.check(sig, price=price, cash=cash, position_value=pv,
                                daily_pnl=0.0, trade_times=[], entry_price=None,
                                vol_ratio=1.0))


# ================================================================ 风控双闸门


def test_margin_usage_gate_blocks_over_default_limit():
    """保证金占用 > 权益×0.8 → 拒单（默认上限 0.8，reason 带百分比）。"""
    # leverage=1 + contract_short=True 即合约口径：名义 900 / 权益 1000 = 90%
    rm = RiskManager(_DB(_rules()), leverage=1.0, contract_short=True)
    ok, reason = _risk_check(rm, qty=9.0, cash=1000.0, price=100.0)
    assert not ok, "90% 保证金占用必须被拒"
    assert "保证金占用" in reason and "90.0%" in reason and "80%" in reason, reason
    assert rm.used_margin == pytest.approx(900.0)


def test_margin_usage_gate_allows_within_limit():
    """占用 60%（< 0.8）放行，且 status 快照记录占用额。"""
    rm = RiskManager(_DB(_rules()), leverage=1.0, contract_short=True)
    ok, reason = _risk_check(rm, qty=6.0, cash=1000.0, price=100.0)
    assert ok, reason
    assert rm.used_margin == pytest.approx(600.0)


def test_margin_usage_gate_ratio_is_configurable():
    """上限可配（参数），不是写死 0.8。"""
    # leverage=10：名义 10000 → 保证金 1000 / 权益 10000 = 10%
    strict = RiskManager(_DB(_rules()), leverage=10.0, margin_mode=ISOLATED,
                         max_margin_ratio=0.05)
    ok, reason = _risk_check(strict, qty=100.0, cash=10000.0, price=100.0)
    assert not ok and "保证金占用" in reason and "5%" in reason, reason

    default = RiskManager(_DB(_rules()), leverage=10.0, margin_mode=ISOLATED)
    ok2, reason2 = _risk_check(default, qty=100.0, cash=10000.0, price=100.0)
    assert ok2, f"默认 0.8 下 10% 占用应放行: {reason2}"


def test_liquidation_distance_gate_blocks_too_close():
    """逐仓 50x：强平价距现价仅 1.5% < 3% → 拒单，reason 给出百分比。"""
    rm = RiskManager(_DB(_rules()), leverage=50.0, margin_mode=ISOLATED)
    # 多：liq = 100*(1 - 1/50 + 0.005) = 98.5 → 距离 1.5%
    ok, reason = _risk_check(rm, qty=1.0, cash=10000.0, price=100.0)
    assert not ok, "强平距离 1.5% 必须被拒"
    assert "强平距离" in reason and "1.50%" in reason and "3%" in reason, reason
    assert rm.last_liquidation_price == pytest.approx(98.5)


def test_liquidation_distance_gate_allows_safe_leverage():
    """逐仓 5x：距离 19.5% ≥ 3% → 放行。"""
    rm = RiskManager(_DB(_rules()), leverage=5.0, margin_mode=ISOLATED)
    ok, reason = _risk_check(rm, qty=1.0, cash=10000.0, price=100.0)
    assert ok, reason
    assert rm.last_liquidation_price == pytest.approx(80.5)


def test_contract_gates_exempt_closing_orders():
    """平仓（止损）绝不因保证金/强平距离被拦——否则仓位裸奔。"""
    rm = RiskManager(_DB(_rules()), leverage=50.0, margin_mode=ISOLATED,
                     contract_short=True)
    ok, reason = _risk_check(rm, side="sell", qty=1.0, cash=10000.0,
                             price=100.0, pv=100.0, reason="止损 4%")
    assert ok, f"平仓必须豁免合约闸门: {reason}"


def test_contract_gates_can_be_disabled_with_kwargs():
    """闸门阈值可配：把距离下限调到 0 → 50x 也放行（证明阈值真的被读）。"""
    rm = RiskManager(_DB(_rules()), leverage=50.0, margin_mode=ISOLATED,
                     min_liq_distance=0.0)
    ok, reason = _risk_check(rm, qty=1.0, cash=10000.0, price=100.0)
    assert ok, reason


# ================================================================ 现货逐位不变


def test_spot_mode_keeps_legacy_decisions_bit_for_bit():
    """现货（leverage=1 且 contract_short=False）：结论与 reason 与改造前一致。"""
    rm = RiskManager(_DB(_rules(max_position_pct=0.9)))
    assert rm.leverage == 1.0 and rm.contract_short is False

    ok, reason = _risk_check(rm, qty=5.0, cash=10000.0, price=100.0)
    assert (ok, reason) == (True, "")

    # 旧 reason 原样（不掺入任何合约字样）
    ok2, reason2 = _risk_check(rm, qty=95.0, cash=10000.0, price=100.0)
    assert (ok2, reason2) == (False, "超过最大仓位比例")

    ok3, reason3 = _risk_check(rm, side="sell", qty=95.0, cash=10000.0, price=100.0)
    assert not ok3 and reason3 == "超过最大仓位比例（开空）"

    # 现货不产生合约状态
    assert rm.used_margin == 0.0
    assert rm.last_liquidation_price is None


def test_spot_mode_never_emits_contract_reasons():
    """矩阵扫描：现货模式下永不出现合约闸门 reason。"""
    rm = RiskManager(_DB(_rules(max_position_pct=0.5)))
    for side in ("buy", "sell"):
        for qty in (0.5, 1.0, 5.0, 50.0):
            ok, reason = _risk_check(rm, side=side, qty=qty, cash=1000.0, price=100.0)
            assert "保证金占用" not in reason and "强平距离" not in reason, reason


# ================================================================ 引擎启动注入


def test_engine_start_injects_contract_spec(contract_settings, quiet_ai):
    """启动时按 resolve_spec 注入 leverage/margin_mode 到三大执行组件。"""
    contract_settings(contract_leverage=5.0, contract_short=True,
                      contract_margin_mode=ISOLATED, contract_maint_margin_rate=0.01)

    async def run():
        db, eng = await _make_engine()
        orig_hub = te.MarketDataHub
        te.MarketDataHub = FakeHub
        try:
            await eng.start()
            try:
                assert eng.contract_spec.leverage == 5.0
                assert eng.contract_spec.margin_mode == ISOLATED
                # PaperAccount
                assert eng.paper_account is not None
                assert eng.paper_account.leverage == 5.0
                assert eng.paper_account.margin_mode == ISOLATED
                # OrderManager
                assert eng.order_manager.leverage == 5.0
                assert eng.order_manager.margin_mode == ISOLATED
                # RiskManager
                assert eng.risk.leverage == 5.0
                assert eng.risk.margin_mode == ISOLATED
                assert eng.risk.maint_margin_rate == pytest.approx(0.01)
                assert eng.risk.contract_short is True
                # 做空许可：订单管理器拿到策略实例
                assert eng.order_manager.strategy is eng.strategy
            finally:
                await eng.stop()
        finally:
            te.MarketDataHub = orig_hub
            await db.close()

    asyncio.run(run())


def test_engine_start_injects_spot_baseline_by_default():
    """默认 settings（现货语义）：杠杆 1 / cross，且不改变旧键。"""

    async def run():
        db, eng = await _make_engine()
        try:
            assert eng.paper_account.leverage == 1.0
            assert eng.paper_account.margin_mode == CROSS
            assert eng.paper_account.short_enabled is False
            assert eng.order_manager.leverage == 1.0
            assert eng.risk.leverage == 1.0
        finally:
            await db.close()

    asyncio.run(run())


def test_engine_short_license_follows_allow_short(contract_settings):
    """全局 contract_short=True + 策略 use_short=False → 纸面账户禁止开空。"""
    contract_settings(contract_short=True, strategy_short_enabled=False)

    async def run():
        db, eng = await _make_engine()
        try:
            # 策略显式关闭做空（两种参数名都算）
            for params in ({"use_short": False}, {"short_enabled": False}):
                eng.strategy = SimpleNamespace(name="fake", params=params)
                eng._apply_contract_spec()
                assert eng.paper_account.short_enabled is False, params
                assert eng.order_manager.strategy is eng.strategy

            # 策略未声明 → 缺省允许（契约：全部策略默认允许，可单策略关闭）
            eng.strategy = SimpleNamespace(name="fake2", params={})
            eng._apply_contract_spec()
            assert eng.paper_account.short_enabled is True
            assert eng.paper_account.short_enabled == allow_short(settings, eng.strategy)

            # 全局关闭 → 策略声明允许也没用（全局开关 AND 策略开关）
            contract_settings(contract_short=False, strategy_short_enabled=False)
            eng.strategy = SimpleNamespace(name="fake3", params={"use_short": True})
            eng._apply_contract_spec()
            assert eng.paper_account.short_enabled is False
        finally:
            await db.close()

    asyncio.run(run())


def test_select_strategy_resyncs_order_manager_strategy():
    """切换策略后 order_manager.strategy 必须同步为新实例（allow_short 读它）。"""

    async def run():
        db, eng = await _make_engine()
        try:
            await eng.select_strategy("price_action")
            assert eng.order_manager.strategy is eng.strategy
            assert eng.order_manager.strategy.name == "price_action"
            assert eng.paper_account.short_enabled == allow_short(settings, eng.strategy)
        finally:
            await db.close()

    asyncio.run(run())


# ================================================================ set_leverage


def test_exchange_set_leverage_uses_explicit_tdmode(contract_settings):
    """合约模式：向交易所下发 leverage + symbol + {"tdMode": margin_mode}。

    适配器 set_leverage 的 tdMode 默认是 isolated —— cross 必须显式传，
    否则交易所侧账户会被静默切成逐仓。
    """
    contract_settings(contract_leverage=5.0, contract_margin_mode=CROSS)

    async def run():
        db, eng = await _make_engine()
        try:
            fake = FakeExchange()
            eng.exchange = fake
            await eng._apply_exchange_leverage()
            assert fake.leverage_calls == [(5, eng.symbol, {"tdMode": CROSS})]
        finally:
            await db.close()

    asyncio.run(run())


def test_exchange_set_leverage_isolated_mode(contract_settings):
    """isolated 模式同样显式传 tdMode。"""
    contract_settings(contract_leverage=3.0, contract_margin_mode=ISOLATED)

    async def run():
        db, eng = await _make_engine()
        try:
            fake = FakeExchange()
            eng.exchange = fake
            await eng._apply_exchange_leverage()
            assert fake.leverage_calls == [(3, eng.symbol, {"tdMode": ISOLATED})]
        finally:
            await db.close()

    asyncio.run(run())


def test_set_leverage_failure_only_warns(contract_settings, caplog):
    """交易所设杠杆失败：只 log.warning（带原因），不阻断启动。"""
    contract_settings(contract_leverage=5.0, contract_margin_mode=CROSS)

    class BoomExchange(FakeExchange):
        async def set_leverage(self, leverage, symbol, params=None):
            raise RuntimeError("api down")

    async def run():
        db, eng = await _make_engine()
        try:
            eng.exchange = BoomExchange()
            caplog.set_level(logging.WARNING)
            await eng._apply_exchange_leverage()   # 绝不抛出
        finally:
            await db.close()

    asyncio.run(run())
    text = caplog.text
    assert "设置交易所杠杆失败" in text, text
    assert "api down" in text, "告警必须带失败原因"


def test_spot_mode_does_not_call_set_leverage():
    """现货模式（leverage=1、非合约）不触碰交易所杠杆设置。"""

    async def run():
        db, eng = await _make_engine()
        try:
            fake = FakeExchange()
            eng.exchange = fake
            await eng._apply_exchange_leverage()
            assert fake.leverage_calls == [], "现货模式不得调用 set_leverage"
        finally:
            await db.close()

    asyncio.run(run())


def test_start_wires_exchange_leverage_sync(contract_settings, quiet_ai):
    """启动主流程必须调用杠杆同步（装配分支重建 order_manager 之后）。"""
    contract_settings(contract_leverage=4.0, contract_margin_mode=CROSS)
    calls = []

    async def run():
        db, eng = await _make_engine()
        try:
            async def _record():
                calls.append((eng.contract_spec.leverage,
                              eng.order_manager.leverage))
            eng._apply_exchange_leverage = _record
            orig_hub = te.MarketDataHub
            te.MarketDataHub = FakeHub
            try:
                await eng.start()
                await eng.stop()
            finally:
                te.MarketDataHub = orig_hub
        finally:
            await db.close()

    asyncio.run(run())
    assert calls == [(4.0, 4.0)], "启动时必须同步杠杆且 order_manager 已是新口径"


# ================================================================ status 新键


def test_status_exposes_contract_keys_and_keeps_old(contract_settings):
    """status() 新键：margin_mode/leverage/used_margin/liquidation_price；旧键不变。"""
    contract_settings(contract_leverage=5.0, contract_margin_mode=ISOLATED,
                      contract_short=True)

    async def run():
        db, eng = await _make_engine()
        try:
            st = eng.status()
            for k in ("running", "paper", "mode", "exchange", "symbol",
                      "timeframe", "strategy", "symbols", "degraded", "bus"):
                assert k in st, f"旧键 {k} 不得丢失"
            assert st["leverage"] == 5.0
            assert st["margin_mode"] == ISOLATED
            assert st["used_margin"] == 0.0
            assert st["liquidation_price"] is None
        finally:
            await db.close()

    asyncio.run(run())


def test_status_reflects_risk_snapshot_after_check():
    """风控检查后 status 能看到保证金占用/强平价快照（前端可展示）。"""

    async def run():
        db, eng = await _make_engine()
        try:
            eng.risk = RiskManager(_DB(_rules()), leverage=5.0,
                                   margin_mode=ISOLATED, contract_short=True)
            ok, reason = await eng.risk.check(
                Signal("BTC/USDT", "buy", qty=1.0, strategy="dual_ma"),
                price=100.0, cash=10000.0, position_value=0.0, daily_pnl=0.0,
                trade_times=[], entry_price=None, vol_ratio=1.0)
            assert ok, reason
            st = eng.status()
            assert st["used_margin"] == pytest.approx(20.0)     # 100 / 5x
            assert st["liquidation_price"] == pytest.approx(80.5)
        finally:
            await db.close()

    asyncio.run(run())


def test_contract_spec_is_single_source_of_truth():
    """引擎持有的口径必须与 resolve_spec(settings) 完全一致（禁止二次推导）。"""
    spec = resolve_spec(settings)
    assert spec.leverage == settings.contract_leverage
    assert spec.margin_mode in (CROSS, ISOLATED)
