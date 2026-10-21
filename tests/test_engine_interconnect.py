"""引擎 ↔ API 配置互联测试（2026-10-20）。

两个此前"名字/生命周期对不上"的断链：
1. `POST /api/trading/contract` 探测公开 `apply_contract_config`，引擎只有私有
   `_apply_contract_spec` ⇒ 运行中改杠杆/保证金/做空**静默不生效**；
2. 合约配置与 AI 接管状态只落 KV，**重启即丢**（面板说开着，引擎按默认跑）。
"""
import pytest

from config.settings import settings
from core.bus import EventBus
from engine.trading_engine import TradingEngine


class _FakeDB:
    def __init__(self, kv=None):
        self.kv = dict(kv or {})

    async def kv_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value):
        self.kv[key] = value

    async def kv_json_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_json_set(self, key, value, is_secret=False):
        self.kv[key] = value


@pytest.fixture()
def restore_settings():
    """用例结束后恢复全局 settings，避免污染其它测试。"""
    snap = {k: getattr(settings, k) for k in
            ("contract_short", "contract_leverage", "contract_margin_mode",
             "contract_maint_margin_rate", "strategy_short_enabled")}
    yield
    for k, v in snap.items():
        setattr(settings, k, v)


@pytest.mark.asyncio
async def test_apply_contract_config_hot_applies_to_all_consumers(restore_settings):
    eng = TradingEngine(_FakeDB(), EventBus())
    applied = await eng.apply_contract_config(
        enabled=True, leverage=5, margin_mode="isolated", maint_margin_rate=0.01,
        short_enabled=True)
    # 返回实际生效值
    assert applied["leverage"] == 5 and applied["margin_mode"] == "isolated"
    assert applied["maint_margin_rate"] == pytest.approx(0.01)
    assert applied["enabled"] is True and applied["short_enabled"] is True
    # settings 被写入
    assert settings.contract_leverage == 5
    assert settings.contract_margin_mode == "isolated"
    assert settings.contract_short is True
    # 三个消费者拿到同一份口径（单一真源）
    assert eng.risk.leverage == 5
    assert eng.risk.margin_mode == "isolated"
    assert eng.risk.contract_short is True
    assert eng.order_manager.leverage == 5
    assert eng.order_manager.margin_mode == "isolated"
    assert eng.paper_account.leverage == 5
    assert eng.paper_account.short_enabled is True


@pytest.mark.asyncio
async def test_apply_contract_config_disable_restores_spot(restore_settings):
    eng = TradingEngine(_FakeDB(), EventBus())
    await eng.apply_contract_config(enabled=True, leverage=10, short_enabled=True)
    applied = await eng.apply_contract_config(enabled=False, leverage=1.0, short_enabled=False)
    assert applied["leverage"] == 1.0 and applied["enabled"] is False
    assert settings.contract_short is False
    assert eng.paper_account.short_enabled is False


@pytest.mark.asyncio
async def test_startup_restores_contract_and_ai_state(restore_settings):
    db = _FakeDB({
        "contract_config": {"enabled": True, "leverage": 3, "margin_mode": "cross",
                            "maint_margin_rate": 0.005, "short_enabled": True},
        "ai_trading_state": {"enabled": True, "mode": "grid"},
    })
    eng = TradingEngine(db, EventBus())
    calls = []

    async def _select(name):
        calls.append(("select", name))
        return {"strategy": name}

    async def _params(p):
        calls.append(("params", dict(p)))
        return {"params": dict(p)}

    eng.select_strategy = _select
    eng.update_strategy_params = _params
    await eng._restore_contract_and_ai_state()
    assert settings.contract_leverage == 3
    assert settings.contract_short is True
    assert ("select", "ai_trader") in calls
    assert ("params", {"mode": "grid"}) in calls


@pytest.mark.asyncio
async def test_startup_restore_is_noop_without_kv(restore_settings):
    eng = TradingEngine(_FakeDB(), EventBus())
    called = []
    eng.select_strategy = lambda name: called.append(name)
    await eng._restore_contract_and_ai_state()
    assert called == []
    assert settings.contract_leverage == 1.0


@pytest.mark.asyncio
async def test_apply_strategy_params_fans_out_to_all_symbols(restore_settings):
    """2026-10-20：参数热更必须下发到**所有标的的克隆实例**（审计 C#B1/B2）。"""
    from strategies import get_strategy

    eng = TradingEngine(_FakeDB(), EventBus())
    eng.symbols = ["BTC/USDT", "ETH/USDT"]
    eng.symbol = "BTC/USDT"
    eng.strategies = {s: get_strategy("ai_grid") for s in eng.symbols}
    eng.strategy = eng.strategies["BTC/USDT"]
    await eng.apply_strategy_params("ai_grid", {"tp_pct": 0.033})
    assert eng.strategies["BTC/USDT"].params["tp_pct"] == pytest.approx(0.033)
    assert eng.strategies["ETH/USDT"].params["tp_pct"] == pytest.approx(0.033), \
        "副标的克隆必须同步（否则仅主标的生效）"


@pytest.mark.asyncio
async def test_update_strategy_params_syncs_hub_ma(restore_settings):
    """2026-10-20（审计 A#4）：改 dual_ma 周期后必须同步行情中枢的 MA 周期。

    否则 hub 仍按旧周期算 ma_fast/ma_slow，信号不变，界面却提示"已热更"。
    """
    from strategies import get_strategy

    eng = TradingEngine(_FakeDB(), EventBus())
    eng.symbols = ["BTC/USDT"]
    eng.symbol = "BTC/USDT"
    eng.strategies = {"BTC/USDT": get_strategy("dual_ma")}
    eng.strategy = eng.strategies["BTC/USDT"]
    await eng.update_strategy_params({"fast_period": 7, "slow_period": 21})
    assert (eng._ma_fast_period, eng._ma_slow_period) == (7, 21)
