"""风控与下单的做空判据一致性（2026-10-20，审计 B#23）。

修复前：下单走 `allow_short(settings, strategy)`（含旧字段 strategy_short_enabled），
风控却只读 `settings.contract_short` ⇒ 旧配置下**真开空**，但保证金占用/强平距离
两道闸门整体短路（`_is_contract_mode()` 返回 False）。
"""
from types import SimpleNamespace

import pytest

from config.settings import settings
from engine.risk import RiskManager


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
def clean_settings():
    keys = ("contract_enabled", "contract_short", "strategy_short_enabled",
            "contract_leverage")
    saved = {k: getattr(settings, k) for k in keys}
    yield settings
    for k, v in saved.items():
        setattr(settings, k, v)


def _rm(contract_short=False, strategy=None):
    rm = RiskManager(_FakeDB(), leverage=1.0)
    rm.contract_short = contract_short
    rm.strategy = strategy
    return rm


def test_legacy_short_flag_enables_contract_gates(clean_settings):
    """旧字段 strategy_short_enabled 打开时，风控必须按合约口径走（闸门不能短路）。"""
    clean_settings.contract_enabled = True
    clean_settings.contract_short = False
    clean_settings.strategy_short_enabled = True
    clean_settings.contract_leverage = 1.0
    rm = _rm(contract_short=False, strategy=SimpleNamespace(params={"use_short": True}))
    assert rm._is_contract_mode() is True


def test_strategy_use_short_false_disables_gates_when_global_off(clean_settings):
    clean_settings.contract_enabled = True
    clean_settings.contract_short = False
    clean_settings.strategy_short_enabled = False
    rm = _rm(contract_short=False, strategy=SimpleNamespace(params={"use_short": True}))
    assert rm._is_contract_mode() is False, "全局关且策略未开 → 现货口径"


def test_risk_flag_alone_still_enables_gates(clean_settings):
    """风控自身标记 contract_short=True 时仍按合约口径（保守：闸门多开无害）。"""
    clean_settings.contract_enabled = False
    rm = _rm(contract_short=True)
    assert rm._is_contract_mode() is True


def test_master_switch_off_keeps_spot_when_no_short(clean_settings):
    clean_settings.contract_enabled = False
    clean_settings.contract_short = False
    clean_settings.strategy_short_enabled = False
    clean_settings.contract_leverage = 10.0
    rm = _rm()
    # contract_spec 是从 settings 派生的 property：总开关关 ⇒ 恒 1x/现货
    assert rm.contract_spec.leverage == 1.0
    assert rm._is_contract_mode() is False
