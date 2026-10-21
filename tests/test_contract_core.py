"""core/contract.py 契约测试（全局做空 / 合约交易的单一真源）。

这些断言是**跨模块契约**：回测、纸面、实盘、风控、API 都调用同一组函数，
口径一旦漂移，回测与实盘的强平价/资金费就会不一致（历史上发生过）。
"""
import math
from types import SimpleNamespace

import pytest

from core.contract import (
    CROSS, ISOLATED, DEFAULT_MAINT_MARGIN_RATE, MAX_LEVERAGE, MarginSpec,
    allow_short, funding_payment, initial_margin, is_liquidated,
    liquidation_distance, liquidation_price, maintenance_margin, resolve_spec,
)


def test_margin_spec_clamps_and_sanitizes():
    assert MarginSpec(leverage=0).leverage == 1.0
    assert MarginSpec(leverage=-3).leverage == 1.0
    assert MarginSpec(leverage=float("nan")).leverage == 1.0
    assert MarginSpec(leverage=10_000).leverage == MAX_LEVERAGE
    assert MarginSpec(margin_mode="bogus").margin_mode == CROSS
    assert MarginSpec(margin_mode="isolated").margin_mode == ISOLATED
    assert MarginSpec(maint_margin_rate=-1).maint_margin_rate == DEFAULT_MAINT_MARGIN_RATE
    assert MarginSpec(maint_margin_rate=0.9).maint_margin_rate == DEFAULT_MAINT_MARGIN_RATE
    assert MarginSpec(leverage=1).is_contract is False


def test_initial_and_maintenance_margin():
    spec = MarginSpec(leverage=10, maint_margin_rate=0.005)
    assert initial_margin(2000.0, spec) == pytest.approx(200.0)
    assert maintenance_margin(2000.0, spec) == pytest.approx(10.0)
    assert initial_margin(-5.0, spec) == 0.0


def test_liquidation_price_isolated_long_short():
    spec = MarginSpec(leverage=10, margin_mode=ISOLATED, maint_margin_rate=0.005)
    # 多：entry*(1-1/10+0.005) = 100*0.905
    assert liquidation_price(100.0, 1.0, 1000.0, spec) == pytest.approx(90.5)
    # 空：entry*(1+1/10-0.005) = 100*1.095
    assert liquidation_price(100.0, -1.0, 1000.0, spec) == pytest.approx(109.5)
    # 逐仓与账户现金无关
    assert liquidation_price(100.0, 1.0, 1.0, spec) == pytest.approx(90.5)


def test_liquidation_price_cross_uses_equity():
    spec = MarginSpec(leverage=10, margin_mode=CROSS, maint_margin_rate=0.005)
    # 多，qty=1，cash=1000：p = (1*100 - 1000)/(1*(1-0.005)) < 0 → 钳 0
    assert liquidation_price(100.0, 1.0, 1000.0, spec) == pytest.approx(0.0)
    # 现金只剩 50：p = (100-50)/0.995
    assert liquidation_price(100.0, 1.0, 50.0, spec) == pytest.approx(50 / 0.995)
    # 空头 qty=-1，cash=200：p = (-1*100-200)/(-1*1.005)
    assert liquidation_price(100.0, -1.0, 200.0, spec) == pytest.approx(300 / 1.005)


def test_liquidation_price_cross_short_below_entry():
    """空头现金充足时强平价必须高于开仓价（否则方向反了）。"""
    spec = MarginSpec(leverage=5, margin_mode=CROSS, maint_margin_rate=0.005)
    liq = liquidation_price(100.0, -2.0, 300.0, spec)
    assert liq is not None and liq > 100.0


def test_no_liquidation_for_spot_or_flat():
    assert liquidation_price(100.0, 1.0, 1000.0, MarginSpec(leverage=1.0)) is None
    assert liquidation_price(100.0, 0.0, 1000.0, MarginSpec(leverage=10)) is None
    assert liquidation_price(0.0, 1.0, 1000.0, MarginSpec(leverage=10)) is None


def test_is_liquidated_and_distance():
    assert is_liquidated(89.0, 1.0, 90.0) is True
    assert is_liquidated(91.0, 1.0, 90.0) is False
    assert is_liquidated(110.0, -1.0, 109.0) is True
    assert is_liquidated(110.0, 0.0, 109.0) is False
    assert liquidation_distance(100.0, 90.0) == pytest.approx(0.1)
    assert liquidation_distance(100.0, None) is None


def test_funding_payment_sign():
    # 正费率：多头支付、空头收取
    assert funding_payment(1000.0, 0.0001, 1.0) == pytest.approx(0.1)
    assert funding_payment(1000.0, 0.0001, -1.0) == pytest.approx(-0.1)
    # 负费率反向
    assert funding_payment(1000.0, -0.0002, 1.0) == pytest.approx(-0.2)
    assert funding_payment(1000.0, 0.0, 1.0) == 0.0
    assert funding_payment(0.0, 0.0001, 1.0) == 0.0


def test_allow_short_gate_matrix():
    # 全局关 → 一律不允许
    off = SimpleNamespace(contract_enabled=False, contract_short=False,
                          strategy_short_enabled=False)
    assert allow_short(off) is False
    strat_allow = SimpleNamespace(params={})
    assert allow_short(off, strat_allow) is False
    # 全局开（两个字段任一）→ 默认允许
    on = SimpleNamespace(contract_enabled=True, contract_short=True,
                         strategy_short_enabled=False)
    assert allow_short(on) is True
    assert allow_short(on, strat_allow) is True
    legacy = SimpleNamespace(contract_enabled=True, contract_short=False,
                             strategy_short_enabled=True)
    assert allow_short(legacy, strat_allow) is True
    # 单策略关闭 → 不允许（"可单策略关闭"）
    for kv in ({"use_short": False}, {"short_enabled": False}):
        st = SimpleNamespace(params=kv)
        assert allow_short(on, st) is False
    # 显式打开的字符串 false 必须被当作 False（历史 bug：bool("false") is True）
    st_false = SimpleNamespace(params={"use_short": False})
    assert allow_short(on, st_false) is False


def test_resolve_spec_from_settings():
    s = SimpleNamespace(contract_enabled=True, contract_leverage=5,
                        contract_margin_mode="isolated", contract_maint_margin_rate=0.01)
    spec = resolve_spec(s)
    assert (spec.leverage, spec.margin_mode, spec.maint_margin_rate) == (5, ISOLATED, 0.01)
    # 缺字段时回落安全默认
    spec2 = resolve_spec(SimpleNamespace())
    assert spec2.leverage == 1.0 and spec2.margin_mode == CROSS
    assert math.isclose(spec2.maint_margin_rate, DEFAULT_MAINT_MARGIN_RATE)


def test_master_switch_has_execution_power():
    """2026-10-20 P0：总开关关闭时，即使 leg/ short 写成非默认值也必须退回现货。

    联调实测过：只写 settings 不读总开关 ⇒ "关掉合约"后引擎仍按 10x 永续下单。
    """
    from core.contract import resolve_spec
    off = SimpleNamespace(contract_enabled=False, contract_leverage=10,
                          contract_short=True, contract_margin_mode="isolated",
                          contract_maint_margin_rate=0.01)
    spec = resolve_spec(off)
    assert spec.leverage == 1.0 and spec.margin_mode == CROSS
    assert allow_short(off) is False
    # 打开才回到 10x
    on = SimpleNamespace(**{**vars(off), "contract_enabled": True})
    assert resolve_spec(on).leverage == 10.0
    assert allow_short(on) is True
