"""Round 3 回归：`param_optimize` 不得把**当前 mode/factor 下无效**的参数当优化维度。

依据（第 31 批实测）：pullback 模式的 price_action 改 breakout_pct/rsi_ob，入场数不变
⇒ AI 若照旧建议这两项，就是**空转**；而旧代码会照单全收并写一条"优化成功"日志，
策略行为一字未变（用户看到"优化过了但没区别"）。

修复：`filter_inactive_params` 按 `param_schema[*].applies_when`（结构化声明）确定性剔除；
全部无效时**不写成功日志**，并如实返回 `ignored`。
"""
from __future__ import annotations

import pytest

from ai.optimizer import _inactive_under_current_params, filter_inactive_params
from strategies.factor_signal import FactorSignalStrategy
from strategies.price_action import PriceActionStrategy


def _pa(mode: str = "pullback") -> PriceActionStrategy:
    st = PriceActionStrategy()
    st.params.update({"mode": mode})
    return st


def _fs(**over) -> FactorSignalStrategy:
    st = FactorSignalStrategy()
    st.params.update(over)
    return st


def test_pullback_drops_breakout_only_params():
    kept, dropped = filter_inactive_params(
        {"breakout_pct": 0.01, "rsi_ob": 75.0, "stop_loss_pct": 0.02, "size_pct": 0.3}, _pa())
    assert sorted(dropped) == ["breakout_pct", "rsi_ob"]
    assert set(kept) == {"stop_loss_pct", "size_pct"}


def test_breakout_keeps_its_own_params():
    kept, dropped = filter_inactive_params({"breakout_pct": 0.01, "rsi_ob": 75.0}, _pa("breakout"))
    assert dropped == [] and set(kept) == {"breakout_pct", "rsi_ob"}


@pytest.mark.parametrize("factor,expect_dropped", [
    ("mom_ma10", ["combo_spec", "expression"]),
    ("custom", ["combo_spec"]),
    ("combo", ["expression"]),
])
def test_factor_dependent_params(factor, expect_dropped):
    kept, dropped = filter_inactive_params(
        {"expression": "close*2", "combo_spec": "{}", "stop_loss_pct": 0.01}, _fs(factor=factor))
    assert sorted(dropped) == expect_dropped
    assert "stop_loss_pct" in kept


def test_zhold_drops_thresholds_only():
    kept, dropped = filter_inactive_params(
        {"buy_threshold": 1.0, "sell_threshold": -1.0, "stop_loss_pct": 0.01},
        _fs(factor="mom_ma10", mode="zhold"))
    assert sorted(dropped) == ["buy_threshold", "sell_threshold"]
    assert "stop_loss_pct" in kept


def test_unconditional_params_are_never_dropped():
    """grid 无 applies_when ⇒ 一个都不能被剔除。"""
    from strategies.grid import GridStrategy
    st = GridStrategy()
    kept, dropped = filter_inactive_params({"grid_pct": 0.02, "max_positions": 5}, st)
    assert dropped == [] and set(kept) == {"grid_pct", "max_positions"}


@pytest.mark.parametrize("cond,cur,expect", [
    ("mode=breakout", {"mode": "pullback"}, True),
    ("mode=breakout", {"mode": "breakout"}, False),
    ("mode=trend 或 reversal；zhold 模式不比较阈值", {"mode": "zhold"}, True),
    ("mode=trend 或 reversal；zhold 模式不比较阈值", {"mode": "reversal"}, False),
    ("factor=custom", {"factor": "combo"}, True),
    ("", {"mode": "pullback"}, False),                     # 无条件 ⇒ 生效
    ("mode=breakout", {}, False),                          # 当前参数无该键 ⇒ 保守视为生效
    ("看不懂的声明", {"mode": "pullback"}, False),          # 解析不了 ⇒ 保守视为生效
])
def test_condition_parser_is_conservative(cond, cur, expect):
    assert _inactive_under_current_params(cond, cur) is expect
