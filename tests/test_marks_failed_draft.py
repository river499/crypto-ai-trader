"""Round 3 回归：**未过风险标记 ⇒ draft**（R3-20 决策 ③' + 用户决定"接"）。

背景：决策 ③' 把 `sharpe`/`oos_anchor`/`dd` 降级为**标记**后，未过标记的产物照样注册成
`active`。按用户决定，现在把它们标为 **draft（未证明）**：
仍可用、可人工启用，但 **AI 不自动接管**（`engine/trading_engine.py:1665` 与
`web/api/ai.py:927` 都按 `is_draft` 拦截），也不会成为迭代父代。
"""
from __future__ import annotations

import pytest

from strategies import (_DYNAMIC, _draft_reason_from_flags, get_dynamic, is_draft,
                        register_dynamic, remove_dynamic)
from ai.strategy_designer import draft_reason_for, mark_status


@pytest.mark.parametrize("marks", [["sharpe"], ["sharpe", "dd"], ("oos_anchor",)])
def test_marks_failed_produces_a_draft_reason(marks):
    reason = _draft_reason_from_flags({"marks_failed": marks})
    assert "风险标记未过" in reason
    for m in marks:
        assert m in reason
    assert "可人工启用" in reason


def test_empty_marks_is_not_a_draft():
    assert _draft_reason_from_flags({"marks_failed": []}) == ""
    assert _draft_reason_from_flags({}) == ""


def test_more_severe_reasons_win():
    """过拟合/密度/验证降级都比"风险标记"更严重，必须优先报。"""
    for flag in ("blocked_by_overfit", "overfit_inconclusive", "density_unverified",
                 "validation_degraded"):
        reason = _draft_reason_from_flags({flag: True, "marks_failed": ["sharpe"]})
        assert "风险标记未过" not in reason, f"{flag} 应优先于风险标记"


def test_design_side_delegates_to_the_same_rule():
    spec = {"marks_failed": ["sharpe"]}
    assert draft_reason_for(spec) == _draft_reason_from_flags(spec)


def test_mark_status_marks_it_draft_with_reason():
    out = mark_status({"name": "x", "marks_failed": ["sharpe"]})
    assert out.get("status") == "draft"
    assert "风险标记未过" in (out.get("draft_reason") or "")


def test_registration_turns_it_into_a_draft():
    """端到端（注册层）：带 marks_failed 的 spec 注册后 status=draft、reason 非空。"""
    name = "r3_marks_failed"
    if get_dynamic(name):
        remove_dynamic(name)
    got = register_dynamic(name, {"name": name, "executor": "dual_ma",
                                  "params": {"fast_period": 10},
                                  "marks_failed": ["sharpe", "dd"]})
    try:
        spec = get_dynamic(got)
        assert spec["status"] == "draft"
        assert "sharpe" in (spec.get("draft_reason") or "")
        assert is_draft(got) is True
    finally:
        remove_dynamic(got)


def test_spec_without_marks_stays_active():
    name = "r3_no_marks"
    if get_dynamic(name):
        remove_dynamic(name)
    got = register_dynamic(name, {"name": name, "executor": "dual_ma",
                                  "params": {"fast_period": 10}})
    try:
        assert get_dynamic(got)["status"] == "active"
        assert is_draft(got) is False
    finally:
        remove_dynamic(got)
        _DYNAMIC.pop(name, None)
