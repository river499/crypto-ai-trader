"""Round 3 回归：迭代**验证门降级**（校验窗口不足，切不出选优/留出段）不得无声通过。

修复前：`ai/iteration.py` 在 `_split_is_oos` 返回 (None, None) 时只写一条 log.warning，
随后**照常注册成 active** ⇒ 没做过留出段（样本外）验证的产物看起来"已验证"
（与早期修的 P0 同类：过拟合守卫"无法判定"、密度门"未能完成检测"都曾被静默放行）。
修复后：打 `validation_degraded` 标记，由 `_draft_reason_from_flags` 统一判为 draft。
"""
from __future__ import annotations

import inspect

import ai.iteration as it
from strategies import _draft_reason_from_flags
from ai.strategy_designer import draft_reason_for, mark_status


def test_flag_produces_a_draft_reason():
    reason = _draft_reason_from_flags({"validation_degraded": True})
    assert "留出段" in reason and "证据不足" in reason


def test_no_flag_means_not_draft():
    assert _draft_reason_from_flags({}) == ""


def test_design_side_delegates_to_the_same_rule():
    """单一事实源：设计侧不得另写一套（曾有两份实现漂移）。"""
    for spec in ({"validation_degraded": True}, {}, {"density_unverified": True}):
        assert draft_reason_for(spec) == _draft_reason_from_flags(spec)


def test_mark_status_marks_it_draft():
    out = mark_status({"name": "x", "validation_degraded": True})
    assert out.get("status") == "draft"
    assert "留出段" in (out.get("draft_reason") or "")
    assert mark_status({"name": "y"}).get("status") == "active"


def test_iteration_sets_the_flag_in_the_degraded_branch():
    """锁住调用点：降级分支必须打标记，不能只 log.warning。

    注意：`无法切分选优/留出段` 这句在模块里出现多次（`_split_is_oos` 的文档字符串里也有），
    所以从**标记本身**往后取窗口，而不是对那句措辞做 find（首匹配在文档字符串里 —— 我第一版就栽在这）。
    """
    src = inspect.getsource(it)
    marker = 'spec["validation_degraded"] = True'
    assert marker in src, "降级分支没有打 validation_degraded 标记"
    idx = src.find(marker)
    window = src[idx:idx + 600]
    assert "无法切分选优/留出段" in window, "标记不在降级分支内（位置/措辞变了？）"
