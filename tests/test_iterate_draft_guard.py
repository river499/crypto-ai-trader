"""Round 3 验证：草稿**不能作为迭代链父代**（L2 注释里的这条承诺，实测确实实现了）。

背景：我一度据"立即返回 `{ok, task_id}` 无任何警告"判定这是缺陷 —— **判错了**。
真相：守卫在后台任务 `_run` 里（`is_draft(target.name)` → `raise RuntimeError`），
迭代的失败一律经**任务通道**上报（与 auto_optimize / design 的后台任务同一模式），
且文案可操作（"请改选已通过验证的策略迭代，或先针对它重新设计一版能过门的策略"）。
"""
from __future__ import annotations

import inspect

import web.api.ai as ai_api
from strategies import (get_dynamic, is_draft, register_dynamic, remove_dynamic)


def test_draft_guard_exists_in_the_iterate_task():
    src = inspect.getsource(ai_api.iterate_strategy)
    assert "is_draft(target.name)" in src, "迭代入口缺少草稿守卫（劣质策略会继续繁殖）"
    assert "不能作为迭代起点" in src and "请改选" in src, "拒绝文案不可操作"


def test_is_draft_reflects_the_registered_status():
    """与第 36 批的修复联动：注册层现在会把原因一并写进 spec，`is_draft` 依据 status。"""
    name = "r3_is_draft_check"
    if get_dynamic(name):
        remove_dynamic(name)
    got = register_dynamic(name, {"name": name, "executor": "dual_ma",
                                  "params": {"fast_period": 10},
                                  "overfit_suspected": True})
    try:
        assert is_draft(got) is True
        assert "过拟合" in (get_dynamic(got).get("draft_reason") or "")
    finally:
        remove_dynamic(got)


def test_active_strategy_is_not_draft():
    name = "r3_not_draft_check"
    if get_dynamic(name):
        remove_dynamic(name)
    got = register_dynamic(name, {"name": name, "executor": "dual_ma",
                                  "params": {"fast_period": 10}})
    try:
        assert is_draft(got) is False
    finally:
        remove_dynamic(got)


def test_immediate_response_is_just_task_acceptance():
    """锁住既有模式：受理即返回 `{ok, task_id}`，失败由任务通道上报（不是静默成功）。"""
    src = inspect.getsource(ai_api.iterate_strategy)
    assert '"task_id"' in src
    assert "RuntimeError" in src, "任务内失败必须抛出（经任务通道上报），不得吞掉"
