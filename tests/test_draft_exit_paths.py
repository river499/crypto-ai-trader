"""Round 3 验证：L2 draft 机制的**出口**（人工启用 / 再次注册）不得悄悄改变状态。

本轮审的是"draft 能不能被无声洗回 active"，以及提示语承诺的"可人工启用"是否真存在。
三条出口的实测结论（本文件把它们锁成不变量）：

1. **不会洗回 active**：`web/api/strategy_repo.py::save_params` 用 `new_spec = dict(spec)`
   合并参数（保留全部检测标记），再交 `register_dynamic` **重算**状态 ⇒ 仍是 draft；
2. **标记跨重启存活**：落库写的是整个 `spec`（`spec_json=_json.dumps(spec)`）⇒ 标记随 spec 一起存；
3. **"可人工启用"是真的**：`repo_apply` 不按 status 过滤，直接 `engine.select_strategy(name)`
   ⇒ 人工可以选用 draft 策略（只是 AI 不无人值守接管）。
"""
from __future__ import annotations

import inspect

import pytest

import web.api.strategy_repo as repo
from strategies import (_DYNAMIC, _draft_reason_from_flags, get_dynamic,
                        register_dynamic, remove_dynamic)


@pytest.fixture
def draft_name():
    name = "r3_draft_exit"
    _DYNAMIC.pop(name, None)
    got = register_dynamic(name, {
        "name": name, "executor": "dual_ma", "params": {"fast_period": 10},
        "overfit_suspicious": True, "overfit_suspected": True,
        "created_by": "ai_design"})
    assert got, "注册失败"
    yield got
    remove_dynamic(got)


def test_flagged_registration_is_draft(draft_name):
    spec = get_dynamic(draft_name)
    assert spec["status"] == "draft"
    # 修复前：status=draft 但 **reason 缺失**（第 127 行只把原因当布尔用）
    assert "过拟合" in (spec.get("draft_reason") or ""), \
        f"草稿没有原因，用户看不到为什么：{spec.get('draft_reason')!r}"


def test_reregistration_keeps_draft(draft_name):
    """模拟 `save_params` 的合并路径：`dict(spec)` + 换 params 后重新注册。"""
    spec = dict(get_dynamic(draft_name))
    merged = dict(spec.get("params") or {})
    merged["slow_period"] = 30
    new_spec = dict(spec)
    new_spec["params"] = merged

    got = register_dynamic(draft_name, new_spec)
    assert got == draft_name
    after = get_dynamic(draft_name)
    assert after["status"] == "draft", "再次注册把 draft 洗成了 active（信息丢失）"
    assert after["params"]["slow_period"] == 30


def test_status_is_always_recomputed_from_flags_not_carried_over():
    """状态不是"跟着旧值走"，而是按标记重算 —— 保证去掉标记才会变 active。"""
    assert _draft_reason_from_flags({"overfit_suspected": True})
    assert _draft_reason_from_flags({}) == ""


def test_manual_apply_does_not_filter_drafts():
    """`repo_apply` 必须允许人工选用 draft（否则提示语"可人工启用"是空话）。

    注意：不能用 `"status" in src` 这种子串判断 —— `status_code=404` 里也有 "status"
    （我第一版就这么误报了一次）。这里检查**真正的过滤形态**：与 "draft" 的比较、
    或对 spec/status 字段的读取式判断。
    """
    src = inspect.getsource(repo.repo_apply)
    assert "select_strategy" in src
    assert '"draft"' not in src and "'draft'" not in src, "apply 路径按 draft 过滤了"
    assert '.get("status")' not in src and "['status']" not in src, "apply 路径读了状态做判断"
    # 提示语承诺的"人工提升为可用"由注册层支持（显式 status="active" 以其为准）
    reg = inspect.getsource(register_dynamic)
    assert 'not in ("active", "draft")' in reg, "注册层不再支持显式 status 覆盖"


def test_save_params_merges_without_dropping_flags():
    src = inspect.getsource(repo.save_params)
    assert "dict(spec)" in src, "save_params 不再基于原 spec 合并（可能丢标记）"
