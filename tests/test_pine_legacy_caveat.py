"""Round 3 回归：老记录的 Pine **免责兜底句**必须真的生效（第 49 批修的死分支）。

背景：`resolve_pine` 在"有 `pine_code` 但 `pine_note` 为空"（= 第 19/20 批之前的旧记录）时，
会补一句"AI 手写的图表代码…其买卖点与引擎实际行为没有对应保证"。但它的来源判断写的是
`created_by == "ai_design"` —— **设计路径实际写入的是 `"ai"`**（`ai/strategy_designer.py`），
于是第一个条件永不成立 ⇒ **该兜底对老记录从未生效**，用户仍会把那段手写 Pine 当成策略真实逻辑。

修复：`_AI_AUTHORED_SOURCES = {"ai", "ai_design"}`（写读两侧取值集中一处，防再漂移）。
"""
from __future__ import annotations

import pytest

from strategies.pine_utils import _AI_AUTHORED_SOURCES, PINE_TEMPLATE_EXECUTORS, resolve_pine


def _no_template_executor() -> str:
    """挑一个**没有** Pine 模板的执行器（测试不写死具体名字）。"""
    for ex in ("factor_signal", "dual_ma", "grid", "rl_adaptive"):
        if ex not in PINE_TEMPLATE_EXECUTORS:
            return ex
    pytest.skip("所有已知执行器都有模板，本用例不适用")


def _legacy_spec(**over) -> dict:
    """模拟旧记录：有手写 Pine 代码、但没有写入侧的 pine_note。"""
    spec = {"name": "old_ai", "executor": _no_template_executor(),
            "pine_code": "//@version=5\nstrategy('x')\nplot(close)", "params": {}}
    spec.update(over)
    return spec


@pytest.mark.parametrize("created_by", ["ai", "ai_design"])
def test_ai_authored_legacy_record_gets_the_caveat(created_by):
    code, note = resolve_pine(_legacy_spec(created_by=created_by))
    assert code, "有代码就该回代码"
    assert "没有对应保证" in note, f"created_by={created_by} 时兜底句缺失（死分支复活了？）"


@pytest.mark.parametrize("source_field", [{"source": "ai"}, {"ai_designed": True}])
def test_legacy_alias_fields_still_work(source_field):
    """`source="ai"` / `ai_designed` 两个旧字段的兜底不能被删（历史记录可能只有它们）。"""
    _, note = resolve_pine(_legacy_spec(**source_field))
    assert "没有对应保证" in note


@pytest.mark.parametrize("created_by", ["drl_train", "evolve_engine", "pine_import", ""])
def test_non_ai_sources_get_no_caveat(created_by):
    """反向对照：进化/DRL 的 Pine 是**从模型导出**的、导入的是用户自己的代码 —— 都不该套这句话。"""
    _, note = resolve_pine(_legacy_spec(created_by=created_by))
    assert "没有对应保证" not in note, f"created_by={created_by!r} 不该被贴 AI 手写免责句"


def test_written_note_wins_over_backfill():
    """写入侧已给 note 时以其为准（不回炉改写）。"""
    _, note = resolve_pine(_legacy_spec(created_by="ai", pine_note="写入侧的原因"))
    assert note == "写入侧的原因"


def test_source_set_is_explicit_and_minimal():
    assert _AI_AUTHORED_SOURCES == frozenset({"ai", "ai_design"})
