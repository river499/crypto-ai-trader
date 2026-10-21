"""Round 3 回归：设计/迭代产物的**文本字段**不能是空串或纯空白。

修复前 `_require` 只检查"键在、且是 str"：`logic=""`（甚至 `"   "`）静默通过 ——
而 `logic` 是**唯一向用户说明"这个策略在做什么"**的字段，空着也能注册成功，
用户在详情里看到的就是一个没有逻辑说明的策略（与 `params: {}` 同形：键在、值为空）。
"""
from __future__ import annotations

import pytest

from ai.strategy_designer import design_executor_catalog
from ai.validator import ValidationError, validate_ai_output

CAT = design_executor_catalog()
CTX = {
    "allowed_executors": list(CAT),
    "executor_schemas": {k: v["param_schema"] for k, v in CAT.items()},
    "executor_defaults": {k: v["defaults"] for k, v in CAT.items()},
    "param_schema": CAT["dual_ma"]["param_schema"],
}
BASE = {"name": "ai_x", "title": "双均线趋势跟随", "description": "快慢均线交叉入场",
        "logic": "快线上穿慢线做多、下穿平仓；止损 2%、止盈 5%",
        "executor": "dual_ma", "params": {"fast_period": 10, "slow_period": 30},
        "risk_tips": ["单笔风险不超过 1%"]}


@pytest.mark.parametrize("field", ["logic", "title", "description"])
@pytest.mark.parametrize("bad", ["", "   ", "\t\n"])
def test_blank_text_fields_are_rejected(field, bad):
    with pytest.raises(ValidationError) as ei:
        validate_ai_output("strategy_design", {**BASE, field: bad}, CTX)
    assert any(e["field"] == field for e in ei.value.errors), ei.value.errors


@pytest.mark.parametrize("field", ["logic", "title", "description"])
def test_rejection_reason_names_the_field_and_is_actionable(field):
    with pytest.raises(ValidationError) as ei:
        validate_ai_output("strategy_design", {**BASE, field: ""}, CTX)
    err = next(e for e in ei.value.errors if e["field"] == field)
    assert "不能为空" in err["reason"] and "写清" in err["reason"]


def test_normal_payload_still_passes():
    validate_ai_output("strategy_design", dict(BASE), CTX)      # 不抛


def test_optional_risk_tips_may_still_be_empty():
    """不能顺手把可选字段也收紧：risk_tips 为空是合法的。"""
    validate_ai_output("strategy_design", {**BASE, "risk_tips": []}, CTX)
    validate_ai_output("strategy_design",
                       {k: v for k, v in BASE.items() if k != "risk_tips"}, CTX)


def test_executor_error_still_reported_first():
    """报错优先级不回归：执行器非法时先报执行器（不能被文本检查顶掉）。"""
    with pytest.raises(ValidationError) as ei:
        validate_ai_output("strategy_design",
                           {**BASE, "executor": "ghost", "logic": ""}, CTX)
    assert ei.value.errors[0]["field"] == "executor"


def test_iterate_payload_is_covered_too():
    """迭代产物同样是用户可见的，走的是同一个 `_validate_strategy`。"""
    with pytest.raises(ValidationError) as ei:
        validate_ai_output("strategy_iterate", {**BASE, "logic": "  "}, CTX)
    assert any(e["field"] == "logic" for e in ei.value.errors)
