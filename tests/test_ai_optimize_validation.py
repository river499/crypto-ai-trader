"""Round 3 回归：`param_optimize` 通道的 `reason` 与"缺 ctx"报错；以及防空转。

修复前：
  · `reason` 用 `not data.get("reason")` 判空 ⇒ `"   "` / `"\\t\\n"` / `123` / `["x"]` 全过
  · ctx 缺 `param_schema` 时，`_validate_params` 对着空 schema 把每个参数判成
    "参数 X 不在策略 schema 中" —— 真因是调用方漏传，AI 却会去改参数名
  · `strategy_design` / `strategy_iterate` 的 lambda 直接 `ctx["param_schema"]` ⇒ 裸 KeyError
"""
from __future__ import annotations

import pytest

from ai.validator import _VALIDATORS, ValidationError, validate_ai_output
from strategies import get_strategy

FEATURE = "param_optimize"
SCHEMA = get_strategy("dual_ma").param_schema
CTX = {"param_schema": SCHEMA}
GOOD = {"params": {"fast_period": 12, "slow_period": 30},
        "reason": "行情由趋势转为震荡，缩短快线以提高响应速度"}
DESIGN = {"name": "ai_x", "title": "标题", "description": "描述", "logic": "逻辑",
          "executor": "dual_ma", "params": {"fast_period": 10, "slow_period": 30},
          "risk_tips": []}


def _errors(payload: dict, ctx: dict | None = None, feature: str = FEATURE) -> list[dict]:
    with pytest.raises(ValidationError) as ei:
        validate_ai_output(feature, payload, CTX if ctx is None else ctx)
    errs = ei.value.errors
    # 防空转：feature 名写错会让一切都"被拒"，断言就变成假 PASS（本轮真踩过）
    assert not any("未知 AI 功能" in str(e.get("reason")) for e in errs), errs
    return errs


def test_feature_keys_are_valid():
    """把"探针用错 feature 名"这个坑固化成断言。"""
    for f in ("param_optimize", "strategy_design", "strategy_iterate"):
        assert f in _VALIDATORS


@pytest.mark.parametrize("bad", ["", "   ", "\t\n", None, 123, ["x"],
                                 {"why": "扩容"}])
def test_blank_or_non_string_reason_is_rejected(bad):
    errs = _errors({**GOOD, "reason": bad})
    assert any(e["field"] == "reason" for e in errs), errs


def test_reason_missing_is_rejected():
    errs = _errors({k: v for k, v in GOOD.items() if k != "reason"})
    assert any(e["field"] == "reason" for e in errs)


def test_normal_optimize_payload_passes():
    validate_ai_output(FEATURE, dict(GOOD), CTX)          # 不抛


def test_missing_param_schema_reports_the_real_cause():
    """真因是"调用方漏传 ctx"，不能误报成"参数不在 schema 中"。"""
    errs = _errors(GOOD, ctx={})
    assert errs and errs[0]["field"] == "_ctx"
    assert "param_schema" in errs[0]["reason"]
    assert not any("不在策略 schema" in e["reason"] for e in errs), errs


@pytest.mark.parametrize("feature", ["strategy_design", "strategy_iterate"])
def test_design_and_iterate_do_not_raise_bare_keyerror(feature):
    errs = _errors(dict(DESIGN), ctx={}, feature=feature)
    assert errs[0]["field"] == "_ctx"
    assert not any("不在策略 schema" in e["reason"] for e in errs), errs


@pytest.mark.parametrize("payload,expect_field,expect_text", [
    ({**GOOD, "params": {}}, "params", "参数为空"),
    ({**GOOD, "params": []}, "params", "缺少参数对象"),
    ({**GOOD, "params": {"fast_period": 9999}}, "params.fast_period", "大于最大值"),
    ({**GOOD, "params": {"nope": 1}}, "params.nope", "不在策略 schema 中"),
])
def test_existing_param_checks_unchanged(payload, expect_field, expect_text):
    errs = _errors(payload)
    assert any(e["field"] == expect_field and expect_text in e["reason"] for e in errs), errs
