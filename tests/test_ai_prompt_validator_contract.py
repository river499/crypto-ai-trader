"""Round 3 回归：提示词/校验层契约。

对应四个被探针实测确认、随后修复的缺口（见 .optim/bughunt/round3/REPORT.md §1quinquies）：
  · `{"params": {}}` 曾能通过校验（AI 可交"零参数策略"）
  · 提示词的参数清单只给范围不给默认值（AI 无从知道基线）
  · 重试注入的"合规示例"缺 `executor`，**自己就过不了校验**（每次多执行器设计必命中）
  · `design_executor_catalog()` 交出的 `param_schema` 是类属性那个 dict 对象（共享可变量）
"""
from __future__ import annotations

import json

import pytest

from ai.client import _FEWSHOT_EXAMPLES, _fewshot_for
from ai.prompts import design_strategy_messages
from ai.strategy_designer import DESIGN_EXECUTORS, design_executor_catalog
from ai.validator import ValidationError, validate_ai_output
from strategies import _REGISTRY

_CATALOG = design_executor_catalog()
_SCHEMAS = {k: v["param_schema"] for k, v in _CATALOG.items()}
_DEFAULTS = {k: v["defaults"] for k, v in _CATALOG.items()}
_CTX = {"allowed_executors": list(_CATALOG), "executor_schemas": _SCHEMAS,
        "executor_defaults": _DEFAULTS,
        "param_schema": _SCHEMAS["dual_ma"]}
_BASE = {"name": "p", "title": "t", "description": "d", "logic": "l",
         "executor": "dual_ma", "risk_tips": []}


def _errs(params) -> list[str]:
    payload = dict(_BASE)
    if params is not None:
        payload["params"] = params
    try:
        validate_ai_output("strategy_design", payload, _CTX)
        return []
    except ValidationError as e:
        return [x["reason"] for x in e.errors]


def test_empty_params_rejected():
    reasons = _errs({})
    assert reasons and any("不能为空" in r for r in reasons)


def test_missing_params_still_rejected():
    assert any("缺少必填字段 params" in r for r in _errs(None))


def test_non_empty_params_accepted():
    assert _errs({"fast_period": 10}) == []


def test_unknown_key_and_out_of_range_still_rejected():
    """既有行为，勿回归：未知键、越界值都必须被拒。"""
    assert any("不在策略 schema" in r for r in _errs({"note": "x"}))
    assert any("最大值" in r for r in _errs({"fast_period": 999}))


def _prompt() -> str:
    snap = {"symbol": "BTC/USDT", "timeframe": "1h", "price": 100.0,
            "candles": [[1767322800000 + i * 3600000, 100.0, 101.0, 99.0, 100.5, 1000.0]
                        for i in range(30)],
            "indicators": {"close": 100.5, "ma_fast": 100.0, "ma_slow": 99.0}}
    return "\n".join(m["content"] for m in design_strategy_messages(
        snap, [], executor_catalog=_CATALOG))


def test_prompt_renders_param_defaults():
    line = next((ln for ln in _prompt().splitlines() if "fast_period" in ln), "")
    assert "fast_period(int 2~120) 默认10" in line
    assert "默认" in line


@pytest.mark.parametrize("executor", DESIGN_EXECUTORS)
def test_every_design_executor_block_has_defaults(executor):
    prompt = _prompt()
    assert f"- {executor}：" in prompt
    block = prompt.split(f"- {executor}：", 1)[1].split("\n")[1]
    assert "默认" in block, f"{executor} 的参数块没渲染默认值：{block[:80]}"


def test_fewshot_example_is_self_valid_multi_executor():
    """多执行器场景：示例必须含 executor 且自身通过校验（此前缺 executor ⇒ 重试必失败）。"""
    example = _fewshot_for("strategy_design", _CTX)
    assert '"executor"' in (example or "")
    validate_ai_output("strategy_design", json.loads(example), _CTX)   # 不抛即可


def test_fewshot_example_uses_defaults_not_schema_lower_bounds():
    """示例数值应优先取**出厂默认值**：机械取 schema 下界会给出坏参数
    （factor_signal 的下界 buy=sell=-100，实测 81 笔 / -10.03%）。"""
    ex = json.loads(_fewshot_for("strategy_design", _CTX))
    used = {k: v for k, v in ex["params"].items() if k in _DEFAULTS[ex["executor"]]}
    assert used, f"示例没有用到任何默认值：{ex['params']}"
    for k, v in used.items():
        assert v == _DEFAULTS[ex["executor"]][k], f"{k}: {v} != 默认 {_DEFAULTS[ex['executor']][k]}"


def test_fewshot_example_for_factor_signal_avoids_lower_bound():
    ctx = {"allowed_executors": ["factor_signal"],
           "executor_schemas": {"factor_signal": _SCHEMAS["factor_signal"]},
           "executor_defaults": {"factor_signal": _DEFAULTS["factor_signal"]},
           "param_schema": _SCHEMAS["factor_signal"]}
    example = _fewshot_for("strategy_design", ctx)
    assert "-100" not in (example or "")
    validate_ai_output("strategy_design", json.loads(example), ctx)


def test_fewshot_example_is_self_valid_single_executor():
    ctx = {"allowed_executors": ["dual_ma"],
           "executor_schemas": {"dual_ma": _SCHEMAS["dual_ma"]},
           "param_schema": _SCHEMAS["dual_ma"]}
    example = _fewshot_for("strategy_design", ctx)
    assert '"executor": "dual_ma"' in (example or "")
    validate_ai_output("strategy_design", json.loads(example), ctx)


def test_static_fewshot_has_executor():
    static = _FEWSHOT_EXAMPLES["strategy_design"]
    assert '"executor"' in static
    assert _fewshot_for("strategy_design", None) == static


def test_catalog_schema_is_decoupled_from_class_attribute():
    for name in DESIGN_EXECUTORS:
        assert _CATALOG[name]["param_schema"] is not _REGISTRY[name].param_schema
    probe = "__r3_alias_probe__"
    _CATALOG["dual_ma"]["param_schema"][probe] = {"type": "float"}
    try:
        assert probe not in _REGISTRY["dual_ma"].param_schema
    finally:
        _CATALOG["dual_ma"]["param_schema"].pop(probe, None)


def test_catalog_exposes_defaults_matching_executor_factory():
    for name in DESIGN_EXECUTORS:
        defaults = _CATALOG[name]["defaults"]
        assert defaults, f"{name} 未提供默认值"
        assert set(defaults) <= set(_CATALOG[name]["param_schema"]), \
            f"{name} 的默认值里出现了 schema 外的键"
