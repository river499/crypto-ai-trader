"""Round 3 回归：每条 AI feature 的**契约三件套**必须自洽（校验器 / JSON schema / 示范样例）。

修复前：
  · `strategy_iterate` 的**静态示范样例**用的是 dual_ma 键（fast_period/slow_period），
    却被交给"任意父代策略"的迭代 ⇒ 迭代 price_action/grid/factor_signal 时照抄必被自家
    校验器拒（"参数 fast_period 不在策略 schema 中"），而重试文案还会把它当"合规示例"回喂。
    这正是第 9 批在 strategy_design 上修过的同病（那次只修了 design，没修 iterate）。
  · `pine_review`（第 20 批新增的校验器）漏了 JSON schema ⇒ 只能拿弱约束 json_object，
    而其余 feature 都有 provider 侧结构化输出。
"""
from __future__ import annotations

import json

import pytest

import ai.client as client
from ai.schemas import schema_for
from ai.strategy_designer import design_executor_catalog
from ai.validator import _VALIDATORS, ValidationError, validate_ai_output
from strategies import get_strategy

CAT = design_executor_catalog()
CTX_BY_FEATURE = {
    # 阶段四：market_analysis 新增"evidence/summary 引用的指标必须在快照中真实存在"校验
    # ⇒ 示范样例（evidence 引用 rsi=52.1）必须在**含该指标**的上下文里自洽，
    # 不能再用空快照（空快照下引用任何指标都会被判"快照中不存在"，那不是样例的错）。
    "market_analysis": {"snap": {"indicators": {"close": 100.0, "rsi": 52.1}}},
    "param_optimize": {"param_schema": get_strategy("dual_ma").param_schema},
    "strategy_design": {"param_schema": CAT["price_action"]["param_schema"],
                        "allowed_executors": list(CAT),
                        "executor_schemas": {k: v["param_schema"] for k, v in CAT.items()},
                        "executor_defaults": {k: v["defaults"] for k, v in CAT.items()}},
    "trade_review": {"summary": {}},
    "factor_mine": {},
    "pine_review": {},
}


def test_every_feature_has_a_json_schema():
    """缺 schema 时只能退到 json_object（弱约束）⇒ AI 更易给出校验器会拒的形状。"""
    missing = [f for f in _VALIDATORS if not schema_for(f)]
    assert not missing, f"缺 JSON schema 的 feature：{missing}"


@pytest.mark.parametrize("feature", ["market_analysis", "param_optimize", "strategy_design",
                                     "trade_review", "factor_mine", "pine_review"])
def test_static_fewshot_passes_its_own_validator(feature):
    """示范样例是模型答案的样板，还会在重试文案里回喂——它自己必须合规。"""
    raw = client._FEWSHOT_EXAMPLES.get(feature)
    assert raw, f"{feature} 没有示范样例"
    validate_ai_output(feature, json.loads(raw), CTX_BY_FEATURE[feature])   # 不抛


@pytest.mark.parametrize("executor", ["price_action", "dual_ma", "grid", "factor_signal"])
def test_iterate_fewshot_is_schema_valid_for_every_parent(executor):
    """迭代示例必须按**被迭代策略自己的** schema 生成（静态样例固定 dual_ma 键，会越界）。"""
    sch = CAT[executor]["param_schema"]
    base = dict(get_strategy(executor).params)
    payload = json.loads(client._fewshot_for(
        "strategy_iterate", {"param_schema": sch, "base_params": base}) or "{}")
    validate_ai_output("strategy_iterate", payload, {"param_schema": sch})   # 不抛


@pytest.mark.parametrize("executor", ["dual_ma", "factor_signal"])
def test_iterate_fewshot_uses_parent_params_not_schema_bounds(executor):
    """示例参数应以父代当前值为基准：schema 下界是极端值（factor_signal buy/sell=-100），
    照抄会"教出"一组坏参数。"""
    sch = CAT[executor]["param_schema"]
    base = dict(get_strategy(executor).params)
    payload = json.loads(client._fewshot_for(
        "strategy_iterate", {"param_schema": sch, "base_params": base}) or "{}")
    for k, v in payload["params"].items():
        assert v == base[k], f"{k}: 示例用了 {v!r}，父代当前值是 {base[k]!r}"


def test_iterate_fewshot_static_fallback_is_superseded_when_ctx_present():
    """无 ctx 时才会退回静态样例（生产调用点始终传 param_schema），此处锁定该边界。"""
    static = client._FEWSHOT_EXAMPLES["strategy_iterate"]
    assert client._fewshot_for("strategy_iterate", None) == static
    assert client._fewshot_for("strategy_iterate", {}) == static
    dynamic = client._fewshot_for("strategy_iterate",
                                  {"param_schema": CAT["grid"]["param_schema"]})
    assert dynamic != static and "grid_pct" in dynamic


def test_static_iterate_sample_fails_for_a_foreign_schema():
    """记录静态样例的边界：它用 dual_ma 键 ⇒ 在 price_action 父代下必然不合规。"""
    raw = client._FEWSHOT_EXAMPLES["strategy_iterate"]
    with pytest.raises(ValidationError):
        validate_ai_output("strategy_iterate", json.loads(raw),
                           {"param_schema": CAT["price_action"]["param_schema"]})


def test_iterate_ctx_carries_base_params():
    """调用点必须传 `base_params`，否则示例会落到 schema 下界。"""
    import inspect
    import ai.iteration as it
    src = inspect.getsource(it)
    assert '"base_params"' in src, "ai/iteration.py 未传 base_params"
