"""Round 3 回归：提示词的"会被自动校验"承诺必须与 schema 一致。

修复前设计/优化/迭代三处提示词都**无条件**写着"止盈>止损、超买>超卖"，
而 grid 的 schema 只有 grid_pct/qty_per_grid/max_positions ⇒ AI 照承诺把
stop_loss_pct/take_profit_pct 写进 params，反被校验器以"参数 … 不在策略 schema 中"
硬拒（钉死 grid 时每次设计都必然白烧一轮重试）。
"""
from __future__ import annotations

import pytest

from ai.prompts import (_validation_rules_note, design_strategy_messages,
                        iteration_messages, price_action_optimize_messages)
from ai.strategy_designer import design_executor_catalog
from ai.validator import ValidationError, validate_ai_output
from strategies import get_strategy

CATALOG = design_executor_catalog()
SNAP = {"symbol": "BTC/USDT", "timeframe": "1h", "price": 100.0,
        "candles": [[1767322800000 + i * 3600000, 100.0, 101.0, 99.0, 100.5, 1000.0]
                    for i in range(30)],
        "indicators": {"close": 100.5, "ma_fast": 100.0, "ma_slow": 99.0}}


def _design_line(catalog: dict) -> str:
    text = "\n".join(m["content"] for m in
                     design_strategy_messages(SNAP, [], executor_catalog=catalog))
    return next((ln for ln in text.splitlines() if "自动校验" in ln), "")


def _iter_line(strategy) -> str:
    text = "\n".join(m["content"] for m in iteration_messages(strategy, {}, SNAP))
    return next((ln for ln in text.splitlines() if "自动校验" in ln), "")


def _optimize_line(strategy) -> str:
    text = "\n".join(m["content"] for m in
                     price_action_optimize_messages(strategy, {}, SNAP, "focus"))
    return next((ln for ln in text.splitlines() if "自动校验" in ln), "")


def test_note_is_schema_driven():
    grid = _validation_rules_note([CATALOG["grid"]["param_schema"]])
    pa = _validation_rules_note([CATALOG["price_action"]["param_schema"]],
                                with_executor=True)
    assert "止盈" not in grid and "超买" not in grid
    assert "schema 内" in grid and "名称合法" in grid
    assert "止盈>止损" in pa and "executor 必须在目录内" in pa
    assert "超买>超卖" not in pa, "没有执行器定义 rsi_os，不该承诺这条检查"


def test_multi_executor_uses_conditional_wording():
    line = _design_line(CATALOG)
    assert "仅当所选执行器含" in line
    assert "stop_loss_pct/take_profit_pct" in line


def test_pinned_grid_prompt_drops_stop_loss_promise():
    line = _design_line({k: v for k, v in CATALOG.items() if k == "grid"})
    assert "止盈" not in line


def test_pinned_price_action_keeps_stop_loss_promise():
    line = _design_line({k: v for k, v in CATALOG.items() if k == "price_action"})
    assert "止盈>止损" in line


def test_iterate_and_optimize_prompts_follow_the_same_rule():
    grid = get_strategy("grid")
    assert "止盈" not in _iter_line(grid)
    assert "改进必须引用真实表现" in _iter_line(grid)
    assert "止盈" not in _optimize_line(grid)
    assert "止盈>止损" in _iter_line(get_strategy("price_action"))


def test_grid_params_with_stop_loss_are_rejected():
    """这条断言是上面所有约束的**理由**：照旧承诺写就会被硬拒。"""
    grid_sch = CATALOG["grid"]["param_schema"]
    ctx = {"allowed_executors": ["grid"], "executor_schemas": {"grid": grid_sch},
           "param_schema": grid_sch}
    base = {"name": "ai_grid", "title": "网格", "description": "d", "logic": "l",
            "executor": "grid", "risk_tips": []}
    with pytest.raises(ValidationError) as ei:
        validate_ai_output("strategy_design",
                           {**base, "params": {"grid_pct": 0.01,
                                               "stop_loss_pct": 0.02}}, ctx)
    assert any("不在策略 schema" in e["reason"] for e in ei.value.errors)
    validate_ai_output("strategy_design",
                       {**base, "params": {"grid_pct": 0.01}}, ctx)   # 不抛


def test_no_design_executor_defines_rsi_os():
    """记录事实：校验器的『超买>超卖』检查当前**不可达**（没有任何 schema 有 rsi_os）。

    保留该校验作为将来执行器新增 rsi_os 时的防御；提示词因此不该承诺它。
    """
    have = [n for n, i in CATALOG.items() if "rsi_os" in (i["param_schema"] or {})]
    assert have == []
