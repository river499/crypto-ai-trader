"""Round 3 回归：条件参数（`applies_when`）必须被渲染进提示词。

第 30/31 批实测出两处"模式内失效/反向"的参数：
  · price_action.volume_confirm  两种模式**方向相反**（标签已写清）
  · price_action.breakout_pct / rsi_ob  在 pullback 模式**完全不读**（改多少都不变）
此前这类信息只存在于少数标签的文字里，无法机械核对。本批改为 **schema 结构化声明**
（`applies_when`），由 `_schema_param_block` 统一渲染"（仅 … 时生效）"。
"""
from __future__ import annotations

import pytest

import ai.strategy_designer as sd
from ai.prompts import _schema_param_block, design_strategy_messages
from strategies import get_strategy

CAT = sd.design_executor_catalog()

SNAP = {"symbol": "BTC/USDT", "timeframe": "1h", "price": 100.0,
        "candles": [[1767322800000 + i * 3600000, 100.0, 101.0, 99.0, 100.5, 1000.0]
                    for i in range(30)],
        "indicators": {"close": 100.5, "ma_fast": 100.0, "ma_slow": 99.0}}

# 已知的条件参数（executor → {参数: applies_when 里必须出现的关键词}）
EXPECTED = {
    "price_action": {"breakout_pct": "breakout", "rsi_ob": "breakout"},
    "factor_signal": {"expression": "custom", "combo_spec": "combo",
                      "buy_threshold": "zhold", "sell_threshold": "zhold"},
}


@pytest.mark.parametrize("ex,key", sorted((e, k) for e, d in EXPECTED.items() for k in d))
def test_conditional_param_declares_applies_when(ex, key):
    spec = CAT[ex]["param_schema"][key]
    assert spec.get("applies_when"), f"{ex}.{key} 缺 applies_when 声明"


@pytest.mark.parametrize("ex,key", sorted((e, k) for e, d in EXPECTED.items() for k in d))
def test_applies_when_is_rendered_into_the_param_block(ex, key):
    block = _schema_param_block(CAT[ex]["param_schema"])
    assert f"{key}" in block
    assert f"仅 {CAT[ex]['param_schema'][key]['applies_when']} 时生效" in block


def test_prompt_contains_the_conditional_notes():
    for ex in ("price_action", "factor_signal"):
        only = {ex: CAT[ex]}
        text = "\n".join(m["content"] for m in design_strategy_messages(
            SNAP, [], executor_catalog=only))
        for key, kw in EXPECTED[ex].items():
            assert "时生效" in text and key in text, f"{ex}.{key} 未渲染"
            assert kw in text


def test_unconditional_params_gain_no_note():
    block = _schema_param_block(CAT["grid"]["param_schema"])
    assert "时生效" not in block, block
    block2 = _schema_param_block(get_strategy("dual_ma").param_schema)
    assert "时生效" not in block2, block2
