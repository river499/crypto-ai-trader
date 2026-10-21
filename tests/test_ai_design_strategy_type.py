"""Round 3 回归：设计端点的 `strategy_type` 入参处理。

修复前：
  · `"TREND"`（仅大小写不同）解析不到 ⇒ 静默落到"AI 自选/price_action"，
    而 `trend` 本该是 dual_ma —— 一个大小写差异就换了设计方向；
  · 任意未识别取值（`breakoutt`）被端点原样透传，同样静默换方向，界面上没有任何提示。
修复后：取值归一化（strip + lower）；未识别值在**端点**400 并给出合法清单；
空串与 `custom`（文档里的"自定义"＝AI 自选）照旧放行。
"""
from __future__ import annotations

import pytest

from ai.strategy_designer import (DESIGN_STRATEGY_TYPES, STRATEGY_TYPE_EXECUTOR,
                                  resolve_design_executor)

import web.api.ai as ai_api


class _StubEng:
    def __init__(self):
        self.seen: list[dict] = []

    async def design_strategy(self, **kw):
        self.seen.append(kw)
        return {"ok": True, "registered": True, "status": "active", "name": "x"}


@pytest.mark.parametrize("value,expect", [
    ("trend", "dual_ma"), ("TREND", "dual_ma"), (" trend ", "dual_ma"),
    ("breakout", "price_action"), ("mean_reversion", "factor_signal"), ("grid", "grid"),
])
def test_resolve_is_case_and_space_insensitive(value, expect):
    assert resolve_design_executor(value) == expect


def test_unspecified_and_custom_mean_ai_choice():
    assert resolve_design_executor("") == "price_action"
    assert resolve_design_executor("custom") == "price_action"
    assert "custom" in DESIGN_STRATEGY_TYPES
    assert set(STRATEGY_TYPE_EXECUTOR) <= DESIGN_STRATEGY_TYPES


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["breakoutt", "nonexistent", "trend2"])
async def test_endpoint_rejects_unrecognised_type(bad):
    eng = _StubEng()
    with pytest.raises(ai_api.HTTPException) as ei:
        await ai_api.design_strategy(payload={"strategy_type": bad}, engine=eng)
    assert ei.value.status_code == 400
    assert "未识别的 strategy_type" in str(ei.value.detail)
    assert "trend" in str(ei.value.detail)
    assert not eng.seen, "未识别类型不得触发设计（不该烧 AI 额度）"


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["", "custom", "trend", "TREND", " trend ", "breakout"])
async def test_endpoint_accepts_known_values_and_normalises(value):
    """只断言"取值被规整后传给引擎"，不假设引擎其余依赖齐备（桩只提供该路径所需）。"""
    eng = _StubEng()
    await ai_api.design_strategy(payload={"strategy_type": value}, engine=eng)
    assert eng.seen, "已知取值必须触发设计调用"
    assert eng.seen[0]["strategy_type"] == value.strip().lower()
