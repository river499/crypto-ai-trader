"""Round 3 回归：`strategy_type` 指南**不得承诺执行器做不到的机制**。

两份独立文案共同决定 AI 收到什么：`_STRATEGY_TYPE_GUIDE[type]`（指南）与
`_EXECUTOR_HINT[执行器]` + 该执行器的 `param_schema`（能力）。
若指南提到执行器没有的机制，AI 会写出"说得到、做不到"的 logic/Pine ——
用户读到的策略逻辑与引擎真实行为脱节（与第 15/18 批同源）。

修复前实测不符：trend 的"趋势线/动量"、breakout 的"通道/布林带"、mean_reversion 的"乖离"。
"""
from __future__ import annotations

import pytest

import ai.strategy_designer as sd
from ai.prompts import _STRATEGY_TYPE_GUIDE

CAT = sd.design_executor_catalog()

# 机制词 → 该词在执行器侧的可核验落点（hint 文本 / schema 键 / choices 取值）
MECHANISMS = {
    "均线": ("fast_period", "slow_period", "均线"),
    "布林": ("bb_pos", "布林"),
    "通道": ("channel", "通道"),
    "动量": ("mom", "mom_ma", "动量"),
    "乖离": ("bias", "乖离"),
    "RSI": ("rsi",),
    "量能": ("volume_confirm", "量能"),
    "放量": ("volume_confirm", "放量"),
    "网格": ("grid_pct", "网格"),
    "关键位": ("use_sr_stop", "关键位"),
    "趋势线": ("trendline", "趋势线"),
}


def _capability_text(executor: str) -> str:
    """执行器"能表达什么"：hint + 参数键 + **choices 取值**（缺了 choices 会误报，见探针注释）。"""
    parts = [sd._EXECUTOR_HINT.get(executor, ""), " ".join(CAT[executor]["param_schema"])]
    for spec in CAT[executor]["param_schema"].values():
        if isinstance(spec, dict) and spec.get("choices"):
            parts.append(" ".join(str(c) for c in spec["choices"]))
    return " ".join(parts).lower()


@pytest.mark.parametrize("stype,guide", sorted(_STRATEGY_TYPE_GUIDE.items()))
def test_guide_only_promises_what_the_pinned_executor_can_do(stype, guide):
    executor = sd.STRATEGY_TYPE_EXECUTOR.get(stype)
    if executor is None:          # custom：AI 自选执行器，不做单执行器比对
        pytest.skip("custom 由 AI 自选执行器")
    haystack = _capability_text(executor)
    missing = [w for w, keys in MECHANISMS.items()
               if w in guide and not any(k.lower() in haystack for k in keys)]
    assert not missing, f"{stype}→{executor} 指南承诺了执行器没有的机制：{missing}"


@pytest.mark.parametrize("stype", ["trend", "breakout", "mean_reversion"])
def test_the_three_fixed_guides_no_longer_mention_foreign_mechanisms(stype):
    """锁定本次修复：这三段此前各自提到了执行器表达不了的机制。"""
    guide = _STRATEGY_TYPE_GUIDE[stype]
    banned = {"trend": ("趋势线", "动量"), "breakout": ("通道", "布林"),
              "mean_reversion": ("乖离",)}[stype]
    hits = [w for w in banned if w in guide]
    assert not hits, f"{stype} 指南仍提到 {hits}"


def test_guides_still_describe_their_own_mechanism():
    """反向断言：不能为了通过检查而把指南删空——核心机制词必须仍在。"""
    assert "双均线" in _STRATEGY_TYPE_GUIDE["trend"]
    assert "关键位" in _STRATEGY_TYPE_GUIDE["breakout"]
    assert "回归" in _STRATEGY_TYPE_GUIDE["mean_reversion"]
    assert "网格" in _STRATEGY_TYPE_GUIDE["grid"]
