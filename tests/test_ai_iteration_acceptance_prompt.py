"""Round 3 回归：迭代提示词必须如实给出**验收标准**，且阈值与真门同源。

修复前迭代提示词只说"提出改进点、说明为什么能提升表现"，从不提门在量什么 ——
而门的有效约束是**风险调整后**的指标（实测 93 个候选里 88% 挂在留出段夏普上，
69% 的候选其实提高了留存段收益仍被拒，见 REPORT §1quaterdecies）。
"""
from __future__ import annotations

import re

import pytest

import ai.iteration as it
from ai.prompts import _iteration_acceptance_block, iteration_messages
from strategies import get_strategy

SNAP = {"symbol": "BTC/USDT", "timeframe": "1h", "price": 100.0,
        "candles": [[1767322800000 + i * 3600000, 100.0, 101.0, 99.0, 100.5, 1000.0]
                    for i in range(30)],
        "indicators": {"close": 100.5, "ma_fast": 100.0, "ma_slow": 99.0}}
ST = get_strategy("dual_ma")


def _prompt(perf=None, prev=None) -> str:
    return "\n".join(m["content"] for m in
                     iteration_messages(ST, perf or {}, SNAP, previous=prev))


def test_iteration_prompt_states_acceptance_criteria():
    prompt = _prompt()
    assert "【验收标准】" in prompt
    assert "选优段" in prompt and "留出段" in prompt
    # R3-20 决策 ②→③'（用户选择）后语义变化：提示词必须**明确区分**"绑定判据"与
    # "不会拒绝你的风险标记" —— 否则 AI 会以为夏普/回撤仍会否决它（旧文案正是这么说的）。
    assert "绑定判据" in prompt and "不会拒绝你" in prompt
    assert "夏普" in prompt and "回撤" in prompt      # 标记仍要讲清方向


def test_criteria_values_come_from_constants():
    block = _iteration_acceptance_block()
    for expected in (f"{it._ITER_IS_FRACTION:.0%}", f"{it._ITER_MIN_GAIN:.1%}",
                     f"{it._ITER_OOS_TOLERANCE:.1%}", f"{it._ITER_DD_TOLERANCE:g}",
                     f"{it._ITER_SHARPE_TOLERANCE:g}", f"{it._ITER_MIN_TRADES}"):
        assert expected in block, f"阈值 {expected!r} 未按常量渲染"


def test_criteria_do_not_drift_when_constant_changes(monkeypatch):
    """阈值禁止手写：改常量，提示词必须跟着变。"""
    monkeypatch.setattr(it, "_ITER_MIN_GAIN", 0.05)
    block = _iteration_acceptance_block()
    assert "5.0%" in block and "1.0%" not in block


def test_criteria_are_a_rule_not_holdout_results():
    """判据与 performance/previous 无关，且不含常量之外的数字（不泄漏留出段数值）。"""
    block = _iteration_acceptance_block()
    other = _prompt(perf={"total_return": -0.99, "win_rate": 0.11},
                    prev=[{"name": "v1", "critique": "x", "improvements": [],
                           "summary": "s", "version": "1", "params": {},
                           "backtest": {"new": {"total_return": 0.5}, "improved": True}}])
    assert block in other
    # R3-20（决策 ②）新增第 3 条绑定判据后，列表序号 "3." 被当成"常量之外的数字"而误报。
    # 守卫意图是**不得泄漏留出段数值** —— 序号不是数值。故先剥离行首序号再提取：
    # 不给 "3" 开白名单（那会真的放过一个泄漏的 3），守卫强度不变。
    body = re.sub(r"(?m)^\s*\d+\.\s*", "", block)
    nums = set(re.findall(r"\d+\.\d+|\b\d+\b", body))
    allowed: set = set()
    for e in (f"{it._ITER_IS_FRACTION:.0%}", f"{it._ITER_MIN_GAIN:.1%}",
              f"{it._ITER_OOS_TOLERANCE:.1%}", f"{it._ITER_DD_TOLERANCE:g}",
              f"{it._ITER_SHARPE_TOLERANCE:g}", f"{it._ITER_MIN_TRADES}"):
        allowed |= set(re.findall(r"\d+\.\d+|\b\d+\b", e))
    assert nums <= allowed, f"出现常量之外的数字：{sorted(nums - allowed)}"


@pytest.mark.parametrize("keep", ["改进必须引用真实表现", "【思考框架（内部推理）】",
                                  "fast_period"])
def test_other_prompt_sections_intact(keep):
    assert keep in _prompt()
