"""Round 3 回归：密度门的**执行器例外**（UI「突破交易」决策 a → 第 46 批进一步放行 breakout 端）。

背景：UI 一等选项"突破交易"钉死在 `price_action`，而它是"关键位突破/回调"型天然低频：
  · 子智能体扫 36 组提频旋钮 × 6 个不重叠 1000 根窗口：`[11, 11, 6, 11, 12, 3]` 笔/1000；
  · 本机直读真实 `data/klines.db` 复测：**breakout 端 4.0/1000**、pullback 端 22~23/1000；
  · 对照 grid 最高 362、dual_ma 16~21；全局门槛 15 ⇒ 该类型 **0/6 窗口可达**（必然失败）。

处置（用户批准 3~4 区间，取**上端=实测值本身**）：`price_action` 例外门槛 **4/1000 根**。
**其余执行器一律仍按 15。** 已知代价：3000 根折算 12 笔，刚过迭代验证门 10 笔下限 ⇒ 证据偏弱。
⚠️ 记录：15 原本是**有意**把 price_action/grid 默认参数排除在外的（"回测漂亮、长期不出信号"
那一类），本次是按用户决策做的**窄例外**，不是把门槛整体放松。
"""
from __future__ import annotations

import pytest

from ai.strategy_designer import (_DENSITY_MIN_TRADES_PER_1000, _density_rate_for,
                                  _judge_density, _min_trades_for)

# 子智能体实测的 6 个不重叠窗口（price_action 提频旋钮拉满）
MEASURED_WINDOWS = [11, 11, 6, 11, 12, 3]
PA_RATE = _density_rate_for("price_action")      # 从常量取，避免测试里再写死一个数


def test_default_threshold_unchanged_for_other_executors():
    assert _DENSITY_MIN_TRADES_PER_1000 == 15
    for ex in ("dual_ma", "grid", "factor_signal", "rl_adaptive", ""):
        assert _density_rate_for(ex) == 15, ex


def test_price_action_gets_the_measured_exception():
    assert PA_RATE == 4, "用户批准的 3~4 区间取上端（= 本机实测 breakout 值 4.0/1000）"
    assert _density_rate_for(" price_action ") == 4        # 容忍空白（规范化）


def test_min_trades_scales_per_executor():
    assert _min_trades_for(1000, "price_action") == 4
    assert _min_trades_for(3000, "price_action") == 12     # 同一归一化口径（代价：仅略高于 10）
    assert _min_trades_for(1000, "dual_ma") == 15
    assert _min_trades_for(3000, "dual_ma") == 45


@pytest.mark.parametrize("trades,expect_pa,expect_dm", [
    (23, True, True), (12, True, False), (11, True, False), (6, True, False),
    (4, True, False),                       # ← 本机实测的 breakout 值：现在**能过**
    (3, False, False), (2, False, False),   # 仍拦得住极稀疏设计
])
def test_judgement_uses_the_executor_threshold(trades, expect_pa, expect_dm):
    pa = _judge_density(trades, 1000, "price_action")
    dm = _judge_density(trades, 1000, "dual_ma")
    assert pa["passed"] is expect_pa
    assert dm["passed"] is expect_dm
    assert pa["min_trades_per_1000"] == 4 and dm["min_trades_per_1000"] == 15
    assert pa["min_trades"] == 4 and dm["min_trades"] == 15


def test_the_old_threshold_was_unreachable_and_the_new_one_is_not():
    """把决策依据锁成断言：旧门槛 15 在实测窗口 0/6 通过；新门槛 4 通过 5/6（最差的 3 仍不过）。"""
    old_pass = sum(1 for t in MEASURED_WINDOWS if t >= _DENSITY_MIN_TRADES_PER_1000)
    new_pass = sum(1 for t in MEASURED_WINDOWS if t >= PA_RATE)
    assert old_pass == 0, "若旧门槛本来就能过，本例外就失去依据了"
    assert new_pass == 5, f"新门槛下应为 5/6（实测窗口 {MEASURED_WINDOWS}）"


def test_grid_knob_guidance_carries_concrete_numbers():
    """防回归：grid 的提频引导必须带**实测数字**（0.005 / 0.02），否则模型会把 0.02 当『适度』。
    2026-10-15 实测：grid_pct=0.005→ETH 81 / BTC 25 笔/1000；默认 0.02→0~5 笔/1000（差约 50 倍）。"""
    import ai.strategy_designer as sd
    txt = sd._DENSITY_KNOBS["grid"]
    assert "0.005" in txt, "grid 引导退化回了模糊的『调小 grid_pct』（真实失败教训）"
    assert "0.02" in txt


def test_default_judgement_signature_still_works():
    """`executor` 是**新增可选参数** ⇒ 老调用方（不传）行为不变。"""
    assert _judge_density(20, 1000)["passed"] is True
    assert _judge_density(14, 1000)["passed"] is False
    assert _min_trades_for(1000) == 15
