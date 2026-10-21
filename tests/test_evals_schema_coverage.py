"""Round 3 回归：设计/迭代评测（`ai/evals.py`）的**覆盖率口径**。

它是"改一句提示词"时的结构级尺子。修复前 `_structural_pass` 固定用
`ctx["param_schema"]`（设计通道里是 price_action 的 schema）算覆盖率，而设计通道
**允许自由选执行器** ⇒ 一份完全合法的 dual_ma 产出被算成 3/8=0.375（恰好命中
price_action 里同名的 size_pct/stop_loss_pct/take_profit_pct）；按 dual_ma 自己的
8 键 schema 算应为 5/8=0.625。尺子量错对象，会把人引向优化失真的指标。
"""
from __future__ import annotations

from ai.evals import (GOLDEN_SET, _schema_for_output, _structural_pass,
                      evaluate_design_prompt, evaluate_iterate_prompt)

GOOD_PA = {
    "name": "ai_breakout", "title": "关键位突破", "description": "S/R 突破入场",
    "logic": "突破关键位且量能确认时做多，跌破止损", "executor": "price_action",
    "params": {"mode": "breakout", "breakout_pct": 0.002, "volume_confirm": 1.3,
               "rsi_ob": 72, "stop_loss_pct": 0.02, "take_profit_pct": 0.05,
               "use_sr_stop": True, "size_pct": 0.4},
    "risk_tips": ["单笔风险不超过 1%"], "pine_code": "//@version=5\nstrategy('x')\n",
}
GOOD_DUAL = {
    "name": "ai_trend", "title": "双均线趋势", "description": "快慢均线交叉",
    "logic": "快线上穿慢线做多，下穿平仓", "executor": "dual_ma",
    "params": {"fast_period": 10, "slow_period": 30, "size_pct": 0.5,
               "stop_loss_pct": 0.03, "take_profit_pct": 0.06},
    "risk_tips": [], "pine_code": "//@version=5\nstrategy('x')\n",
}
GOOD_ITER = {
    "name": "dual_ma", "title": "双均线（改进）", "description": "缩短快线",
    "logic": "快线 10→8 提高响应", "params": {"fast_period": 8, "slow_period": 30},
    "risk_tips": [], "critique": "原策略在震荡区频繁止损",
    "improvements": ["缩短快线"], "summary": "提高响应速度",
}


def test_golden_set_is_usable():
    assert GOLDEN_SET and all("snap" in c for c in GOLDEN_SET)


def test_harness_separates_good_from_bad():
    good = evaluate_design_prompt(lambda snap: dict(GOOD_PA))
    bad = evaluate_design_prompt(lambda snap: {"name": "x"})
    assert good["validator_pass_rate"] == 1.0 and good["pine_provision_rate"] == 1.0
    assert bad["validator_pass_rate"] == 0.0


def test_iterate_harness_works():
    assert evaluate_iterate_prompt(lambda snap: dict(GOOD_ITER))["validator_pass_rate"] == 1.0


def test_coverage_uses_the_outputs_own_executor_schema():
    good = evaluate_design_prompt(lambda snap: dict(GOOD_DUAL))
    # dual_ma schema 8 键、产出 5 键 ⇒ 5/8；修复前是拿 price_action schema 算的 3/8
    assert good["param_schema_coverage"] == round(5 / 8, 4), good


def test_schema_for_output_falls_back_for_single_executor_channels():
    """没有 `executor_schemas` 的通道（迭代）必须落回 param_schema，行为不变。"""
    sch = {"fast_period": {}, "slow_period": {}}
    assert _schema_for_output({"executor": "dual_ma", "params": {}},
                              {"param_schema": sch}) is sch
    assert _schema_for_output({"params": {}}, {"param_schema": sch}) is sch
    # 有 executor_schemas 但 executor 缺失/未知 ⇒ 仍落回 param_schema
    ctx = {"param_schema": sch, "executor_schemas": {"grid": {"grid_pct": {}}}}
    assert _schema_for_output({"params": {}}, ctx) is sch
    assert _schema_for_output({"executor": "ghost", "params": {}}, ctx) is sch
    assert _schema_for_output({"executor": "grid", "params": {}}, ctx) == {"grid_pct": {}}


def test_structural_pass_counts_against_the_right_schema():
    """合成 ctx 的 schema 必须覆盖产出的全部参数，否则失效的是"校验"而非"覆盖率"。"""
    dual_schema = {"fast_period": {}, "slow_period": {}, "size_pct": {},
                   "stop_loss_pct": {}, "take_profit_pct": {}}
    ctx = {"param_schema": {"mode": {}, "size_pct": {}},
           "allowed_executors": ("price_action", "dual_ma"),
           "executor_schemas": {"price_action": {"mode": {}, "size_pct": {}},
                                "dual_ma": dual_schema}}
    valid, covered, total = _structural_pass("strategy_design", GOOD_DUAL, ctx)
    assert valid, "该产出在其执行器 schema 内应当通过校验"
    assert (covered, total) == (5, 5), (covered, total)
    # 对照：若仍按 param_schema（price_action）算，只有 size_pct 命中 ⇒ 1/2
    assert _schema_for_output(GOOD_DUAL, ctx) is dual_schema
