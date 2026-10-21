"""Round 4 回归：子代理扫描 → 主代理复证后确认修复的 5 个缺陷（A/B/C/D/E）。"""
from __future__ import annotations

import inspect

from ai.prompts import design_strategy_messages
from ai.strategy_designer import _density_rate_for
from ai.validator import validate_ai_output


def _param_ctx():
    return {"param_schema": {"take_profit_pct": {"type": "float", "min": 0.001, "max": 0.5},
                             "stop_loss_pct": {"type": "float", "min": 0.001, "max": 0.5}}}


def test_a_param_optimize_now_rejects_inverted_risk_params():
    """R4-A：tp<=sl / rsi_ob<=rsi_os 在 param_optimize 通道必须被拒（此前放行进实盘）。
    validate_ai_output 失败时**抛** ValidationError。"""
    import pytest
    from ai.validator import ValidationError
    with pytest.raises(ValidationError) as ei:
        validate_ai_output("param_optimize",
                           {"params": {"take_profit_pct": 0.02, "stop_loss_pct": 0.05},
                            "reason": "test", "focus": "f"}, _param_ctx())
    assert "止盈必须大于止损" in str(ei.value)
    # 正常组合仍放行
    ok = validate_ai_output("param_optimize",
                            {"params": {"take_profit_pct": 0.06, "stop_loss_pct": 0.03},
                             "reason": "test", "focus": "f"}, _param_ctx())
    assert ok is None, f"正常组合被误拒: {ok}"


def test_b_pinned_prompt_renders_the_executor_threshold():
    """R4-B：钉死 price_action 时提示词显示其专属门槛 4（此前恒显示全局 15）。"""
    msgs = design_strategy_messages({"symbol": "X", "timeframe": "1h", "price": 1.0,
                                     "candles": []}, [], strategy_type="breakout",
                                    executor_catalog={},
                                    density_min_per_1000=_density_rate_for("price_action"))
    text = "".join(str(m.get("content", "")) for m in msgs)
    real = _density_rate_for("price_action")
    assert f"≥{real:g} 笔/1000" in text, f"提示词未按执行器渲染门槛（应 {real}）"
    assert "≥15 笔/1000" not in text


def test_c_delete_persists_db_before_registry():
    """R4-C：repo_delete 必须先落库再删注册表（失败时注册表未动，重启不复活）。"""
    import web.api.strategy_repo as repo
    src = inspect.getsource(repo.repo_delete)
    db_pos = src.index("delete(AiStrategy)")
    rm_pos = src.index("remove_dynamic(name)")
    assert db_pos < rm_pos, "注册表删除先于 DB（删除失败会留下残留行复活）"


def test_d_close_short_is_counted_in_metrics():
    """R4-D：平空成交（side=buy + close_short）必须进入 pnl 与持仓统计。"""
    import backtest.metrics as m
    src = inspect.getsource(m)
    assert 't.get("close_short") is True' in src, "metrics 未纳入平空成交"
    import backtest._matching as match
    msrc = inspect.getsource(match)
    assert '"close_short": True' in msrc, "平空成交未打 close_short 标记"


def test_e_funding_timer_resets_when_flat():
    """R4-E：持仓清空时资金费计时器复位（重开仓从新持仓首根起算）。"""
    import backtest._matching as m
    src = inspect.getsource(m)
    assert "if position == 0:" in src and "_last_fund_ts = None" in src


def test_b_density_comments_match_the_constant():
    """R4-B 附带：strategy_designer 文档注释不得再写 8（真实门槛 4）。"""
    import ai.strategy_designer as sd
    src = inspect.getsource(sd)
    assert "8/1000" not in src or "4/1000" in src, "过时注释（8）残留"


def test_f_param_optimize_fewshot_is_schema_valid():
    """R4-F：param_optimize 的 few-shot 必须按**当前 schema**合成（此前写死 dual_ma 键，
    grid 等 schema 照抄必再失败、重试额度白烧）。"""
    import ai.client as c
    ex = c._fewshot_for("param_optimize", {"param_schema": {"grid_pct": {"type": "float",
                                                                         "min": 0.0001,
                                                                         "max": 0.1}},
                                           "base_params": {"grid_pct": 0.02}})
    import json
    parsed = json.loads(ex)
    assert set(parsed["params"]) == {"grid_pct"}, f"示例仍含非 schema 键: {parsed['params']}"
    assert 0.0001 <= parsed["params"]["grid_pct"] <= 0.1
    # 且能通过自家校验器
    from ai.validator import validate_ai_output
    assert validate_ai_output("param_optimize",
                              {"params": parsed["params"], "reason": "示例"},
                              {"param_schema": {"grid_pct": {"type": "float", "min": 0.0001,
                                                             "max": 0.1}}}) is None


def test_f_proxy_probe_runs_off_the_event_loop():
    """R4-F：proxy 节点探测必须走 asyncio.to_thread（同步 socket 探测在 async 端点=事件循环冻结）。"""
    import web.api.proxy as p
    src = inspect.getsource(p.scan_proxy_nodes)
    assert "asyncio.to_thread" in src, "节点探测仍在事件循环上同步执行"
    assert "probe_node" in src


def test_f_cost_scan_worst_is_the_max_product():
    """R4-F：cost_scan 的 worst 必须是费用×滑点乘积最大的组合（此前写死 ≥5×5）。"""
    import backtest.cost_scan as cs
    src = inspect.getsource(cs)
    assert "fee_mult >= 5" not in src, "worst 硬编码 5x5 残留"
    assert "max(rows" in src


def test_g_matching_leverage_addon_gate():
    """R4-G：杠杆（lev>1）+显式 qty 的加仓买单不再被 `elif cash>0` 静默丢弃。"""
    import backtest._matching as m
    src = inspect.getsource(m)
    assert '> 1.0 and sig.qty' in src, "杠杆加仓门未放行显式 qty"


def test_g_matching_intrabar_stop_survives_buy_pending():
    """R4-G：只有平仓侧（sell）挂单才跳过保护性止损；买单挂单不停摆止损。"""
    import backtest._matching as m
    src = inspect.getsource(m)
    assert 'and not _pending_sell and i > 0' in src, "挂单期止损仍被一刀切禁用"
    assert 'getattr(\n                pending_signal, "side", "") == "sell"' in src or \
        '"sell"' in src.split("_pending_sell =")[1][:200]


def test_g_matching_forced_liquidation_covers_short():
    """R4-G：期末强制平仓必须覆盖空头（contract_short 期末持空要回补并扣费）。"""
    import backtest._matching as m
    src = inspect.getsource(m)
    assert "elif position < 0 and lots:" in src
    assert "期末强制平仓（空头）" in src
