"""持续进化引擎纯函数层测试（drl/evolve_engine.py，屎山治理②的第一步）。

目标：在拆 `_train_strategy_drl_once`(906 行) 前，先把它依赖的**纯函数/小方法**钉住——
这些函数输入输出确定、不依赖 EvolveEngine 实例状态，是拆分时的安全锚点。
覆盖：
- `_strategy_drl_train_cfg(episodes)`：配置键齐全、数值有界（n_episodes/decision_interval 下限）
- `_oos_inactive_reason(oos, min_turnover)`：活跃度守卫全分支（换手/笔数/持仓比/兜底）
- `_strategy_drl_train_cfg` 与训练端口径同源（不重复实现、不返回 None）
"""

from drl.evolve_engine import _oos_inactive_reason, _strategy_drl_train_cfg


# ---------- _strategy_drl_train_cfg ----------

def test_strategy_drl_train_cfg_has_all_key_fields():
    cfg = _strategy_drl_train_cfg(episodes=5)
    # 训练与 Pine 导出口径同源：这些键缺一不可（拆分 906 行函数时的契约）
    for key in ("episodes", "n_episodes", "collect_workers", "ppo_epochs",
                "mini_batch_size", "hidden", "seed", "train_ratio", "val_ratio",
                "fee_rate", "vol_penalty", "min_trade_zone", "state_window",
                "lr_actor", "lr_critic", "gamma", "entropy_coef", "reward_mode",
                "benchmark_position", "risk_coef", "decision_interval",
                "episode_window", "short_enabled", "val_eval_interval"):
        assert key in cfg, f"训练配置缺键 {key}（拆分锚点）"
    assert cfg["episodes"] == 5
    # 有界下限（旧值会被 0/负数打崩）
    assert cfg["n_episodes"] >= 1
    assert cfg["decision_interval"] >= 1
    assert cfg["collect_workers"] >= 0
    assert cfg["seed"] is not None and int(cfg["seed"]) >= 0


def test_strategy_drl_train_cfg_episodes_boundary():
    for eps in (0, -3, 1, 100):
        cfg = _strategy_drl_train_cfg(episodes=eps)
        assert cfg["episodes"] == eps          # 原样传递（0 由训练端处理为不限时）
        assert cfg["n_episodes"] >= 1          # 该键独立有界


def test_strategy_drl_train_cfg_is_dict_not_none():
    assert isinstance(_strategy_drl_train_cfg(16), dict)


# ---------- _oos_inactive_reason（活跃度守卫） ----------

def test_oos_inactive_turnover_guard():
    # 实收换手基数（最准）足够 → 通过
    assert _oos_inactive_reason({"oos_turnover": 0.5}, 0.01) is None
    # 换手过低 → 拦截（"一手没做"不构成择时能力）
    r = _oos_inactive_reason({"oos_turnover": 0.001}, 0.01)
    assert r and "换手" in r and "0.001" in r


def test_oos_inactive_trades_fallback():
    # 无换手字段 → 用真实交易笔数兜底
    assert _oos_inactive_reason({"oos_trades": 12}, 0.01) is None
    r = _oos_inactive_reason({"oos_trades": 0}, 0.01)
    assert r and "未交易" in r


def test_oos_inactive_position_ratio_weakest():
    # 段末持仓比（最弱判据）：>5% 视为参与过
    assert _oos_inactive_reason({"oos_position_ratio": 0.3}, 0.01) is None
    r = _oos_inactive_reason({"oos_position_ratio": 0.01}, 0.01)
    assert r and "position_ratio" in r


def test_oos_inactive_empty_and_bad_types_are_lenient():
    # 判据数据缺失/类型坏 → 不误伤（返回 None，让收益判据裁决）
    assert _oos_inactive_reason({}, 0.01) is None
    assert _oos_inactive_reason({"oos_turnover": "abc", "oos_trades": "x"}, 0.01) is None
    assert _oos_inactive_reason({"oos_turnover": None, "oos_trades": None}, 0.01) is None


def test_oos_inactive_priority_order():
    """判据优先级：turnover > trades > position_ratio（新→旧兼容老报告）。"""
    # turnover 达标但 trades 为 0 → 以 turnover 为准（通过）
    assert _oos_inactive_reason({"oos_turnover": 0.5, "oos_trades": 0}, 0.01) is None
    # turnover 过低但 trades 很多 → 以 turnover 为准（拦截）
    r = _oos_inactive_reason({"oos_turnover": 0.001, "oos_trades": 30}, 0.01)
    assert r and "换手" in r
