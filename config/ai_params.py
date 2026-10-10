"""AI 参数注册表：71 个 evolve_* 参数的唯一元数据源（UI 分组/标签/说明/推荐值/依赖）。

分组按系统：factor 因子挖掘 / strategy 策略DRL / evolve 进化引擎 / risk 风控门 /
advanced 高级与观测（观测类走查，默认折叠）。

键名 = config API 短名（settings 字段去掉 evolve_ 前缀），与
web/api/evolve.py::_CONFIG_KEYS、EvolveEngine.config_keys() 一致。

元数据字段：
  group 分组键 / label 中文标签 / editable 可否经 API 热改（False=仅配置文件）
  desc 一句话说明（核心参数必填）/ type int|float|bool|str|list
  min/max 数值范围 / recommended 推荐值 / recommended_note 推荐依据
  core 是否默认展开 / depends 依赖提示（改它会影响什么）

min/max 只是 UI 输入框的提示范围，真正的校验权威是
drl/evolve_engine.py::EvolveEngine.apply_config 里的 _check(...) 边界：
注册表只允许比引擎更窄（registry.min >= engine.min、registry.max <= engine.max），
越界会让 apply_config 事务性整体拒绝、同批其它编辑一起丢失。
该不变式由 tests/test_ai_params_registry.py 锁定，改数值必须同步。
"""
from __future__ import annotations

from typing import Any

# 分组顺序 = UI 展示顺序；collapsed=True 默认折叠
GROUPS: list[dict[str, Any]] = [
    {"key": "factor", "label": "因子挖掘", "icon": "🧬", "collapsed": False},
    {"key": "strategy", "label": "策略DRL", "icon": "🎯", "collapsed": False},
    {"key": "evolve", "label": "进化引擎", "icon": "⚙️", "collapsed": False},
    {"key": "risk", "label": "风控门", "icon": "🛡️", "collapsed": False},
    {"key": "advanced", "label": "高级 / 观测", "icon": "🔬", "collapsed": True},
]

# short: (组, 中文标签, 可热改, 一句话说明)
_TABLE: dict[str, tuple[str, str, bool, str]] = {
    # ---- 因子挖掘（8：6 可改 + 2 内部）----
    "factor_miner_episodes": ("factor", "每轮训练轮数", True, "每轮进化的训练回合数，越大越稳越慢"),
    "factor_miner_interval": ("factor", "训练间隔(秒)", True, "因子挖掘循环的间隔秒数"),
    "train_time_budget": ("factor", "单轮训练预算(秒)", True, "单轮训练 CPU 时间上限，超时提前收尾"),
    "factor_miner_fitness_mode": ("factor", "适应度口径", True, "net=扣成本净收益 / ic=抽象 IC 评分"),
    "factor_miner_cost_per_turn": ("factor", "换手成本(单边)", True, "方向翻转的双边费率，用于净收益口径"),
    "factor_miner_net_fitness_scale": ("factor", "净收益缩放", True, "net 口径的 fitness 缩放系数"),
    "factor_miner_reset_after_rejects": ("factor", "连续被拒重置阈值", False, "连续 N 轮被拒后从零重训（0=关）"),
    "factor_summary_bars": ("factor", "因子摘要窗口", False, "因子摘要统计窗口 K 线数（0=关）"),
    # ---- 策略DRL（15：10 可改 + 5 内部）----
    "strategy_drl_enabled": ("strategy", "策略DRL总开关", True, "关闭后不训练、不观测、不入门链（建议保持关）"),
    "strategy_drl_episodes": ("strategy", "每轮策略训练轮数", True, "每轮策略 DRL 的回合数"),
    "strategy_drl_interval": ("strategy", "策略训练间隔(秒)", True, "策略 DRL 循环的间隔秒数"),
    "strategy_drl_n_episodes": ("strategy", "PPO 采样回合数", True, "每次参数更新前采集的回合数"),
    "strategy_drl_ppo_epochs": ("strategy", "PPO 更新轮数", True, "每批数据的梯度更新遍数"),
    "strategy_drl_min_trade_zone": ("strategy", "最小交易区", True, "仓位变化小于该值不调仓（降换手）"),
    "strategy_drl_population": ("strategy", "冠军/挑战者双种群", True, "同时维护两个模型竞争上岗"),
    "strategy_drl_replay_capacity": ("strategy", "经验回放容量", True, "跨轮存活的历史轨迹条数（0=关）"),
    "strategy_drl_replay_mix_ratio": ("strategy", "回放混合比", True, "每批中历史轨迹的占比"),
    "strategy_drl_reset_after_rejects": ("strategy", "连续拒绝重置阈值", True, "连续 N 轮被拒后从零重训（0=关）"),
    "strategy_drl_curriculum": ("strategy", "课程学习", False, "先易后难的分层采样训练"),
    "strategy_drl_curriculum_start": ("strategy", "课程起始难度", False, "课程学习的初始难度比例"),
    "strategy_drl_multi_symbol": ("strategy", "多标混样训练", False, "跨标的混样训练策略模型"),
    "strategy_drl_multi_mix_ratio": ("strategy", "多标混合比", False, "每批中其它标的样本占比"),
    "strategy_drl_short_enabled": ("strategy", "允许做空", False, "动作空间是否含做空档（需合约内核）"),
    # ---- 进化引擎（11：9 可改 + 2 内部）----
    "symbols": ("evolve", "训练标的池", True, "参与训练的交易对列表（单标=固定品种训练）"),
    "timeframe": ("evolve", "训练时间周期", True, "留空则跟随默认周期"),
    "rolling_window": ("evolve", "滚动窗口(K线)", True, "训练使用的历史 K 线根数"),
    "rollback_threshold": ("evolve", "回退阈值", True, "新模型低于最佳模型此比例时回退"),
    "min_new_bars": ("evolve", "增量触发根数", True, "新增 K 线达此根数才训练"),
    "min_train_gap_sec": ("evolve", "最小训练间隔(秒)", True, "两轮训练之间的最小间隔"),
    "reject_downshift_after": ("evolve", "连续被拒降频阈值", True, "连续 N 轮被拒后自动降频"),
    "train_on_demo": ("evolve", "演示数据兜底", True, "交易所不可达时用合成数据训练"),
    "anchor_max_fitness": ("evolve", "锚点适应度上限", True, "超过该值视为锚点异常不可比"),
    "enabled": ("evolve", "持续进化总开关", False, "关=所有后台训练循环停止"),
    "max_versions": ("evolve", "版本保留数", False, "模型仓库保留的历史版本数"),
    # ---- 风控门（3，全部可改）----
    "vol_penalty": ("risk", "波动率惩罚", True, "训练奖励中的波动惩罚系数"),
    "oos_min_bars": ("risk", "OOS 最小样本", True, "样本外安检所需最少 K 线"),
    "cross_symbol_oos": ("risk", "跨标传导 OOS", True, "用其它标的验证泛化性"),
    # ---- 高级 / 观测（34：15 可改 + 19 内部）----
    "strategy_drl_walkforward_obs": ("advanced", "walk-forward 观测", True, "同品种多折走查开关"),
    "strategy_drl_walkforward_folds": ("advanced", "walk-forward 折数", True, "走查折数"),
    "strategy_drl_walkforward_bars": ("advanced", "walk-forward 窗口", True, "每折 K 线根数"),
    "walkforward_min_trades": ("advanced", "走查最少交易数", True, "折内交易数下限（不足视为无效折）"),
    "gap01_obs": ("advanced", "GAP-01 验收观测", True, "两档成本的实盘就绪观测开关"),
    "gap01_folds": ("advanced", "GAP-01 折数", True, "验收走查折数"),
    "gap01_bars": ("advanced", "GAP-01 窗口", True, "每折 K 线根数"),
    "gap01_min_trades": ("advanced", "GAP-01 最少交易", True, "折内交易数下限"),
    "gap01_cost_multiplier": ("advanced", "GAP-01 成本倍数", True, "成本放大倍数（压力测试）"),
    "gap01_fail_reset_after": ("advanced", "GAP-01 失败重置", True, "连续失败 N 次重置（0=关）"),
    "gap01_stable_pass_required": ("advanced", "GAP-01 稳定通过数", True, "连续通过 N 次才算稳定"),
    "strategy_drl_longwindow_obs": ("advanced", "长窗回放观测", True, "30/90 天长窗回放开关"),
    "strategy_drl_longwindow_30d_bars": ("advanced", "30 天窗口", True, "30 天对应 K 线数"),
    "strategy_drl_longwindow_90d_bars": ("advanced", "90 天窗口", True, "90 天对应 K 线数"),
    "strategy_drl_longwindow_every_n": ("advanced", "长窗抽检间隔", True, "每 N 轮做一次长窗回放"),
    "strategy_drl_backbone": ("advanced", "网络骨干", False, "mlp 展平窗口 / gru 序列编码"),
    "strategy_drl_hidden": ("advanced", "隐藏层结构", False, "如 [16,16]；过大需蒸馏才能导出 Pine"),
    "strategy_drl_gru_hidden": ("advanced", "GRU 隐层维度", False, "GRU 骨干的隐层宽度"),
    "strategy_drl_seed": ("advanced", "随机种子", False, "训练随机种子（复现实验用）"),
    "strategy_drl_seeds": ("advanced", "多种子训练数", False, "单轮跑几个种子取优"),
    "strategy_drl_state_window": ("advanced", "状态窗口", False, "状态里包含的历史帧数"),
    "strategy_drl_decision_interval": ("advanced", "决策间隔", False, "每 N 根才决策一次"),
    "strategy_drl_history_bars": ("advanced", "历史数据量", False, "训练用历史 K 线上限"),
    "strategy_drl_episode_window": ("advanced", "单回合窗口", False, "单回合采样 K 线数"),
    "strategy_drl_benchmark_position": ("advanced", "基准仓位", False, "超额收益基准的仓位"),
    "strategy_drl_fitness_excess": ("advanced", "超额收益口径", False, "fitness 用相对基准超额"),
    "strategy_drl_reward_mode": ("advanced", "奖励模式", False, "奖励口径（excess 等）"),
    "strategy_drl_risk_coef": ("advanced", "风险惩罚系数", False, "奖励中的风险惩罚权重"),
    "strategy_drl_deploy_requires_benchmark": ("advanced", "部署需跑赢基准", False, "部署门：必须优于 Buy&Hold"),
    "strategy_drl_deploy_requires_longwindow": ("advanced", "部署需长窗通过", False, "部署门：长窗回放须通过"),
    "strategy_drl_deploy_min_oos_turnover": ("advanced", "部署最小换手", False, "部署门：OOS 换手下限"),
    "strategy_drl_deploy_min_positive_fraction": ("advanced", "部署正收益占比", False, "部署门：正收益折数占比下限"),
    "strategy_drl_deploy_longwindow_90d": ("advanced", "部署需 90 天窗", False, "部署门：是否要求 90 天窗通过"),
    "strategy_drl_collect_workers": ("advanced", "采集并行度", False, "采样线程数（0=自动）"),
}

# 核心参数（默认展开）完整元数据；type/范围/推荐值/依赖
_CORE: dict[str, dict[str, Any]] = {
    "symbols": {
        "type": "list", "core": True,
        "depends": "改标的池会重置轮换起点；收缩到单标需保存时带确认位（面板已自动带）",
    },
    "timeframe": {
        "type": "str", "core": True,
        "depends": "改周期会重建训练窗口与锚点（历史模型不可比）",
    },
    "rolling_window": {
        # min 1000：引擎 _check conv=max(1000, int(v)) / min_v=1000，低于此值只会被静默抬回
        "type": "int", "min": 1000, "max": 100000, "recommended": 5000, "core": True,
        "recommended_note": "★ 已实测：5000 根（15m ≈52 天）",
        "depends": "窗口越大越稳但越慢；与单轮训练预算共同决定可行性",
    },
    "rollback_threshold": {
        # max 1.0：引擎 _check max_v=1.0（超过 1.0 会被整批拒绝）
        "type": "float", "min": 0.0, "max": 1.0, "recommended": 0.95, "core": True,
        "recommended_note": "★ 默认 0.95：新模型低于最佳 95% 才回退",
    },
    "factor_miner_episodes": {
        # max 500：引擎 _check max_v=500（原先写 512 → 越界值让整批保存被丢弃）
        "type": "int", "min": 1, "max": 500, "recommended": 8, "core": True,
        "recommended_note": "★ 已实测：连续训练取小值（8 轮起步）",
        "depends": "轮数 × 单轮耗时 应 ≤ 单轮训练预算",
    },
    "factor_miner_interval": {
        "type": "int", "min": 5, "max": 3600, "recommended": 60, "core": True,
        "recommended_note": "★ 连续训练：60s",
    },
    "train_time_budget": {
        "type": "float", "min": 0.0, "max": 3600.0, "recommended": 300.0, "core": True,
        "recommended_note": "★ 已实测：128 轮策略 DRL ≈57s，300s 预算留足余量",
        "depends": "预算本身就是 CPU 上限；调小会让训练提前收尾",
    },
    "factor_miner_fitness_mode": {
        "type": "str", "choices": ["net", "ic"], "recommended": "net", "core": True,
        "recommended_note": "★ 已实测（成本对齐修复）：net=扣成本净收益，与回测收益同向",
        "depends": "改口径触发锚点不可比 → 自动重建基线",
    },
    "factor_miner_cost_per_turn": {
        "type": "float", "min": 0.0, "max": 0.02, "recommended": 0.002, "core": True,
        "recommended_note": "★ 现货 taker 0.1% × 2（保守口径）；OKX 合约 taker 0.05% × 2 = 0.001",
    },
    "strategy_drl_enabled": {
        "type": "bool", "recommended": False, "core": True,
        "recommended_note": "★ 架构决策：策略DRL 已关闭（82 轮 0 接受），保留代码可逆",
    },
    "strategy_drl_episodes": {
        # max 500：引擎 _check max_v=500（原先写 2000 → 越界值让整批保存被丢弃）
        "type": "int", "min": 1, "max": 500, "recommended": 128, "core": True,
        "recommended_note": "★ 已实测曲线：8→学不出；40→val+0.013；128~150→val+0.02",
    },
    "vol_penalty": {
        "type": "float", "min": 0.0, "max": 500.0, "recommended": 40.0, "core": True,
        "recommended_note": "★ 已实测：20→40 提升",
    },
    "oos_min_bars": {
        # min 50：引擎 _check min_v=50（原先写 30 → 30~49 会被整批拒绝）
        "type": "int", "min": 50, "max": 100000, "recommended": 250, "core": True,
        "recommended_note": "★ 默认 250：样本外证据最小样本数",
    },
}


def settings_field(short: str) -> str:
    """短名 → settings 字段名。"""
    return f"evolve_{short}"


def _infer_type(short: str) -> str:
    """从 pydantic 字段注解推断 UI 控件类型（未在 _CORE 显式声明时用）。"""
    from config.settings import Settings
    field = Settings.model_fields.get(settings_field(short))
    ann = str(getattr(field, "annotation", "str"))
    if "list" in ann:
        return "list"
    if "bool" in ann:
        return "bool"
    if "int" in ann:
        return "int"
    if "float" in ann:
        return "float"
    return "str"


PARAMS: dict[str, dict[str, Any]] = {}
for _short, (_group, _label, _editable, _desc) in _TABLE.items():
    _meta: dict[str, Any] = {
        "group": _group, "label": _label, "editable": _editable, "desc": _desc,
        "type": _infer_type(_short), "core": False,
    }
    _meta.update(_CORE.get(_short, {}))
    PARAMS[_short] = _meta


def editable_keys() -> set[str]:
    """可经 API 热改的参数短名集合（Task 2 的白名单来源）。"""
    return {k for k, m in PARAMS.items() if m["editable"]}


def registry() -> dict[str, Any]:
    """给 API/UI 的注册表：按组聚合，组内核心参数排前、其余按名排序。"""
    groups: list[dict[str, Any]] = []
    for g in GROUPS:
        items = [
            {"key": k, **{kk: vv for kk, vv in m.items() if kk != "group"}}
            for k, m in PARAMS.items() if m["group"] == g["key"]
        ]
        items.sort(key=lambda p: (not p.get("core"), p["key"]))
        groups.append({**g, "params": items})
    return {"groups": groups}
