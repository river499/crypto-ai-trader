"""AI 参数注册表：74 个参数的唯一元数据源（UI 分组/标签/说明/推荐值/依赖）。

分组按系统：factor 因子挖掘 / strategy 策略DRL / evolve 进化引擎 / risk 风控门 /
advanced 高级与观测（观测类走查，默认折叠）。

键名即 settings 字段名（一名到底：字段名 = yaml 键 = API 键 = 注册表键），与
web/api/evolve.py::_CONFIG_KEYS、EvolveEngine.config_keys() 一致。

**2026-10 软件强制（用户拍板）**：参数太杂乱，可编辑面收窄到「品种 / 周期」两把
钥匙（见 EDITABLE_KEYS）——其余 72 项一律为**软件强制内置值**：注册表条目全部保留
（作为强制默认值的文档 + scripts/validate_config.py 的派生依据 + 前端只读展示），
但 UI 不再暴露输入框、API 不再接受修改（web/api/evolve.py::_CONFIG_KEYS 由
editable_keys() 派生，POST 非白名单键直接 422）。改回可编辑 = 把键加回 EDITABLE_KEYS。

元数据字段：
  group 分组键 / label 中文标签 / editable 可否经 API 热改（**由 EDITABLE_KEYS 判定**）
  desc 一句话说明（核心参数必填）/ type int|float|bool|str|list
  min/max 数值范围 / choices 枚举允许值 / recommended 推荐值 / recommended_note 推荐依据
  core 是否默认展开 / depends 依赖提示（改它会影响什么）

min/max/choices 有三处消费者，改前必须一起看：
  1) UI 输入框提示（web/static/index.html 的 :min="p.min" :max="p.max"）；
  2) 配置门禁 scripts/validate_config.py::build_evolve_schema()——它把注册表的
     min/max/choices 翻成校验规则（choices → enum），注册表是配置边界的唯一真源；
  3) 真正的运行期校验权威是 drl/evolve_engine.py::EvolveEngine.apply_config 里的
     _check(...) 边界：注册表只允许比引擎更窄（registry.min >= engine.min、
     registry.max <= engine.max），越界会让 apply_config 事务性整体拒绝、同批其它编辑
     一起丢失。该不变式由 tests/test_ai_params_registry.py 锁定，改数值必须同步。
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

# 2026-10 软件强制（用户拍板）：**可编辑面收窄的唯一真源**。
# 只有「品种 / 周期」两把钥匙留给用户；其余 72 项是软件强制内置值（注册表条目
# 全部保留，但 UI 不再暴露、API 不再接受修改）。
# 下方 _TABLE 第 3 列保留参数**注册时的历史标记**（文档/沿革用），**不再参与判定**
# ——若两者冲突，一律以本集合为准（editable_keys()/PARAMS[...]["editable"]/
# registry() 三者都从这里派生，API 白名单也由 editable_keys() 派生）。
EDITABLE_KEYS: frozenset[str] = frozenset({
    "engine_symbols",    # 训练标的池（品种）
    "engine_timeframe",  # 训练时间周期
})

# short: (组, 中文标签, 可热改(历史标记, 见 EDITABLE_KEYS), 一句话说明)
_TABLE: dict[str, tuple[str, str, bool, str]] = {
    # ---- 因子挖掘（10：6 可改 + 4 内部）----
    "factor_episodes": ("factor", "每轮训练轮数", True, "每轮进化的训练回合数，越大越稳越慢"),
    # 2026-10 长历史轨 + 低峰执行 + 近期子窗加权（默认全部关闭 = 旧行为）
    "factor_long_history_startup_delay_sec": ("factor", "长历史启动延迟(秒)", True,
                                              "启动后 N 秒内不启动长历史轮（低峰执行）"),
    "factor_long_history_quiet_hours": ("factor", "静默时段(UTC小时)", True,
                                        "如 13,14：命中整点不启动且不消耗节流计时"),
    "factor_recency_half_life_bars": ("factor", "近期加权半衰期(根)", True,
                                      "0=关闭；>0 给近期样本更高权重抗 regime 漂移"),
    "factor_interval": ("factor", "训练间隔(秒)", True, "因子挖掘循环的间隔秒数"),
    "factor_train_time_budget": ("factor", "单轮训练预算(秒)", True, "单轮训练 CPU 时间上限，超时提前收尾"),
    "factor_fitness_mode": ("factor", "适应度口径", True, "net=扣成本净收益 / ic=抽象 IC 评分"),
    "factor_cost_per_turn": ("factor", "换手成本(单边)", True, "方向翻转的双边费率，用于净收益口径"),
    "factor_net_fitness_scale": ("factor", "净收益缩放", True, "net 口径的 fitness 缩放系数"),
    "factor_reset_after_rejects": ("factor", "连续被拒重置阈值", False, "连续 N 轮被拒后从零重训（0=关）"),
    "factor_summary_bars": ("factor", "因子摘要窗口", False, "因子摘要统计窗口 K 线数（0=关）"),
    # 长历史轨（2026-10 由并行会话补为真实字段；此处补注册表以消除"字段存在但未注册"的红灯）
    # 二者均为软件强制（editable=False）：长历史窗口/重训间隔属调度口径，不由用户热改。
    "factor_history_bars": ("factor", "长历史挖掘窗口", False,
                            "长历史轨训练窗口 K 线数（如 1h×10年≈87600；0=只用滚动窗）"),
    "factor_long_history_min_interval_sec": ("factor", "长历史轨最小重训间隔(秒)", False,
                                             "长历史轨两次训练的最小间隔秒（如 86400=每日；0=关）"),
    # ---- 策略DRL（15：10 可改 + 5 内部）----
    "strategy_enabled": ("strategy", "策略DRL总开关", True, "关闭后不训练、不观测、不入门链（建议保持关）"),
    "strategy_episodes": ("strategy", "每轮策略训练轮数", True, "每轮策略 DRL 的回合数"),
    "strategy_interval": ("strategy", "策略训练间隔(秒)", True, "策略 DRL 循环的间隔秒数"),
    "strategy_n_episodes": ("strategy", "PPO 采样回合数", True, "每次参数更新前采集的回合数"),
    "strategy_ppo_epochs": ("strategy", "PPO 更新轮数", True, "每批数据的梯度更新遍数"),
    "strategy_min_trade_zone": ("strategy", "最小交易区", True, "仓位变化小于该值不调仓（降换手）"),
    "strategy_population": ("strategy", "冠军/挑战者双种群", True, "同时维护两个模型竞争上岗"),
    "strategy_replay_capacity": ("strategy", "经验回放容量", True, "跨轮存活的历史轨迹条数（0=关）"),
    "strategy_replay_mix_ratio": ("strategy", "回放混合比", True, "每批中历史轨迹的占比"),
    "strategy_reset_after_rejects": ("strategy", "连续拒绝重置阈值", True, "连续 N 轮被拒后从零重训（0=关）"),
    "strategy_curriculum": ("strategy", "课程学习", False, "先易后难的分层采样训练"),
    "strategy_curriculum_start": ("strategy", "课程起始难度", False, "课程学习的初始难度比例"),
    "strategy_multi_symbol": ("strategy", "多标混样训练", False, "跨标的混样训练策略模型"),
    "strategy_multi_mix_ratio": ("strategy", "多标混合比", False, "每批中其它标的样本占比"),
    "strategy_short_enabled": ("strategy", "允许做空", False, "动作空间是否含做空档（需合约内核）"),
    # ---- 进化引擎（14：12 可改 + 2 内部）----
    "engine_symbols": ("evolve", "训练标的池", True, "参与训练的交易对列表（单标=固定品种训练）"),
    "engine_timeframe": ("evolve", "训练时间周期", True, "留空则跟随默认周期"),
    "engine_rolling_window": ("evolve", "滚动窗口(K线)", True, "训练使用的历史 K 线根数"),
    "engine_rollback_threshold": ("evolve", "回退阈值", True, "新模型低于最佳模型此比例时回退"),
    "engine_stall_rounds": ("evolve", "停滞判定轮数", True, "连续未接受达此轮数判定停滞（真锁死预警）"),
    "engine_rounds_keep": ("evolve", "轮次保留数", True, "每条谱系保留的最近轮次数（防表无界增长）"),
    "engine_stop_training_grace": ("evolve", "停止宽限(秒)", True, "停止/禁用时等待训练收尾的宽限秒数"),
    "engine_min_new_bars": ("evolve", "增量触发根数", True, "新增 K 线达此根数才训练"),
    "engine_min_train_gap_sec": ("evolve", "最小训练间隔(秒)", True, "两轮训练之间的最小间隔"),
    "engine_reject_downshift_after": ("evolve", "连续被拒降频阈值", True, "连续 N 轮被拒后自动降频"),
    "engine_train_on_demo": ("evolve", "演示数据兜底", True, "交易所不可达时用合成数据训练"),
    "engine_anchor_max_fitness": ("evolve", "锚点适应度上限", True, "超过该值视为锚点异常不可比"),
    "engine_enabled": ("evolve", "持续进化总开关", False, "关=所有后台训练循环停止"),
    "engine_max_versions": ("evolve", "版本保留数", False, "模型仓库保留的历史版本数"),
    # ---- 风控门（3，全部可改）----
    "risk_vol_penalty": ("risk", "波动率惩罚", True, "训练奖励中的波动惩罚系数"),
    "risk_oos_min_bars": ("risk", "OOS 最小样本", True, "样本外安检所需最少 K 线"),
    "risk_cross_symbol_oos": ("risk", "跨标传导 OOS", True, "用其它标的验证泛化性"),
    # ---- 高级 / 观测（34：15 可改 + 19 内部）----
    "obs_walkforward_enabled": ("advanced", "walk-forward 观测", True, "同品种多折走查开关"),
    "obs_walkforward_folds": ("advanced", "walk-forward 折数", True, "走查折数"),
    "obs_walkforward_bars": ("advanced", "walk-forward 窗口", True, "每折 K 线根数"),
    "obs_walkforward_min_trades": ("advanced", "走查最少交易数", True, "折内交易数下限（不足视为无效折）"),
    "obs_gap01_enabled": ("advanced", "GAP-01 验收观测", True, "两档成本的实盘就绪观测开关"),
    "obs_gap01_folds": ("advanced", "GAP-01 折数", True, "验收走查折数"),
    "obs_gap01_bars": ("advanced", "GAP-01 窗口", True, "每折 K 线根数"),
    "obs_gap01_min_trades": ("advanced", "GAP-01 最少交易", True, "折内交易数下限"),
    "obs_gap01_cost_multiplier": ("advanced", "GAP-01 成本倍数", True, "成本放大倍数（压力测试）"),
    "obs_gap01_fail_reset_after": ("advanced", "GAP-01 失败重置", True, "连续失败 N 次重置（0=关）"),
    "obs_gap01_stable_pass_required": ("advanced", "GAP-01 稳定通过数", True, "连续通过 N 次才算稳定"),
    "obs_longwindow_enabled": ("advanced", "长窗回放观测", True, "30/90 天长窗回放开关"),
    "obs_longwindow_30d_bars": ("advanced", "30 天窗口", True, "30 天对应 K 线数"),
    "obs_longwindow_90d_bars": ("advanced", "90 天窗口", True, "90 天对应 K 线数"),
    "obs_longwindow_every_n": ("advanced", "长窗抽检间隔", True, "每 N 轮做一次长窗回放"),
    "strategy_backbone": ("advanced", "网络骨干", False, "mlp 展平窗口 / gru 序列编码"),
    "strategy_hidden": ("advanced", "隐藏层结构", False, "如 [16,16]；过大需蒸馏才能导出 Pine"),
    "strategy_gru_hidden": ("advanced", "GRU 隐层维度", False, "GRU 骨干的隐层宽度"),
    "strategy_seed": ("advanced", "随机种子", False, "训练随机种子（复现实验用）"),
    "strategy_seeds": ("advanced", "多种子训练数", False, "单轮跑几个种子取优"),
    "strategy_state_window": ("advanced", "状态窗口", False, "状态里包含的历史帧数"),
    "strategy_decision_interval": ("advanced", "决策间隔", False, "每 N 根才决策一次"),
    "strategy_history_bars": ("advanced", "历史数据量", False, "训练用历史 K 线上限"),
    "strategy_episode_window": ("advanced", "单回合窗口", False, "单回合采样 K 线数"),
    "strategy_benchmark_position": ("advanced", "基准仓位", False, "超额收益基准的仓位"),
    "strategy_fitness_excess": ("advanced", "超额收益口径", False, "fitness 用相对基准超额"),
    "strategy_reward_mode": ("advanced", "奖励模式", False, "奖励口径（excess 等）"),
    "strategy_risk_coef": ("advanced", "风险惩罚系数", False, "奖励中的风险惩罚权重"),
    "strategy_deploy_requires_benchmark": ("advanced", "部署需跑赢基准", False, "部署门：必须优于 Buy&Hold"),
    "strategy_deploy_requires_longwindow": ("advanced", "部署需长窗通过", False, "部署门：长窗回放须通过"),
    "strategy_deploy_min_oos_turnover": ("advanced", "部署最小换手", False, "部署门：OOS 换手下限"),
    "strategy_deploy_min_positive_fraction": ("advanced", "部署正收益占比", False, "部署门：正收益折数占比下限"),
    "strategy_deploy_longwindow_90d": ("advanced", "部署需 90 天窗", False, "部署门：是否要求 90 天窗通过"),
    "strategy_collect_workers": ("advanced", "采集并行度", False, "采样线程数（0=自动）"),
}

# 核心参数（默认展开）完整元数据；type/范围/推荐值/依赖
_CORE: dict[str, dict[str, Any]] = {
    "engine_symbols": {
        "type": "list", "core": True,
        "depends": "改标的池会重置轮换起点；收缩到单标需保存时带确认位（面板已自动带）",
    },
    "engine_timeframe": {
        "type": "str", "core": True,
        # Task 4b 并入：允许值 = 引擎唯一白名单 backtest/data_loader.py::_BINANCE_TF
        # （evolve_engine.py 就用它拦截）+ 空串（settings 默认值，语义="跟随
        # default_timeframe"，面板"跟随默认"选项即它）。旧手写 enum 只有 6 个周期且不含
        # 空串——照搬会把默认值和面板可选的 30m 判成非法（见 task-4b-report 第 7 条）。
        # data_loader 白名单若变，此处同步（test_validate_config.py 有一致性断言）。
        "choices": ["", "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h",
                    "6h", "8h", "12h", "1d", "3d", "1w", "1M"],
        "depends": "改周期会重建训练窗口与锚点（历史模型不可比）",
    },
    "engine_rolling_window": {
        # min 1000：引擎 _check conv=max(1000, int(v)) / min_v=1000，低于此值只会被静默抬回
        "type": "int", "min": 1000, "max": 100000, "recommended": 5000, "core": True,
        "recommended_note": "★ 已实测：5000 根（15m ≈52 天）",
        "depends": "窗口越大越稳但越慢；与单轮训练预算共同决定可行性",
    },
    "engine_rollback_threshold": {
        # max 1.0：引擎 _check max_v=1.0（超过 1.0 会被整批拒绝）
        "type": "float", "min": 0.0, "max": 1.0, "recommended": 0.95, "core": True,
        "recommended_note": "★ 默认 0.95：新模型低于最佳 95% 才回退",
    },
    "factor_episodes": {
        # max 500：引擎 _check max_v=500（原先写 512 → 越界值让整批保存被丢弃）
        "type": "int", "min": 1, "max": 500, "recommended": 8, "core": True,
        "recommended_note": "★ 已实测：连续训练取小值（8 轮起步）",
        "depends": "轮数 × 单轮耗时 应 ≤ 单轮训练预算",
    },
    "factor_interval": {
        # min 1：引擎 _check min_v=1（原先写 5 → 4~1 会被校验器拒掉但引擎接受，已放宽对齐）
        "type": "int", "min": 1, "max": 3600, "recommended": 60, "core": True,
        "recommended_note": "★ 连续训练：60s",
    },
    "factor_train_time_budget": {
        # max 86400.0：引擎 _check max_v=86400.0（原先写 3600 → 3601~86400 被误拒，已放宽对齐）
        "type": "float", "min": 0.0, "max": 86400.0, "recommended": 300.0, "core": True,
        "recommended_note": "★ 已实测：128 轮策略 DRL ≈57s，300s 预算留足余量",
        "depends": "预算本身就是 CPU 上限；调小会让训练提前收尾",
    },
    "factor_fitness_mode": {
        "type": "str", "choices": ["net", "ic"], "recommended": "net", "core": True,
        "recommended_note": "★ 已实测（成本对齐修复）：net=扣成本净收益，与回测收益同向",
        "depends": "改口径触发锚点不可比 → 自动重建基线",
    },
    "factor_cost_per_turn": {
        # max 0.1：引擎 _check max_v=0.1（原先写 0.02 → 0.02~0.1 被误拒，已放宽对齐）
        "type": "float", "min": 0.0, "max": 0.1, "recommended": 0.002, "core": True,
        "recommended_note": "★ 现货 taker 0.1% × 2（保守口径）；OKX 合约 taker 0.05% × 2 = 0.001",
    },
    "strategy_enabled": {
        "type": "bool", "recommended": False, "core": True,
        "recommended_note": "★ 架构决策：策略DRL 已关闭（82 轮 0 接受），保留代码可逆",
    },
    "strategy_episodes": {
        # max 500：引擎 _check max_v=500（原先写 2000 → 越界值让整批保存被丢弃）
        "type": "int", "min": 1, "max": 500, "recommended": 128, "core": True,
        "recommended_note": "★ 已实测曲线：8→学不出；40→val+0.013；128~150→val+0.02",
    },
    "risk_vol_penalty": {
        # max 1000.0：引擎 _check max_v=1000.0（原先写 500 → 500~1000 被误拒，已放宽对齐）
        "type": "float", "min": 0.0, "max": 1000.0, "recommended": 40.0, "core": True,
        "recommended_note": "★ 已实测：20→40 提升",
    },
    "risk_oos_min_bars": {
        # min 50：引擎 _check min_v=50（原先写 30 → 30~49 会被整批拒绝）
        "type": "int", "min": 50, "max": 100000, "recommended": 250, "core": True,
        "recommended_note": "★ 默认 250：样本外证据最小样本数",
    },
}


# 非核心参数的边界与枚举（Task 4b）。
#
# 来历：`scripts/validate_config.py` 的 evolve 段在 ac50bd3 之前是**手写**的 55 项，
# 其中 41 项带校验规则（38 个 min / 13 个 max / 2 个 allowed / 1 个 enum）。Task 4 把
# 该段改为从注册表派生——但注册表当时只有 9 个参数声明了 min/max，等于校验强度被
# 静默削掉（spec §架构 的原意是"把 min/max 并入注册表，注册表成为边界的唯一真源"）。
# 本 dict 就是那次并入的结果：37 组约束（41 项减去 4 项边界注册表早已声明的
# engine_rolling_window / factor_episodes / factor_interval / strategy_episodes，
# 那 4 项保留在 _CORE 里）——其中 36 组在此（34 组数值 + strategy_backbone /
# strategy_reward_mode 两组枚举），第 37 组（engine_timeframe 的 choices）随其核心
# 元数据放在 _CORE。
#
# 2026-10 遗留清理（阶段二遗留缺陷项 2）：引擎 `_check` 声明了 min_v/max_v 的参数，
# 注册表必须声明**相同**边界——此前 5 组更严（会被校验器误拒、引擎却接受）已放宽到
# 引擎值，5 个引擎有边界而注册表未声明的参数已补齐，另有 3 个原"死设置"字段
# （engine_stall_rounds / engine_rounds_keep / engine_stop_training_grace）补字段后
# 随 apply_config 新增的 _check 一并声明了最小边界。本 dict 现有 44 组
# （42 组数值 + 2 组枚举）。
#
# 取值原则（改任一条前先读）：
#   1) 不得超出引擎 _check 的 min_v/max_v（注册表只允许更窄；本次已全部对齐到引擎值）；
#   2) 旧手写规则**比引擎宽**时以引擎为准——共 6 条，逐条见
#      .superpowers/sdd/2026-10-10-param-rename/task-4b-report.md；
#   3) 旧手写规则比引擎窄时取更严的一条（安全方向）；
#   4) 枚举统一写 choices（与 factor_fitness_mode 同惯例）；旧 schema 用的 `allowed`
#      规则键在校验器里**从未被解释过**（_check_value 只认 min/max/enum/pattern），
#      属死规则——并入后经 build_evolve_schema 翻成 enum，首次真正生效。
#   5) 键不得与 _CORE 重复（重复会静默覆盖 _CORE，由 test_validate_config.py 锁定）。
_LIMITS: dict[str, dict[str, Any]] = {
    # ---- 因子（1）----
    # 引擎 _check 1.0..100000.0（原未声明 → 补齐引擎值）
    "factor_net_fitness_scale": {"min": 1.0, "max": 100000.0},
    # ---- strategy（23）----
    "strategy_interval": {"min": 1},                        # 引擎 min_v=1（无上限）
    "strategy_n_episodes": {"min": 1, "max": 256},          # 引擎 1..256
    "strategy_ppo_epochs": {"min": 1, "max": 64},           # 引擎 1..64
    "strategy_collect_workers": {"min": 0, "max": 64},      # 引擎 0..64
    "strategy_curriculum_start": {"min": 0.0, "max": 1.0},  # 引擎 0.0..1.0
    # 旧手写 max=1.0 > 引擎 max_v=0.5 → 冲突，以引擎为准
    "strategy_min_trade_zone": {"min": 0.0, "max": 0.5},
    "strategy_replay_capacity": {"min": 0, "max": 100000},  # 引擎 0..100000
    "strategy_replay_mix_ratio": {"min": 0.0, "max": 1.0},  # 引擎 0.0..1.0
    # 引擎 0..100000（min=1 比引擎更严 → 0=关闭会被误拒，已放宽对齐引擎）
    "strategy_reset_after_rejects": {"min": 0, "max": 100000},
    # drl/agent.py:312 只认这两个（其余回落 mlp）
    "strategy_backbone": {"choices": ["mlp", "gru"]},
    # drl/env.py:141 只认这两个（其余回落 absolute）
    "strategy_reward_mode": {"choices": ["absolute", "excess"]},
    "strategy_benchmark_position": {"min": 0.0, "max": 1.0},   # 引擎无 _check（配置面）
    "strategy_risk_coef": {"min": 0.0, "max": 1000.0},
    "strategy_decision_interval": {"min": 1, "max": 1440},
    "strategy_history_bars": {"min": 0},
    "strategy_episode_window": {"min": 0},
    "strategy_deploy_min_oos_turnover": {"min": 0.0},
    "strategy_deploy_min_positive_fraction": {"min": 0.0, "max": 1.0},
    "strategy_seed": {"min": 0},
    "strategy_seeds": {"min": 1, "max": 8},
    "strategy_gru_hidden": {"min": 4, "max": 256},
    "strategy_state_window": {"min": 1, "max": 16},
    "strategy_multi_mix_ratio": {"min": 0.0, "max": 1.0},
    # ---- 进化引擎（8）----
    "engine_max_versions": {"min": 1},
    # 引擎 _check min_v=2（停滞判定必须 ≥2 轮；低于只在引擎侧被 max(2,…) 抬升）
    "engine_stall_rounds": {"min": 2},
    # 引擎 _check min_v=100（保留轮数下限；低于只在引擎侧被 max(100,…) 抬升）
    "engine_rounds_keep": {"min": 100},
    # 引擎 _check min_v=0.0
    "engine_stop_training_grace": {"min": 0.0},
    # 以下 4 组引擎 _check 曾声明边界但注册表未声明 → 补齐引擎值
    "engine_min_new_bars": {"min": 0, "max": 100000},
    "engine_min_train_gap_sec": {"min": 0, "max": 604800},
    "engine_reject_downshift_after": {"min": 0, "max": 100000},
    "engine_anchor_max_fitness": {"min": 0.0, "max": 1e9},
    # engine_timeframe 的 choices 随其核心元数据放在 _CORE（核心参数元数据不拆两处）
    # ---- 观测（12）----
    "obs_walkforward_folds": {"min": 1, "max": 10},         # 引擎 1..10
    # 旧手写 min=100 < 引擎 min_v=2000 → 冲突，以引擎为准
    "obs_walkforward_bars": {"min": 2000, "max": 100000},
    # 引擎 0..1000（min=1 比引擎更严 → 0=无下限会被误拒，已放宽对齐引擎）
    "obs_walkforward_min_trades": {"min": 0, "max": 1000},
    "obs_gap01_folds": {"min": 1, "max": 10},               # 引擎 1..10
    # 旧手写 min=100 < 引擎 min_v=2000 → 冲突，以引擎为准
    "obs_gap01_bars": {"min": 2000, "max": 100000},
    # 引擎 0..1000（min=1 比引擎更严 → 0=无下限会被误拒，已放宽对齐引擎）
    "obs_gap01_min_trades": {"min": 0, "max": 1000},
    "obs_gap01_cost_multiplier": {"min": 1.0, "max": 10.0},  # 引擎 1.0..10.0
    # 引擎 0..100000（min=1 比引擎更严 → 0=关闭会被误拒，已放宽对齐引擎）
    "obs_gap01_fail_reset_after": {"min": 0, "max": 100000},
    # 引擎 0..100000（min=1 比引擎更严 → 0=关闭会被误拒，已放宽对齐引擎）
    "obs_gap01_stable_pass_required": {"min": 0, "max": 100000},
    # 旧手写 min=100 < 引擎 min_v=1000 → 冲突，以引擎为准
    "obs_longwindow_30d_bars": {"min": 1000, "max": 200000},
    "obs_longwindow_90d_bars": {"min": 1000, "max": 400000},
    "obs_longwindow_every_n": {"min": 1, "max": 100000},    # 引擎 1..100000
}


def _infer_type(short: str) -> str:
    """从 pydantic 字段注解推断 UI 控件类型（键名即字段名）。"""
    from config.settings import Settings
    field = Settings.model_fields.get(short)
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
for _short, (_group, _label, _registered_editable, _desc) in _TABLE.items():
    _meta: dict[str, Any] = {
        "group": _group, "label": _label,
        # 2026-10 软件强制：editable 以 EDITABLE_KEYS 为唯一真源（上面 _TABLE 第 3 列
        # 只是历史标记）——否则 registry() 仍会把这些软件强制值标成可编辑，
        # 前端渲染出输入框、用户改完保存才吃 422。
        "editable": _short in EDITABLE_KEYS,
        "desc": _desc, "type": _infer_type(_short), "core": False,
    }
    _meta.update(_CORE.get(_short, {}))
    _meta.update(_LIMITS.get(_short, {}))
    PARAMS[_short] = _meta


def editable_keys() -> set[str]:
    """可经 API 热改的参数名集合（= settings 字段名，Task 2 的白名单来源）。

    2026-10 软件强制：口径已收窄为 EDITABLE_KEYS（品种 / 周期 2 项）。本函数与
    registry() 都读 PARAMS[...]["editable"]，而该标记由 EDITABLE_KEYS 判定——
    三处口径同源，不会出现"注册表说可改、白名单说不行"的分裂。
    """
    return {k for k, m in PARAMS.items() if m["editable"]}


def registry() -> dict[str, Any]:
    """给 API/UI 的注册表：按组聚合，组内核心参数排前、其余按名排序。

    每组条目**全量返回**（软件强制后共 74 项，作为强制默认值的文档与只读展示），
    其中 editable 仅对 EDITABLE_KEYS（品种/周期）为 True —— 前端据此把其余项渲染成
    只读（index.html: `v-if="p.editable"` 才出输入框），与 API 白名单严格一致。
    """
    groups: list[dict[str, Any]] = []
    for g in GROUPS:
        items = [
            {"key": k, **{kk: vv for kk, vv in m.items() if kk != "group"}}
            for k, m in PARAMS.items() if m["group"] == g["key"]
        ]
        items.sort(key=lambda p: (not p.get("core"), p["key"]))
        groups.append({**g, "params": items})
    return {"groups": groups}
