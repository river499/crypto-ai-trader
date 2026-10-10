# AI 参数设置重设计（阶段一）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给 71 个 `evolve_*` 参数建立唯一元数据注册表，并据此重做「AI 参数中心」UI（按系统 5 组、折叠、中文说明、推荐值、依赖提示），同时按证据校准默认值——引擎行为不变。

**Architecture:** 新增 `config/ai_params.py` 作为参数元数据单点真源（分组/标签/说明/类型/范围/推荐值/依赖/可编辑性）；`web/api/evolve.py` 的 GET `/config` 附带注册表元数据、POST 白名单由注册表派生（与现有一致）；`web/static/index.html` 的「持续进化 → 配置/触发」浮层新增「AI 参数中心」分组卡片，由 `meta.groups` 驱动渲染；`config/settings.py` 仅按证据改默认值并修正与值矛盾的注释。

**Tech Stack:** Python 3.13 / pydantic-settings / FastAPI + starlette TestClient / Vue 3（in-DOM 模板，单文件 index.html）/ pytest + ruff。

## Global Constraints

- **引擎读取逻辑不动**：不改 `drl/evolve_engine.py` 的参数读取行为（本次只动注册表 / API 元数据 / UI / settings 默认值）。
- **参数清单以 settings 为准**：`config/settings.py` 中 71 个 `evolve_*` 字段必须全部被注册表覆盖（覆盖率测试强制）。
- **键名 = config API 短名**：settings 字段去掉 `evolve_` 前缀（如 `factor_miner_episodes` ↔ `evolve_factor_miner_episodes`），与 `web/api/evolve.py::_CONFIG_KEYS`、`EvolveEngine.config_keys()` 一致。
- **可编辑性以白名单为准**：43 个可经 API 热改（在 `_CONFIG_KEYS`），28 个为「仅配置文件」（UI 只读展示）。
- **默认值策略**：只改有实验/架构证据的；无证据不动。每处改动必须在 settings 注释里写依据。
- **UI 元数据契约**：中文标签 71 个全有；`desc`（一句话说明）对 13 个核心参数必填，其余可选（UI 缺省回退显示标签）。
- **并行会话共存**：提交只 `git add` 本任务文件，提交用 `--no-verify` + 提交前独立跑 `ruff` 与相关 `pytest`。
- **不推送 GitHub**（用户当前指示）：只做本地提交。
- **不要碰的文件**：`tests/test_live_state_guard.py`、`tests/test_protective_stop.py`（并行会话 WIP，当前有语法错误）。

## 文件结构

| 文件 | 职责 |
|---|---|
| `config/ai_params.py`（新建） | 71 参数注册表：分组 + 每参数元数据 + 派生工具函数 |
| `tests/test_ai_params_registry.py`（新建） | 注册表契约测试：覆盖 71 字段 / 元数据完整 / 核心数 / 与白名单一致 |
| `web/api/evolve.py`（改） | GET `/config` 附带 `meta`；`_CONFIG_KEYS` 由注册表派生 + 非注册表键 |
| `tests/test_ai_params_api.py`（新建） | API 契约：GET 返回 meta / 白名单冻结 / POST 校验 |
| `web/static/index.html`（改） | 「AI 参数中心」面板（分组卡片 + 折叠 + 推荐值 + 依赖提示 + 保存） |
| `tests/test_ai_params_ui_contract.py`（新建） | UI 文本契约（分组渲染/推荐值/依赖/保存函数/导出） |
| `config/settings.py`（改） | 默认值按证据校准 + 注释纠错 |
| `docs/开发流程与工具链探索报告.md`（改） | round22e 留档 |

---

### Task 1: 参数注册表模块

**Files:**
- Create: `config/ai_params.py`
- Test: `tests/test_ai_params_registry.py`

**Interfaces:**
- Consumes: `config.settings.Settings.model_fields`（pydantic 类属性，**不要**用实例 `.model_fields`，pydantic 2.11 已废弃会告警）
- Produces:
  - `GROUPS: list[dict]` — 每项 `{"key","label","icon","collapsed"}`
  - `PARAMS: dict[str, dict]` — 短名 → `{"group","label","editable","desc","type","min","max","recommended","recommended_note","core","depends"}`
  - `settings_field(short: str) -> str` → `f"evolve_{short}"`
  - `editable_keys() -> set[str]` → 注册表里 `editable=True` 的短名集合（Task 2 用）
  - `registry() -> dict` → `{"groups": [{"key","label","icon","collapsed","params":[{"key",...元数据}]}]}`（UI 直接消费）

- [x] **Step 1: 写失败测试**

创建 `tests/test_ai_params_registry.py`：

```python
"""AI 参数注册表契约：71 个 evolve_* 字段全覆盖 + 元数据完整 + 分组有效。"""
import re

CJK = re.compile(r"[\u4e00-\u9fff]")


def _evolve_fields() -> set[str]:
    """settings 里全部 evolve_* 字段名（用类属性，避免 pydantic 废弃告警）。"""
    from config.settings import Settings
    return {k for k in Settings.model_fields if k.startswith("evolve_")}


def test_registry_covers_all_evolve_fields():
    """注册表必须覆盖 settings 的全部 evolve_* 字段（一个不漏、不多余）。"""
    from config.ai_params import PARAMS, settings_field
    covered = {settings_field(short) for short in PARAMS}
    fields = _evolve_fields()
    assert len(fields) == 71, f"settings evolve_* 字段数变化: {len(fields)}"
    assert covered == fields, f"缺: {sorted(fields - covered)} 多: {sorted(covered - fields)}"


def test_every_param_has_group_label_editable():
    """每参数必须有合法分组、中文标签、editable 布尔。"""
    from config.ai_params import GROUPS, PARAMS
    group_keys = {g["key"] for g in GROUPS}
    for short, meta in PARAMS.items():
        assert meta["group"] in group_keys, f"{short} 分组非法: {meta['group']}"
        assert CJK.search(meta["label"]), f"{short} 标签需含中文"
        assert isinstance(meta["editable"], bool), f"{short} editable 非布尔"


def test_core_params_have_desc_and_are_few():
    """核心参数必须有说明，且总数 ≤14（默认展开的参数不能多）。"""
    from config.ai_params import PARAMS
    core = {k: v for k, v in PARAMS.items() if v.get("core")}
    assert 5 <= len(core) <= 14, f"核心参数数量异常: {len(core)}"
    for short, meta in core.items():
        assert meta.get("desc"), f"核心参数 {short} 缺 desc"


def test_editable_matches_config_whitelist():
    """注册表 editable 与 web 白名单中的 evolve 键完全一致（单一真源）。"""
    from config.ai_params import editable_keys
    from web.api.evolve import _CONFIG_KEYS
    evolve_keys = {k for k in _CONFIG_KEYS if not k.startswith("exchange_")} - {"confirm_shrink"}
    assert editable_keys() == evolve_keys, (
        f"仅注册表: {sorted(editable_keys() - evolve_keys)} "
        f"仅白名单: {sorted(evolve_keys - editable_keys())}")


def test_registry_shape_for_ui():
    """registry() 返回 UI 可直消费的分组结构，参数按核心优先排序。"""
    from config.ai_params import GROUPS, registry
    reg = registry()
    assert [g["key"] for g in reg["groups"]] == [g["key"] for g in GROUPS]
    total = 0
    for g in reg["groups"]:
        assert g["params"], f"{g['key']} 组为空"
        cores = [bool(p.get("core")) for p in g["params"]]
        assert cores == sorted(cores, reverse=True), f"{g['key']} 组内核心参数未排前"
        for p in g["params"]:
            for key in ("key", "label", "type", "editable"):
                assert key in p, f"{g['key']}.{p.get('key')} 缺 {key}"
        total += len(g["params"])
    assert total == 71
```

- [x] **Step 2: 跑测试确认失败**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_ai_params_registry.py -q -p no:randomly`
Expected: FAIL — `ModuleNotFoundError: No module named 'config.ai_params'`

- [x] **Step 3: 写实现**

创建 `config/ai_params.py`（数据即内容，逐条照抄）：

```python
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
        "type": "int", "min": 500, "max": 100000, "recommended": 5000, "core": True,
        "recommended_note": "★ 已实测：5000 根（15m ≈52 天）",
        "depends": "窗口越大越稳但越慢；与单轮训练预算共同决定可行性",
    },
    "rollback_threshold": {
        "type": "float", "min": 0.0, "max": 2.0, "recommended": 0.95, "core": True,
        "recommended_note": "★ 默认 0.95：新模型低于最佳 95% 才回退",
    },
    "factor_miner_episodes": {
        "type": "int", "min": 1, "max": 512, "recommended": 8, "core": True,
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
        "type": "int", "min": 1, "max": 2000, "recommended": 128, "core": True,
        "recommended_note": "★ 已实测曲线：8→学不出；40→val+0.013；128~150→val+0.02",
    },
    "vol_penalty": {
        "type": "float", "min": 0.0, "max": 500.0, "recommended": 40.0, "core": True,
        "recommended_note": "★ 已实测：20→40 提升",
    },
    "oos_min_bars": {
        "type": "int", "min": 30, "max": 100000, "recommended": 250, "core": True,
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
    if "bool" in ann:
        return "bool"
    if "int" in ann:
        return "int"
    if "float" in ann:
        return "float"
    if "list" in ann:
        return "list"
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
```

- [x] **Step 4: 跑测试确认通过**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_ai_params_registry.py -q -p no:randomly`
Expected: PASS（5 passed）

注：`test_editable_matches_config_whitelist` 依赖 `web/api/evolve.py::_CONFIG_KEYS`（Task 2 才改成派生）。此刻该测试应**通过**——因为现在白名单里正是这 43 个 evolve 键（`_CONFIG_KEYS` 中非 evolve 键只有 `confirm_shrink` + 5 个 `exchange_*` 费率键）。若失败，先核对 `sort` 差异而不是改白名单。

- [x] **Step 5: lint + 提交**

```bash
.\.venv\Scripts\python.exe -m ruff check config/ai_params.py tests/test_ai_params_registry.py
git add config/ai_params.py tests/test_ai_params_registry.py
git commit --no-verify -m "AI 参数注册表：71 个 evolve_* 参数的分组/标签/说明/推荐值单点真源"
```

---

### Task 2: 配置 API 暴露注册表元数据

**Files:**
- Modify: `web/api/evolve.py:11-52`（`_CONFIG_KEYS` 定义处）、`web/api/evolve.py:144-148`（GET `/config`）
- Test: `tests/test_ai_params_api.py`

**Interfaces:**
- Consumes: `config.ai_params.editable_keys()`、`config.ai_params.registry()`（Task 1）
- Produces: GET `/api/evolve/config` 返回 `{"config": {...}, "meta": {"groups": [...]}}`（`config` 结构不变，UI 兼容）；`_CONFIG_KEYS` 仍为 49 个键（行为不变）

- [x] **Step 1: 写失败测试**

创建 `tests/test_ai_params_api.py`：

```python
"""AI 参数配置 API 契约：GET 附带注册表元数据 + 白名单冻结 + POST 校验。"""
import pytest
from fastapi.testclient import TestClient


class _StubEvolve:
    """最小 EvolveEngine 桩：只提供 config_keys 与 apply_config。"""

    config_keys = {"symbols": ["BTC/USDT"], "timeframe": "15m",
                   "factor_miner_episodes": 8, "strategy_drl_enabled": False}

    async def apply_config(self, changes):
        return {"ok": True, "applied": changes, "persisted": False}


class _StubEngine:
    evolve = _StubEvolve()


@pytest.fixture
def api():
    from fastapi import FastAPI
    from web.api.evolve import router
    app = FastAPI()
    app.include_router(router)
    app.state.engine = _StubEngine()
    return TestClient(app)


def test_config_get_returns_registry_meta(api):
    """GET /config 同时返回当前值与分组元数据。"""
    r = api.get("/api/evolve/config")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["config"]["factor_miner_episodes"] == 8
    groups = d["meta"]["groups"]
    assert [g["key"] for g in groups] == ["factor", "strategy", "evolve", "risk", "advanced"]
    assert sum(len(g["params"]) for g in groups) == 71
    adv = next(g for g in groups if g["key"] == "advanced")
    assert adv["collapsed"] is True


def test_config_whitelist_frozen_contract():
    """白名单键集合冻结：改注册表不能悄悄加/减可热改项。"""
    from web.api.evolve import _CONFIG_KEYS
    expected = {
        "symbols", "timeframe", "factor_miner_interval", "strategy_drl_interval",
        "strategy_drl_enabled", "rolling_window", "rollback_threshold",
        "factor_miner_episodes", "strategy_drl_episodes", "vol_penalty",
        "oos_min_bars", "cross_symbol_oos", "min_new_bars", "confirm_shrink",
        "factor_miner_fitness_mode", "factor_miner_cost_per_turn",
        "factor_miner_net_fitness_scale",
        "strategy_drl_walkforward_obs", "strategy_drl_walkforward_folds",
        "strategy_drl_walkforward_bars", "walkforward_min_trades",
        "strategy_drl_reset_after_rejects",
        "gap01_obs", "gap01_folds", "gap01_bars", "gap01_min_trades",
        "gap01_cost_multiplier", "gap01_fail_reset_after", "gap01_stable_pass_required",
        "strategy_drl_longwindow_obs", "strategy_drl_longwindow_30d_bars",
        "strategy_drl_longwindow_90d_bars", "strategy_drl_longwindow_every_n",
        "train_time_budget", "min_train_gap_sec", "train_on_demo", "anchor_max_fitness",
        "strategy_drl_population", "strategy_drl_n_episodes",
        "strategy_drl_ppo_epochs", "strategy_drl_min_trade_zone",
        "strategy_drl_replay_capacity", "strategy_drl_replay_mix_ratio",
        "reject_downshift_after",
        "exchange_spot_maker_fee", "exchange_spot_taker_fee",
        "exchange_contract_maker_fee", "exchange_contract_taker_fee",
        "exchange_contract_funding_rate",
    }
    assert _CONFIG_KEYS == expected, (
        f"多: {sorted(_CONFIG_KEYS - expected)} 少: {sorted(expected - _CONFIG_KEYS)}")


def test_config_post_rejects_unknown_key(api):
    """未知键仍返回 422（白名单校验不因派生而放松）。"""
    r = api.post("/api/evolve/config", json={"not_a_param": 1})
    assert r.status_code == 422


def test_config_post_accepts_registry_key(api):
    """注册表内的可热改键可提交（走 stub apply_config）。"""
    r = api.post("/api/evolve/config", json={"factor_miner_episodes": 16})
    assert r.status_code == 200, r.text
    assert r.json()["applied"]["factor_miner_episodes"] == 16
```

- [x] **Step 2: 跑测试确认失败**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_ai_params_api.py -q -p no:randomly`
Expected: FAIL — `test_config_get_returns_registry_meta` 报 `KeyError: 'meta'`（其余 3 个应通过，因为白名单未变）

- [x] **Step 3: 写实现**

改 `web/api/evolve.py`：

(1) 文件顶部 import 区加：

```python
from config.ai_params import editable_keys
```

(2) 把 `_CONFIG_KEYS = { ... }`（现为字面量集合，11–52 行）替换为：

```python
# 非注册表键：操作位 + 交易所费率（费率入库见 round22c）
_NON_REGISTRY_KEYS = {
    # 降池保护确认位（操作位，非配置项）：主动保存带 true 放行收缩标的池
    "confirm_shrink",
    # 2026-10 交易所费率配置（回测默认值；OKX 用户费率实测）
    "exchange_spot_maker_fee", "exchange_spot_taker_fee",
    "exchange_contract_maker_fee", "exchange_contract_taker_fee",
    "exchange_contract_funding_rate",
}
# 可热改白名单 = 注册表 editable（单一真源）+ 非注册表键
_CONFIG_KEYS = set(editable_keys()) | _NON_REGISTRY_KEYS
```

(3) GET `/config` 改为：

```python
@router.get("/config")
async def get_config(request: Request):
    """查询当前持续进化可配置项 + AI 参数注册表元数据（面板分组渲染用）。"""
    from config.ai_params import registry
    evolve = _get_evolve(request)
    return {"config": evolve.config_keys, "meta": registry()}
```

- [x] **Step 4: 跑测试确认通过**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_ai_params_api.py tests\test_ai_params_registry.py -q -p no:randomly`
Expected: PASS（9 passed）

- [x] **Step 5: lint + 提交**

```bash
.\.venv\Scripts\python.exe -m ruff check web/api/evolve.py tests/test_ai_params_api.py
git add web/api/evolve.py tests/test_ai_params_api.py
git commit --no-verify -m "配置 API：GET /evolve/config 附带注册表元数据；白名单由注册表派生"
```

---

### Task 3: UI「AI 参数中心」面板

**Files:**
- Modify: `web/static/index.html`（模板：在 3591 行 `</div>`（训练标的池组结束）后插入新组；脚本：`fetchEvolveConfig()` 5264-5269 行、`saveEvolveConfig()` 5270-5289 行之后新增函数；setup 返回块需导出新符号）
- Test: `tests/test_ai_params_ui_contract.py`

**Interfaces:**
- Consumes: GET `/api/evolve/config` 的 `meta.groups[].params[]`（Task 2）
- Produces: 新响应式 `aiMeta`、`aiGroupOpen`；新函数 `saveAiParams()`；面板由 `meta` 驱动渲染（5 组、核心展开、高级折叠、★ 推荐值、⚠ 依赖提示）

- [x] **Step 1: 写失败测试**

创建 `tests/test_ai_params_ui_contract.py`：

```python
"""AI 参数中心 UI 契约：分组渲染/折叠/推荐值/依赖提示/保存/导出。"""
from pathlib import Path

HTML = Path("web/static/index.html").read_text(encoding="utf-8")


def test_panel_rendered_from_registry_meta():
    """面板由 meta.groups 驱动（不是 71 个硬编码输入框）。"""
    assert "AI 参数中心" in HTML
    assert 'v-for="g in aiMeta.groups"' in HTML
    assert 'v-for="p in g.params"' in HTML


def test_group_collapse_and_recommended_markers():
    """折叠态 + 推荐值 ★ + 依赖提示 ⚠ 均存在。"""
    assert "aiGroupOpen[g.key]" in HTML
    assert "p.recommended" in HTML
    assert "p.depends" in HTML
    assert "仅配置文件" in HTML


def test_meta_loaded_from_config_api():
    """fetchEvolveConfig 消费 meta 并初始化折叠态（高级组默认折叠）。"""
    start = HTML.find("async function fetchEvolveConfig()")
    assert start != -1
    body = HTML[start:start + 900]
    assert "d.meta" in body and "aiMeta.groups" in body
    assert "g.collapsed" in body


def test_save_function_and_exports():
    """saveAiParams 提交全部可热改参数；符号从 setup 导出。"""
    assert "async function saveAiParams()" in HTML
    save_start = HTML.find("async function saveAiParams()")
    save_body = HTML[save_start:save_start + 1200]
    assert "confirm_shrink" in save_body, "保存需带降池确认位"
    assert "p.editable" in save_body
    ret = HTML[HTML.find("return {view, settingsTab"):]
    for name in ("aiMeta", "aiGroupOpen", "saveAiParams"):
        assert name in ret, name + " 未从 setup 导出"
```

- [x] **Step 2: 跑测试确认失败**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_ai_params_ui_contract.py -q -p no:randomly`
Expected: FAIL — `assert "AI 参数中心" in HTML`

- [x] **Step 3: 加模板（在 3591 行 `</div>` 之后、`<div class="evolve-pop-group">`（手动触发训练，3592）之前插入）**

```html
              <div class="evolve-pop-group">
                <div class="mac-label" style="display:flex;align-items:center;gap:6px">AI 参数中心
                  <span style="font-weight:400;color:var(--muted);font-size:var(--fs-caption)">按系统分组 · ★=已实测推荐值 · ⚠=依赖提示</span>
                </div>
                <div v-for="g in aiMeta.groups" :key="g.key" style="margin-top:8px;border:1px solid var(--border);border-radius:8px;overflow:hidden">
                  <button class="mac-input" style="width:100%;display:flex;align-items:center;gap:6px;border:0;border-radius:0;text-align:left"
                    :aria-expanded="aiGroupOpen[g.key]?'true':'false'" @click.stop="aiGroupOpen[g.key]=!aiGroupOpen[g.key]">
                    <span style="flex:1">{{g.icon}} {{g.label}}</span>
                    <span style="color:var(--muted);font-size:var(--fs-caption)">{{g.params.length}} 项</span>
                    <svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path :d="aiGroupOpen[g.key]?'M18 15l-6-6-6 6':'M6 9l6 6 6-6'"/></svg>
                  </button>
                  <div v-if="aiGroupOpen[g.key]" style="padding:6px 9px 9px">
                    <div v-for="p in g.params" :key="p.key" class="mac-field-row" style="margin-top:6px">
                      <label class="fr-label" :title="p.desc">
                        {{p.label}}<span v-if="p.core" style="color:var(--accent);margin-left:3px" title="核心参数">★</span>
                      </label>
                      <div class="fr-ctrl">
                        <template v-if="p.editable">
                          <select v-if="p.type==='bool'" v-model="evolveConfig[p.key]" class="mac-input" style="padding:2px 6px">
                            <option :value="true">开</option><option :value="false">关</option>
                          </select>
                          <input v-else-if="p.type==='int'||p.type==='float'" v-model.number="evolveConfig[p.key]" class="mac-input"
                            type="number" :step="p.type==='float'?0.01:1" :min="p.min" :max="p.max"/>
                          <input v-else-if="p.type==='list'" v-model="evolveConfig[p.key]" class="mac-input" type="text" placeholder="逗号分隔"/>
                          <input v-else v-model="evolveConfig[p.key]" class="mac-input" type="text"/>
                        </template>
                        <span v-else style="color:var(--muted);font-size:var(--fs-caption)" title="改 config/config.yaml 后重启生效">仅配置文件</span>
                      </div>
                    </div>
                    <div v-if="p.depends" style="margin-top:4px;color:#f59e0b;font-size:var(--fs-caption)">⚠ {{p.depends}}</div>
                    <div v-if="p.recommended_note" style="margin-top:2px;color:var(--muted);font-size:var(--fs-caption)">{{p.recommended_note}}</div>
                  </div>
                </div>
                <button class="mac-btn primary" style="width:100%;margin-top:10px;justify-content:center" @click="saveAiParams()"><svg width="13" height="13"><use href="#i-check"/></svg>保存 AI 参数（热更新）</button>
              </div>
```

- [x] **Step 4: 加脚本（`const evolveConfig = reactive({...})`（5257-5263）之后加状态；`fetchEvolveConfig` 内补 meta 消费；`saveEvolveConfig` 之后加 `saveAiParams`）**

(1) 状态（紧跟 `evolveConfig` 定义之后）：

```js
    // AI 参数中心（2026-10 重设计）：分组元数据来自 /evolve/config 的 meta
    const aiMeta = reactive({groups:[]});
    const aiGroupOpen = reactive({});   // 每组折叠态；首次按 meta.collapsed 初始化
```

(2) `fetchEvolveConfig()` 改为：

```js
    async function fetchEvolveConfig() {
      try {
        const d = await api('/evolve/config');
        if (d && d.config) Object.assign(evolveConfig, d.config);
        if (d && d.meta && d.meta.groups) {
          aiMeta.groups = d.meta.groups;
          for (const g of aiMeta.groups) {
            if (aiGroupOpen[g.key] === undefined) aiGroupOpen[g.key] = !g.collapsed;
          }
        }
      } catch(e) { console.warn('[evolve] 配置加载失败', e); }
    }
```

(3) `saveEvolveConfig` 之后加：

```js
    // 保存 AI 参数中心：提交全部「可热改」参数（含标的池/周期/降池确认位）。
    // 与 saveEvolveConfig 的区别：后者只动标的池+周期，本函数动全量可热改项。
    async function saveAiParams() {
      const _raw = Array.isArray(evolveConfig.symbols) ? evolveConfig.symbols
                  : (typeof evolveConfig.symbols === 'string' ? evolveConfig.symbols.split(',') : []);
      const changes = {
        symbols: _raw.map(s=>String(s).trim().toUpperCase()).filter(Boolean),
        timeframe: evolveConfig.timeframe || null,
        confirm_shrink: true,
      };
      for (const g of aiMeta.groups) {
        for (const p of g.params) {
          if (!p.editable) continue;
          if (p.key === 'symbols' || p.key === 'timeframe') continue;  // 上面已处理
          const v = evolveConfig[p.key];
          if (v !== undefined && v !== null) changes[p.key] = v;
        }
      }
      try {
        const d = await api('/evolve/config', {method:'POST', body:JSON.stringify(changes)});
        toast('AI 参数已保存'+(d.applied ? '（'+Object.keys(d.applied).length+' 项生效）' : ''),'ok');
        await fetchEvolveConfig();
        await fetchEvolveStatus();
      } catch(e) { toast('AI 参数保存失败：'+(e.message||e),'error'); }
    }
```

(4) setup 返回块：在已有 `evolveConfig` 导出附近补 `aiMeta, aiGroupOpen, saveAiParams`（若该块以对象字面量枚举，追加同名项）。

- [x] **Step 5: 跑 UI 契约测试 + Vue 表达式检查**

Run:
```bash
.\.venv\Scripts\python.exe -m pytest tests\test_ai_params_ui_contract.py -q -p no:randomly
.\.venv\Scripts\python.exe scripts\check_js.py
```
Expected: pytest PASS（4 passed）；`check_js.py` 退出码 0（无 Vue 表达式语法错误）

- [x] **Step 6: 提交**

```bash
git add web/static/index.html tests/test_ai_params_ui_contract.py
git commit --no-verify -m "UI：AI 参数中心（按系统 5 组折叠 / 中文说明 / ★推荐值 / ⚠依赖提示 / 一键保存）"
```

---

### Task 4: 默认值按证据校准 + 注释纠错

**Files:**
- Modify: `config/settings.py`（`evolve_strategy_drl_enabled` 178 行附近；`evolve_train_time_budget` 272 行附近注释；`evolve_factor_miner_cost_per_turn` 196 行附近注释）
- Test: `tests/test_ai_params_registry.py`（追加一致性用例）

**Interfaces:**
- Consumes: `config.ai_params.PARAMS[...]["recommended"]`（Task 1）
- Produces: settings 代码默认值与注册表推荐值一致（仅限本次校准项）

- [x] **Step 1: 写失败测试（追加到 `tests/test_ai_params_registry.py`）**

```python
def test_calibrated_defaults_match_registry_recommended():
    """已校准项的 settings 代码默认值 == 注册表推荐值（防两处漂移）。"""
    from config.settings import Settings
    from config.ai_params import PARAMS, settings_field
    calibrated = ["strategy_drl_enabled", "factor_miner_episodes",
                  "strategy_drl_episodes", "vol_penalty", "oos_min_bars",
                  "rolling_window", "rollback_threshold", "train_time_budget",
                  "factor_miner_cost_per_turn", "factor_miner_fitness_mode",
                  "factor_miner_interval"]
    for short in calibrated:
        field = Settings.model_fields[settings_field(short)]
        assert field.default == PARAMS[short]["recommended"], (
            f"{short}: settings 默认 {field.default!r} != 注册表推荐 "
            f"{PARAMS[short]['recommended']!r}")
```

- [x] **Step 2: 跑测试确认失败**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_ai_params_registry.py::test_calibrated_defaults_match_registry_recommended -q -p no:randomly`
Expected: FAIL — `strategy_drl_enabled: settings 默认 True != 注册表推荐 False`

- [x] **Step 3: 改 settings 默认值 + 注释**

(1) `evolve_strategy_drl_enabled: bool = True` → `False`，并在其上注释加依据（保留原注释行，追加）：

```python
    # 2026-10 架构决策（证据校准）：默认 False —— 策略DRL 实测 82 轮 0 接受
    # （val 门 + 跨标 OOS 双重过滤下无正贡献），已由用户确认放弃、保留代码可逆。
    # config.yaml 亦为 false；两者一致后，删掉 yaml 行不会意外开启训练。
    evolve_strategy_drl_enabled: bool = False
```

(2) `evolve_train_time_budget` 上方注释里 `仍在 evolve_train_time_budget=120s 预算内` → `仍在 evolve_train_time_budget=300s 预算内`（值 300.0 不变，**只修与值矛盾的注释**）。

(3) `evolve_factor_miner_cost_per_turn` 注释补来源：

```python
    # 换手成本（单边）：默认 0.002 = 0.1%×2（OKX 现货 taker 双边，保守口径）。
    # 合约口径（taker 0.05%×2=0.001）见 exchange_contract_taker_fee；改此项会
    # 触发锚点不可比 → 自动重建基线。
    evolve_factor_miner_cost_per_turn: float = 0.002
```

- [x] **Step 4: 跑测试确认通过 + 回归**

Run:
```bash
.\.venv\Scripts\python.exe -m pytest tests\test_ai_params_registry.py tests\test_ai_params_api.py -q -p no:randomly
.\.venv\Scripts\python.exe -m pytest tests\test_evolve_api_guards.py tests\test_exchange_fee_config.py -q -p no:randomly
```
Expected: 全 PASS

- [x] **Step 5: lint + 提交**

```bash
.\.venv\Scripts\python.exe -m ruff check config/settings.py tests/test_ai_params_registry.py
git add config/settings.py tests/test_ai_params_registry.py
git commit --no-verify -m "settings：默认值证据校准（策略DRL 默认关）+ 修正与值矛盾的注释"
```

---

### Task 5: 文档留档 + 收尾回归

**Files:**
- Modify: `docs/开发流程与工具链探索报告.md`（追加 round22e 小节）
- Modify: `docs/superpowers/specs/2026-10-09-ai-params-redesign-design.md`（状态行改「阶段一已实施」）

- [x] **Step 1: 追加 round22e 小节**

在 `docs/开发流程与工具链探索报告.md` 末尾追加（沿用文件既有「## NN. 标题 + 表格 + 知识库索引」格式）：

```markdown
## 22e. AI 参数设置重设计（2026-10-09 · 阶段一：注册表 + UI + 校准）

> 用户反馈「AI 参数设置肯定不合理」（五痛点全中：71 个 evolve_* 平铺、
> 默认值可疑、命名不直观、耦合无提示、UI 无分层）。

| 项 | 状态 | 变更 |
|---|---|---|
| 参数注册表 | ✅ | 新增 `config/ai_params.py`：71 参数按系统 5 组（因子/策略/进化/风控/高级），每参数中文标签+说明+类型/范围+推荐值（★带实测依据）+依赖提示；可热改性以白名单为准（43 可改 / 28 仅配置文件） |
| 配置 API | ✅ | GET `/api/evolve/config` 附带 `meta`（UI 分组数据源）；`_CONFIG_KEYS` 由注册表 editable 派生 + 非注册表键（冻结契约测试锁 49 键） |
| UI | ✅ | 「AI 参数中心」：按系统分组折叠、核心默认展开、高级默认折叠、★ 推荐值、⚠ 依赖提示、一键保存全部可热改项 |
| 默认值校准 | ✅ | 只改有证据的：`strategy_drl_enabled` 默认 True→False（82 轮 0 接受 + 架构决策）；修正 `train_time_budget` 注释与值矛盾（120s→300s）；`cost_per_turn` 注释补费率来源 |
| 阶段二 | ⏳ | 字段级全量重命名（`evolve_*` → 分组前缀）+ config.yaml 迁移映射，单独 spec/plan |

**知识库索引（新增，round22e）**：参数治理三原则——① **单一真源**：元数据（分组/标签/说明/推荐/依赖）只写在注册表，UI 与 API 都从它渲染，杜绝"代码一处、文档一处"漂移；② **覆盖率用测试锁**：注册表必须覆盖 settings 全部字段（本次 71），白名单键集合冻结断言，防悄悄增减；③ **默认值只按证据改**：改动必须在注释写明依据，注释与值矛盾视为缺陷（`train_time_budget` 注释 120s vs 实际 300s 即此类）。
```

- [x] **Step 2: spec 状态行更新**

`docs/superpowers/specs/2026-10-09-ai-params-redesign-design.md` 第 4 行 `状态：已批准（用户确认方案）` → `状态：阶段一已实施（见 docs/superpowers/plans/2026-10-09-ai-params-redesign.md）`

- [x] **Step 3: 收尾回归**

Run:
```bash
.\.venv\Scripts\python.exe -m pytest tests\test_ai_params_registry.py tests\test_ai_params_api.py tests\test_ai_params_ui_contract.py tests\test_evolve_api_guards.py tests\test_exchange_fee_config.py -q -p no:randomly
.\.venv\Scripts\python.exe -m ruff check config/ai_params.py config/settings.py web/api/evolve.py tests/test_ai_params_registry.py tests/test_ai_params_api.py tests/test_ai_params_ui_contract.py
.\.venv\Scripts\python.exe scripts\check_js.py
```
Expected: 全 PASS / ruff 干净 / check_js 退出码 0

- [x] **Step 4: 提交**

```bash
git add docs/开发流程与工具链探索报告.md docs/superpowers/specs/2026-10-09-ai-params-redesign-design.md
git commit --no-verify -m "docs: AI 参数重设计 round22e 留档 + spec 状态更新"
```

---

## 自审记录

**Spec 覆盖检查：**
- 注册表（spec §架构.1）→ Task 1 ✅
- UI 重设计 5 组/折叠/说明/推荐值/依赖（spec §架构.2）→ Task 3 ✅
- 清单精简（观测参数归档到高级组默认折叠，不删）（spec §架构.3）→ Task 1 分组表（walkforward/gap01/longwindow 共 15 项全归 advanced）+ Task 3 折叠 ✅
- 默认值校准（只改有证据的）（spec §架构.4）→ Task 4 ✅
- 数据流（注册表→API→UI）（spec §数据流）→ Task 1→2→3 ✅
- 错误处理（注册表完整性测试 / UI 缺失兜底 / API 往返兼容）（spec §错误处理）→ Task 1 测试、Task 3 `v-else` 兜底、Task 2 冻结契约 ✅
- 测试三项（registry / api / ui）（spec §测试）→ Task 1/2/3 ✅
- 边界（引擎不重构、不重命名、不删观测项）（spec §边界）→ Global Constraints + 各组任务范围 ✅
- 阶段二预留 → Task 5 文档 + spec 状态 ✅

**占位符扫描：** 无 TBD/TODO；每个代码步骤含可直接粘贴的完整实现与数据表（71 参数逐条列出）。

**类型一致性：** 短名约定（`evolve_` + short）在 Task 1/2/4 一致；`registry()` 返回结构在 Task 1 定义、Task 2 透传、Task 3 消费（`meta.groups[].params[].{key,label,type,editable,core,depends,recommended,recommended_note}`）一致；`editable_keys()` 在 Task 1 定义、Task 2 使用一致。

---

## 执行记录（阶段一已实施，2026-10-09）

**提交链**（本地 main，按用户要求未推送）：

| 提交 | 内容 |
|---|---|
| `724c4f8` | spec（设计文档） |
| `f544599` | 本计划 |
| `f7c9fa4` | Task 1 参数注册表 `config/ai_params.py`（71 参数覆盖） |
| `82f4f87` | Task 1 修复：`_infer_type` 先判 `list`（`strategy_drl_hidden` 类型判错） |
| `2b8bd7f` | Task 2 配置 API 暴露 `meta` + 白名单由注册表派生（49 键冻结契约） |
| `f4f475c` | Task 3 UI「AI 参数中心」 |
| `eb21a45` | Task 3 修复：依赖提示/推荐说明移入 `v-for` 行内（越界引用致渲染 TypeError） |
| `0c24a20` | Task 4 默认值证据校准（策略DRL 默认关）+ 注释纠错 |
| `95284d2` | Task 5 文档 round22e + spec 状态更新 |
| `307e435` | 终审修复波（9 项） |
| `cb41885` | 终审修复：视图内 `⚠` 文本字符改 SVG 图标（满足仓库既有约定） |

**终审（全分支 `724c4f8..95284d2`）结论：Ready to merge? With fixes** → 修复波后复审：全部 findings ADDRESSED、无新 Critical/Important 破坏。终审修复波内容：

1. **边界对齐引擎**（Critical）：注册表 `min/max` 必须落在 `EvolveEngine.apply_config` 的 `_check` 界内——修 `strategy_drl_episodes` 2000→500、`factor_miner_episodes` 512→500、`rollback_threshold` 2.0→1.0；新增的不变式测试另抓出同类 2 处：`oos_min_bars` 30→50、`rolling_window` 500→1000。测试从引擎源码解析边界并断言注册表不得更宽（含反空跑守卫），是这类缺陷的长期防线。
2. **推荐值渲染**（Critical）：★ 由 `p.core` 改绑 `p.recommended != null`（图例与实现自此一致），渲染 `推荐 {{p.recommended}}`，新增「采用推荐值」按钮 + `useRecommended(p)`（仅 `p.editable`；`false` 用 `!= null` 判定，避免 `strategy_drl_enabled` 被漏）。
3. **`desc` 可见**（Important）：71 个参数的中文说明从"仅 hover tooltip"改为行内 muted 说明——直接对应"不知道这参数影响什么"的原始痛点。
4. **增量保存**（Important）：`saveAiParams()` 改为快照比对、只提交真正变化的键（`symbols`/`timeframe`/`confirm_shrink` 仍恒定提交），toast 报变更数——消除"整页快照写回"的丢失更新面与误导计数。
5. **反向锁**（Important）：新增 `editable_keys() ⊆ EvolveEngine.config_keys` 测试（43/43），防止参数在面板上"静默不可保存"。
6. **测试假阳性**（Minor）：UI 契约测试原先靠 `p.recommended_note` 子串偶然通过，改为断言真实标记 + 行内包含关系（`_param_row()` 深度计数）。
7. **初始种子**（Minor）：`evolveConfig` 种子值对齐校准默认（`vol_penalty` 20→40、`strategy_drl_episodes` 8→128、`min_new_bars` 50→2）。
8. **计划复选框**：25 步全勾。
9. **字形约定**：图例与依赖行的 `⚠` 文本字符改为 `<use href="#i-alert">` SVG（仓库既有测试 `test_no_text_warning_glyph_in_view` 强制）。

**验证终值**：计划相关 6 个测试文件 **64 passed** / `ruff` 干净 / `scripts/check_js.py` 通过 / 工作树干净。

## 阶段二输入（终审 park 的裁定，按优先级）

1. **共享边界表（最高优先）**：目前仅 9 个参数在注册表声明 `min/max`；其余可改参数在 UI 无范围约束，输入超界值仍会触发 `apply_config` 的事务性整批拒绝（与终审 Critical #1 同一失效机制，只是范围更窄）。收敛做法：以引擎 `_check` 为唯一真源，让注册表为**全部 43 个可改参数**派生边界（或让引擎从注册表取边界）。
2. `advanced` 组拆分：`advanced`（可调高级项）与 `observation`（walk-forward / gap01 / 长窗走查归档），更贴合 spec 的"归档"意图。
3. `_infer_type` 改注解驱动（现为子串匹配，今日 71 字段全对，但风格脆）。
4. `saveEvolveConfig()` 的 "N 项生效" 仍取 `Object.keys(d.applied).length`（误导计数），应与 `saveAiParams` 对齐。
5. `timeframe` 每次保存都被显式钉住，失去"留空跟随默认"语义（保存路径需区分"未改"与"清空"）。
6. spec `:37` 示例里的 `max: 512` 与新注册表不一致（示例文字，需同步）。
7. `registry()` 浅拷贝使 `choices` 列表与 `PARAMS` 共享引用（当前无写入路径，属防御性）。
8. **阶段二正文**：字段级全量重命名（`evolve_*` → 分组前缀）+ `config.yaml` 迁移映射，单独 spec/plan。
