# AI 参数重设计 · 阶段二：参数全层重命名 + 配置迁移（设计）

日期：2026-10-10
状态：已实施（见 docs/superpowers/plans/2026-10-10-param-rename.md）
前置：`2026-10-09-ai-params-redesign-design.md`（阶段一：注册表 + UI + 默认值校准，已实施）

## 背景与动机

阶段一交付了「AI 参数中心」面板与元数据注册表，但**名字本身**没动：71 个字段仍叫 `evolve_factor_miner_episodes`、`evolve_strategy_drl_episodes` 这类形式。用户确认的四条动机：

1. 手改 `config/config.yaml` 时看不懂键名
2. 代码里字段名太长、前缀语义混乱（`evolve_` 冗余、`_drl`/`miner` 重复表达分组）
3. 面板/API 里用户看到的参数键仍不直观
4. 曾因命名产生过实际误操作/误解

因此本阶段是**全层重命名**：settings 字段名、`config.yaml` 键名、API 键名、注册表键名统一为同一套新名。

## 命名方案

规则：按系统加前缀 + 去掉冗余词，**一名到底**（settings 字段 = yaml 键 = API 键 = 注册表键）。

| 前缀 | 含义 | 参数数 |
|---|---|---|
| `factor_` | 因子挖掘系统 | 8 |
| `strategy_` | 策略 DRL 系统 | 34 |
| `engine_` | 进化引擎自身（标的池/窗口/开关等） | 11 |
| `risk_` | 风控与验收门 | 3 |
| `obs_` | 观测 / 走查（walk-forward、GAP-01、长窗） | 15 |

去掉的三类冗余词：`evolve_` 前缀、`strategy_drl_` 中的 `drl`、`factor_miner_` 中的 `miner`。

**命名组 ≠ 面板组（唯一一处）**：阶段一面板的「高级/观测」组混装了两类语义不同的参数，本阶段按**语义**而非面板位置命名——其中 15 个观测类归 `obs_*`，19 个策略 DRL 内部参数归 `strategy_*`。名字应表达"属于哪个系统"，而不是"显示在哪个折叠面板里"。

### 完整对照表（71 项，权威依据）

<!-- BEGIN RENAME TABLE -->
| 阶段一面板分组 | 旧（短名） | 新名 |
|---|---|---|
| factor | `factor_miner_cost_per_turn` | `factor_cost_per_turn` |
| factor | `factor_miner_episodes` | `factor_episodes` |
| factor | `factor_miner_fitness_mode` | `factor_fitness_mode` |
| factor | `factor_miner_interval` | `factor_interval` |
| factor | `factor_miner_net_fitness_scale` | `factor_net_fitness_scale` |
| factor | `factor_miner_reset_after_rejects` | `factor_reset_after_rejects` |
| factor | `factor_summary_bars` | `factor_summary_bars` |
| factor | `train_time_budget` | `factor_train_time_budget` |
| strategy | `strategy_drl_curriculum` | `strategy_curriculum` |
| strategy | `strategy_drl_curriculum_start` | `strategy_curriculum_start` |
| strategy | `strategy_drl_enabled` | `strategy_enabled` |
| strategy | `strategy_drl_episodes` | `strategy_episodes` |
| strategy | `strategy_drl_interval` | `strategy_interval` |
| strategy | `strategy_drl_min_trade_zone` | `strategy_min_trade_zone` |
| strategy | `strategy_drl_multi_mix_ratio` | `strategy_multi_mix_ratio` |
| strategy | `strategy_drl_multi_symbol` | `strategy_multi_symbol` |
| strategy | `strategy_drl_n_episodes` | `strategy_n_episodes` |
| strategy | `strategy_drl_population` | `strategy_population` |
| strategy | `strategy_drl_ppo_epochs` | `strategy_ppo_epochs` |
| strategy | `strategy_drl_replay_capacity` | `strategy_replay_capacity` |
| strategy | `strategy_drl_replay_mix_ratio` | `strategy_replay_mix_ratio` |
| strategy | `strategy_drl_reset_after_rejects` | `strategy_reset_after_rejects` |
| strategy | `strategy_drl_short_enabled` | `strategy_short_enabled` |
| evolve | `anchor_max_fitness` | `engine_anchor_max_fitness` |
| evolve | `enabled` | `engine_enabled` |
| evolve | `max_versions` | `engine_max_versions` |
| evolve | `min_new_bars` | `engine_min_new_bars` |
| evolve | `min_train_gap_sec` | `engine_min_train_gap_sec` |
| evolve | `reject_downshift_after` | `engine_reject_downshift_after` |
| evolve | `rollback_threshold` | `engine_rollback_threshold` |
| evolve | `rolling_window` | `engine_rolling_window` |
| evolve | `symbols` | `engine_symbols` |
| evolve | `timeframe` | `engine_timeframe` |
| evolve | `train_on_demo` | `engine_train_on_demo` |
| risk | `cross_symbol_oos` | `risk_cross_symbol_oos` |
| risk | `oos_min_bars` | `risk_oos_min_bars` |
| risk | `vol_penalty` | `risk_vol_penalty` |
| advanced | `gap01_bars` | `obs_gap01_bars` |
| advanced | `gap01_cost_multiplier` | `obs_gap01_cost_multiplier` |
| advanced | `gap01_fail_reset_after` | `obs_gap01_fail_reset_after` |
| advanced | `gap01_folds` | `obs_gap01_folds` |
| advanced | `gap01_min_trades` | `obs_gap01_min_trades` |
| advanced | `gap01_obs` | `obs_gap01_enabled` |
| advanced | `gap01_stable_pass_required` | `obs_gap01_stable_pass_required` |
| advanced | `strategy_drl_backbone` | `strategy_backbone` |
| advanced | `strategy_drl_benchmark_position` | `strategy_benchmark_position` |
| advanced | `strategy_drl_collect_workers` | `strategy_collect_workers` |
| advanced | `strategy_drl_decision_interval` | `strategy_decision_interval` |
| advanced | `strategy_drl_deploy_longwindow_90d` | `strategy_deploy_longwindow_90d` |
| advanced | `strategy_drl_deploy_min_oos_turnover` | `strategy_deploy_min_oos_turnover` |
| advanced | `strategy_drl_deploy_min_positive_fraction` | `strategy_deploy_min_positive_fraction` |
| advanced | `strategy_drl_deploy_requires_benchmark` | `strategy_deploy_requires_benchmark` |
| advanced | `strategy_drl_deploy_requires_longwindow` | `strategy_deploy_requires_longwindow` |
| advanced | `strategy_drl_episode_window` | `strategy_episode_window` |
| advanced | `strategy_drl_fitness_excess` | `strategy_fitness_excess` |
| advanced | `strategy_drl_gru_hidden` | `strategy_gru_hidden` |
| advanced | `strategy_drl_hidden` | `strategy_hidden` |
| advanced | `strategy_drl_history_bars` | `strategy_history_bars` |
| advanced | `strategy_drl_longwindow_30d_bars` | `obs_longwindow_30d_bars` |
| advanced | `strategy_drl_longwindow_90d_bars` | `obs_longwindow_90d_bars` |
| advanced | `strategy_drl_longwindow_every_n` | `obs_longwindow_every_n` |
| advanced | `strategy_drl_longwindow_obs` | `obs_longwindow_enabled` |
| advanced | `strategy_drl_reward_mode` | `strategy_reward_mode` |
| advanced | `strategy_drl_risk_coef` | `strategy_risk_coef` |
| advanced | `strategy_drl_seed` | `strategy_seed` |
| advanced | `strategy_drl_seeds` | `strategy_seeds` |
| advanced | `strategy_drl_state_window` | `strategy_state_window` |
| advanced | `strategy_drl_walkforward_bars` | `obs_walkforward_bars` |
| advanced | `strategy_drl_walkforward_folds` | `obs_walkforward_folds` |
| advanced | `strategy_drl_walkforward_obs` | `obs_walkforward_enabled` |
| advanced | `walkforward_min_trades` | `obs_walkforward_min_trades` |
<!-- END RENAME TABLE -->

三项经用户确认的判断：

- **`_obs` 后缀改 `_enabled`**：`gap01_obs` → `obs_gap01_enabled`、`strategy_drl_walkforward_obs` → `obs_walkforward_enabled`、`strategy_drl_longwindow_obs` → `obs_longwindow_enabled`（原 `obs` 是"观测开关"缩写，保留会读成 `obs_gap01_obs`）。
- **`train_time_budget` → `factor_train_time_budget`**：随其在注册表中的因子分组。
- **`symbols`/`timeframe` → `engine_symbols`/`engine_timeframe`**：面板最常动的两个参数，前端有硬编码引用，一并改。

### 命名校验（已机械验证）

- 71 项全覆盖，新名无重复
- 与 71 项之外的既有 settings 字段**零冲突**
- 前缀全部合规，无 `evolve`/`_drl`/`miner` 残留

## 架构：让"映射"消失

阶段一注册表内有 `settings_field(short) = f"evolve_{short}"` 翻译层。一名到底后该层**删除**——`PARAMS` 的键就是字段名、yaml 键、API 键。

| 位置 | 现状 | 阶段二 |
|---|---|---|
| `config/ai_params.py` | `PARAMS["factor_miner_episodes"]` + `settings_field()` | `PARAMS["factor_episodes"]`，`settings_field()` 删除 |
| `config/settings.py` | `evolve_factor_miner_episodes: int = 8` | `factor_episodes: int = 8` |
| `config/config.yaml` | `evolve_factor_miner_episodes: 8` | `factor_episodes: 8` |
| `GET /api/evolve/config` | 返回短名 | 返回同套新名（前端 meta 驱动，自动跟随） |
| `drl/evolve_engine.py` | `getattr(settings, "evolve_factor_miner_episodes", 8)`（159 处） | `getattr(settings, "factor_episodes", 8)` |

### 顺带消除第二份真源

`scripts/validate_config.py` 内手写了第二份 71 参数 schema（名字/类型/范围）。阶段二把 **evolve 段从注册表派生**，并把该 schema 里的 min/max 并入注册表——这同时解决阶段一 park 的"43 个可改参数只有 9 个声明了边界"（注册表成为边界的唯一真源）。非 evolve 段（交易所/网络/策略等）保持手写。

## 迁移机制：硬切 + 大声告警

不引入兼容层，换取"任何地方都只有一套名字"。代价是迁移必须一次做对，故配三道检测。

1. **迁移脚本 `scripts/migrate_param_names.py`**
   - **行级**替换 `config/config.yaml` 键名（**不用** `yaml.safe_dump`——会抹掉文件注释）
   - **幂等**：已迁移则无操作；`--dry-run` 预览
   - **自动备份** `config.yaml.bak-<时间戳>`
   - 无对应新名的旧键：**原样保留 + 报告**，不猜不删
2. **启动时漏迁检测**（`extra="ignore"` 静默陷阱的解药）
   - 扫 yaml 原始 dict，凡匹配 `^evolve_` 的键 → 响亮 WARNING（含"请运行 scripts/migrate_param_names.py"）
   - 同一告警暴露到 `GET /api/evolve/config`，面板顶部展示
3. **校验器兜底**：`validate_config.py` 对旧 `evolve_*` 键给出**明确错误**（而非普通未知键警告），因为其后果是"配置静默失效、退回默认值"

**回滚**：迁移脚本自动备份 + 改动全在 git，`git revert` 即可。

## 验证策略

真正的危险不是报错，而是**漏改某处 `getattr(settings, "evolve_xxx")` → 运行时静默取默认值**（代码不报错、面板照常，实盘配置静默失效）。故分六层：

1. **值不变证明**：迁移前 dump 71 个参数的**实际生效值**（含 config.yaml 覆盖）为 JSON → 迁移后用新名再 dump → 逐一比对断言零变化。
   **边界说明**：此层只证明"settings 字段本身没问题"，**证明不了 159 处调用点都改对了**（调用点漏改时返回的是它自己的内联兜底值，直读字段的 dump 看不见）。
2. **零残留锁（调用点安全网，载重层）**——分两种形态，**作用域不同**，这是本设计最易出错之处：

   **(a) 字段名锁（运行时代码/脚本/测试/前端/配置；文档与迁移夹具豁免）**：断言那 71 个 `evolve_*` 字段名（迁移映射的键集合，精确匹配）不再出现在运行时代码 / 脚本 / 测试 / 前端 / `config.yaml`。字段名形态无歧义（不存在合法的非参数用途），故可全仓库断言。**豁免面**：`docs/` 整体豁免（文档——尤其记录改名映射的本 spec/plan——必须能原样引用旧名）；`tests/test_param_rename_migration.py` 与锁自身豁免（它们按设计要写旧键字面量作夹具）。实测基线：573 处，分布于 `drl/evolve_engine.py`(224) / `config/settings.py`(79) / `scripts/validate_config.py`(55) / `config/config.yaml`(55) / 测试 25 文件(115) / `drl/evolve_observations.py`(23) / `drl/model_zoo.py`(3) / `drl/{gap01,evolve_rules,agent}.py`(各 1) / 本阶段 spec(11，随文档豁免)。

   **(b) 短名锁（仅限参数面，禁止全仓库断言）**：断言旧短名不再出现于**参数面**位置——`config/ai_params.py` 的注册表键、`drl/evolve_engine.py::config_keys()` 返回的键、`web/api/evolve.py::_CONFIG_KEYS`、前端 `evolveConfig.<名>` 与两个保存函数的载荷键。
   **为什么不能全仓库断言**：部分旧短名**必须原样保留**，因为它们同时是别的命名空间：
   - **身份指纹语义键**：`_strategy_drl_identity_config` 里的 `"episodes"`/`"vol_penalty"`/`"oos_min_bars"`/`"backbone"`/`"reward_mode"`… **改了会让全部锚点/模型失效**（本设计首要红线）
   - **`train_cfg` 键**：`drl/agent.py` 等处的训练配置字典键（如 `"vol_penalty"`/`"oos_min_bars"`）
   - **无关 JSON 键**：`data/models/*/meta.json` 里的 `"timeframe"`、其他 API 载荷里的 `"enabled"`/`"symbols"`

   **盲替换会破坏无关代码**：实测有 **10 个旧短名属于通用英文词**，在非参数语境大量出现——`timeframe`(221 处/72 文件)、`enabled`(75/32)、`vol_penalty`(32/14)、`oos_min_bars`(24/12)、`symbols`(22/11)、`reject_downshift_after`(2/1)、`factor_miner_interval`/`strategy_drl_interval`/`strategy_drl_replay_capacity`/`strategy_drl_replay_mix_ratio`(各 1)。其余 **61 个短名仅出现在 evolve 语境**，可安全机械替换。**故改名必须逐文件、按语义位置进行，禁止全仓库 find-replace。**
3. **`getattr` 结构契约（AST 层，比文本 grep 更强）**：用 `ast` 解析全部 `.py`，断言每个 `getattr(settings, "X", ...)` 的 `X` **存在于 `Settings.model_fields`**——不误报注释/文档字符串里的名字，且能抓拼写错误。判定按 5 组新前缀进行（改名后已无 `evolve_*` 字段名，若仍按旧前缀判定则条件恒假、锁空转）；3 个**既有死引用**（`engine_stall_rounds`/`engine_rounds_keep`/`engine_stop_training_grace`，settings 里从未有对应字段 → 引擎恒走内联兜底、无法配置）显式登记为豁免，并断言它们确实仍不存在于 `model_fields`，属本次顺带发现的遗留缺陷、另案处理。
4. **注册表契约更新**：覆盖断言改为"全部 5 组前缀字段" + **反向断言 settings 内不再有 `evolve_*` 字段**。
5. **迁移脚本测试**：新旧混名 yaml → 键改对、注释保留、幂等（跑两次同结果）、备份生成。
6. **回归**：全量套件 + `scripts/check_js.py` + `validate_config.py`。

## 顺带修复：内联兜底值对齐真实默认值（35 处）

自审体检发现：154 处 `getattr(settings, "evolve_*", <内联兜底>)` **全部带内联兜底**，其中 **35 处的兜底值与 settings 真实默认值不一致**（历史上默认值上调后未同步）。今天它们不会发作（pydantic 字段恒存在，`getattr` 走不到兜底），但**一旦某处调用点漏改，兜底立刻生效且完全静默**：

| 参数 | 内联兜底 | 真实默认 | 站点数 | 漏改后果 |
|---|---|---|---|---|
| `strategy_episodes`（旧 `evolve_strategy_drl_episodes`） | `8` | `128` | 6 | 静默用 8 轮训练 |
| `strategy_enabled`（旧 `evolve_strategy_drl_enabled`） | `True` | `False` | 2 | **静默重新开启已关闭的策略DRL** |
| `risk_vol_penalty` | `20.0` | `40.0` | 3 | 风控口径静默变化 |
| `obs_gap01_bars` | `6000` | `15000` | 2 | 走查窗口缩水 |
| `obs_gap01_folds` | `2` | `4` | 2 | 走查折数减半 |
| `factor_train_time_budget` | `0.0` | `300.0` | 3 | 训练预算归零 |
| `strategy_decision_interval` | `1` | `8` | 1 | 决策频率静默变化 |
| `strategy_episode_window` | `0` | `3000` | 1 | 回合窗口静默变化 |
| `strategy_history_bars` | `0` | `30000` | 2 | 历史数据量静默归零 |
| `strategy_replay_capacity` | `0` | `128` | 2 | 经验回放静默关闭 |
| `strategy_reset_after_rejects` | `0` | `3` | 3 | 重置阈值静默关闭 |
| `obs_gap01_fail_reset_after` | `0` | `3` | 3 | 同上 |
| `factor_reset_after_rejects` | `0` | `5` | 1 | 同上 |
| `strategy_deploy_requires_longwindow` | `False` | `True` | 2 | 部署门静默放松 |
| `strategy_deploy_min_positive_fraction` | `0.0` | `0.666…` | 2 | 部署门静默放松 |

（六处兜底值非字面量、无法静态比对，如 `evolve_timeframe`/`evolve_symbols` 的兜底为表达式，不在本项范围。）

**做法**：把 35 处兜底值机械替换为与真实默认一致；随后新增测试锁死不变式——**所有 `getattr(settings, name, <字面量兜底>)` 的兜底必须等于该字段默认值**。此改动**运行时行为零变化**（兜底从不生效），但把"静默错值"变成"响亮失败"。


## 错误处理

- 迁移脚本遇无对应新名的 `evolve_*` 键：保留 + 报告，不猜不删
- 漏迁只告警不阻断启动
- `apply_config` 的持久化自动跟随字段名，无需特判
- 迁移期间 `config.yaml` 若被运行中的 App 回写（`safe_dump` 会抹注释）：要求迁移前停止应用

## 范围边界（明确不做）

- **不改历史文档**：`docs/` 下旧计划与报告是"当时的记录"，改了即篡改历史；本阶段 spec/plan 是改名映射的权威记录，**同样必须能原样引用旧名**（故字段名锁整体豁免 `docs/`，见"验证策略"第 2(a) 条）
- **不动引擎行为**：`_strategy_drl_identity_config` 的语义键（`"episodes"`/`"backbone"`/`"reward_mode"`…）原样保持 → **身份指纹不变 → 锚点/模型不失效**（已核实指纹与字段名无关）
  - 唯一例外：上文"内联兜底值对齐"（35 处）属于**行为等价的修正**——兜底值今天从不生效，改它不改变任何运行时取值，但需以全量回归 + 值不变证明作为证据
  - 六处**非字面量**兜底（`evolve_timeframe`/`evolve_symbols` 等的表达式兜底）不在本项范围
- **不改非 evolve 字段**（5 个 `exchange_*` 费率、`confirm_shrink` 等）
- **不动阶段一的面板结构与注册表分层**，只换键名

## 风险与对策

| 风险 | 对策 |
|---|---|
| 漏改 `getattr` 字符串 → 静默回退默认值 | 第②层零残留扫描为载重安全网（漏改点必留 `evolve_` 字面量）+ 第③层 AST 契约；第①层值不变证明覆盖字段本身 |
| 漏改调用点 + 内联兜底值≠真实默认 → 静默取错值 | 本次把 35 处兜底对齐真实默认，并加测试锁死"兜底 == 默认"；此后同类问题变为响亮失败 |
| `config.yaml` 漏迁 → 旧键被 `extra="ignore"` 静默忽略 | 迁移脚本 + 启动告警 + 面板提示 + 校验器报错（三道） |
| 迁移脚本用 `safe_dump` 抹掉注释 | 强制行级替换，测试断言注释保留 |
| 并行会话同改 `drl/evolve_engine.py` | 主体改名在尽量少的提交内一次完成，避免长时间"半改名"状态 |
| 改名触发锚点重建（最坏情况） | 已核实指纹用语义短键，与字段名无关；迁移后断言指纹值不变 |
