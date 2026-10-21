# 代码质量审计报告（屎山地图）与修复路线图

> 2026-10 全局审计：473 个 Python 文件 / 100,116 行；前端 `web/static/index.html` 8,925 行单文件。
> 方法：AST 静态扫描（文件行数 / 函数行数 / except 分布 / import 环 / print 残留），非运行时采样。

## 1. 结论先行

项目**异常处理与依赖结构是健康的**（这俩不是屎山）：

- 真裸 `except:`（无类型捕获，会连 `KeyboardInterrupt` 一起吞）**0 处**；
  分布合理：`Exception` 475、类型化异常（ValueError/OSError/TimeoutError…）齐全、`BaseException` 仅 2 处（且是退出路径）。
- 包内**循环 import 0 处**。
- `print(` 850 处，**生产代码（drl/engine/ai/web/backtest/core/factors/strategies）零残留**：
  738 在 `scripts/exp/*`（实验脚本）、62 在 tests（断言输出）、25 在 `run.py`（CLI）、其余在工具目录。

真正的屎山集中在**巨型文件与巨型函数**，且最臭的几个**没有任何测试背书**。

## 2. 巨型文件 TOP（>900 行）

| 文件 | 行数 | 说明 |
|---|---|---|
| `drl/evolve_engine.py` | 4888 | 训练编排+配置+观察+OOS 全揉一起 |
| `drl/agent.py` | 2088 | PPO agent + `train_drl` 训练主循环 |
| `engine/trading_engine.py` | 1948 | 撮合/风控/多标的/行情 |
| `drl/factor_miner.py` | 1526 | 因子强化学习训练 |
| `factors/lab.py` | 1112 | AI因子实验室（近日本会话新增，结构分节清晰） |
| `web/api/drl.py` | 1069 | 训练端点 + worker 线程/回滚 |
| `web/api/factors.py` | 993 | 因子端点（含 mine_factors 283 行） |
| `web/api/ai.py` | 988 | AI 端点 |
| `drl/env.py` | 976 | 环境 step/precompute |
| `web/api/backtest.py` | 952 | 回测端点 + 后台 worker |

## 3. 巨型函数（≥120 行）与风险分级

| 函数 | 行数 | 测试背书 | 风险 |
|---|---|---|---|
| `drl/agent.py::train_drl` | **1033 → 854**（OOS 段已提取） | ✅ test_drl_curriculum/distill/deploy_gate 直接调用 | 🟡 已拆第一步 |
| `drl/evolve_engine.py::_train_strategy_drl_once` | 906 | **无直接** | 🔴 |
| `drl/factor_miner.py::train_factor_miner` | 766 | ✅ 6 测试文件 | 🟡 可拆（注意：该文件被并行会话修改中，暂缓） |
| `drl/evolve_engine.py::_train_factor_miner_once` | 485 | **无** | 🔴 |
| `drl/evolve_engine.py::apply_config` | 305 | **无** | 🔴 |
| `ai/strategy_designer.py::design` | 336 | **无** | 🔴 |
| `ai/iteration.py::iterate` | 274 | **无** | 🔴 |
| `web/api/factors.py::mine_factors` | **283 → 146**（已拆 §4.1） | ✅ 22 项 API 测试 | 🟢 已拆 |
| `web/api/drl.py::start_training/_worker/_run` | 283/265/243 | ✅ 17 测试文件 | 🟡 可拆 |
| `backtest/_matching.py::run_matching_loop/_execute_fill` | 230/168 | ✅ 有回测测试 | 🟡 |
| `drl/env.py::step` | 184 | ✅ 部分 | 🟡 |
| `strategies/rl_adaptive.py::on_candle` | 179 | 🟡 | 🟡 |

> 勘误（2026-10）：上一版审计按"文件名含 agent"判定 `train_drl` 无测试——**误报**。
> 实际 `test_drl_curriculum.py`(5 处)、`test_drl_distill.py`(4 处)、`test_deploy_gate_benchmark.py`(3 处) 都直接 import 调用 `train_drl`。

## 4. 本轮已修（零行为变化，测试全绿背书）

### 4.1 `web/api/factors.py::mine_factors` 283 → 146 行主干
按阶段提取 6 个私有函数，行为完全不变（22 项 API 测试全绿）：
- `_lab_feedback(rows)`：登记表 → 提示词反馈（有效可深化 / 已证伪别再来）
- `_mine_market_desc(df, timeframe)`：加密口径市场特征描述（周期=bar、波动率日化）
- `_mine_prompts(prev_feedback, market_desc, existing)`：提示词组装（单/多模型共用）
- `_load_mine_cross_data(body)`：跨品种数据（仅 exchange 源，单个失败降级）
- `_multi_model_mine(engine, db, prompts, profile_ids)`：多模型并发 → 归一化去重 → 共识
- `_run_lab_pipeline(...)`：L0–L3 分级验证 + 程序进化变异（CPU 密集，由调用方 to_thread）

### 4.2 `drl/agent.py::train_drl` 1033 → 763 行（四次提取）
分四步机械提取（脚本化逐字搬运，锚点断言 + `py_compile` + ruff 验证），行为零变化：

- **`_evaluate_oos(...)`（192 行）**：OOS 独立评估（多段评估/基准相对超额/regime 对比/过拟合硬门），
  原 183 行提取。`train_drl` 1033 → 854。
- **`_build_deployable_pine(...)`（65 行）**：DRL → Pine 导出 + 蒸馏小网络（OOS 硬门拦截时只给原因），
  原 55 行提取。`train_drl` 854 → 803。
- **`_emit_train_progress(...)`（17 行）**：主训练循环内进度回调上报，原 14 行。`train_drl` 803 → 791。
- **`_collect_and_update(...)`（41 行）**：**主循环首块**——并行收集 → 回放混合采样 →
  PPO 多轮 mini-batch 更新 → EMA 推进 → 批量收益，返回 `(trajs, stats, total_ret)`
  （副作用：replay_buf 追加、agent 权重/EMA 更新）。原 32 行。`train_drl` 791 → 763。

> 踩坑记录（机械提取方法论）：①脚本粗暴替换缩进 → 层级压平（IndentationError），
> 改为**逐行减前缀**；②提取块沿用原名 `_adv_scale/_ema_decay` 与签名参数名不一致
> （ruff F821），签名对齐修复。另：期间 `drl/agent.py` 出现**并行会话并发改动**
> （git diff +338/−285），重读确认四个新函数均保留后继续，无丢失。

### 4.3 `drl/evolve_engine.py` 纯函数层测试（拆 906 行方法的前置）
新增 `tests/test_evolve_engine_smoke.py`（8 项）：在为 `_train_strategy_drl_once`(906 行) 拆分前，
先把其依赖的**纯函数**钉住为契约：
- `_strategy_drl_train_cfg(episodes)`：26 个必含键（训练/Pine 导出口径同源的拆分锚点）、
  n_episodes/decision_interval 有界下限、episodes 边界（0/负/1/100）原样透传
- `_oos_inactive_reason(oos, min_turnover)`：活跃度守卫全部支路——
  换手足够/不足、trades 兜底、position_ratio 最弱判据、空/坏类型不误伤、
  判据优先级（turnover > trades > position_ratio）

**回归背书**：累计 167 项 DRL 相关测试全绿（curriculum/distill/deploy_gate/pine_export_fix/
oos_segments/val_selection/short_support/fixes/reward/improvements/seed），其中多个测试真实跑完
训练并经过被搬走的 OOS 评估与 Pine 导出路径。两个新函数现在都**可独立单测**（输入输出清晰、无训练副作用）。

- 注意：`drl/factor_miner.py`、`drl/env.py` 正被**并行会话修改**，拆分暂缓（避免冲突覆盖）

## 5. 专项路线图（需**先补测试再拆**，禁止盲拆）

按风险/收益排序：

1. **P0 `drl/agent.py::train_drl`（1033 行）**：先为各阶段（经验采集/PPO 更新/回放/early-stop/日志）补 smoke 测试，
   再按"阶段函数化"拆分（`_collect_rollout / _ppo_update / _replay / _early_stop_check / _emit_stats`）。
2. **P0 `drl/evolve_engine.py`（4888 行）**：按职责拆文件（`config.py / train_once.py / observations.py / oos.py / orchestration.py`），
   拆分时**逐文件跑全量 DRL 测试**（17 个 test_drl_* 现成可用，但注意这些文件是并行会话高频改动区，需先冻结）。
3. **P1 `ai/strategy_designer.py::design` + `ai/iteration.py::iterate`**：为 Pine 生成/迭代链补 evals 测试后拆分。
4. **P1 `drl/factor_miner.py::train_factor_miner`（766 行）**：6 个测试文件背书，可做第二优先级拆分。
5. **P2 前端 `web/static/index.html`（8,925 行单文件，无构建链）**：这是最大的单文件屎山；拆成
   `templates/*.html`（v-if 分页）+ `js/modules/*.js` + `css/`，需要引入极简构建/拼接脚本（脚本按需加载，
   与现有"无构建、刷新即生效"的部署形态兼容）。⚠️ 高影响，需单独立项，不在日常小步重构内做。

## 6. 长期卫生机制（防再生）

- CI 门槛：`ruff` 全绿已生效；建议加 `flake8-bugbear`（BLE001 强制 `# noqa: BLE001` 注释或改 `except Exception`）。
- 新增函数超 200 行 / 文件超 1200 行 → 必须配测试并在 review 说明拆分计划。
- `scripts/exp/*` 实验脚本不计入上述门槛（一次性产物），但不得 import 进生产路径。

> 数据来源：`.optim/_audit1.py`（文件/函数/异常/print 扫描）、`_audit2.py`（分布）、`_audit3.py`（修正后的裸 except 与 import 环检测）。审计脚本为一次性工具，已随本报告归档思路、删除临时文件。
