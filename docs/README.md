# 文档索引（docs/）

> 81 份文档按主题分组。**先看每组的「入口」**，再按需深入。
> 规范：新增文档必须在本文件登记（CI 的 `check_doc_sync` 会校验引用一致性）；审计结论请入库到 `docs/audits/`（`.optim/` 被 gitignore）。

---

## 0. 先读这三份（任何人接手都从这里开始）

| 文档 | 作用 |
|---|---|
| `../README.md` | 项目总览、启动方式、目录结构 |
| `../CONTRIBUTING.md` | 分支/提交规范、门禁清单、红线与回滚规范 |
| `LIVE_READINESS.md` | 实盘就绪度与能力缺口（GAP 编号被代码注释直接引用） |

---

## 1. 架构与工程基线

| 文档 | 作用 |
|---|---|
| `REDEV_GUIDE.md` | 重开发指南：模块边界与改动入口 |
| `REFACTOR_PLAN.md` | 重构分期计划与已完成项 |
| `BASELINE.md` | 性能/测试基线快照 |
| `CODE_QUALITY_AUDIT.md` | 代码质量审计（含历史问题清单） |
| `开发流程与工具链探索报告.md` | CI/工具链选型与实践结论 |
| `文件整理与代码质量-2026-10-09.md` | 目录治理与质量专项 |
| `AUTONOMOUS_OPTIMIZATION.md` | 自动优化（进化）体系说明 |
| `ALPHA_DIRECTIONS.md` | 收益来源方向的判断与取舍 |

## 2. 数据与回测

| 文档 | 作用 |
|---|---|
| `回测功能优化项.md` | 回测内核待办（含执行口径 GAP-04 背景） |
| `性能基线-2026-10.md` | profiling 结论与优化前后对比 |
| `性能优化项目清单.md` | 性能专项清单（含已做/未做） |
| `占用性能优化专项-2026-10-09.md` | 资源占用专项（GC/内存） |
| `EVOLVE_SPEC_SYMBOL_TIMEFRAME.md` | 训练标的/周期配置口径 |

## 3. DRL 与因子挖掘（**结论已封存，改动前必读**）

| 文档 | 作用 |
|---|---|
| **`结项-因子挖掘路线封存说明-2026-10-13.md`** | **总入口**：三条支线全部终结的结论 + 9 份证据索引 + 方法论坑位 |
| `drl因子挖掘分析-2026-10-11.md` | 现状体检（三个"假 0"、成本墙 22×） |
| `drl因子挖掘-周期与成本AB-2026-10-11.md` | 15m/1h/4h × 成本 A/B |
| `drl因子挖掘-4h长窗复检-2026-10-11.md` | 4h 长窗复检（含样本内重叠更正） |
| `drl因子挖掘-段位分离-2026-10-12.md` | nested 切分（翻转率 100%→44%） |
| `分析-PBO体检-2026-10-12.md` | CSCV/DSR：成本口径下 PBO 是恒等式 |
| `分析-因子池能力扫描-2026-10-12.md` | 池子能力：方向无、波动有 |
| `分析-波动率增量价值-2026-10-13.md` | 波动率目标化无增量（oracle 也否定） |
| `DRL做空支持-评估与落地.md` | 做空评估与交易内核改造清单 |
| `P0_DRL多标的混合训练.md` | 多标的训练支持 |
| `持续进化DRL-审计报告.md` / `持续进化板块停留在纸面-诊断报告.md` | 进化板块两轮审计 |

## 4. AI 与分析

| 文档 | 作用 |
|---|---|
| `AI交易板块.md` | AI 交易板块：四策略设计、真实数据验证、API、边界与回滚 |
| `AI因子实验室-体系与加密口径.md` | 因子实验室的登记表/多重检验/发布门 |
| `AI多模型档案.md` | 多模型投票/档案机制 |
| `QUANT_ADVICE.md` | 量化建议与经验教训 |
| `ML交易机器人同类项目参考.md` | 同类项目对照 |

## 5. 交易、做空与合约

| 文档 | 作用 |
|---|---|
| **`全局做空与合约交易-契约.md`** | 模块划分、接口契约、不变量、端到端实测结果与待复核结论 |
| `全局做空杠杆支持报告-2026-10.md` | 早期做空/杠杆支持范围 |
| `LIVE_READINESS.md` | 实盘就绪度（风控/熔断/对账/最小下单额） |

## 6. 审计与结项（按时间倒序）

| 文档 | 作用 |
|---|---|
| `../CHANGELOG.md` | 变更总账（本轮全部改动，含证据锚点） |
| `../BACKLOG.md` | 审计未闭环项台账（ID/严重度/状态/证据） |
| `audits/README.md` | **本轮四份集成审计的阅读指引与结论摘要** |
| `代码bug扫描报告.md` | 早期 bug 扫描 |
| `全量bug搜查修复报告-2026-10-R3.md` | R3 全量搜查（P0/P1 定义口径来源） |
| `全量bug搜查修复报告-2026-10-09.md` | 10-09 全量搜查 |
| `全部bug搜查修复汇总-2026-10.md` | 汇总视图 |
| `提交总结.md` | 阶段性提交总结 |

## 7. 调研（外部实践对照）

| 文档 | 作用 |
|---|---|
| `调研-DRL因子挖掘开源与论文-2026-10-12.md` | 业界做法与论文速览 |
| `调研-因子挖掘验证与防过拟合实践-2026-10-12.md` | 防过拟合方法论 |
| `调研-落地映射-你的因子挖掘vs业界-2026-10-12.md` | 逐条映射本项目 |

## 8. 计划与决策（历史归档，勿当现状）

| 目录 | 说明 |
|---|---|
| `plans/` | 早期模块拆分与 M1-M6 计划（`architecture.md`、`plan_m1..m6`） |
| `superpowers/plans/` | 按日期的一次性实施计划（2026-09 ~ 2026-10） |
| `superpowers/specs/` | 对应的设计规格（与 plan 同名 `-design`） |

> 这些计划反映**当时的判断**，其中"因子挖掘要跑到多少 IC"等目标已被 10-13 的封存结论推翻。引用前先看 `结项-...封存说明`。

## 9. 架构决策记录（ADR）

| 文档 | 决策 |
|---|---|
| `adr/0001-drl-factor-mining-controlled-restore.md` | 因子挖掘受控恢复，策略 DRL 维持关闭 |
| `adr/0002-contract-single-source-of-truth.md` | 合约/做空单一真源 + `contract_enabled` 总开关 |
| `adr/0003-trade-on-open-alignment.md` | 成交时点 `trade_on_open=True` 与回测对齐 |
| `adr/0004-ai-trading-boundary.md` | AI 交易板块边界：确定性策略 + AI 只做选模式/调参/风控 |

---

## 维护约定

1. 新增文档 → 在本文件对应分组加一行（含一句话作用）；涉及决策 → 同时写 ADR。
2. 文档之间引用用相对路径；被推翻的结论**改状态不删文件**（历史证据链）。
3. 审计/诊断类文档在被修复后，在文首加 `> 状态：已修复/部分修复（日期）`，避免后人当现状读。


### 研究结论（可复现实验）
- [`research/maker-fill-probe.md`](research/maker-fill-probe.md) —— 限价单 **maker 成交率实测**（testnet 探针已就绪；实测受网络阻塞；回测口径显示 maker 占比仅 9%、成交比例 0.63 ⇒ 「限价省费」前提脆弱）
- [`research/limit-at-levels.md`](research/limit-at-levels.md) —— 限价单**挂支撑/阻力位**是否优于市价（结论：无收益增量，胜0/平11/负1；复现 `scripts/research_limit_at_levels.py`）
- [`research/limit-and-contract-cost.md`](research/limit-and-contract-cost.md) —— **限价挂单**的真实影响 + **合约口径**真实成本重评（复现 `scripts/research_limit_and_contract.py`）
- [`research/realistic-cost-experiment.md`](research/realistic-cost-experiment.md) —— **真实成本**实验：打开内核已实现的 maker/taker 分费率、成交量参与率、真实资金费后重跑结论（复现 `scripts/research_realistic_cost.py`）
- [`research/ai-trend-robustness.md`](research/ai-trend-robustness.md) —— `ai_trend` 参数**稳健性**扫描（看平台期，不是找最优；复现 `scripts/research_ai_trend_robustness.py`）
- [`research/ai-trend-slope-oos.md`](research/ai-trend-slope-oos.md) + [`research/ai-trend-cost-sensitivity.md`](research/ai-trend-cost-sensitivity.md) —— 低 `slope_enter` 的**样本外**与**成本敏感性**检验（复现 `scripts/research_ai_trend_slope_oos.py` / `scripts/research_ai_trend_cost_sensitivity.py`）

- [`research/mode-selection-value.md`](research/mode-selection-value.md) —— 自动选模式 vs 固定子策略 vs 事后最优（结论：auto 无增量，−2.98pp；复现脚本 `scripts/research_mode_selection_value.py`）
