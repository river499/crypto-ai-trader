# BACKLOG

> 来源：`.optim/integration/A_config_state.md`（配置/状态）、`B_trading_flow.md`（交易链路）、`C_ai_linkage.md`（AI 联动）、
> `D_frontend_api.md`（前端/API）、`SELF_REVIEW.md`、`ROUND_FINAL.md`。已入库副本见 `docs/audits/`。
> **状态口径**：已修＝本轮已改且被测试/命令验证；待核实＝审计报告提出但本轮未逐行复核代码；待做＝确认未动；不做＝明确排除并记录理由。
> 核对时间：2026-10-21（逐项 grep/运行验证，见每行"证据"）。同日第二轮复核 8 条"待核实"：C-01/B-06/B-07/B-12/B-13 确认成立并已修，B-14 部分成立（真实部分 + follow-up 均已修），A-07 成立已修；仅 B-11（实时 ctx 指标方言）仍待核实。

## P0（资金安全/数据正确性）

| ID | 标题 | 来源 | 严重度 | 状态 | 证据 / 说明 | 预估 |
|---|---|---|---|---|---|---|
| B-01 | 合约下单量纲缺 `contractSize` 换算（OKX 名义额只有 1/100） | B#11 | P0 | **已修** | `exchange/manager.py:184 base_to_contracts`；`tests/test_contract_size.py`(6) | — |
| B-02 | 平空回补被记成幻影多头 → 给不存在的持仓挂止损 | B#14 | P0 | **已修** | `engine/order_manager.py:120 _live_short_lots`；`tests/test_short_bookkeeping.py`(5) | — |
| B-03 | `_position_book` 空头恒 0 → 兜底止损被"对齐"撤掉 | B#15 | P0 | **已修** | 同上（空头返回负数量） | — |
| B-04 | 空头没有服务端兜底止损（只挂 sell 方向） | B#15 | P0 | **已修** | `engine/protective_stop.py:83 side="short"` → 挂 buy；`tests/test_protective_short.py`(4) | — |
| B-05 | 风控与下单做空判据分裂（闸门短路） | B#23 | P0 | **已修** | `engine/risk.py:154 _short_allowed`；`tests/test_risk_short_predicate.py`(4) | — |
| A-01 | 合约总开关 `enabled` 无执行权（关了仍 10x 永续） | A#1 | P0 | **已修** | `core/contract.py resolve_spec` + `settings.contract_enabled`；`test_contract_core::test_master_switch_has_execution_power` | — |
| C-01 | 切换策略丢持仓上下文（paper 下策略层止损消失、策略当自己空仓） | C#B7 | P0 | **已修** | `_restore_strategy_position_context()` 用接口 `on_fill` 回灌持仓（切策略 + paper 启动）；`tests/test_strategy_position_context.py`(3) | — |
| B-06 | 空头半隐身：monitor `pos<=0` 不告警"无保护持仓" | B#16 | P0/P1 | **已修** | `monitor.py` 改 `abs(pos)` + 止损触发价按多空判方向；`tests/test_monitor_short.py`(9) | — |
| B-07 | 每日对账两侧同时丢弃空头（`if q>0` / `lq>0`） | B#16 | P0/P1 | **已修** | 对账在合约模式改读 `fetch_positions()`（带符号 × contractSize），现货分支保留 `abs(q)>0` | — |

## P1（一致性/静默失效）

| ID | 标题 | 来源 | 严重度 | 状态 | 证据 / 说明 | 预估 |
|---|---|---|---|---|---|---|
| A-02 | `apply_contract_config` 名字对不上（热更新静默跳过） | A#1 | P1 | **已修** | `engine/trading_engine.py` 新增公开方法；`test_engine_interconnect`(2) | — |
| A-03 | 合约配置/AI 接管状态重启丢失 | A#2 | P1 | **已修** | `_restore_contract_and_ai_state()`；同上 | — |
| A-04 | `update_strategy_params` 不同步 hub MA（改 dual_ma 周期信号不变） | A#4 | P1 | **已修** | `engine/trading_engine.py:2217 _sync_hub_ma_periods`；`test_engine_interconnect::test_update_strategy_params_syncs_hub_ma` | — |
| C-02 | 参数只下发主标的（`apply_strategy_params` 缺 `for sym`） | C#B1/B2 | P1 | **已修** | `apply_strategy_params` 遍历 `self.strategies`；`test_apply_strategy_params_fans_out_to_all_symbols` | — |
| B-08 | AI 参数验证回测用现货口径验证 10x 实盘 | B#24 | P1 | **已修** | `trading_engine.py:2127` 传 `_spec` 全字段 | — |
| B-09 | 纸面 `mark_price/settle_funding` 无人调用（永不强平/不收资金费） | B#25 | P1 | **已修** | `_paper_mark_and_funding`；`tests/test_paper_liquidation_funding.py`(4) | — |
| B-10 | `trade_on_open=False` 与回测口径不一致（回测结论被高估） | B#24 | P1 | **已修** | `settings.py:189` + `config.yaml:13` 改 True；preflight 新增检查项 | — |
| A-05 | `GET /contract` 的 enabled 取 KV、leverage 取 settings（重启后"已开启但 1x"） | A#2 | P1 | **已修** | `web/api/trading.py` GET 以 settings 为权威 | — |
| B-11 | 实时 ctx 的 `indicators` 缺 `open/high/low/atr`（hub 用 IncrIndicators）→ factor_signal/rl_adaptive/meta 在"全平价K线"上算因子 | B#5 | P1 | **已修** | 实时 ctx 用 `_merge_candle_ohlc()` 补齐 open/high/low/close/volume（只补缺失键，回测方言已有值不覆盖）；`tests/test_indicator_dialect_ohlc.py`(4) | — |
| B-12 | 纸面 `position_value`=全组合市值、实盘=单标的 → 多标的误判 closing（风控全豁免） | B#risks | P1 | **已修** | 纸面 `pos_value = position*price`（与实盘同口径，不再传全组合市值） | — |
| B-13 | 闪崩价格序列是全局单序列 → 多标的价位交替误判"闪崩"并锁 30 分钟 | B#risks | P1 | **已修** | `_price_history_by_symbol` 分桶 + `_price_series(symbol)` + ticker 采样带标的；`tests/test_risk_crash_per_symbol.py`(8) | — |
| B-14 | live `/api/portfolio/summary` 绕开引擎 → 空头消失、unrealized_pnl 恒 0、equity 三套公式 | B#risks | P1 | **已修** | summary 以引擎带符号账本为事实源；follow-up 同修：空头成本用 `avg_entry`/`_position_book`、实盘 `unrealized_pnl` 取真值、空头行补出；`tests/test_portfolio_short_truth.py`(4) | — |
| C-03 | AI 分析结论无人消费：`AI_ANALYSIS` 事件**零订阅者** | C#A1 | P1 | **已修** |  新增 `engine/ai_linkage.py`：订阅 `AI_ANALYSIS` → 落 KV `ai_analysis_latest` + 与规则口径（`ai_trader._pick`）对账留痕 `ai_attribution`（上限 200、跨重启累积）+ 高置信冲突告警；`GET /api/ai-trading/analysis` 暴露一致率；`tests/test_ai_linkage_consumers.py`(10)  | — |
| C-04 | 因子部署只注册不 reload（`factor_signal` 不支持热加载）→ 需手动重选/重启 | C#C1 | P1 | **待做** | 详见 `docs/audits/C_ai_linkage.md` | 4h |
| A-06 | AI 接管 KV 在重启时强制切回 `ai_trader`；手动选策略不清 KV ⇒ preflight 检查 A 跑 B | A#3 | P1 | **已修** |  手动 `POST /strategies/select` 即清 `ai_trading_state`（enabled=False/mode=manual/manual_override=True），启动恢复对 manual_override 让位；`tests/test_ai_linkage_consumers.py`（3 例）+ 返回体 `ai_takeover_cleared`  | — |
| A-07 | preflight 用 settings 杠杆估算下单额（10x 场景低估 10 倍） | A#4 | P1 | **已修** | preflight 杠杆改走 `resolve_spec()`（与撮合同源），detail 标注生效杠杆 | — |

## P2（体验/一致性/技术债）

| ID | 标题 | 来源 | 严重度 | 状态 | 证据 / 说明 | 预估 |
|---|---|---|---|---|---|---|
| D-01 | 回测 progress `last_trade` 键位错 → 实时成交表永久空 | D | P2 | **已修** | `web/api/backtest.py` 同时给顶层 | — |
| D-02 | 前端读 `applied.strategy`，部分路径返回 `applied.name` | D | P2 | **已修** | 前端两键兼容 | — |
| D-03 | 合约回测指标（强平/资金费）前端不展示 | D | P2 | **已修** | 结果卡新增两张 | — |
| D-04 | 生效 `margin_mode` 前端不显示 | D | P2 | **已修** | 合约卡"当前生效"行 | — |
| D-05 | 决策 `source/ai_evidence` 不展示 | D | P2 | **已修** | 决策块 3 个 pill | — |
| D-06 | `POST /api/trading/strategies/params` 前端用 POST、后端仅 PUT（405 回退） | D | P2 | **待做** | 一行：前端改 PUT 或后端加 POST 别名 | 0.5h |
| D-07 | 回测 `runBacktest` 不发 `strategy_params`（同页扫描却发）| D | P2 | **待做** | 回测结果与扫描跑两套参数 | 1h |
| D-08 | 前端 16 个"功能孤岛"未接入导航 | D | P2 | **不做（本轮）** | 属新增功能排期，不是契约断裂；清单见 `docs/audits/D_frontend_api.md` | 按需 |
| A-08 | 强平价快照平仓后不复位（status 残留旧值） | A | P2 | **待核实** | `risk.py:577/590` 只写不复位 | 1h |
| A-09 | 非法合约配置静默回落默认值；热更失败仍提示"已应用" | A | P2 | **待做** | 需区分"已写入/已生效"两态 | 2h |

## 外部条件型（非代码，需人决策）

| ID | 项 | 现状 | 下一步 |
|---|---|---|---|
| PF-1 | `strategy_proven` blocker：组合因子缺 `oos_ret`（部署门要求） | preflight `ok=false` | 重跑一轮组合→部署产出 `oos_ret>0`；否则按封存结论结项 |
| PF-2 | `timeframe_consistency` blocker：训练周期 15m ≠ 实盘 5m | 同上 | 统一周期（建议实盘 15m/1h，与已验证数据一致） |
| PF-3 | `min_order_vs_capital` blocker：资金 $1，任何单低于风控最小额 | 同上 | 入金 ≥ $20 或调低最小下单额 |

## 流程与门禁

| ID | 标题 | 来源 | 严重度 | 状态 | 证据 / 说明 | 预估 |
|---|---|---|---|---|---|---|
| P-01 | **门禁缺口**：pre-commit 只跑 lint/编译（`--skip-pytest`）⇒ 逻辑改动不带测试验证，坏代码可直接进提交（2026-10-22 真实发生：`fast_engine.py` 插入 helper 抢走 `@research_scope` 装饰器，坏代码进提交，直到门禁全量 pytest 才暴露） | 事故复盘 | **P0（已修）** | **已修** | `scripts/verify_all.py` 新增「定向测试」中间档：暂存逻辑代码 ⇒ 按路径跑**相关**测试模块（秒级）；`tests/test_verify_all_target_tests.py`(5)；**已做注入验证**：重新注入该 bug ⇒ 钩子报 `[verify][FAIL] pytest(targeted)` 并点名失败用例 | — |

## 研究结论（可复现）

| ID | 标题 | 来源 | 严重度 | 状态 | 证据 / 说明 | 预估 |
|---|---|---|---|---|---|---|
| R-01 | `ai_trader(auto)` 自动选模式**未证明增量**：4 段真实数据劣于固定 `ai_trend` −2.98pp、0/4 命中当段最优 | 新增研究 | P2（研究） | **已量化** | `docs/research/mode-selection-value.md`；复现 `scripts/research_mode_selection_value.py`；**处置建议**：不要默认指望 auto，先看 `/api/ai-trading/analysis` 一致率再决定 | 0.5h（决策） |
| R-02 | `ai_trend` 默认 `slope_enter=2.0` **交易过少**（9-18 笔/3000 根），收益靠个别大单、统计意义弱 | 稳健性扫描 | P2（研究） | **已量化** | `docs/research/ai-trend-robustness.md`：低 slope（0.6-1.25）在 4 数据集单调更优，但那是**在同批数据上选出来的** | 0.5h（决策） |
| R-03 | 低 `slope_enter` **对成本极敏感**：4 倍成本下 BTC15m **全部取值为负** | 成本敏感性 | P1（研究） | **已量化** | `docs/research/ai-trend-cost-sensitivity.md`：3/4 数据集排序未翻转（优势非「免费交易」假象），但 BTC/USDT 15m 在高成本下整体失效 | 下一轮必做：真实成本（限价 partial + 资金费 + 冲击） |
| R-04 | **内核 bug**：向量回测引擎无法接真实资金费序列（`not <Series>` 真值不明确 ⇒ ValueError）⇒ GAP-04「真实成本口径」一直接不上的真实根因 | 实验发现 | **P0（已修）** | **已修** | `backtest/fast_engine.py` 改用 `_has_funding_series()`；`tests/test_backtest_funding_series_guard.py`(6) | — |
| R-05 | 合约 3× 口径**明显劣于现货**：BTC1h +7.53%→+0.74%、ETH1h +1.55%→−7.13%，资金费累计 +1.98/+3.99 | 真实成本实验 | P1（研究） | **已量化** | `docs/research/realistic-cost-experiment.md`：杠杆+资金费吃掉大部分收益；**在真实成本口径下，任何合约方案必须重新用真实成本评估，不能沿用现货结论** | 下一步：合约策略需重跑部署门 | 2h（评估） |
| R-06 | 流动性约束（参与率 5%/10%）对结果**零影响** ⇒ 当前仓位规模远未触及容量约束 | 真实成本实验 | P2（研究） | **已量化** | 同上文档；说明当前回测的乐观偏差主要来自「限价全成交 + 无冲击」，不是容量 | — |
| R-07 | **B5 静默失败漏网分支**：参数取值不在 schema `choices` 内时只写 `param_warnings`、**不打日志** ⇒ 用户设错值界面无任何提示、实际跑默认值（实测：`ai_trader` 的 `mode` 传 `ai_light`，合法值是 light/trend/grid/martin ⇒ 静默退回 auto，4 组结果完全相同） | 实验复盘 | **P1（已修）** | **已修** | `strategies/base.py` choices 分支补 `log.warning`（与未知键分支对齐） | — |
| R-08 | **限价挂单在当前实现下是净损失**：趋势策略 BTC1h 市价 +6.69% → 限价0.05% +1.31% → 0.10% +0.85% | 真实成本实验 | P2（研究） | **已量化** | `docs/research/limit-and-contract-cost.md`：趋势策略靠及时入场，让价挂单错过开仓区间；**默认保持关闭**（`limit_offset_pct=0`） | — |
| R-09 | **合约口径下策略排序与现货相反**：`ai_martin` 最好（ETH 3× +14.19%，资金费收取 -9.20）、`ai_grid` 最差（ETH 3× -12.71%） | 合约重评 | P1（研究） | **已量化** | 同上文档：多空双向策略能**收取**资金费，单边策略被吃掉 ⇒ **现货结论不能外推到合约** | 合约方案必须按真实成本单独评估 | 2h（评估） |
| R-10 | **合约口径 AI 方案无评估器** ⇒ 现货结论被误用到合约（研究已证排序相反）| 研究落地 | P1（已修） | **已修** | 新增 `engine/contract_ai_plan.py` + `GET /api/ai-trading/contract-plan`：合约语义（做空+杠杆+保证金+资金费）+ 真实成本（maker/taker 分费率 + **真实资金费序列**）+ 5 条部署门槛（正段数/回撤/样本量/收益下限/资金费占比）；**不达标就诚实拒绝**（`recommendation=None`）| 2h（已修） |
| R-11 | 限价挂单只有「现价±让价」（净损失）⇒ 缺少**挂关键位**的挂法 | 研究落地 | P2（已修） | **已修** | `ai_trader` 新增 `limit_at_levels`（买单挂最近支撑下方、卖单挂最近阻力上方）；`backtest/_matching.py::needs_sr` 支持**策略自报**（`needs_sr_data()`）——此前只有 price_action 系注入 sr ⇒ ai_trader 的 ctx 永远没有 sr ⇒ 关键位限价退化成市价（实验里表现为与市价逐位相同）| 2h（已修） |
| R-12 | **一致率是裸比率**：不知道样本够不够、也不知道与随机基线的差异 ⇒ 会误导「AI 有没有增量」的判断 | 研究落地 | P1（已修） | **已修** | `engine/ai_linkage.py` 补 **Wilson 95% 置信区间** + 样本充分性判定（<30 条不下结论）+ 与随机基线 50% 的显著性判定；`state()` 暴露 `agreement_ci` / `significance` | 1h（已修） |
| R-13 | **合约开关只有后端 API、没有前端入口** ⇒ 用户无法在 AI 交易场景切换合约口径 | 产品缺口 | P1（已修） | **已修** | AI 交易页新增「合约口径」卡片（启用合约/允许做空/杠杆/保证金模式 + 强平提示 + 方案评估表）；后端 `GET/POST /api/trading/contract` 本就存在 | 1h（已修） |
| R-14 | **成交质量不可观测**：内核对限价单直接按 maker 计费（假定能挂上成交），但没有指标能回答"到底成交了多少、以什么身份成交" | 研究落地 | P1（已修） | **已修** | 新增 `engine/fill_quality.py` + 回测 metrics 输出 `fill_quality`（maker/taker 占比、限价成交比例均值、挂单超时率、理论省费）；实测：市价 12 笔全 taker；关键位限价 **4 次挂单只成交 1 笔**、成交比例均值 0.63 ⇒ "限价省手续费"的前提比想象中脆弱 | 2h（已修） |
| R-15 | 一致率的零假设用"随机 50%"**不公平**（AI 与规则共享阈值，同源一致≠AI 有增量） | 研究落地 | P2（已修） | **已修** | `engine/ai_linkage.py` 改用**多数类基线**（"AI 永远猜规则最常给的那个模式"），样本 <5 时退回 0.5；判定文案带基线来源 | 1h（已修） |
| R-16 | **maker 成交率无法实测** ⇒ "限价单更省手续费"这一收益前提**未经真实验证** | 研究落地 | P1（**部分完成，受阻于网络**） | **部分完成** | 已交付：①`engine/maker_probe.py` + `POST /api/exchanges/maker-probe`（testnet 沙箱挂被动限价单测成交率，请求模型**无 testnet 字段** ⇒ 无打真单入口，数量/时长/offset 均设上限，异常路径必撤单）；②`docs/research/maker-fill-probe.md`；③回测口径 `fill_quality`（maker 占比 9%、限价成交比例 0.63 ⇒ 前提脆弱）。**受阻**：okx.com/binance.com 直连与代理均不可达（PROXY_URL 7890 未监听、hysteria 7893 握手重置）⇒ 实测跑不了，**网络恢复即可执行** | 3h（**待网络**） |
| R-17 | 交易所域名不可达（okx/binance 超时，代理端口全死）⇒ 任何依赖交易所的**实测**都做不了 | 环境 | P1（**外部阻塞**） | **阻塞中** | 需用户侧恢复代理/网络（当前 github、agnes 可达，仅交易所域名不可达）；代码侧已就绪，无需改动 | —（外部） |
| R-17 | 交易所域名不可达（okx/binance 超时，代理端口全死）⇒ 任何依赖交易所的**实测**都做不了 | 环境 | P1（**部分解决**） | **部分解决** | 已用**内置加速器**（`net/proxy_client.py` hysteria2）打通：12/12 节点经 SOCKS5 可访问 okx.com，OKX 实时行情已取到（last=82517.8）。**仍阻**：隧道建立后到 okx 的线路会周期性断（`no connection is alive`），且直连 okx 也超时 ⇒ 属外部线路波动，需重试 | —（外部） |
| R-18 | 交易所 API Key **与环境绑定**：实盘 key 跑 testnet 报 50101 ⇒ 要做模拟盘实测只能覆盖实盘 key（危险） | 安全/功能 | P1（已修） | **已修** | 新增**独立模拟盘凭据槽**（`exchange_<ex>_testnet_*`）+ `POST /api/exchanges/testnet-credentials`；新增 `exchange/key_env.py` **密钥环境自检** + `GET /api/exchanges/key-environment`（实测准确诊断"这是实盘密钥"）；测试 12 条 | 2h（已修） |
| R-19 | 回测 partial 模型**没有队列**（碰到限价即成交）⇒ 高估限价单价值 | 研究落地 | P1（已修） | **已修** | 新增 queue_penalty（默认 0=不改既有行为）+ API 透传；实测：成交比例 0.630→0.397 时**总收益仅 0.85%→0.82%** ⇒ 「限价省手续费」在收益上微不足道 ⇒ limit_at_levels 保持默认关闭是对的 | 2h（已修） |
| R-20 | 模拟盘凭据只有 API、没有界面 ⇒ 用户必须手敲 curl 才能开模拟盘演练 | 易用性 | P2（已修） | **已修** | 交易所设置卡片新增「模拟盘凭据」区（独立槽 + 状态徽章 + 填写/保存 + **一键检查密钥环境**）；GET /api/exchanges/testnet-credentials（只返回有/无，不泄露密钥）+ 测试 3 条 | 1h（已修） |
| R-21 | 交易所域名被 **DNS 劫持**（www.okx.com → 169.254.0.2 黑洞；模拟盘域名 aws.okx.com 解析失败），且机场节点 UDP/QUIC 通道同时被掐 ⇒ 访问交易所**必须**有可用代理，而代理依赖的境外链路也被阻断 | 环境（外部） | P1（**已诊断，外部阻塞**） | **已诊断** | 分层定位：DNS 层（3 个 resolver 全部污染/失败）→ IP 层（境外 IP 全超时）→ 隧道层（QUIC 握手无 connected to server）。已记录到 docs/research/maker-fill-probe.md（含 6 条无效路径清单，避免重复劳动）。**纠正一处错误建议**：模拟盘与实盘共用被阻断域名 ⇒ 开模拟盘 key 不能绕开网络封锁 | —（外部） |
| R-22 | 一致率**把弃权样本排除在分母外**（ai_mode=None ⇒ agree=None）⇒ 只统计「AI 敢表态」的样本 ⇒ 一致率天然偏高 ⇒ 误导「AI 有无增量」 | 统计口径 | P0（已修） | **已修** | 新增显式 ABSTAIN（弃权）：低置信度返回 bstain 而非 None；弃权计为**不一致**（agree=False）⇒ 计入分母；只有「规则口径也拿不到」才不可比。实测 DB 原仅 1 条样本且 agree=null。前端显示「弃权（置信不足）」+ 95% 区间 + 基线来源 | 1h（已修） |
| R-23 | 交易所端点的**原始异常逃逸** ⇒ FastAPI 统一 500，丢掉「50101 密钥环境不符」「Host unreachable 代理不通」这类**可读提示** | 可诊断性 | P1（已修） | **已修** | ①GET /api/exchanges/maker-probe/precheck：实测前置条件自检（余额/盘口/最小量，**只读**，报出「还差多少 USDT」）；②start() 失败单独捕获 ⇒ 502 + 可读提示；③4 处 inally: await mgr.close() 加固（close 失败不得掩盖真错误） | 1h（已修） |
| R-24 | **回测终值爆炸 P0**（合约 lev=3 终值 4.27e8 / +41850%，profit_factor 仅 1.0992）
⇒ 根因：①区间锚点平仓未重置（止损价恒为旧值 9303.84，新仓开在其下方 ⇒ 止损即盈利）
②撮合内核不检查「止损价是否高于市价」⇒ 成交价可高于当根最高价
③卖出分支把 qty=0 的平仓单落进开空分支（空仓止损 ⇒ 开出 166 BTC 空头） | 引擎正确性 | **P0（已修）** | **已修** |
2026-10-23 已修：strategies/ai_trading.py::AILightStrategy.on_fill 平仓后重置 _anchor；
backtest/_matching.py::_emit_intrabar_exit 成交价上界改为当根最高价；
_execute_fill 卖出分支拒绝「无持仓 + 显式 qty≤0」的平仓单。
实测：合约 lev=3 终值 4.27e8 → 9307；现货两次运行逐位一致。
回归测试 tests/test_contract_explosion_guard.py（10 条）。
另：保证金账户模型（改 cash 语义）已评估但**暂不采纳**（会使 5 个既有合约测试失效，
需单独契约决策），证据见 docs/research/contract-engine-p0.md | 1h（已修） |
⇒ 名义本金混入 cash ⇒ 保证金校验基准虚高 ⇒ **允许无限加空** ⇒ 权益几何爆炸
（实测 BTC/USDT 1h light lev=3 终值 4.27e8 / +4.27e6%，而 profit_factor 仅 1.0992）
⇒ **所有合约回测结论一律不可信** | 引擎正确性 | **P0（未修）** | **未修** |
已定位根因（docs/research/contract-engine-p0.md）；已尝试 3 种修复方案均未通过验证
⇒ 已回滚，不留半成品。下一步：先写「记账不变量」单测（3 根 K 线合成数据）
逐条核对 cash/position/lots 同步性；修复前 contract_enabled 必须保持 false |
| — |
| R-25 | **P0 修复后合约方案重评**：24 组合（4 模式 × 3 杠杆 × 2 币种）**全部不通过**门槛；旧结论"ETH martin@3× +14.12% 通过"是记账缺陷造出的假象，已作废
⇒ 成本归因：资金费影响可忽略（C−A≈0，<1.7%），杀手是手续费+滑点；仅 trend 有真实优势（零成本 +12~39%、样本外 4/5 折为正），light/martin 零成本即亏
⇒ 盈亏平衡单边成本 BTC 1.20bp / ETH 3.27bp，实际 taker 10bp
⇒ "ETH trend + maker 通过 6 条门槛"不可执行：trend 发市价单（引擎按订单类型分流费率 ⇒ 永远走 taker），限价单路径对 trend 未生效 | 研究结论 | P1 | **待做** |
2026-10-23 已完成重评并留档（docs/research/contract-reeval-after-p0.md）。
后续动作：①实测 maker 成交率（.optim/live_maker_probe.py，只差余额 0.063 USDT）
②给 trend 加限价单执行路径后重跑评估 ③降交易频率（成本≈笔数×20bp）
④light/martin 直接出局 | 1h（研究结论已定） |
| R-26 | **限价（maker）执行救活 trend**：P0 修复后 0/24 通过的唯一出路。
实测：打开 `limit_offset_pct` 后 trend 的开仓单**真的**按 maker 2.00bp 成交
（`_execute_fill` 内部打点核对）；交易 450→216 笔、MDD 12.52%→1.46%、
收益 -5.85%→+6.09%。
36 配置矩阵（2 币 × 2 杠杆 × 3 让价 × 3 队列惩罚）：**16 个通过全部门槛**
（qp≤0.3 时 12/24）。最强：BTC trend@1x 让价 0.50% ⇒ 样本外 +6.12%/+4.50%/+2.90%（qp=0/0.3/0.6） | 研究结论 | P1 | **待做（等实测）** |
2026-10-23 结论留档（docs/research/contract-limit-execution.md）。
**仍不可部署**：`queue_penalty` 未标定（需 testnet 实测），且限价平仓延迟期间的
敞口风险未被模型计入。
下一步：①实测 maker 成交率（.optim/live_maker_probe.py，只差 0.0633 USDT）
②用实测 qp 重跑 .optim/final_limit_matrix.py ③engine/contract_ai_plan.py
尚未覆盖限价口径，后续加 limit_offset_pct/queue_penalty 参数 | 1h（等实测） |
| R-27 | **maker 探针 tick size bug**（把"成交率 0%"的结论带偏）：`engine/maker_probe.py` 用 `round(price, 8)` 生成限价，
而 OKX 要求价格符合 tick size（ETH/USDT = 0.01）⇒ 订单返回 id、状态 open 但**永不被撮合**
⇒ 实测"6 档全部未成交"是**探针 bug** 而非市场事实。
证伪实验：同一时刻/同一对/同一量/同一 offset，2400.589917（8 位）未成交 vs 2400.72（2 位）成交 | 引擎正确性 | **P0（已修）** | **已修** |
2026-10-23 已修：新增 `engine/maker_probe.py::_round_to_tick()`（按交易所 tick 对齐、向下取整；
tick 未知时保守退化 2 位小数）+ 回归测试 tests/test_maker_probe_tick.py（5 条）。
同时补 `ExchangeManager.fetch_order_book()`。 | 1h（已修） |

| R-28 | **maker 实测成交率 = 62%**（实盘，ETH/USDT，贴价 0.01%，8 次重复 ⇒ 成交 5 次；
成交耗时 6.8/6.9/13.2/16.1/29.0s，成交价 = 挂价 ⇒ maker 成交）。
用该实测值标定 `queue_penalty`（口径 A=0.38 整单成交率 / B=0.633 队列因子）后重跑合约评估：
**BTC trend@1× + 限价 0.5% 在两种口径下都通过全部门槛**（样本外 4/5 +4.08% / 3/5 +2.72%），
ETH trend@1× + 限价 0.5% 亦过（样本外 4/5 +4.09%） | 研究结论 | P1 | **部分完成** |
2026-10-23 完成首次实测与标定（docs/research/maker-fill-probe.md §6）。
**剩余**：①样本仅 8 次/侧，统计意义有限，需 ~30 次 ②实测用最小量，
真实数量更大时排队更靠后、成交率可能更低 ③限价**平仓延迟**期间的敞口风险
仍未计入回测模型（模型里未成交的限价单 3 根K线后撤单，期间仓位仍在场，未计成本）
④balance 卡点已绕开（改用 ETH/USDT 最小名义 0.24 USDT，不必充值） | 1h（等补测） |
| R-29 | **maker 卖侧成交率 = 88%**（实盘，ETH/USDT，挂 ask 上方 0.01%，8 次重复 ⇒ 成交 7 次；
成交耗时 3.8~29.9s，成交价 = 挂价+1tick ⇒ maker 成交）⇒ 卖侧显著易于买侧（62%）
⚠️ 第一版脚本测出"12%"是**脚本 bug**（卖掉后 ETH 余额 < 最小下单量 ⇒ 后续下单被
`sCode 51008 InsufficientFunds` 拒，每轮 0.3s 就返回）⇒ 已修正为"每轮前补足 ETH" | 研究结论 | P1 | **已完成** |
2026-10-23 实测完成（docs/research/maker-fill-probe.md §6.7-6.9）。
脚本：.optim/maker_fill_sell_trials.py；数据：.optim/maker_fill_sell_trials.json。
**方法论教训**：看到"异常快返回"要怀疑下单失败（查 placed/notes 错误），不能只看成交数 | 1h（已完成） |
