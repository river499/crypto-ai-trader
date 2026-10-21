# 集成审计 D：前端 ↔ 后端 API ↔ 引擎 契约对齐

审计时点：2026-10-20 10:05（Asia/Shanghai）。**只读审计，未改任何代码**（本文件除外）。
审计对象：`web/static/index.html`（9975 行）、`web/api/*.py`（19 个 router）、`web/main.py`、`engine/trading_engine.py`、`core/contract.py`、`backtest/{metrics,_matching,fast_engine}.py`。

> 与 `A_config_state.md` 的边界：A 从"配置→引擎"侧已判定 3 条（合约总开关、AI 接管 KV、POST params 405）。
> 本报告从**前端消费侧**独立复验并补充行号证据（F01/F02/F12），新增的是**字段级/展示级/刷新级**错位（F03–F18）。
> 两报告结论一致处不重复展开原因，只标注「同 A#n」。
>
> **并发变更提示（必读）**：审计期间合约链路被并行修复——`config/settings.py`（10:03:34，新增 `contract_enabled:441`）、
> `web/api/trading.py`（10:04:04，去掉 `if enabled:`、GET 以 settings 为权威）、`engine/trading_engine.py`（10:04:04）、
> `core/contract.py`（10:04:59，`resolve_spec`/`allow_short` 加总开关门）。**F01 在 10:04:59 已被修复**，
> 本报告于 10:06 重读该 4 个文件后改写 F01（保留取证 + 残余 2 条），其余受影响面已逐条复核。
> 另：A 报告文末"settings 没有 `contract_enabled` 字段"一句已过时（现 `settings.py:438-441` 已存在并被 `resolve_spec:146` 消费）。

---

## 1. 端到端存在性对齐（任务 1 前半）

取证命令（只读）：

```powershell
# 前端：146 处 api( 调用 → 98 个唯一路径（api() 统一加 /api 前缀，index.html:7831-7835）
[regex]::Matches((Get-Content web\static\index.html -Raw), "api\(\s*'([^']+)'")
# 后端：19 个 APIRouter + main 共 134 个路由
Select-String -Path web\api\*.py,web\main.py -Pattern '@(router|app)\.(get|post|put|delete)\('
```

| 结论 | 数量 | 说明 |
|---|---|---|
| 前端调用但后端**完全不存在**的路径（硬 404） | **0** | 98 个路径逐一命中（含 `/api/logs?...` 动态串：index.html:5805-5808 → logs.py:158 `@router.get("")`） |
| 前端调用但**HTTP 方法**不存在（405 后回退） | **1** | `POST /api/trading/strategies/params`（F12） |
| 后端有、前端从未调用（功能孤岛） | **16** | 见 §2 |
| 字段/契约错位（§3 共 18 条） | **18** | 其中**键名不一致 2 条**（F04 `applied.strategy`、F05 `last_trade`）、**后端有值前端不用 6 条**（F03/F06/F09/F10/F11/F15）、**请求体缺字段 3 条**（F07/F08/F17）、其余为刷新/流程错位（F12/F13/F14/F16/F18） |

**字段名/单位总判**：核心单位口径**全部正确**——后端 `total_return/max_drawdown/win_rate` 是**小数**（`backtest/metrics.py:122-129`），前端 AI 卡 `*100`（index.html:7530-7537）、回测卡 `pct()`（index.html:7837）都是小数→百分比，无一处重复乘除。

---

## 2. 功能孤岛：后端有、前端从没用过（16 条）

| # | 后端位置 | 端点 | 前端取证 | 影响 | 建议 |
|---|---|---|---|---|---|
| O01 | `web/api/backtest.py:907` | `POST /api/backtest/cost-scan` | 全文件无 `cost-scan` | 成本压力测试（费用/滑点 ×N 敏感性）已实现但无入口，用户无法回答"手续费翻倍策略还活不活" | 回测页「工具」并列加一张卡（与 grid-scan 同交互） |
| O02 | `web/api/backtest.py:956` | `POST /api/backtest/portfolio` | 无 `backtest/portfolio`（7956 处 `portfolio/` 是 `/portfolio/summary`） | 多标的组合回测无 UI | 同上，或在「市场」页给组合入口 |
| O03 | `web/api/backtest.py:1012` | `POST /api/backtest/multi-window` | 无 `multi-window` | 多历史窗口稳健性对比无 UI，用户只能单窗口跑一次 | 与 overfit 合并为「稳健性」面板 |
| O04 | `web/api/evolve.py:272` | `GET /api/evolve/versions` | 无 `/versions` | 模型版本列表不可见 | 版本列表并入「持续进化」页 |
| O05 | `web/api/evolve.py:289` | `POST /api/evolve/rollback` | 无 `/rollback`（index.html:5849 只显示 `manual_rollback` 状态文案） | **能看"手动回退"状态，却没有回退按钮** | 状态为 rollback 时给「回退到上一版」按钮 |
| O06 | `web/api/ai.py:888` | `POST /api/ai/auto-optimize` | 无 `auto-optimize` | AI 参数优化入口缺失（`/ai/design-strategy`、`/ai/iterate-strategy` 都在用，唯独它没用） | 确认是否废弃；保留则补按钮，废弃则删路由 |
| O07 | `web/api/factors.py:131` | `GET /api/factors/ic-history` | 无 `ic-history` | 因子 IC 历史曲线拿不到，量化页只能看当前值 | 量化页 IC 卡片加走势 |
| O08 | `web/api/factors.py:1050` | `POST /api/factors/model-factor` | 无 `model-factor` | 模型因子（DRL 输出当因子）无入口 | 与因子库合并 |
| O09 | `web/api/market.py:351` | `GET /api/market/overview` | 无 `overview` | 后端专为"市场页首屏涨跌榜"写的聚合接口没有市场页消费（前端改调 `/tickers?limit=40`，index.html:6998） | 要么用 overview，要么删它（两份排序逻辑） |
| O10 | `web/api/ops.py:54` | `GET /api/ops/overview` | 无 `overview` | 运维总览（引擎活性/告警/行情/日志体积）无页面，排障只能翻日志 | 「系统设置」加"运维"页签，或做成健康页 |
| O11 | `web/api/trading.py:523` | `GET /api/trading/alerts` | 无 `trading/alerts`；前端改从 `/trading/status.alerts` 取（index.html:7973） | 两条路径同源不同形，删一条 | 删端点或让 status 复用它 |
| O12 | `web/api/strategy_repo.py:154` | `GET /api/strategy-repo`（模板仓库 + 分类） | 无（只用 `/all`、`/params`、`/rename`、`/delete`、`/import-pine`、`/pine/{name}`） | 4 个内置模板分类（trend/breakout/mean_reversion/grid）无展示 | 全策略页加「模板库」筛选 |
| O13 | `web/api/strategy_repo.py:271` | `GET /api/strategy-repo/{key}` | 无 | 模板详情不可读 | 随 O12 |
| O14 | `web/api/strategy_repo.py:279` | `POST /api/strategy-repo/apply` | 无 `strategy-repo/apply` | "一键应用内置模板"后端就绪、前端无入口（前端走 `/trading/strategies/select`，语义不同：不注册模板） | 随 O12 |
| O15 | `web/api/drl.py:723` | `GET /api/drl/models/{name}` | 无（只用 `use/evaluate/evaluate_oos/delete`） | 单模型详情（元数据/指纹）不可见 | 模型表行展开时拉它 |
| O16 | `web/api/exchanges.py:95` | `POST /api/exchanges/contract/query` | 无 `contract/query` | 交易所侧合约规格/档位查询无入口 → 用户只能填"维持保证金率"猜 | 合约卡加「查询交易所规格」 |

---

## 3. 字段级错位主表

| # | 位置(前端 index.html 行 / 后端文件:行) | 期望 | 实际 | 影响 | 建议修法 | 严重度 |
|---|---|---|---|---|---|---|
| F01 | index.html:4170（`v-model="ct.enabled"`）、7406-7412（POST body）、4249-4252（状态卡）、7344（"（总开关已关闭，未生效）"）；`web/api/trading.py:244-253`、`265-267`、`141`、`core/contract.py:116-137`、`140-154`、`config/settings.py:438-441`、`engine/trading_engine.py:241-276` | 关闭「合约交易」总开关 ⇒ 引擎/风控/下单全部回落现货 1×，且状态卡与合约卡一致 | **已在 10:04:59 的并行修复中解决**（10:06 复核）：`resolve_spec` 在 `enabled=False` 时恒返回 `1×/cross`（contract.py:146-151）、`allow_short` 加总开关门（contract.py:125-126）、POST 无论开关都热更新（trading.py:265-267）、GET 的 `enabled` 改以 settings 为权威（trading.py:138-141）。修复前：POST 只有 `if enabled:` 才调热更新、`resolve_spec` 不读 `enabled` | 修复前用户以为已关合约、引擎仍按 10× 算强平，而状态卡同时显示"杠杆已生效"——现两卡已同源。**残余 2 条**：①关闭时把 `leverage` 归一成 1.0 并写回 KV（trading.py:247,256-262），前端 `applyContract` 随即把 `ct.leverage` 覆盖成 1（7413）⇒ 重新开启时**上次的 10×/做空配置已被遗忘**，必须重填；②`lifespan` 不把 KV 应用到 settings（只在 `engine.start()` 内，engine:283-288），`trading_auto_start=false` 时先打开合约页会看到 config.yaml 值，且 `/preflight` 用 `settings.contract_leverage` 估算资金（trading.py:359）——同 A#2 | ①关闭时 KV 保留 `leverage_last/short_enabled_last` 或前端在关闭时不覆写 `ct.leverage`（只读展示），重开时回填并提示"原配置 10×"；②启动早期（构造 `TradingEngine` 前）把 `contract_config` KV 应用到 settings，`preflight` 复用同一解析函数 | P0 → **已修复**（残余 P3） |
| F02 | index.html:7626（策略卡「启用」→ `/trading/strategies/select`）、7631（文案自认"接管开关仍为开启"）；`web/api/trading.py:551-557`、`web/api/ai_trading.py:145-157`、`engine/trading_engine.py:296-300` | 手动启用某策略 ⇒ 接管状态同步关闭（或至少状态面板显示真实引擎策略） | `select` 只切引擎、**不清 KV**；`/state` 仍回 `enabled:true, mode:旧模式`；重启时 `if ai.enabled: select_strategy("ai_trader")` 把手动选择**静默覆盖** | AI 页"启用 ai_light"在重启后变回 ai_trader；接管横幅显示"模式 趋势 AI"而引擎跑 ai_light，两个真源。（同 A#3，此处给前端触发点） | `select_strategy` 成功后写 `ai_trading_state.enabled=false`（或 `last_manual_select_at` 参与 restore 比较）；前端 `aiSelectStrategy` 成功后重读 `/state` | **P1** |
| F03 | index.html:7646-7659（只读 `d.applied` / `d.state`）；`web/api/ai_trading.py:186-221` | 展示后端返回的 `warnings[]`（关闭接管但引擎仍跑 ai_trader、标的/周期不生效等 3 类告警） | 响应体有 `warnings`、`effective_symbol`、`effective_timeframe`（ai_trading.py:218-221），前端**一个都没读** | 后端专门为"别让用户误以为已切换"加的告警永远到不了屏幕：用户关掉接管，以为引擎回现货策略，实际仍在 ai_trader | 保存成功后 `if (d.warnings?.length) toast(d.warnings.join('；'),'info')` 并在面板列出 | **P1** |
| F04 | index.html:7658（`applied.strategy`）；`engine/trading_engine.py:2196`、`web/api/ai_trading.py:201` | `applied.strategy` = 引擎实际切到的策略名 | `select_strategy` 返回 `{"name","params","symbols"}`，**没有 `strategy` 键**；`applied` 原样透传 | 提示永远缺"；引擎已切换到 X"这半句，用户无法确认切换真的发生（叠加 F02 时尤其误导） | 前端改 `applied.name`；顺带在 `/takeover` 响应里显式写 `applied_strategy_name` | P2 |
| F05 | index.html:8845-8848（读 `p.last_trade`）、8840（读 `p.last_item.position`）；`web/api/backtest.py:409-410`、`417-422` | 进度里顶层 `last_trade` 存在（`backtest.py:90` 的缓存注释也这么写） | `last_trade` 被塞进 `item["last_trade"]`，顶层只写 `i/n/pct/last_price/kline_history/last_item/running`——**顶层永远没有 last_trade** | 回测实时监控的「最近成交（卖出平仓）」表**永久为空**（`recent_trades` 永不加项），「最近成交盈亏」卡恒为 `-`；用户会误以为回测没成交 | `_PROGRESS[task_id]` 里补 `"last_trade": item.get("last_trade")`（或前端改读 `p.last_item.last_trade`，注意去重键 `ts`） | **P1** |
| F06 | index.html:8934-8962（`btMetrics.cards`）、8948-8952（costNote）；`backtest/_matching.py:122-133`、`web/api/backtest.py:518-520`、`526-539` | 合约回测要能看出"强平 N 次 / 资金费支出 / 杠杆 x / 做空开 / 保证金占用峰值" | 后端把 `liquidations/rejected_margin/margin_used_peak/funding_paid` 写进 metrics，并把 `leverage/contract_short/margin_mode/maint_margin_rate` 写进 `metrics.cost`；前端**全文件 0 次**出现 `liquidations`/`funding_paid`，costNote 只拼 fee/funding/slippage/limit_model | 10× 做空回测与 1× 现货回测的**结果卡长得一模一样**：看不出被强平过、也不知道资金费吃掉了多少；`funding_rate` 只有输入框显示，没有结果回显 | cards 增 2 张：「强平次数」「资金费支出」；costNote 追加 `· {lev}×/{margin_mode}{做空? '·允许做空':''}`；为 0 时灰显 | **P1** |
| F07 | index.html:3433-3455（回测合约 4 字段）、5271（`bt` 对象）；`web/api/backtest.py:141-152` | 回测合约参数与「合约卡」全局口径同源（`maint_margin_rate` 尤其决定强平价） | 表单只有 `leverage/margin_mode/contract_short/funding_rate`，**没有 `maint_margin_rate`** → 恒用后端默认 `0.005`（backtest.py:146），而全局合约卡可改（trading.py:228）；同样从不发 `fee_profile`（backtest.py:152），合约档位费率（OKX mk0.02%/tk0.05%）失效 | 用户在合约卡把 MMR 设成 2%，回测仍按 0.5% 算 → **回测强平价比实盘远 4 倍**；合约回测按现货 0.1% 手续费，成本被系统性高估 | 表单加 MMR 输入（或从 `/trading/contract` 预填+只读）；合约开关打开时自动带 `fee_profile:'contract'` | **P1** |
| F08 | index.html:5271（`bt` 无 `strategy_params`）、8829（`JSON.stringify(bt)`）；`web/api/backtest.py:119`、`494` | 「回测跑的就是实盘正在跑的那套参数」 | `bt` 对象**根本没有 `strategy_params`**（只有 `runFactorBacktest`/`runOverfitForBest` 临时加，index.html:9140/8755）；`/backtest/run` 因此用 `strategy_params={}` ⇒ 策略出厂默认值。而同页的参数扫描却用 `base_params:{...strategyParams}`（8730）——`strategyParams` 已被 `/trading/strategies` 用**当前热更新值**覆盖（trading.py:542-545） | 同一页面两套参数口径：扫描/过拟合用实盘参数，正式回测用出厂默认。用户按回测结论做实盘，实盘跑的是另一套参数；UI 提示"参数跟随策略默认值"（3420）与事实相反 | `runBacktest` 发送前补 `strategy_params:{...strategyParams.value}`（与 grid-scan 同源），或后端缺省时读引擎当前参数 | **P1** |
| F09 | index.html:7518-7520（`aitParamCount`）、4514/4517（"N 项可调参数/参数已就绪"）；`web/api/ai_trading.py:102-120`（每套都带 `default_params` + `param_schema` + `description`） | AI 页能看/改这 4 套策略的参数（页面文案："AI 负责选模式/调参数"、"参数已就绪"） | `param_schema` **完全没用**（只 `Object.keys(default_params).length` 计数）；`description` 也没用（用的是 `desc`）；AI 页没有任何参数编辑入口 | "参数已就绪 12 项"是个空承诺：用户点不进去，也看不到 `mode`、`use_short`、`stop_pct` 当前值；想调只能去全策略页/因子页 | 卡片展开区按 `param_schema` 渲染表单 → `PUT /trading/strategies/params`（注意走 F13 的刷新链）；或把文案改成"参数由 AI 管理" | P2 |
| F10 | index.html:4680-4684、4691-4693（只显示 `degraded`）；`web/api/ai_trading.py:305-340`（`source` 取 `"ai"` 或 `"rules"`、`degraded` 只在异常时非空） | 面板要区分「AI 给出的结论」与「规则降级」 | 前端只渲染 `degraded`；AI 正常返回"无强方向"时后端给 `source:"rules"` 且 `degraded:""`（ai_trading.py:321-326）⇒ 面板**无任何降级标记**，reason 里那句"（规则选模式）"也没被强调 | 用户以为自己看到的是 AI 决策，实际是确定性规则；与后端刻意加的 `source` 字段（注释："此前属虚假归因"）目标相反 | 头部再加一个 pill：`source==='ai' ? 'AI 结论' : '规则降级'`；`degraded` 与 `source` 分开显示 | P2 |
| F11 | index.html:7481（`aitState.last_decision`）、7590（赋值后无任何渲染） | 刷新/重进页面能看到"上次 AI 决策"（决策留痕） | 后端 `/state` 返回 `state.last_decision`（ai_trading.py:353-354），前端读进 `aitState` 后**全文件无消费点** | 刷新即丢决策记录；而 `meta.description` 页面自称"决策留痕"（index.html:4932） | 用 `last_decision` 预填 `aitDecision`（时间戳标注"历史"），避免空白态 | P2 |
| F12 | index.html:7375-7394（先 POST，405 再 PUT）；`web/api/trading.py:560`（只有 `@router.put`） | 契约写 POST，后端就应有 POST | 后端只注册 PUT；回退判定是对 `e.message` 做正则匹配（`405` 或 `Method Not Allowed`），而 `api()` 抛出的是 `d.detail` 文本（index.html:7833） | 每次保存合约都多一次 405 + 一条 WARN 日志；若中间层改写 detail 文案，回退不触发 → 进外层 catch（7420-7423）：**全局配置已落库，UI 却报"保存失败"**，且策略级做空开关没写（同 A#11） | 后端加 `@router.post` alias；或前端直接 PUT 并改契约文档 | P2 |
| F13 | index.html:7793-7797（`setLiveStrategy`）；对照 9133/9479（同类流程都调了 `loadStrategy`） | 任一入口切策略后，`paramSchema/strategyParams` 与引擎同源 | `setLiveStrategy` 只 `currentStrategy.value = name`，**不调 `loadStrategy()`**；`paramSchema/strategyParams` 仍是上一条策略的（7996 只在 loadStrategy 里写） | 实盘页切到 grid/ai_trend 后：①参数扫描 `base_params`（8730）把旧策略参数塞进新策略 → 整组扫描 400 或结果无意义；②`pushContractShort` 按**旧** schema 选键（7380-7386）→ 做空开关可能写到新策略不存在的 `short_enabled` 上，被后端按"未知参数"忽略 | `setLiveStrategy` 成功后 `await loadStrategy()`（与 9133 一致）；或统一封装 `switchStrategy(name)` | P2 |
| F14 | index.html:9255-9262（`labDeployStrategy`）；对照 9129-9133（`useFactorStrategy` 有 `loadStrategy()`） | 部署因子策略后 schema/参数同步 | `labDeployStrategy` 只把 `currentStrategy` 置为 `factor_signal`，**不调 `loadStrategy()`**（`useFactorStrategy` 调了，两个几乎相同的流程不一致） | 部署后参数扫描/合约做空写回继续用旧 schema（同 F13 的两个危害） | 同上，统一封装 | P2 |
| F15 | index.html:4248-4256（只有 `statusLeverage`/`statusLiquidation`）；`engine/trading_engine.py:562`（`protective_stop`）、`569`（`margin_mode`）、`571`（`used_margin`）、`web/api/trading.py:508`（`pending_config`） | 状态卡显示"保证金模式 / 保证金占用 / 保护性止损是否挂着 / 当前展示的是否为未生效配置" | 四个后端字段**前端 0 消费**（grep `used_margin`/`protective_stop`/`margin_mode`/`pending_config` 均无） | ①停引擎时 `/trading/status` 用 KV 覆盖 exchange/symbol/strategy 并置 `pending_config=true`（trading.py:489-517），界面看不出"这是将要用的、不是正在跑的"——正是该端点注释里的误导场景；②无法确认保护性止损是否真的挂上；③全仓/逐仓只能去合约卡看 | 状态条加 `pending_config ? '（未生效配置）'` 角标；合约相关并到同一张卡：`{{leverage}}× · {{margin_mode}} · 占用 {{used_margin}}`；`protective_stop.status` 为假时亮黄点 | P2 |
| F16 | index.html:8581-8585（`selectStrategy`/`saveParams`）；模板 | 策略页有"应用当前策略 / 热更新参数"按钮 | 两个函数**定义后只出现在 setup 返回对象**（9738），模板无任何 `@click` 引用 → 死代码；全站唯一改参数的 UI 只剩"参数扫描应用最优"(8748)、"因子部署"(9130/9260)、"合约做空写回"(7389) | 用户没有通用参数编辑入口（配合 F09：AI 策略参数完全不可编辑）；`PUT /strategies/params` 的 5 个调用点分散在 3 个页面，行为/刷新各不相同（见 §4） | 恢复参数编辑面板（按 `paramSchema` 渲染）并接 `saveParams`，或删除死代码避免误以为有入口 | P2 |
| F17 | index.html:7675-7677（AI 模拟只发 name/symbol/timeframe/limit/start_cash）；`web/api/ai_trading.py:86-94`（`BacktestIn.params`） | 用"当前生效参数"模拟（页面文案："真实历史行情模拟"） | `params` 从不发送 ⇒ 恒为 `{}` ⇒ 跑策略出厂参数 | AI 页模拟结果与引擎当前跑的参数不一致（同 F08 的口径问题，换了个入口） | 前端默认带 `cat.params`（`/catalog` 已返回 `current/params`，index.html:7616 只用了 `current`）；表单给"参数来源：出厂/当前"选择 | P2 |
| F18 | index.html:7413-7417（保存合约后 `pushContractShort` 写策略参数）；`web/api/trading.py:560-562` | 写回策略参数后，页面上的策略参数/schema 与引擎一致 | 写回成功只 `toast`，**不 `loadStrategy()`**；且该写回对内置策略只改内存（重启回退），对动态策略不落库（`/strategies/params` 只热更新当前实例） | 合约卡"允许做空（全局）已开启" + 策略卡"use_short 未勾"并存；重启后策略级做空回退，实盘不再开空且无提示（与 A#4 同一根因，此处给前端刷新缺口） | 写回后 `await loadStrategy()`；跨重启需求走 `POST /strategy-repo/params`（动态策略）或在 UI 明示"仅本次运行" | P2 |

---

## 4. 状态刷新矩阵（任务 5）

轮询只在 dashboard 视图生效（index.html:9635-9636），其余视图**完全依赖动作后的显式刷新**，故下表每一处"漏刷"都会长期停在旧值。

| 动作 | 前端行 | 已刷新 | **漏刷** | 可见后果 |
|---|---|---|---|---|
| AI 页策略卡「启用」 | 7626-7638 | `loadStrategy()`（顶栏芯片+参数）、`loadAiTrading()`（目录 + `/state` 接管/当前策略 + 卡片高亮） | `/trading/status`（引擎状态/杠杆）、`/portfolio/summary` | 引擎若在运行，仪表盘的状态卡/杠杆/告警不刷新；接管状态仍显示 enabled（F02） |
| AI 接管「保存并应用」 | 7646-7660 | `loadStrategy()` + `loadAiTrading()` | `/trading/status` | 顶栏策略名会更新（来自 loadStrategy 7996）；引擎状态卡在 AI 页用的是 `/state.engine_running`，无影响 |
| AI「决策并应用」 | 7690-7702 | `loadStrategy()` + `loadAiTrading()`（仅非 dry_run） | 同 | 同 |
| 合约卡「保存并应用」 | 7406-7419 | `loadAll()`（→ `/trading/status` 杠杆/强平）+ `loadContract()` + 策略参数写回 | `/ai-trading/state`、`loadStrategy()`（F18） | 杠杆/强平会按新口径刷新（10:04 修复后）；但关闭时 `applyContract(d)` 会把 `ct.leverage` 覆盖成 1（F01 残余①） |
| 实盘页策略下拉切换 | 7793-7797 | 仅本地 `currentStrategy` | `loadStrategy()`（F13）、`/trading/status` | 参数扫描/做空写回用错 schema |
| 因子「使用方案」 | 9129-9134 | `loadStrategy()` ✓ | — | 正确范例 |
| 因子实验「部署」 | 9255-9262 | 仅本地 `currentStrategy` | `loadStrategy()`（F14） | 同 F13 |
| 参数扫描「应用最优」 | 8748-8750 | 本地 `strategyParams` ✓ | `/trading/strategies`（无需）、`/trading/status`（不影响） | 无（但回测仍不读它，见 F08） |
| 顶栏策略名双源 | 7960（`/trading/status.strategy`）、7996（`/trading/strategies.current`） | 两者都写 `currentStrategy` | — | 二源不同步时会闪回（AI 页切策略只走 7996；5s 轮询只在 dashboard 走 7960） |

---

## 5. 分项核对（任务 2/3/4 的结论）

**AI 交易板块（任务 2）** — 字段与单位**基本全对齐**，缺的是"用起来"：

- `catalog.strategies[].default_params` ✅ 有且被计数（7518）；`param_schema` ⚠️ 后端有（ai_trading.py:110）前端不用（F09）。
- `state.state.enabled/mode/updated_at/last_decision` ✅ 键名全对（7586-7590 vs ai_trading.py:147-157）；`last_decision` 未渲染（F11）。
- `backtest.metrics.{total_return,max_drawdown,total_trades,win_rate,final_equity,sharpe}` ✅ 全对齐，**小数语义正确**（前端 ×100，7530-7542 vs metrics.py:122-136）；`equity_curve` 是 `list[float]`（fast_engine.py:206 + `metrics.py:150` 签名），前端 `Number(raw[i])` 可正常成图（7545-7550）。
- `decision.mode/reason/degraded` ✅ 键名对；`source` 未展示（F10）；`applied.strategy` 键名错（F04）。
- `takeover` 的 `warnings/effective_symbol/effective_timeframe` 未展示（F03）。

**合约/做空卡（任务 3）** — 读的字段**全部存在**：`enabled/leverage/margin_mode/maint_margin_rate/short_enabled/spec/liq_hint`（index.html:7356-7366 vs trading.py:133-155），无一处读空；`maint_margin_rate` 单位是小数、显示时 ×100（7336-7345），与后端 `[0,0.5)` 口径一致。保存后**确实**会 `loadAll()` 刷新 `/trading/status` 的 `leverage`/`liquidation_price`（7417 → 7955 → 7968-7971）。总开关语义已在 10:04:59 修复（F01），剩余三条：关闭时表单值被归一覆盖、重开需重填（F01 残余①）、写回策略不刷新（F18）、`margin_mode/used_margin` 不展示（F15）。

**回测表单（任务 4）** — 字段名**完全对齐**：`leverage/contract_short/margin_mode/funding_rate` 与 `BacktestRequest` 同名同义（index.html:5271/8737/8765 vs backtest.py:141-146）。错位在**缺字段**：`maint_margin_rate`（F07，后端有前端不发）、`strategy_params`（F08，后端有前端不发）、`fee_profile`（F07）。返回的 `metrics.liquidations/funding_paid` **前端一处都没有展示**（F06）。

---

## 6. 最值得先修的 3 条

> 排除项：原第一优先「合约总开关不生效」已在 10:04:59 的并行提交修复（见 F01），只留两条 P3 残余，
> 不再占用优先级；下面 3 条都发生在 **前端消费侧**，后端数据都已在，改动小、收益直接。

1. **F08 + F06 回测与实盘"参数/口径分叉"，而回测卡片还看不出来（P1）**
   `runBacktest` 从不发 `strategy_params`（用出厂参数），同页的参数扫描却发实盘参数（8730），
   于是"扫描出来的最优参数"与"正式回测"跑的不是同一套；合约回测的强平次数/资金费/杠杆连展示位都没有。
   两条合起来使"回测结论"不能用于实盘决策。修法：`runBacktest` 补 `strategy_params:{...strategyParams}`（与 8737 对齐）
   + `btMetrics.cards` 增「强平次数/资金费」、`costNote` 带 `N×/margin_mode/做空`（后端字段全在，见 F06）。

2. **F02 + F03 AI 接管状态机与告警通道断链（P1）**
   手动选策略不清 `ai_trading_state`（重启被 ai_trader 夺回），后端为此写的 `warnings` 前端一个都不显示，
   `applied.strategy` 键名又错 ⇒ 用户在 AI 页做的每次选择都可能被静默推翻且无提示。
   修法三行：`select` 时写 `enabled:false`；`if (d.warnings?.length) toast(...)`；`applied.name`。

3. **F05 回测实时监控的"最近成交"永久为空（P1，最容易修）**
   后端把 `last_trade` 放在 `last_item` 内（backtest.py:409-410），前端读顶层 `p.last_trade`（8845）⇒
   `recent_trades` 永不加项，成交表空、"最近成交盈亏"恒 `-`。用户会误判"回测没有成交"。
   修法：`backtest.py:417-422` 补 `"last_trade": item.get("last_trade")`（或前端改读 `p.last_item.last_trade`）。

**同批建议（顺手，不单列）**：F07（回测表单缺 `maint_margin_rate`/`fee_profile`，强平价与实盘差数倍）、
F13/F14（两处切策略漏 `loadStrategy()`，三行修完）。

---

## 附：审计边界

- 仅静态阅读（Python/HTML/JS 源码）；未启动服务、未跑构建、未发请求，故"运行时才暴露"的问题（如 405 具体文案）按代码路径推断并标注。
- `web/static/index.html.bak_*`（27 个历史备份）未纳入统计，避免旧代码污染结论。
- 未审计：`web/api/drl.py`、`factors.py`、`ai.py` 的深层业务字段（体量大且不在本次 5 项范围内），仅做了路径存在性与其对外 `return` 键名抽查（`/drl/combo/apply→strategy`、`/factors/lab/deploy→params/mode`、`/evolve/factor/deploy→name/version` 均对齐）。
