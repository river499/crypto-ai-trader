# 集成审计 A：配置/开关"该贯通却断链"清单

审计时点：2026-10-20 10:00（Asia/Shanghai）。只读审计，未改任何代码。

> **并发变更提示（重要）**：审计过程中 `engine/trading_engine.py` 在 09:57:25 被并行修改
> （新增公开 `apply_contract_config()`、`_restore_contract_and_ai_state()`，并新增
> `tests/test_engine_interconnect.py`）。本报告按该版本（sha256 `032481A0…7BCEBF4`）审计：
> "引擎没有 `apply_contract_config`"、"重启不恢复 contract_config / ai_trading_state"这两条
> **已被并行修复**，不再列入；下面列的是修复后仍存在的断点，其中 #1 是新代码留下的核心缺口。

## 断点清单

| # | 位置(文件:行) | 该通到哪 | 现状 | 影响 | 建议修法 | 严重度 |
|---|---|---|---|---|---|---|
| 1 | `web/api/trading.py:262-265`、`engine/trading_engine.py:252-262`、`core/contract.py:137-144` | 总开关 `enabled=false` ⇒ 全链路回落现货 1×（spec/风控/下单/纸面） | POST 只有 `if enabled:` 才调热更新（trading.py:263）——**关闭时引擎完全不动**；`apply_contract_config` 里 `enabled` 仅作 `short_enabled` 缺省回退（engine:260-261），不参与 leverage/margin_mode；`resolve_spec` 根本不读 `enabled`（contract.py:139-144），`settings` 也没有 `contract_enabled` 字段（settings.py:432-442） | 关闭后 `order_manager._is_contract_mode()` 仍因 `self.spec.is_contract`（order_manager.py:784）为 True 而**继续走永续下单**，`risk` 仍按 10x 闸门（risk.py:154-160）。同一页面自相矛盾：状态卡"杠杆 10× / 杠杆已生效"（index.html:4251-4252）vs 合约卡"（总开关已关闭，未生效）"（index.html:7344） | 把 `enabled` 变成权威门：`enabled=false` 时强制 `MarginSpec(1.0,"cross")`（或 `resolve_spec` 内读 `contract_enabled`）；POST 去掉 `if enabled:`；KV 恢复时同样以 enabled 决定生效 spec；补"关闭即回现货"测试 | **P0** |
| 2 | `web/api/trading.py:133-152`（137 `spec=resolve_spec(settings)`、138 `enabled` 取 KV）、`engine/trading_engine.py:275-299`、`web/api/trading.py:356-357` | 冷启动后 GET/预检与"将生效值"同源 | 进程重启后 `settings` 回到 config.yaml（leverage=1），KV 仍是 10；`GET /contract` 返回 `enabled=true` + `leverage=1.0`（同一响应两个真源）；KV→settings 的恢复只在 `engine.start()` 内（engine:455） | 面板显示"已开启但现货 1×"；用户此时点保存会把 KV 里 10x **覆写成 1x**。`/preflight` 用 `settings.contract_leverage`（trading.py:357）估算 `order_value=equity*size*lev`（406-407）：10x 场景低估 10 倍，可能误报"资金与最小下单额自洽"失败而**阻断实盘启动** | lifespan 里在 `TradingEngine` 构造前把 `contract_config` KV 应用到 settings（与代理覆盖 `_load_proxy_override` 同型）；或 GET/preflight 统一用"KV 覆盖后的 spec"；加"冷启动 GET==KV"测试 | **P1** |
| 3 | `engine/trading_engine.py:291-297`、`web/api/trading.py:291-292`、`web/api/trading.py:549-555`、`web/api/ai_trading.py:188-202` | AI 接管状态与"实际将启动的策略"同一真源 | 只要 KV `ai_trading_state.enabled=true`，每次 `start()` 都无条件 `select_strategy("ai_trader")`（engine:294）；而手动 `/strategies/select` 不清理该 KV（trading.py:549-555）；preflight 仍按 `live_trading_config.strategy` 做草稿/周期门（trading.py:291-292） | 用户 takeover 后手动切回 `dual_ma`/`evolve_combo`，**重启被静默夺回 ai_trader**；preflight 检查的是策略 A、实际启动策略 B（草稿门/周期一致性门可能漏检或误拦） | 策略选择处同步接管开关（select 时写 `enabled:false`），或 restore 用 `updated_at` 与 live 配置比对；preflight 复用同一个"解析将启动策略"的函数（含 AI 覆盖） | **P1** |
| 4 | `engine/trading_engine.py:2194-2201` vs `2240-2268` | 参数热更新 ⇒ 引擎行为立即变化且重启保持 | `update_strategy_params`（PUT `/strategies/params`）只 `update_params`；只有 `apply_strategy_params` 做 `_sync_hub_ma_periods()`（2254-2255）与 `_persist_applied_params()`（2266-2267）；update 路径也不调 `_apply_contract_spec()` | dual_ma 改 `fast_period/slow_period` 后行情中枢仍用旧周期（`ws_market.py:197-209` 重建计算器；`dual_ma.py:75` 读 `ind["ma_fast"]/["ma_slow"]`）→ **信号不变**，但 UI 弹"参数已热更新"（index.html:8583）；动态策略参数在切走再切回时被 `_DYNAMIC` 的旧值重建（`strategies/__init__.py:226`）或重启回退；改 `short_enabled` 后 `paper_account.short_enabled` 不重算（纸面门见 `order_manager.py:186`） | 两个入口合并成一个实现：锁内 update 所有 symbol + `_sync_hub_ma_periods` + `_apply_contract_spec`，锁外 `_persist_applied_params`；补"改 MA 周期后中枢指标变化"测试 | **P1** |
| 5 | `engine/trading_engine.py:2250-2256` | 参数热更新覆盖**每个 symbol** 的克隆实例 | `apply_strategy_params` 只改 `self.strategy`（主标的）；`update_strategy_params`（2198-2200）才循环 `self.symbols`；AI 接管/参数优化走的是前者（`ai_trading.py:131-136`、`trading_engine.py:1685/1690`） | 多标的时副标的 `self.strategies[sym]` 保持旧参数，同一策略在主/副标的行为不一致且无任何提示；"已应用"只对主标的成立 | 循环 `self.symbols` 更新并返回按标的的实际生效值；或明确只支持单标的并在 API/UI 报错 | **P1** |
| 6 | `core/contract.py:116-134`、`engine/trading_engine.py:258-261`、`index.html:4172-4177` | 「合约交易」与「允许做空」做 AND | `allow_short` 只看 `contract_short/strategy_short_enabled`，不看 `enabled`；POST 允许 `enabled=false + short_enabled=true`；`apply_contract_config` 在该组合下仍把 `contract_short` 置 True | 合约卡显示"关闭"，实际仍可开空且 `order_manager` 走永续下单路径；与卡片文案"关闭时任何策略都不会开空"直接矛盾 | `allow_short` 增加 `enabled` 门；或 POST 在 `enabled=false` 时强制 `short_enabled=false` 并回显 | **P1** |
| 7 | `engine/risk.py:144-152、577、590`、`engine/trading_engine.py:567-568`、`index.html:4253-4256` | 强平价/保证金随仓位实时反映 | `_last_liquidation_price`/`_last_used_margin` 只在 `_contract_guards` **新开仓**路径写入（risk.py:577/590），平仓或仓位归零无任何重置 | 首笔杠杆开仓后，空仓期间状态卡永久显示一个旧强平价（与 engine.py:561 注释"无仓位=0/None"不符），误导风险判断 | 仓位归零/平仓成交时清空这两个字段；或 status 判断当前持仓为 0 时直接返回 None | P2 |
| 8 | `web/static/index.html:4249-4256`、`engine/trading_engine.py:565` | `/api/trading/status` 的杠杆/强平价/**保证金模式**都要显示 | 后端返回了 `margin_mode`（engine:565），前端只消费 `leverage`/`liquidation_price`（index.html:7968-7971），全文件没有 `st.margin_mode` 的消费点 | 用户无法在状态卡确认全仓/逐仓；只能看合约卡的 `spec`，而重启窗口下 spec 可能来自另一个真源（见 #2） | 加"保证金模式"卡片，或并入杠杆卡 sub 文案 | P2 |
| 9 | `drl/evolve_engine.py:5023、5029、5048`、`config/config.yaml:1-2`、KV `live_trading_config`（实测 `okx`/`ETH/USDT`/`5m`） | 训练/OOS 取数与实盘同交易所 | evolve 取数用 `settings.default_exchange`（5039 `cache_key`、5048 `load_klines_cached`；`default_symbol` 仅在调用方未传时兜底，5023），而实盘交易所来自 KV（`trading_engine.py:340`）；`_load_live_config` 不回写 settings | 训练/因子/长窗回放用 binance 数据，实盘在 OKX 下单（标的目前显式传入，只有交易所漂移）；跨所价差/缺失会让模型口径与实际成交环境不一致 | 启动时把 KV 的 exchange/symbol/timeframe 写回 settings（单一真源），或 evolve 直接读 live config/引擎实例 | P2 |
| 10 | `config/settings.py:434-442`、`engine/trading_engine.py:280-288` | 合约配置只有一个真源 | 现在有 3 份：config.yaml/.env 的 `contract_*`、KV `contract_config`、运行时动态属性 `contract_enabled`。每次 `start()` 用 KV 覆盖 settings，即使运维在 .env 显式配了值；GET 不返回来源 | 改 config.yaml 的 `contract_leverage` **无声无效**（被 KV 覆盖），排查时无法判断生效值来自哪 | 响应增加 `source`，或 KV 只存"UI 覆盖"并在 .env 显式配置与 KV 冲突时告警 | P2 |
| 11 | `web/api/trading.py:558`（只有 `@router.put`）、`index.html:7389-7394` | 契约里的 `POST /api/trading/strategies/params` 可用 | 后端只注册 PUT；前端先发 POST 吃 405 再回退 PUT（注释自认"契约写的是 POST"） | 按契约用 POST 的外部调用方 405；回退依赖错误文案含 `405/Method Not Allowed`，若代理改写文案则**策略级做空开关静默未写** | 加 POST alias，或前端直接 PUT 并修正契约文档 | P2 |
| 12 | `engine/trading_engine.py:241-273`、`engine/trading_engine.py:658-665` | 热更与 K 线处理互斥 | `apply_contract_config` 不持 `_strategy_lock`，逐字段写 settings（253-261）再逐属性注入（`_apply_contract_spec` 216-238）；K 线路径持 `_strategy_lock`（658-665） | 一根 K 线可能同时看到"新 leverage + 旧 margin_mode/spec"，下单与风控各读一半，产生混合口径的订单 | 热更持 `_strategy_lock` 执行；注意与交易所 await 的锁顺序（锁内不 await 网络） | P2 |
| 13 | `core/contract.py:44-54` | 非法合约配置要显式失败 | `MarginSpec.__post_init__` 对 NaN/越界 `mmr`（49-52）、未知 `margin_mode`（53-54）**静默回落默认值**，无日志；settings 没有 validator | config.yaml 把 `contract_maint_margin_rate` 写成 `5`（而非 0.005）或 `margin_mode: ioislated` → 实际按默认跑，用户以为改了 | settings 加 `field_validator`（`0<=mmr<0.5`、mode∈{cross,isolated}），非法启动即 WARNING/报错——与 `detect_legacy_param_keys` 的"必须喊出来"原则一致 | P2 |
| 14 | `web/api/trading.py:262-267`、`index.html:7419` | 热更新失败要告知用户 | `_apply_engine_contract_config` 返回 bool 但被丢弃，异常只 `log.warning`（trading.py:185-187）；响应无 `hot_applied` | 交易所 `set_leverage` 失败/引擎异常时，UI 仍弹"合约设置已保存并应用"，用户以为杠杆已切到交易所侧 | 响应加 `hot_applied`/`warning` 字段，前端按结果给 warning toast | P2 |

## 附：`live_trading_config` / `paper_trading_config` 与 `settings` 的字段重叠（对应任务第 4 点）

| 重叠字段 | settings | KV | 谁覆盖 | 是否有漂移 |
|---|---|---|---|---|
| exchange / symbol / timeframe / strategy / symbols | `default_exchange/default_symbol/default_timeframe/default_strategy` | `live_trading_config` | 引擎启动时 KV 覆盖 `self.*`（`trading_engine.py:340-372`），不回写 settings | **有**：训练/取数仍读 settings.default_*（见 #9） |
| start_cash | `default_start_cash` | `live_trading_config.start_cash`（live/simulated）、`paper_trading_config.start_cash`（paper） | 按模式取 KV（`trading_engine.py:381-392`；`live.py:151` 展示同口径） | 无（`/live/status` 与引擎同源）；`/trading/status` 不返回 start_cash，无展示冲突 |
| slippage / trade_on_open / fee_rate | `paper_slippage`、`trade_on_open` | `paper_trading_config` | KV 覆盖 `self.paper_slippage/self.trade_on_open`（387-400），**任何模式都覆盖** | 无行为漂移；但 settings 值只在 KV 缺失时生效，config.yaml 改动会被 KV 静默压掉（同 #10 模式） |
| paper/live 模式 | `paper_trading` | `trading_mode` | `mode` 覆盖 `self.paper`（`trading_engine.py:336-376`） | 无（仅 `__init__` 到 `_load_live_config` 之间是 settings 值） |
| 合约 4 字段 | `contract_leverage/contract_short/contract_margin_mode/contract_maint_margin_rate` | `contract_config` | 引擎每次 `start()` 用 KV 覆盖 settings（280-288）；`enabled` 只存在于 KV+动态属性 | **有**（#1/#2/#10） |

## 任务逐项结论（速查）

1. **settings.py 4 个新字段**：字段本身齐全（`settings.py:434/438/440/442`），但**没有 `contract_enabled` 字段**——"总开关"不在 settings 里，只能存在于 KV + 运行时动态属性，且 `resolve_spec` 不读它（#1/#10）。
2. **`POST /api/trading/contract` → 运行中引擎**：09:57 新增的 `apply_contract_config` 已让"开启/改杠杆"即时生效（`engine/trading_engine.py:241-273`）；**关闭时不生效**（`web/api/trading.py:263` 的 `if enabled:`），失败也不回传（#1/#14）。
3. **`ai_trading_state` → 引擎重启**：已会自动应用（`engine/trading_engine.py:291-297`）；但该状态与手动选策略、preflight 之间没有一致性维护（#3）。
4. **`live_trading_config` vs settings**：见上表；真正会改变行为的漂移是训练/取数交易所（#9）与合约配置三真源（#10）。
5. **策略参数热更**：`update_strategy_params` 覆盖所有 symbol 但不同步 MA、不落库（#4）；`apply_strategy_params`（AI/迭代路径）只改主标的（#5）。
6. **前端合约卡 / status 新键**：`ct-` 卡读写链路正常；status 的 `leverage`/`liquidation_price` 已显示，**`margin_mode` 未显示**（#8），且强平价快照平仓后不复位（#7）。

## 最值得先修的 3 条

1. **#1 总开关 `enabled` 没有任何执行权（P0）** —— 用户点"关闭合约"后仍以 10x 永续下单、
   仍可开空，而且同一屏两块卡片给出互斥结论（"杠杆已生效" vs "未生效"）。这是唯一会
   直接造成非预期真实仓位/杠杆的一条，改动面却很小：让 `resolve_spec`/`apply_contract_config`
   尊重 `enabled`，POST 去掉 `if enabled:` 的跳过热更新。
2. **#2 冷启动窗口 GET/preflight 两真源（P1）** —— 重启后（引擎尚未 start）面板显示
   "已开启但 1×"，用户一次保存就把 KV 里的 10x 覆写成 1x；`/preflight` 又用 1x 估算下单额，
   会把"10x 下完全够最小下单额"的实盘误判为资金不足而阻断。修法单一：lifespan 里先恢复
   contract KV 到 settings（与代理覆盖同型），GET/preflight 自然同源。
3. **#3 AI 接管 KV 在重启时夺回策略（P1）** —— 手动切回 dual_ma/evolve_combo 并不会清
   `ai_trading_state.enabled`，下次启动被静默切回 ai_trader，而 preflight 检查的仍是
   live 配置里的另一个策略：既换掉了用户的选择，又让启动前检查失去意义。

> 紧随其后：#4（PUT 参数热更新不同步 MA/不落库，"热更新"只是显示更新）与 #6（合约关闭
> 仍允许做空）——两者都属于"看着生效、实际没生效"，建议与 #1 同一批修。
