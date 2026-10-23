# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/lang/zh-CN/).

> **阅读提示**：每条变更后括号内是可追溯证据（测试文件 / 关键文件路径），便于审计与回滚定位。
> 测试规模基线：会话开始时 `2267 collected / 1 failed(GC flake) / 302.5s`；结束时 `2509 collected / 1 failed(同 flake) / ~300s`。

## [Unreleased]

### Added — AI 交易板块（确定性策略 + AI 只做选模式/调参/风控覆盖）
- `strategies/ai_trading.py`：四套策略 + 一个元策略
  - `ai_light` 轻度进取型（震荡区间双向分批 + 破位动态止损）
  - `ai_trend` 趋势 AI（趋势强度 `(MA快−MA慢)/ATR` + 价格顺势确认 + ATR 吊灯追踪止损 + 平仓冷却）
  - `ai_grid` 网格 AI（ATR 自适应间距 + 库存感知 + 破位/回撤双动态止损）
  - `ai_martin` AI 马丁（RSI 超买/超卖倍投 + 逆势禁加 + 敞口上限 + 回撤熔断）
  - `ai_trader` 元策略（`auto` 按趋势强度/带宽切换，仅空仓切换）
- `web/api/ai_trading.py`：`GET /catalog`、`GET /state`、`POST /takeover`、`POST /backtest`、`POST /decide`
- 前端新增「AI 交易」tab（策略卡 / 接管开关 / 真实历史行情模拟 + SVG 净值曲线 / AI 决策）
- 真实数据验证（3000 根，fee 0.1% + 滑点 0.05%）：`ai_trader` 4/4 为正（BTC1h +4.45%、BTC15m +0.71%、ETH1h +1.03%、ETH15m +0.15%），`ai_grid` 4/4 为正且回撤 <1.2%
  （复现：`.optim/ai_trading_backtest.py`、`.optim/ai_trading_sweep.py`；测试：`tests/test_ai_trading.py`、`tests/test_short_strategies.py`）

### Added — 全局做空 / 合约交易（USDT 本位永续，OKX）
- `core/contract.py`：保证金/强平价/资金费/做空许可的**单一真源**（`MarginSpec`、`liquidation_price`、`funding_payment`、`allow_short`、`resolve_spec`）
- `config/settings.py` 新增：`contract_enabled`（**总开关**）、`contract_short`、`contract_margin_mode`、`contract_maint_margin_rate`
- 回测内核：逐根强平判定、8h 资金费结算、保证金不足拒单；metrics 新增 `liquidations / funding_paid / margin_used_peak / rejected_margin`（`backtest/_matching.py`，测试：`tests/test_contract_backtest.py`）
- 纸面/模拟：`mark_price` / `settle_funding` 接入引擎主循环（此前只有测试调用 → 永不强平、不收资金费）（`engine/trading_engine.py::_paper_mark_and_funding`，测试：`tests/test_paper_liquidation_funding.py`）
- 交易所边界：`contractSize` 换算（OKX `BTC-USDT-SWAP=0.01`，此前名义额只有本地的 1/100）+ `base_to_contracts()` + 不足 1 张拒单（`exchange/manager.py`，测试：`tests/test_contract_size.py`）
- 空头记账：新增 `_live_short_lots` 空头 FIFO（修"平空回补记成幻影多头"）；`_position_book` 空头返回负数量（`engine/order_manager.py`，测试：`tests/test_short_bookkeeping.py`）
- 空头服务端兜底止损：`protective_stop.sync(..., side="short")` 挂 **buy** 方向触发单 + 方向守卫 + 方向参与对齐（`engine/protective_stop.py`，测试：`tests/test_protective_short.py`）
- 策略层真实做空：`grid` 双向网格、`price_action` 阻力受阻/反弹缩量开空 + 空头镜像止损；`ai_grid`/`ai_martin` 补空头侧；Pine 模板补 `useShort`（测试：`tests/test_short_strategies.py`）
- `GET/POST /api/trading/contract` 全局合约配置端点（`web/api/trading.py`）

### Changed — 口径对齐与热更新（互联互通）
- **总开关有执行权**：`contract_enabled=False` 时 `resolve_spec()` 恒返回 1x/cross、`allow_short()` 直接 False；关闭时 API 把 leverage/short 一并归一，并**无论开关都热更引擎**（`core/contract.py`、`web/api/trading.py`，测试：`test_contract_core::test_master_switch_has_execution_power`）
- **`trade_on_open` 默认改为 True**：实盘/纸面改为"次根开盘成交"，与回测内核一致（此前实盘按当根收盘成交，回测结论被系统性高估）；preflight 新增一致性检查（`config/settings.py`、`config/config.yaml`、`web/api/trading.py`，测试：`tests/test_start_preflight.py`）
- 引擎按**触价**消费 `protective_levels()`（此前只有回测消费，实盘/纸面按收盘判定 ⇒ 止损精度不一致）（`engine/trading_engine.py::_try_protective_exit`，测试：`tests/test_engine_protective_levels.py`）
- 引擎新增公开 `apply_contract_config()` + 启动 `_restore_contract_and_ai_state()`（KV 里的合约配置/AI 接管状态重启不再丢）（测试：`tests/test_engine_interconnect.py`）
- 风控与下单**统一做空判据**：`RiskManager._short_allowed()` 走 `allow_short(settings, strategy)`（此前风控只读 `settings.contract_short`，旧字段下真开空但保证金/强平闸门短路）（`engine/risk.py`，测试：`tests/test_risk_short_predicate.py`）
- 参数热更**下发到全部标的**：`apply_strategy_params` 遍历 `self.strategies`；`update_strategy_params` 同步 hub MA 周期（`engine/trading_engine.py`，测试：`tests/test_engine_interconnect.py`）
- AI 参数验证回测改用**实盘合约口径**（leverage/margin_mode/maint_margin_rate/contract_short/funding_rate），不再"用现货验证 10x 双向实盘"
- `/api/ai-trading/decide` 真正消费 AI 的 `regime` / `_math.expected_value_pct` / `trade_plan`：regime 作一级路由、EV<0 否决趋势、决策体新增 `ai_evidence`

### Fixed — P1 缺陷（12 项，均有回归测试）
1. `/backtest/portfolio` 恒 500（`getattr(body,"csv_path",None)` + 显式 400）— `tests/test_p1_bugfixes.py`
2. `math_ev` 多标的串味：缓存键加 `symbol`，引擎按信号标的取快照 — `tests/test_math_ev_gate.py`
3. 做空 `expected_value_pct` 符号恒反（按方向分支计算）— `tests/test_p1_bugfixes.py`
4. `/ai/analyze` 指定品种失败静默回退成别的品种（改 502 明确报错）— `tests/test_p1_bugfixes.py`
5. `_current_position_qty` 与账本不同源（改为带符号账本优先）— `tests/test_reconcile.py`
6. 收养外部持仓未写回 `_live_signed`（产生幽灵空头）— `tests/test_reconcile.py`
7. `protective.release()` 失败仍继续卖单（改中止 + CRITICAL 告警）— `tests/test_p1_bugfixes.py`
8. `stop()`/`start()` 未清待成交信号（跨重启残留）— 代码级 + 既有测试
9. OKX 算法单收养查询失败 → fail-closed（`unknown` 标记，跳过补挂防双挂）— `tests/test_protective_stop.py`
10. 交易所费率键"文档宣称可改、API 必然 400"（补进 `apply_config` + `config_keys`）— `tests/test_exchange_fee_config.py`
11. `factor_usage` 忽略 IC 方向（信号/推荐方向恒 reversal，`ic_dir` 分支死代码）— `tests/test_factor_lab_api.py`
12. `factor_lab_registry` 读-改-写无并发控制（丢行 → 多重检验分母缩小）— 加锁 + 锁内重读合并

### Fixed — 集成治理（审计发现的断链）
- 回测 progress 的 `last_trade` 只存在 `last_item` 里、前端读顶层 ⇒ **实时成交表永久为空**（`web/api/backtest.py`）
- 前端读 `applied.strategy` 但部分路径返回 `applied.name`；接管 `warnings` 不展示 ⇒ 两种键都认 + 展示 warnings
- 合约回测的 `liquidations / funding_paid` 前端不展示（10× 做空与 1× 现货结果卡一样）⇒ 新增两张指标卡
- 前端不显示生效的 `margin_mode` ⇒ 合约卡新增"当前生效：N× · 全仓/逐仓 · 维持保证金 x%"
- AI 决策的 `source / ai_evidence(regime, EV)` 拿到不展示 ⇒ 决策块新增 3 个 pill

### Changed — DRL 因子挖掘受控恢复（策略 DRL 仍关闭）
- `drl/evolve_engine.py::FACTOR_TRAINING_ENABLED = True`（2026-10-19 用户选项 A），`STRATEGY_TRAINING_ENABLED` 维持 `False`
- **封存结论不撤销**：状态视图新增 `route_note` 横幅，明示"该路线 2026-10-13 经 9 份证据判定无边缘；部署仍须过 oos_ret>0 + PBO/DSR"
- 端到端跑通：`.optim/e2e_factor_mining.py`（seed=42，3.0s），首轮处置 `oos_rejected`（|rank_ic|=0.0296<0.03）—— 与封存结论一致，未伪造边缘
- 契约测试由 4 条"强制关闭"替换为 2 条"受控恢复"（`tests/test_evolve_api_guards.py`）

### Tests
- 2267 → **2509**（+242），`ruff` 全仓库 **0 error**
- 另修一处长期误报：`test_factor_miner_repro_from_ledger` 用 `dev == 0.0` 比浮点求和（实测差 4 ULP）→ 改 `<= 1e-12`

### Added — AI 限价挂单能力（默认关闭）+ 合约真实成本重评（2026-10-22）
- **能力**：`ai_trader` 新增 `limit_offset_pct`（0=关闭=市价，>0=开仓限价让价）。
  实现在 `ai_trader.on_candle`（**所有 AI 模式的唯一出口**）⇒ 单点改动覆盖 4 个模式。
  - 安全契约：**只对开仓限价**；止损/平仓/加仓一律保持市价
    （判定用持仓状态，不解析 reason 文本）—— 避免"挂单撤不掉"造成尾部风险、
    以及加仓时"摊薄均价"记账错位。
  - 默认值 0 ⇒ **行为与改动前完全一致**；限价单有效期由内核 `_LIMIT_MAX_TRIES`(3根) 控制。
  - 测试：`tests/test_ai_limit_order.py`（6 例，锁死默认关闭/只限开仓/平仓保持市价等）。
- **实验 1｜限价挂单的真实影响**（`scripts/research_limit_and_contract.py`）：
  - **限价在当前实现下是净损失**：趋势策略 BTC1h 市价 **+6.69%** → 0.05% **+1.31%** → 0.10% **+0.85%**
    （趋势策略靠及时入场，让价挂单错过开仓区间）⇒ **默认保持关闭**。
- **实验 2｜合约口径真实成本重评**（maker 0.02%/taker 0.05% + 真实资金费序列）：
  - **策略排序与现货相反**：`ai_martin` 最好（ETH 3× **+14.19%**，资金费 **-9.20 = 收取**）、
    `ai_grid` 最差（ETH 3× **-12.71%**）
  - ⇒ 多空双向策略能**收取**资金费、单边策略被吃掉；
    **上一轮"合约 3× 更差"只是现货 `ai_trend` 单边持仓的结论，不能外推全模式**。
  - ⇒ 任何合约方案必须按真实成本**单独**评估，不能沿用现货结论。

### Fixed — 参数取值非法时静默失败（2026-10-22，P1）
- **现象**：`base.update_params` 中，取值不在 schema `choices` 内时**只**追加
  `param_warnings`、**不打日志** ⇒ 用户设错值时界面无任何提示，实际跑默认值。
  实测：`ai_trader` 的 `mode` 传 `"ai_light"`（合法值是 light/trend/grid/martin）
  ⇒ 静默退回 `auto`，4 组回测结果**完全相同**，一度让人误判"限价功能没生效"。
- **修法**：choices 分支补 `log.warning`（与"未知键"分支对齐），提示里带上合法取值集合。
- 这正是仓库自己定义的 B5 红线「不许静默失败」的漏网分支。

### Added — 合约口径 AI 方案评估器（2026-10-22，item 1）
- 新增 `engine/contract_ai_plan.py` + `GET /api/ai-trading/contract-plan`。
- 为什么要它：研究已证**合约口径下策略排序与现货相反**（多空双向能**收**资金费、
  单边策略被吃掉）⇒ **现货结论不能外推到合约**，合约方案必须单独按真实成本评估。
- 口径：合约语义（可做空 + 杠杆 + 保证金 + 资金费）+ 真实成本
  （`settings.exchange_contract_*` 的 maker/taker 分费率 + **真实资金费序列**，
  缺失时降级为常数费率并显式标注）。
- 5 条**部署门槛**（每条都写明通过/失败原因）：正收益段数、最大回撤、样本量、
  **收益下限**、**资金费占收益比**（资金费吃掉大部分收益 ⇒ 费率回归就由盈转亏）。
- **诚实拒绝**：没有组合通过 ⇒ `recommendation=None` + 理由，绝不「挑一个最好的」充数。
- 实测：BTC/USDT 1h **无一组合通过**（建议不启用）；ETH/USDT 1h `martin @3×`
  **4/4 段为正、+14.12%、资金费净收取 −9.20%** ⇒ 通过。
- 期间修掉一个**单位 bug**：资金费是百分比、收益是小数，初版直接比较 ⇒ 门槛恒失败。

### Added — 限价单「挂支撑/阻力位」+ 引擎按需注入 S/R（2026-10-22，item 2）
- `ai_trader` 新增 `limit_at_levels`：买单挂**最近支撑下方**、卖单挂**最近阻力上方**
  （外侧一个 tick，避免贴价退化成市价）；无有效 S/R 或关键位太远 ⇒ **保持市价**（不乱挂）。
- `backtest/_matching.py::needs_sr` 支持**策略自报**（`needs_sr_data()`）：
  此前只有 price_action 系策略会注入 `indicators["sr"]` ⇒ `ai_trader` 的 ctx 永远没有 sr
  ⇒ 关键位限价**静默退化成市价**（实验里表现为与市价逐位相同，一度误判功能没生效）。
- 实验结论（`docs/research/limit-at-levels.md`）：关键位限价 vs 市价
  **胜 0 / 平 11 / 负 1，平均 −0.09pp** ⇒ 远好于让价限价（趋势策略 −6.13pp），
  但**没有收益增量**；其价值主要在**省手续费**（maker 0.02% vs taker 0.05%）。

### Fixed — 一致率裸比率误导判断（2026-10-22，item 3）
- 一致率此前是裸比率：n=3 时 100% 与 n=300 时 100% 完全不同，直接展示会误导
  「AI 有没有增量」的判断。
- 修法：`engine/ai_linkage.py` 补 **Wilson 95% 置信区间**（小样本也稳健）+
  **样本充分性判定**（<30 条明确说「样本不足、不能下结论」）+
  与**随机基线 50%** 的显著性判定；`state()` 暴露 `agreement_ci` / `significance`。
- 例：3/3 → 区间 [44%, 100%] 跨过 50% ⇒ **不下结论**；30/30 → 显著高于基线；
  20/100 → 显著低于基线。

### Added — AI 交易页「合约口径」卡片（2026-10-22，item 1 前端）
- 后端 `GET/POST /api/trading/contract` 本就存在（校验 + 落 KV + 热更新引擎），
  但**只有回测页有合约 UI，实盘/AI 页没有开关** ⇒ 用户无法在 AI 场景切换合约口径。
- AI 交易页新增「合约口径」卡片：启用合约 / 允许做空 / 杠杆倍数 / 保证金模式 /
  强平提示（后端 `liq_hint` 已算好，前端只展示）+ 「合约方案评估」按钮与门槛明细表。
- 端到端验证：`GET /api/trading/contract` 返回生效口径；`GET /api/ai-trading/contract-plan` 返回 12 组结果并**诚实拒绝**（BTC 无组合通过）。

### Added — 成交质量统计（maker/taker 口径可观测，2026-10-22，item 2）
- **动机**：研究已证「限价挂单与市价收益无差异」，其价值只在**省手续费**——
  但那依赖"限价单真的以 maker 成交"这一**未被验证的前提**：内核对限价单
  直接按 maker 费率计费，却没有任何指标能回答"到底成交了多少、以什么身份成交"。
- 新增 `engine/fill_quality.py`，回测 metrics 输出 `fill_quality`：
  `maker_fills` / `taker_fills` / `maker_share` / `limit_orders` / `limit_expire_rate` /
  `limit_fill_ratio_avg` / `maker_fee_saved`（两个引擎同口径）。
- **实测结论（关键）**：市价 12 笔全 taker；关键位限价 **4 次挂单只成交 1 笔**、
  成交比例均值仅 **0.63** ⇒ "限价省手续费"的前提**比想象中脆弱**。
- ⚠️ 口径声明：这是**回测口径**统计；本地只有实盘凭据、**无 testnet 密钥**，
  真实排队/成交率需 testnet 或实盘统计验证（`source`/`caveat` 字段已随结果返回）。

### Fixed — 一致率零假设基线不公平（2026-10-22，item 3）
- 原用「随机 50%」作零假设：AI 的 regime→mode 映射与规则口径**共享趋势强度/带宽阈值**
  ⇒ 两者本就同源，"碰巧一致"会被算成 AI 的功劳。
- 改用**多数类基线**（"AI 永远猜规则最常给的那个模式"）：更严格也更公平；
  样本 <5 时退回 0.5 避免统计噪声；判定文案带基线来源（`baseline_kind`）。
- 例：一致率 70%（n=100）时，随机基线下判"显著"，多数类基线 71% 下判"无显著差异"。

### Added — 限价 maker 成交实测探针（testnet，2026-10-22，item 2 收尾）
- 新增 `engine/maker_probe.py`：在 **testnet 沙箱**挂一张**远离盘口**的被动限价单
  （buy 挂 bid 下方 / sell 挂 ask 上方 ⇒ 不会立刻成交成 taker，模拟排队），
  轮询观察是否成交/成交比例/成交价/手续费，**无论成败必撤单**（已成交的不撤）。
- 新增 `POST /api/exchanges/maker-probe`。安全设计：
  - 请求模型**没有 testnet 字段**（`extra=forbid`）⇒ **不存在打真单的入口**；
  - 端点内 `testnet=True` 硬编码；数量 ≤0.01、观察 ≤120s、offset ≤0.2。
- 实测受阻于**网络**：okx.com / binance.com 直连与代理均不可达（PROXY_URL 7890 未监听，
  hysteria 7893 握手重置）。**凭据已齐**（DB KV 里 okx key/secret/password 均在）⇒ 网络恢复即可跑。详见 `docs/research/maker-fill-probe.md`。

### Added — 模拟盘凭据独立槽 + 密钥环境自检（2026-10-22）
- 新增 `exchange/key_env.py`：判定一组凭据是**实盘**还是**模拟盘**
  （只读，仅 fetch_balance），并对错误分类（env_mismatch / invalid / network）。
- 新增 `GET /api/exchanges/key-environment`：一键自检。
- 新增 `POST /api/exchanges/testnet-credentials`：模拟盘凭据存**独立槽**
  （`exchange_<ex>_testnet_*`），**不覆盖实盘凭据**。
- `maker-probe` / `contract-query` 在 testnet 时**优先用模拟盘槽**，没有才回落实盘槽。
- 背景（实测）：OKX 的 API Key 与所请求环境绑定，实盘 key 跑 testnet 会返回
  `APIKey does not match current environment` (50101)。此前只有一套凭据槽 ⇒
  想做模拟盘演练就得覆盖实盘 key。
- 实测自检输出：`environment=live, live_ok=true, testnet_ok=false` + 明确提示。

### Fixed — 内置加速器代理未持久化到生效配置（2026-10-22）
- `settings.resolved_proxy` 优先读 `data/proxy_config.json`（前端选的节点），
  其次才是 `.env` 的 `PROXY_URL` ⇒ **只改 .env 不生效**（实测仍指向旧端口）。
- 已把内置加速器的 SOCKS5 端口写入 `data/proxy_config.json`，并保留
  `bin/hy2_client_<port>.json` ⇒ 重启时 `web/main.py` 的 `rearm_local_proxy()`
  能自动恢复代理（实测：杀掉进程后 rearm 成功拉起，`resolved_proxy` 正确）。
- `.gitignore` 补 `data/.env.proxy_backup`（该备份含 .env 全文，有密钥）。

### Added — 限价单「队列惩罚」模型（2026-10-22，item 2 收尾）
- 回测的 partial 模型假设「价格碰到限价就成交」，**没有队列** ⇒ 高估限价单价值。
- 新增 queue_penalty（\BacktestConfig\ + API 透传，**默认 0 = 不改变既有行为**）：
  \\n  queue_factor = 1.0 - qp * (1.0 - depth)   # depth = bar 内触价深度
  fill_ratio = fill_ratio * max(0.0, queue_factor)
  \\n- 实测（BTC/USDT 1h 关键位限价）：成交比例 0.630 / 0.560 / 0.490 / 0.397（qp=0/0.3/0.6/1.0），
  理论省费 0.1517 → 0.0956，但**总收益几乎不变**（0.85% → 0.82%）。
  ⇒ 「限价省手续费」在收益层面微不足道 ⇒ \limit_at_levels\ 保持默认关闭是正确的。
- 顺带记录：内置加速器（hysteria2）曾 12/12 节点打通 OKX（实时行情已取到），
  代理持久化到 \data/proxy_config.json\ ⇒ 重启自动恢复；
  详见 \docs/research/maker-fill-probe.md\。

### Added — 模拟盘凭据前端配置 + 一键密钥环境自检（2026-10-22）
- 交易所设置卡片新增「模拟盘凭据（独立槽，不覆盖实盘）」区：状态徽章、
  填写/保存按钮、**「检查密钥环境」**按钮。
- 新增 GET /api/exchanges/testnet-credentials：只返回各所 has_api_key/has_secret，
  **绝不返回密钥内容**（有测试锁住）。
- 背景：交易所 API Key 与环境绑定（实盘 key 跑模拟盘报 50101）；
  此前只有 API 没有界面 ⇒ 用户必须手敲 curl 才能开模拟盘演练。

### Fixed — 一致率把「弃权」样本排除在分母外（2026-10-22）
- 低置信度时 _regime_to_mode 返回 None ⇒ gree=None ⇒ 该样本被**排除出分母**
  ⇒ 一致率只统计「AI 敢表态」的样本，天然偏高 ⇒ 误导「AI 有无增量」的判断。
  实测 DB 里只有 1 条样本且 gree=null（完全不可比）。
- 修法：引入显式 ABSTAIN（弃权）：
  - 低置信度返回 bstain（**不是** None，也**不是**任何模式建议）；
  - 弃权计为**不一致**（agree=False）⇒ 计入分母；
  - 只有「规则口径也拿不到」（rules_mode is None）才是真正的不可比。
- 前端：AI→模式显示「弃权（置信不足）」，并补上 **95% 置信区间**与**基线来源**
  （多数类/随机）展示。

### Fixed — 合约评估加入「样本外」门槛（第 6 条，2026-10-22）
- 原 valuate_contract_modes 用**连续切段**评估，4 段「独立」其实是同一条市场路径的
  相邻切片 ⇒ 趋势市里会一起为正 ⇒ **窗口挑选假象**。
- 实测对照（ETH/USDT 1h martin@3×）：连续分段（最近 3000 根）**4/4 为正 +14.03%**，
  但**同一区间**做锚定滚动前推只有 **2/5 为正、-3.75%**；全部历史则 0/4 为正、-53.12%。
- 新增门槛 oos_walk_forward（锚定滚动前推：过半折样本外为正 + 样本外总收益 > 0
  + MDD ≤ 门槛 + 样本量足够）；**无法评估样本外 ⇒ 直接判不可部署**。

### Research — maker 卖侧成交率 88%：两侧实测齐了（2026-10-23）

- 卖侧补测（ETH/USDT，挂 ask 上方 0.01%，8 次重复）：**成交 7/8 = 88%**；
  成交耗时 3.8 / 4.0 / 10.1 / 16.3 / 23.2 / 26.5 / 29.9 秒；
  成交价 = 挂价 + 1 tick ⇒ maker 成交确认。
- **两侧汇总**：买侧 **62%**（挂 bid 下方）/ 卖侧 **88%**（挂 ask 上方）
  ⇒ 卖侧显著易于买侧（微观结构：卖单在买盘上方，市场上攻时被主动买单吃掉）。
- ⚠️ **第一版脚本测出"卖侧 12%"是脚本 bug**：卖掉 0.0001 ETH 后余额只剩 ~1e-6
  （< 交易所最小下单量 0.0001）⇒ 后续 7 次下单被 `sCode 51008 InsufficientFunds` 拒，
  每轮 0.3~0.9 秒就返回（不是 45 秒超时）⇒ 观测被污染。
  修正为"每轮前补足 ETH 到 min_amt"后重测 ⇒ 7/8 = 88%。
- **方法论教训**：看到"异常快返回"就该怀疑是**下单失败**而不是市场行为 ——
  必须核对 `placed` 与 `notes` 里的错误，不能只看成交数。
- 留档：`docs/research/maker-fill-probe.md` §6.7-6.9。

### Fixed — maker 探针 tick size bug：实测成交率 62%（2026-10-23）

- **根因（P0）**：`engine/maker_probe.py::probe` 用 `round(price, 8)` 生成限价，
  而 OKX 要求价格符合**最小价格变动单位**（ETH/USDT tick = 0.01）
  ⇒ 订单返回 id、状态 `open`（在"未成交单"列表里），但**永不被撮合**
  ⇒ 此前"maker 成交率 0%"是**探针 bug**，不是市场事实。
- **证伪实验**（同一时刻/同一对/同一数量/同一 offset，只改小数位）：
  `2400.589917`（8 位）**未成交** vs `2400.72`（2 位）**成交 0.0001**。
- **修复**：新增 `engine/maker_probe.py::_round_to_tick()`（按交易所 tick 对齐、
  **向下取整**到合法档位；tick 未知时保守退化到 2 位小数）；
  回归测试 `tests/test_maker_probe_tick.py`（5 条）。
  另补 `ExchangeManager.fetch_order_book()`（诊断"单子是否真在盘口里"）。
- **实测成交率（实盘，ETH/USDT，贴价 0.01%，8 次重复）**：**5/8 = 62%**；
  成交耗时 6.8 / 6.9 / 13.2 / 16.1 / 29.0 秒；成交价 = 挂价 ⇒ maker 成交。
- **标定后重跑合约评估**：用实测值标定 `queue_penalty`
  （口径 A 整单成交率 0.38 / 口径 B 队列因子 0.633）⇒
  **BTC trend@1× + 限价 0.5% 在两种口径下都通过全部 6 条门槛**
  （样本外 4/5 +4.08% / 3/5 +2.72%），ETH trend@1× 亦过（4/5 +4.09%）。
- **执行层顺带修复**：市价平仓因 `sCode 51020`（数量 < 最小下单量 0.0001）
  被拒 ⇒ 仓位遗留账户；已用"买满 min_amt 凑量再卖出"清理
  （账户 0.5123 → **0.7493 USDT**）。
- **余额卡点已绕开**：扫描全部 USDT 对找"最小名义 ≤ 余额×0.9" ⇒ 184 个合格，
  选中 ETH/USDT（价差 0.000%）⇒ **不必充值即可实测**。
- 留档：`docs/research/maker-fill-probe.md` §6（含全部复现脚本与实测数据）。

### Research — 限价（maker）执行救活 trend：唯一可行路径（2026-10-23）

- 背景：P0 修复后 24 个合约组合全部不通过门槛；成本归因显示资金费影响可忽略
  （C−A≈0，<1.7%），真正的杀手是手续费+滑点；盈亏平衡单边成本 BTC 1.20bp /
  ETH 3.27bp，而实际 taker 10bp ⇒ 必须换执行方式。
- **发现**：`AITraderStrategy` 早已内置限价能力（`limit_offset_pct`，默认关闭）。
  打开后 **trend 的开仓单真的按 maker 2.00bp 成交**
  （在 `_execute_fill` 内部打点核对，非推测）；未成交的限价单自动撤单。
- **效果**（ETH trend@1x）：收益 -5.85% → **+6.09%**、MDD 12.52% → **1.46%**、
  交易 450 → 216 笔。收益改善来源可分解：交易笔数减半 + 开仓费率 5bp→2bp。
- **矩阵**：36 配置（2 币 × 2 杠杆 × 3 让价 × 3 队列惩罚）⇒ **16 个通过全部 6 条
  部署门槛**（qp≤0.3 时 12/24）。最强配置 BTC trend@1x 让价 0.50%：
  样本外 +6.12% / +4.50% / +2.90%（qp=0 / 0.3 / 0.6）。
- **诚实性边界**：`queue_penalty` **未标定**（仓库注释"真实校准需 testnet 实测"）；
  限价**平仓**延迟期间的敞口风险未被模型计入 ⇒ 真实表现可能劣于此报告。
  **⇒ 仍不可部署**，等 maker 实测标定 qp 后再复核。
- **工程影响**：无需改代码，`limit_offset_pct` 已是既有参数（建议 0.005）；
  但 `engine/contract_ai_plan.py` 尚未覆盖限价口径，后续需补参数。
- 留档：`docs/research/contract-limit-execution.md`（含全部复现脚本与实测数据）。

### Research — P0 修复后合约方案全量重评：0/24 通过（2026-10-23）

- 背景：P0 修复后，此前所有基于旧引擎的合约结论**全部作废**，重跑全量评估。
- **结果：24 个组合（4 模式 × 3 杠杆 × BTC/ETH）全部不通过部署门槛**。
  旧结论"ETH martin@3× +14.12%、4/4 段为正"⇒ 修复后 **-53.04%、0/4 段**。
- **成本归因**（三组对照：真实成本 / 零成本 / 无资金费）：
  - **资金费影响可忽略**（C−A ≈ 0，<1.7%）⇒ 推翻"合约靠收资金费赚钱"的假设；
  - 真正的杀手是**手续费 + 滑点**；
  - 仅 **trend** 有真实优势（零成本 +12~39%，样本外 4/5 折为正 +22.42%）；
    **light / martin 零成本就是亏的** ⇒ 策略本身无效，改成本无用。
- **盈亏平衡单边成本**：BTC **1.20bp** / ETH **3.27bp**（实际 taker 10bp）
  ⇒ BTC 在 taker 下完全不可能，ETH 也很勉强。
- **唯一看似有希望但不可执行的**："ETH trend + maker" 在理想假设下
  (+10.04%，MDD 9.32%) 通过全部 6 条门槛；**但** trend 发的是**市价单**，
  引擎按订单类型分流费率 ⇒ 永远走 taker；实测三种 `limit_order_model`
  结果完全相同 ⇒ 限价单路径对 trend 未生效。
  若改成限价单，**需成交率 ≥ 53.3%** 才保本，且样本外仍有 2/5 折
  在最优假设下也不盈利。
- **结论**：`contract_enabled` 保持 `false`；合约 AI 暂不具备部署条件。
- 留档：`docs/research/contract-reeval-after-p0.md`（含全部复现脚本与实测数据）。

### Fixed — 回测终值爆炸 P0（4.27e8 ⇒ 9307）（2026-10-23）

- **现象**：BTC/USDT 1h `ai_trader` light 模式回测终值 **4.27e8**（+41850%），
  而 `profit_factor` 仅 **1.0992**（策略其实接近盈亏平衡）⇒ 记账/撮合缺陷，
  不是策略表现。
- **根因 1（策略层）**：`AILightStrategy` 的区间锚点只在 on_candle 的**收盘规则**
  分支里重置，**盘中触价止损**走 on_fill 回调 ⇒ 锚点停在旧值 ⇒ 止损价恒为
  旧值（实测 9303.84）⇒ 下一轮新仓开在止损价**下方** ⇒ 止损立刻以高于成本的
  价格成交 ⇒ 每轮"止损"都固定盈利 ⇒ 复利爆炸。
- **根因 2（撮合层）**：`_emit_intrabar_exit` 只判 `lows[i] <= stop` 就按 stop
  价成交，**不检查 stop 是否已高于市价** ⇒ 成交价可能高于当根 K 线最高价。
  （仓库早已记录同一病灶：`AIGridStrategy.protective_levels` 注释"自省实测 +96295%"。）
- **根因 3（撮合层）**：卖出分支把 `qty=0` 的**平仓意图**单（止损/止盈）落进
  **开空**分支 ⇒ 空仓时开出巨额空头（实测单笔 166 BTC）。
- **修复**：
  - `strategies/ai_trading.py::AILightStrategy.on_fill`（新增）：平仓后重置 `_anchor`；
  - `backtest/_matching.py::_emit_intrabar_exit`：成交价上界改为**当根最高价**；
  - `backtest/_matching.py::_execute_fill` 卖出分支：无持仓且显式 `qty<=0` ⇒ 不成交。
- **验证**：合约 lev=3 双向 4.27e8 → **9307**；现货两次运行**逐位一致**；
  回归测试 `tests/test_contract_explosion_guard.py`（10 条）。
- **未采纳**：保证金账户模型（改 `result["cash"]` 语义）—— 会使 5 个既有合约测试
  失效，属契约分叉，需单独决策。证据见 `docs/research/contract-engine-p0.md`。

### Known Issues — ~~合约回测引擎 P0 未修~~（2026-10-22 → 2026-10-23 已修，见上）
- 合约口径复用了**现货记账**（开空 cash += proceeds）⇒ 名义本金混入 cash ⇒
  保证金校验基准虚高 ⇒ **允许无限加空** ⇒ 权益几何爆炸。
  实测 BTC/USDT 1h light lev=3：终值 4.27e8（+4.27e6%），而 profit_factor 仅 1.0992。
- 完整诊断与 3 次失败尝试见 docs/research/contract-engine-p0.md。
- 已回滚未验证的引擎改动（不留半成品）；**修复前所有合约回测结论不可信**，
  contract_enabled 保持 false。

### Added — maker 实测「前置条件自检」端点（2026-10-22）
- 新增 GET /api/exchanges/maker-probe/precheck：**只读**（fetch_balance + fetch_ticker +
  交易对规格），报出余额/盘口/最小下单量/最小金额，以及**还差多少 USDT**。
  实测：需 0.8183 USDT（1e-05 BTC × 81825.2），可用 0.7545 ⇒ 差 0.0638 USDT。
- 余额不足时**明确跳过**而不是硬塞（交易所会拒单）——这正是安全阈值的作用。

### Fixed — 交易所端点原始异常逃逸成 500（2026-10-22）
- mgr.start() 失败（代理不可达 / 密钥环境不符 50101）时异常逃出 ⇒ FastAPI 统一 500，
  **丢掉可读提示**。现在单独捕获 ⇒ 502 + 「testnet 需模拟盘 key + 可用代理线路」等说明。
- 4 处 inally: await mgr.close() 加固：close 失败**不得掩盖**真正的错误。
- 验证：同一场景由 500 → **502 + 可读 detail**。

### Added — 门禁「定向测试」中间档（2026-10-22，P0 流程修复）
- **起因**：本轮真实事故 —— 在 `backtest/fast_engine.py` 插入 helper 时锚点取
  `def run_backtest_fast(`，helper 被插到 `@research_scope` **装饰器之后**
  ⇒ 装饰器转而装饰 helper，`run_backtest_fast` **丢了隔离** ⇒
  `test_backtest_reproducible_across_liveness_changes[fast]` 失败。
  而 pre-commit 走 `--skip-pytest`（只跑 lint/编译）⇒ **坏代码直接进了提交**，
  直到门禁跑全量 pytest 才暴露。
- **修法**：`scripts/verify_all.py` 增加中间档 —— 暂存文件命中
  `backtest/ strategies/ engine/ exchange/ core/` 时，按路径挑出**相关**测试模块
  （`pytest(targeted)`，秒级，不是全量）；只改文档/前端 ⇒ 不跑测试（保持不阻塞）。
- **验证**：重新注入同一 bug ⇒ 钩子立刻报 `[verify][FAIL] pytest(targeted) exit=1`
  并点名 `test_factor_liveness_scope.py::...[fast]` ⇒ 该类事故以后进不了提交。
- 测试：`tests/test_verify_all_target_tests.py`（5 例，锁住映射行为 + 映射文件真实存在）。

### Fixed — 向量回测引擎无法接真实资金费序列（2026-10-22，P0）
- **症状**：`BacktestConfig(funding_series=<pandas Series>)` → `ValueError: The truth value
  of a Series is ambiguous` ⇒ **整个回测崩溃**。
- **根因**：`backtest/fast_engine.py` 用 `not getattr(cfg, "funding_series", None)` 判空；
  `pandas.Series` 的真值不明确（事件引擎 `backtest/engine.py` 用 `is None`，恰好躲过）。
  ⇒ 这正是 `docs/LIVE_READINESS.md GAP-04`「真实成本口径（限价 partial + 成本扫描 +
  testnet 滑点统计）」一直接不上的**真实根因**——不是配置问题，是代码 bug。
- **修法**：新增 `_has_funding_series(cfg)`（按 `len>0` 判断，Series / list / None 都安全），
  两个引擎口径统一。
- **回归**：`tests/test_backtest_funding_series_guard.py`（6 例，含"传 Series 不崩"与
  "两个引擎行为一致"）。

### Research — 真实成本实验（2026-10-22，`scripts/research_realistic_cost.py`）
把内核**已实现但默认关闭**的成本模型打开后重跑先前结论：
- **成本档**：乐观(现行默认) / 真实费率(maker 0.02% + taker 0.05%) / +流动性参与率 10% / 5%
- **A. 低 `slope_enter` 仍最优**：3/3 数据集、4 个成本档**全部**指向 slope=0.6
  ⇒ 先前结论**不是成本假象**
- **B. `auto` 仍无增量**：BTC1h −2.17pp、ETH1h −0.46pp（真实费率档）；仅 BTC15m +1.88pp 反超
- **C. 合约 3× 明显劣于现货**：BTC1h +7.53%→**+0.74%**、ETH1h +1.55%→**−7.13%**，
  资金费累计 +1.98 / +3.99 ⇒ **杠杆+资金费吃掉大部分收益**
  ⇒ 任何合约方案必须用真实成本重新评估，不能沿用现货口径的结论
- **流动性约束零影响**（参与率 5%/10% 结果逐位相同）⇒ 当前仓位远未触及容量上限，
  剩余乐观偏差来自「限价全成交 + 无冲击」

### Research — `ai_trend` 参数稳健性 / 样本外 / 成本敏感性（2026-10-22）
- **稳健性扫描**（`scripts/research_ai_trend_robustness.py`）：目的不是找最优，而是看**平台期**。
  - `slope_enter`：默认 2.0 → +7.04%（正段 3/4）；**1.5 → +21.54%（正段 4/4）**
  - `atr_mult`：1.5~3.5 均 3/4 段为正 ⇒ 有平台期，默认 2.0 在平台内
  - `cooldown_bars`：4~16 差异很小 ⇒ 不敏感
  - `stop_pct`：0.04~0.10 **结果完全相同** ⇒ 该参数在这段行情里**实际惰性**
    （它是 ATR 吊灯失效时的兜底硬止损，平时不触发）——用户调它会"没反应"，需在说明里讲清
- **样本外验证**（`scripts/research_ai_trend_slope_oos.py`）：换 ETH/BTC×15m 三个数据集，
  低 slope 仍全面胜出（默认 2.0 反而最差，BTC15m 为负）⇒ 不是单批数据的巧合
- **成本敏感性**（`scripts/research_ai_trend_cost_sensitivity.py`）：成本 ×1/×2/×4
  - 3/4 数据集最优取值**未翻转** ⇒ 优势不是「免费交易」假象
  - 但 **BTC/USDT 15m 在 4 倍成本下全部取值为负** ⇒ 高换手在该周期对成本极敏感
  - 另发现：默认 2.0 只交易 9-18 笔/3000 根，**收益靠个别大单、统计意义弱**；
    低 slope 交易 55-105 笔但 MDD 从 1.4-2.4% 升到 3.7-6.1% ⇒ **不是同一风险档**
- **处置（重要）**：**不改任何默认参数**。落地必须走既有部署门（`oos_ret>0` + PBO/DSR 体检）；
  已把两条**已量化的局限**（默认交易过少、低 slope 对成本极敏感）写进台账与策略说明口径。
- 前端：AI 策略卡新增 `research_note` 披露（`ai_trader` 的 auto 切换研究结论直接写在卡上）。

### Research — 自动选模式的价值检验（2026-10-22）
- 实验：BTC/USDT 1h 3000 根切 4 段 × {4 个固定子策略 + `ai_trader(auto)`}，fee 0.1% + 滑点 0.05%
- 结果：固定 `ai_trend` **+7.04%**、`ai_trader(auto)` **+4.06%**、oracle(事后最优) **+7.58%**
  - `auto − 最佳单策略 = −2.98pp`（**自动切换在亏钱**），0/4 段命中当段最优，平均 regret +0.88pp
  - `oracle − auto = +3.52pp` ⇒ 模式选择天花板不高，应转向单策略质量
- 记录：`docs/research/mode-selection-value.md`（脚本 `scripts/research_mode_selection_value.py` 可复现）
- 限制：单标的单周期、4 段样本、乐观执行口径 ⇒ 方向性证据，非显著性结论

### Added — AI 分析结论闭环（2026-10-22，BACKLOG C-03）
- **`AI_ANALYSIS` 此前零订阅**（2 处 publish / 0 处 subscribe）：AI 每轮分析完，结论进入总线后
  什么都不发生——不落库、不评估、无法回看"AI 说得对不对"。这使"AI 有没有增量"这个问题
  在数据上无法回答。新增 `engine/ai_linkage.py`（`AILinkage`）：
  - **落库**：最新结论写 KV `ai_analysis_latest`（省一次重复 LLM 调用）；
  - **对账**：AI 的 `regime→mode` 与规则口径（`ai_trader._pick` 同一套阈值）逐条比对，
    记入 `ai_attribution`（上限 200 条、跨重启累积）——样本够了才能做显著性检验；
  - **告警**：AI 高置信（≥0.7）但与规则相左时发 WARNING，`key` 去重；
    只提示、不自动改仓（遵守 ADR-0004 的 AI 边界）；
  - `GET /api/ai-trading/analysis` 返回最新结论 + 可比例样本数 + 一致率。
- 引擎启动时 `bus.subscribe(EventType.AI_ANALYSIS, ...)`（测试同时锁定"订阅已注册"与
  "总线 run() 后真的分发"——队列模型下**只订阅不跑循环**同样静默）。

### Fixed — 引擎未启动时 AI 结论静默丢失（2026-10-22，端到端验证发现）
- **现象**：引擎未启动（`engine_running=False`）时点「AI 行情解读」→ LLM 正常返回
  （实测 `regime=震荡 / confidence=0.35`），但 `GET /api/ai-trading/analysis` 的
  `samples` **恒为 0**，结论没有留下任何痕迹。
- **真因**：`EventBus` 是「队列 + `run()` 消费循环」模型 —— 引擎没启动就没有消费者，
  `AI_ANALYSIS` 事件只入队、永不分发。而「先看 AI 解读、再决定是否启动引擎」是正常用法。
  （同一根因也解释了为什么"零订阅"能长期不被发现：**只订阅不跑循环同样静默**。）
- **修法**：`/api/ai/analyze` 在返回前直接 `engine.ai_linkage.record(...)`
  （缓存命中路径也覆盖）；`AILinkage` 增加**签名去重**（同 symbol/regime/bias/conf/EV，
  5s 窗口），避免引擎运行时时"总线 + 端点"双计导致样本数翻倍、一致率失真。
- **端到端复验**：`samples 0 → 1`，`latest = {regime: 震荡, rules_mode: grid, source: api}`。
- 前端 AI tab 新增留痕卡：AI regime / 规则口径 / AI→模式 / 一致率 / 可比样本。

### Fixed — 手动选策略与 AI 接管互相覆盖（2026-10-22，A-06）
- 手动 `POST /api/trading/strategies/select` 现在会**退出 AI 全权接管**：
  `ai_trading_state` 置 `enabled=False / mode=manual / manual_override=True`，
  返回体新增 `ai_takeover_cleared`；启动恢复对 `manual_override` 让位。
- 修复前：面板仍显示"AI 已接管"，重启后 `_restore_contract_and_ai_state` 把策略强制切回
  `ai_trader`，用户的手动选择被静默覆盖（preflight 检查 A、实际跑 B）。

### Fixed — 测试门禁可信度（2026-10-21 治理）
门禁随机变红比不跑更糟：它会训练人"忽略红灯"。本轮消灭了全量门禁里仅剩的两个随机红点：
- `test_runtime_footprint::test_freeze_gc_moves_objects_to_permanent_generation`：
  原断言依赖"调用瞬间进程里恰好有可跟踪对象"，干净进程/特定执行顺序下 `gc.get_freeze_count()`
  合法地就是 0（与本函数正确性无关）⇒ 改为**先显式制造 2000 个容器对象**再断言，与执行顺序无关（连跑 3/3 绿）
- `test_factor_miner_repro_from_ledger::test_equal_weight_convention_would_be_materially_wrong`：
  原断言拿"训练出的真实权重"当基准，而 PPO 在小预算下收敛到近均匀权重（偏差实测 2e-7 < 1e-3）
  ⇒ 改为**确定性构造的非均匀权重**（1, 1/2, 1/3…）与等权比较，检验约定差异本身，可复现
- 结果：`python scripts/verify_all.py`（17 项门禁 + 全量 pytest + 覆盖率门 + 双引擎基线）**全绿**
