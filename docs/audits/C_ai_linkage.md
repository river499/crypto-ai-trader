# 集成审计 C：AI / 因子 / DRL 与交易决策的"该联动却断开"清单

- 审计角色：集成审计代理 C（**只读**，未修改任何源码；本文件是唯一产出）
- 审计时间：2026-10-20 09:55–10:15（Asia/Shanghai）
- 代码基线：git HEAD `1f51d68` + 脏工作区
- ⚠️ **行号时效性**：`engine/trading_engine.py` 在本次审计期间正被并发修改（09:56、10:04 各写一次；会话中途行号
  已漂移 +80 行，新增 `_restore_contract_and_ai_state`、`_try_protective_exit`、`_prot_levels`）。下表行号是
  **10:07 复测**的值，且每条同时给出**函数名/关键语句**——若再漂移，请按函数名定位（不要按行号）。
- 方法与边界：逐条读码 + 交叉 grep 调用方；**未运行**代码、未起服务、未写任何 KV/DB。结论分两类：
  「断点」（下方总表）与「核对通过」（第五节，反证某些怀疑不成立，避免误改）。

---

## 一、总表

| # | 位置(文件:行) | 该联动方 | 现状 | 影响 | 建议修法 | 严重度 |
|---|---|---|---|---|---|---|
| A1 | `ai/market_analyst.py:155`、`core/events.py:15`、`engine/trading_engine.py:1665` | AI 分析 → 交易决策 | 分析结果只写 `analyses` 表 + 发 `AI_ANALYSIS`；该事件**全仓零订阅**（只有定义 `AI_ANALYSIS = "ai.analysis"` 与一次 publish）。`analyses` 表的读者只有 web 列表 `web/api/ai.py:1171` 与"上一轮连续性" `market_analyst.py:56-61`。引擎定时分析 `await self.analyst.safe_analyze(snap, position=pos)` 后**丢弃返回值** | 定时 AI 解读对交易零影响；只有人工点 `/api/ai-trading/decide` 才有通道，且那条通道只取 bias（见 A2）。"AI 驱动交易"名存实亡 | 引擎在 `__init__` 订阅 `AI_ANALYSIS`，缓存 `{symbol: {bias,conf,regime,ts,ttl}}` 注入 `on_candle` 的 ctx；信号侧读取该视角做方向一致性/降仓，并把 analysis_id 写进信号 | P1 |
| A2 | `web/api/ai_trading.py:313-320`、`ai/schemas.py:19` | AI 结论 → 模式选择 | schema 强制 AI 输出 `regime`（趋势/震荡/拐点/未知）与可选 `trade_plan`，校验器也强校验（`ai/validator.py:149-160`、`273-290`），但 decide **只读 bias+confidence**：`direction = str(res.get("bias") or …)`；`if direction in (看多…) and conf >= 0.55: mode="trend"`。`regime` 只在连续性 hint 里回显一次（`market_analyst.py:103`） | AI 说"震荡"也会被映射成趋势 AI（trend）；"拐点"信息全丢；`trade_plan` 的 entry/stop/tp/RR/胜率不进任何参数。5 个可选中只有 `trend` 能被 AI 选中，其余全靠规则 | regime 做一级路由（震荡→light/grid、趋势→trend、拐点→不新开/降仓），bias 只定方向，confidence 映射 `size_pct`；`trade_plan` 经 RR 校验后写入 ai_trader 的 `stop_pct/tp_pct` | P1 |
| A3 | `web/api/ai_trading.py:280`、`:292-296`；`web/api/ai.py:666` | 决策快照 ↔ 策略快照 | decide 直接 `snap = await engine._current_snapshot(symbol=symbol, timeframe=timeframe)`，**没有陈旧检查/刷新**；`/api/ai/analyze` 则是 `snap, refreshed = await _refresh_if_stale(engine, snap, data_age_sec)`（`ai.py:666`，阈值 2.5 根K线）。decide 也**不做** `attach_htf_sr` | WS 断线/REST 回落时用旧K线选模式；decision 里没有任何"依据的是哪根K线/多旧"的字段，无法事后判定是否用错行情 | 复用 `_refresh_if_stale`，把 `data_time`/`data_age_sec`/`refreshed`/`snap_source` 写进 `decision` | P2 |
| A4 | `web/api/ai_trading.py:311`；`ai/market_analyst.py:34-36` | AI 分析 ↔ 账户状态 | decide 调 `await asyncio.wait_for(analyst.analyze(snap), timeout=12)`——`position` 用默认 `0.0`、`recent_trades` 默认 `None`；而引擎自动分析走 `safe_analyze(snap, position=pos)`（`trading_engine.py:1665`，pos 由 `_analysis_context` 取真实持仓） | AI 在"以为空仓"前提下选模式：持仓中反手/加仓的建议是失真的；12s 硬超时对带重试的 LLM 偏紧，超时即静默降级 rules | 与引擎同口径：`pos, recent = await engine._analysis_context(snap)` 后传入；超时值走 settings | P2 |
| A5 | `web/api/ai_trading.py:311`、`:327-329`；`web/api/ai.py:45-46`、`:705-715` | 决策留痕 ↔ AI 输出 | decide **每次都新起一次 LLM**（无缓存、不复用最新 Analysis 行），而 `/api/ai/analyze` 有 90s 同K线缓存；`analyst.analyze()` 每次都会**新落一行** Analysis（`market_analyst.py:147-154`，source="manual"） | 同一根K线可产出两份互相矛盾的结论（页面一份、决策一份）；决策慢且不可复现；每次 decide 污染历史解读列表 | 抽出 `engine.get_or_run_analysis(symbol, ttl)` 单一入口，decide / reviewer / optimizer 共用；decision 带 `analysis_id` | P2 |
| A6 | `web/api/ai_trading.py:276-280`；`engine/trading_engine.py:1721-1749` | 决策标的 ↔ 引擎标的 | `symbol = body.symbol or engine.symbol` 后直接取快照，**不校验 `symbol in engine.symbols`**；`_current_snapshot` 对任意 symbol 都会回落 `.vision`/ccxt 网络拉取 | 可对引擎没在跑的标的选模式，再把模式套到引擎上；`/takeover` 反而有"引擎当前标的为 X，本接口不会切换标的"的警告（`:209-212`），decide 没有 | decide 校验标的（不在 `engine.symbols` → 400），或强制 `symbol=engine.symbol` 并把请求标的写进 decision 供审计 | P2 |
| A7 | `engine/trading_engine.py:975`、`:986-988`；`ai/math_gate.py:28-30` | 数学期望 EV 门 ↔ 入场方向 | 门只对 `side == "buy"` 生效：`if getattr(_s,"signal_math_ev_gate",False) and getattr(signal,"side","") == "buy":`，且调用写死 `_gate("buy", _ev, True, …)`；`math_gate.py:28` 自身也是 `if side != "buy": return True, ""` | 做空开仓（`ai_light/ai_trend/ai_grid/ai_martin/factor_signal` 默认 `use_short=True`）**完全绕过**负期望门。门的设计目标"负期望抑制入场"只实现了一半 | 按 `signal.side` + 是否开仓腿传参（buy→用 long EV；sell 且开空→用 short EV；平仓腿跳过），门函数去掉 `side != "buy"` 短路 | P1 |
| A8 | `ai/math_analysis.py:78-89`；`engine/trading_engine.py:986-988` | EV 的方向 ↔ 信号的方向 | EV 由 math 自己的 `direction` 决定（`if direction == "long": … else: # short`），engine 却把该数喂给 `_gate("buy", …)`；两侧方向没有任何一致性判定 | math 判 short 且 short-EV<0 → 误杀 buy；math 判 short 且 short-EV>0 → 用**空头的** EV 给 buy 背书。门实际执行的是"math 方向的期望<0 就别买" | EV 按信号方向重算；或仅在 `direction` 与 side 一致时判定，不一致时放行但记 `gate_reason="direction_mismatch"` | P2 |
| A9 | `ai/math_analysis.py:56-58`、`:77-78`；`ai/math_gate.py:30-31` | EV 门 ↔ 震荡行情 | neutral 分支 `pass  # 区间边界由前端…` ⇒ 无 entry/stop/tp ⇒ `ev_pct = None` ⇒ 门 `if expected_value_pct is None: return True, ""` | 震荡判断下 EV 门等于关闭，而 `ai_light`/`ai_grid` 正是震荡专用策略 ⇒ 门在最需要它的行情里恒放行，且**无任何记录**（看起来像"判过且通过"） | neutral 用 `interval_low/high` 给出区间方案估 EV；或明确写 `gate_skipped="ev_none(neutral)"` 到 RISK/SYSTEM 事件与 Trade.reason | P2 |
| A10 | `ai/math_gate.py:1-6`；`engine/trading_engine.py:976-984`；`ai/market_analyst.py:141` | 分析里的 `_math` ↔ EV 门 | `math_gate` docstring 声称消费"`_math.expected_value_pct`（行情分析里最可信的量化护栏）"，engine 实际 `from ai.math_analysis import math_analysis as _math` **现场重算**；这份结果与落库 `Analysis._math` 不是同一次计算（后者额外带 `htf`、快照来源可能不同） | 同名 EV 有两份事实，排障对不上；每根K线多做一次完整 math（含 `compute_direction` 五信号投票）；decide 落库的 `_math.htf` 恒 None（decide 不 `attach_htf_sr`） | EV 门改为消费 `get_or_run_analysis()._math`（带 analysis_id），或把 docstring 改成"独立复算"并记录重算耗时 | P3 |
| A11 | `strategies/ai_trading.py:20-25` vs `engine/trading_engine.py:693`、`:737` | 文档口径 ↔ 实际链路 | 模块文档仍写"`protective_levels()` **目前只有回测**消费（backtest/_matching.py:423），engine 的实盘/纸面链路**不调用**它"，但 engine 已新增 `_try_protective_exit`（:693）与收盘记录保护位（:737） | 后续维护者会按旧口径推断"实盘止损只有收盘判定"，误判风险/误改；本条正是本次审计中被文档误导过的点 | 更新该 docstring（回测/实盘同口径已成立），并把"实盘保护位来源=_prot_levels 内存缓存"的限制写清 | P3 |
| B1 | `web/api/ai_trading.py:131-133`；`engine/trading_engine.py:2244-2261` vs `:2198-2205` | AI 决策 mode → 全 symbol 策略实例 | `/decide`、`/takeover` 的参数应用走 `_apply_engine_params`，它**优先** `engine.apply_strategy_params("ai_trader", …)`；该方法只写 `self.strategy`（主标的），**没有** `update_strategy_params` 那样 `for sym in self.symbols` 的循环 | 多标的时只有主标的 `mode=X`，副标的的 ai_trader 克隆仍是 `auto` ⇒ 同一次"AI 决策"对大多数标的不生效，主副行为分叉 | `apply_strategy_params` 内对同名实例全量遍历（与 `update_strategy_params` 合并为一条实现），返回 `{sym: applied}` | P1 |
| B2 | `engine/trading_engine.py:1689`、`:1694`、`:2142`、`:2154`；`web/api/strategy_repo.py:350` | 所有 AI/热更新参数 → 全 symbol | 同一根因的其它入口：AI 优化 scheduler（`:1689/:1694`）、`validate_and_apply_ai_params`（`:2142/:2154`）、策略仓库参数保存（`strategy_repo.py:350`）都只走 `apply_strategy_params` | AI 参数优化、验证门通过后的应用在多标的下一律只改主标的；"AI 调好了"在副标的上是假的 | 同 B1；另加回归测试：2 symbol 下 apply 后两实例参数一致 | P1 |
| B3 | `web/api/ai_trading.py:323`、`:332`；`strategies/ai_trading.py:851-862` | 决策的规则分支 ↔ 运行实例参数 | 规则选模式用 **`get_strategy("ai_trader")._pick(...)`**——每次都是**新实例**，读到的是代码默认 `trend_slope=2.5 / range_bb_width=0.02`，且 `mode` 恒为默认 `"auto"` | 用户/AI 调过的阈值不参与决策；更糟：若运行实例已被锁定 `mode="grid"`，decide 仍按 auto 重算并**覆盖**用户锁定的模式 | 用 `engine.strategy`（或 `engine._strategy_for(symbol)`）调用 `_pick`，并先判 `params["mode"]` 是否为固定模式（固定则不重算） | P1 |
| B4 | `engine/trading_engine.py:2180-2185`、`:2217-2223`；`web/api/ai_trading.py:344` | 热更参数 ↔ select_strategy | `select_strategy` 用 `get_strategy(name)` **重新构造**实例 ⇒ 内置策略（ai_trader 等）的 params 回到 `default_params`；`_persist_applied_params` 对内置策略直接 `return`（`spec is None`，:2220-2223）⇒ 连落库机会都没有。而 `/decide`、`/takeover`、`/drl/combo/apply`、`/trading/strategies/select` 都会调它 | "AI 调好的参数被一次接管/切换清空"，且**无警告**（只有 mode 会被立刻补回，其余丢失）；用户看到界面参数回默认值 | select 前快照 `dict(old.params)`，重建后 `new.update_params(snapshot)`（同名策略才恢复），或把内置策略参数也持久化到 KV | P1 |
| B5 | `engine/trading_engine.py:2180-2181` | 多标的克隆语义 | `if hasattr(new_strat, "clone")` —— 全仓库**没有任何策略定义 `clone()`**（grep 只有这两处引用），该分支是死路，实际永远走 `get_strategy(name)` 重建 | 死代码让"每标的独立实例"看起来是靠 clone 保证的；一旦有人补上 `clone()` 但没复制 params/状态，行为会再次静默改变 | 在 `Strategy` 基类实现 `clone()`（`copy.deepcopy` 或 `__class__()`+`update_params(dict(self.params))`）并在 select 前显式传参 | P3 |
| B6 | `engine/trading_engine.py:2186-2187` vs `:123`、`:760` | 策略切换 ↔ 保护位缓存 | `select_strategy` 清空 `_pending_signals`（理由：旧信号不得在新策略下成交），但**没有清 `_prot_levels`**；下一根K线 `_try_protective_exit`（:693）会先用**旧策略**留下的止损/止盈价平仓，之后才重算 | 切换后第一根K线可能按旧策略的口径平仓（尤其 ai_trend 的吊灯价 vs dual_ma 的固定止损，差异很大） | select 内 `self._prot_levels.clear()`，与 `_pending_signals.clear()` 同处；并在返回体里带 `cleared_protection` 便于审计 | P2 |
| B7 | `engine/trading_engine.py:2175-2196`、`:473`、`:877-888`；`strategies/ai_trading.py:794-806`、`:889-890` | 策略切换 ↔ 已有持仓 | `_restore_live_position_state()`（回填 `_entry`）**只在 `_start_locked` 调一次**（:473）；`select_strategy` 换实例后**不回填**。切到 ai_trader 后：`_entry` 属性= `_sub._entry_px`（None）或 `_restored_entry`（None）⇒ `sub._side==""` ⇒ 策略认为自己空仓，`protective_levels()` 返回 None（:889-890 → 基类 :150-151） | **资金安全**：切到 ai_trader（takeover/decide）时若已持仓——paper/simulated 下策略层止损直接消失（`test_paper_mode_has_no_protective_stop`），live 下只剩交易所兜底 7%+2%；同时策略把真实持仓当空仓，可能继续开/加仓 | `select_strategy` 内对每个 symbol 调 `_restore_symbol_position_state(sym)`（或至少把旧实例的 `_entry/_entry_price` 迁移到新实例）；迁移失败必须告警并不允许自动接管 | **P0** |
| B8 | `web/api/ai_trading.py:346-347`；`engine/trading_engine.py:2262-2267` | "已应用"的语义 ↔ 事实 | decide 在 `_apply_engine_params(...)` 正常返回后就 `decision["applied"]=True`；而 `apply_strategy_params` 在"策略已被并发切走"分支里**仍返回 applied dict**（只 log.warning） | 留痕说 applied=True，实际 mode 根本没写进引擎（API 的 `warnings` 也不含这条） | 校验返回的 dict 里确有 `mode==期望值` 才算 applied；否则 `applied=False` + `apply_error="strategy_switched"` | P2 |
| B9 | `web/api/ai_trading.py:353-360` | KV 状态 ↔ 引擎事实 | `if decision["applied"] or switched: st["enabled"]=True`——select 成功但参数失败时也置 enabled，且 `st["mode"]=mode` 照样写 | `/state` 显示"已接管、mode=trend"，引擎实际跑 auto；下次启动的 `_restore_contract_and_ai_state` 会按这个错的 mode 恢复 | enabled 只在 `applied` 为真时置 True；否则 `enabled=False` + `params_error`，UI 明确显示"接管未完成" | P2 |
| B10 | `web/api/ai_trading.py:353-360`；`engine/trading_engine.py:296-301` | 接管状态 ↔ 重启 | `ai_trading_state` 无 TTL、无过期、只有 `/takeover(false)` 能清；而引擎启动新增 `_restore_contract_and_ai_state()`：`if ai.get("enabled"): await self.select_strategy("ai_trader")` | 任何一次非 dry_run 的 `/decide`（哪怕只是好奇点一下）都会让**之后每次开机**强制切到 ai_trader 并沿用旧 mode，用户已换策略也会被覆盖 | KV 加 `expires_at`/`set_at`（如 24h 或"仅本次运行"），或改成 `enabled` 需 `takeover` 显式设置、decide 只写 `last_decision` 不改 enabled | P2 |
| B11 | `engine/trading_engine.py:442`、`:2358`；`engine/protective_stop.py:50-60`；`strategies/ai_trading.py:761-764` | 统一风控参数 ↔ 交易所兜底止损 | 兜底止损的深度来源是 `lambda: getattr(self.strategy,"params",{}).get("stop_loss_pct")`；AI 策略族的字段叫 **`stop_pct`**（ai_trader 更只有 `stop_pct` 统一覆盖），没有 `stop_loss_pct` ⇒ 恒取默认 7%+2% | live 下 ai_* 的交易所兜底止损（9%）比策略自身止损（3%~6%）更宽 ⇒ 兜底无意义；B7 场景里剩下的唯一保护就是这 9% | `stop_pct_source` 支持回退链 `stop_loss_pct → stop_pct → 子策略 stop_pct`，或在 ai_trader 上暴露只读 `stop_loss_pct` 属性 | P2 |
| C1 | `drl/evolve_engine.py:1218-1285`、`:3569-3591`；`web/api/evolve.py:380-440`；`engine/trading_engine.py:2277-2294` | 因子训练/部署 → 运行策略 | `_deploy_factor_strategy` 只 `register_dynamic` + `_upsert_ai_strategy`，**不 select、不 reload**；`/api/evolve/factor/deploy` 同；训练循环自动部署（:3577）也不接管。唯一的运行时回调 `reload_active_strategy_model` 只认 `meta_controller` / RL（`isinstance(st, RLAdaptiveStrategy)`），`factor_signal` 落到 `skipped` | 部署完必须**手动重选策略或重启**才生效；自动部署的 `evolve_combo_*` 若当前没在跑，就永远只是个"注册表里的候选"——"挖到 → 部署 → 交易"最后一跳靠人 | `_deploy_factor_strategy` 末尾调 `engine.reload_active_strategy_model`（新增 factor_signal 分支：按 name 重建实例并保留状态），或在 status 里明示 `runtime_reload="required_manual_select"` | P1 |
| C2 | `strategies/__init__.py:226`；`engine/trading_engine.py:2177` | 已部署 spec ↔ 运行实例 | `get_strategy` 只在**构造时** `st.update_params(_DYNAMIC[name]["params"])`；同名策略重复部署后，已在跑的实例参数仍是旧的 | 第二轮 `evolve_combo_BTC_USDT` 部署（version 递增）对正在跑的实例**零影响**，UI 显示 v2、实际跑 v1 | 部署后按 name 找到运行实例 `update_params(spec["params"])`；并把 `version` 写进实例供 UI/留痕对比 | P2 |
| C3 | `factors/mining.py:317-333`；`strategies/factor_signal.py:157-233` | 部署权重 ↔ 实际合成因子 | 同源部分成立：`CompositeFactorEvaluator` 与训练共享 `compute_factor_matrix` + expanding z（已核对 ✔）。但成员过滤后会**静默丢列并按剩余列重新归一**：`keys = [k for k in self.weights if k and factor_is_live(k)]`、`total = sum(abs(self.weights[c]) for c in cols)`，之后 `out += z[c]*w[c]` | 任一卷入因子 IC 衰变下线/该标的缺列，部署态组合的权重被**悄悄改写**——跑的不再是 OOS 验证过的那配方，且只有 `log.debug`。IC 证明失效却继续交易 | 成员数/权重与部署快照不一致时 fail-closed（返回 None → 不交易）或强制告警 + 自动停用该策略；把 `weights_effective` 写进留痕 | P1 |
| C4 | `factors/library.py:15`、`:44-49`；`strategies/factor_signal.py:162-233` | 因子定义 ↔ 已部署策略 | 因子注册在 import 时一次性写死（`_f(...)` 追加 `_LIB`/`_ALIVE`），部署侧只按 **key 字符串**引用权重，无版本/指纹锁定 | 任何一次因子实现改动（窗口、公式、单位）都会静默改变已部署 `evolve_combo_*` 的行为；`trials.jsonl` 的 `weights` 无法证明"跑的是哪版因子" | 在 spec 里存因子库指纹（`library.code_fingerprint()`）+ 每因子定义 hash；加载时不一致 → draft + 告警 | P2 |
| C5 | `web/api/evolve.py:390-398` vs `drl/evolve_engine.py:3577` | 权重来源 | 手动重部署从 **`_cascade_weights_<symbol>.json` 文件**读权重（可能与已部署 spec 不同轮），训练路径直接用**内存 weights**；代码自己承认 report/fitness 需要从上一版 spec 回退（`evolve.py:400-437`） | 双击同一标的可能拿到"文件里的新权重 + 旧报告"的组合，`evolve_meta` 与真实权重不同源 | 单一事实源：权重只从已注册 spec 读（或训练落盘时同时写 spec_id），文件降级为缓存并校验 hash | P3 |
| C6 | `drl/evolve_engine.py:1232-1238`、`:1287-1302` | 训练周期 ↔ 实盘周期 | 周期一致性硬门只在 `trading_mode == "live"` 且 `live_trading_config.symbol == symbol` 时生效（`_live_timeframe_for` 对非 live 恒 `None`） | paper/simulated 下可以在与实盘不同的周期上部署"已通过 OOS"的产物；正是文档里记录的"15m 训练 / 5m 实盘跑 6 周"那类事故的温床 | 改为"只要当前策略将要跑 TF≠训练 TF 就拒绝"（不看 trading_mode），或在 spec 里标 `trained_tf` 并在选股/启动 preflight 校验 | P2 |
| C7 | `drl/evolve_engine.py:1022`、`:2042-2054`、`:2102-2119` | 因子模型部署 API | `_deploy_lineages = ("factor_miner","strategy_drl")`，但 `_register_deployed_model` 只处理 `strategy_drl`/`DRL_*`，对 `factor_miner` **静默 no-op**；`deploy_model` 仍会返回 `ok=True, registered=True` | 潜在陷阱：任何将来走 `deploy_model("factor_miner")` 的调用会"报部署成功但没注册任何策略"，并可能已把 zoo 快照回退（半成功） | 对未实现的 lineage 显式返回 `ok=False, error="该谱系无策略注册器"`；或补 factor_miner 分支 | P3 |
| C8 | `strategies/factor_signal.py:279-286` | 因子下线 ↔ 在跑策略 | 因子离线时策略只是 `log.debug` 后 `return None`（不再产生信号），combo 则退化为 `factor 恒 0` | 实盘策略静默"停摆"：持仓不动、不再有新信号、无止盈止损逻辑更新，界面一切正常 | 下线时向 `monitor.alert` 推一条（按策略名去重），并把 `factor_status` 暴露到 `/api/trading/strategies` | P2 |
| D1 | `strategies/ai_trading.py:830-849`、`:816-828` | 元策略 `_ensure(mode)` → 子实例参数 | **核对通过（非缺陷）**：`_ensure` 创建时下发 overrides（`:834-836`），`update_params` 对**已存在**的 `_sub` 也重新下发（`:842-849`，含 martin 的 `base_size_pct` 映射 `:824-828`）；`_sub_overrides` 用当前 `_sub_mode` 选键名，正确 | "只在创建时下发一次"的怀疑**不成立**——`stop_pct/tp_pct/size_pct` 的热更能到已存在的子实例 | 保持；建议补一条单测锁死"update_params 后 `_sub.params` 同步"（现有 `tests/test_ai_trading.py:352` 只覆盖创建路径） | — |
| D2 | `strategies/ai_trading.py:864-881`、`:851-862`；`web/api/ai_trading.py:346` | `mode` 变更 ↔ 生效时机 | `mode` 不是下发给子实例的参数，而是每根K线由 `_pick` 读 `self.params["mode"]`；且 `on_candle` 里"持仓中沿用当前子策略"（`:866-868`），只有**空仓**时才 `self._sub=None` 重建（`:871-873`） | 持仓期间切换 mode：API 立即回 `applied=True`，实际要等平仓后下一根K线才生效；中间这段时间界面/留痕与事实不符（`sig.reason` 前缀仍是旧 `[mode]`） | 返回值里带 `mode_effective = pending_flat / immediate`；或允许持仓中切换（仅换"新开仓"的策略、保护位沿用旧子实例） | P2 |
| D3 | `engine/trading_engine.py:2183-2185` + B1 | 元策略 ↔ 多标的 | 每个 symbol 一个 ai_trader 实例、各自一个 `_sub`；但 mode 只下发主标的（B1）⇒ 主标的子策略是 `trend`，副标的仍是 `auto`（按 bb_width/slope 自行换挡） | 同一策略名在同一账户下跑出两种完全不同的行为；副标的的止损口径/频率与主标的不可比，绩效归因失真 | 同 B1；另在 `/state` 返回 `per_symbol_mode` 让分叉可见 | P1 |
| D4 | `strategies/ai_trading.py:838-839`、`:874-876`、`:794-806` | `_ensure` 重建 ↔ 持仓恢复 | 重建子实例时只继承 `self._restored_entry`，而该值**只在** `_entry` setter（引擎启动回填 `_restore_symbol_position_state`）里被赋值；运行期 mode 切换/策略切换都不会回填 | 与 B7 同根：重建后的子策略不认已有持仓，`protective_levels()=None` | 重建前从 `engine._current_state()` 或旧子实例取 `_entry_px/_side` 迁移（元策略应在 `on_candle` 里拿 `ctx["position"]`+旧入场价兜底） | P2 |
| E1 | `ai/`（无 `agents*`）；`ai/__init__.py` | "AI 子智能体" ↔ 主链路 | 仓库**没有** `ai/agents*`、`subagent`、多智能体配置；所谓"AI 角色"是单职责模块：`strategy_designer`（设计）、`iteration`（迭代）、`optimizer`（调参）、`reviewer`（复盘）、`lessons`（教训库）、`evals`（提示词金标）。仅 `docs/调研-DRL因子挖掘开源与论文-2026-10-12.md:45` 提到外部 RD-Agent 的多智能体方案 | 不存在"配置了但没人消费的 agent 池"这种断点；真正的问题是**这些角色之间也不互通**（见 E2-E5），每个都只连到"自己的上一轮" | 如果要往"多角色"走，先落一个共享的 `AnalysisContext`/`DecisionRecord`（见 F5），各角色读写同一份状态，而不是各自开关 | P3 |
| E2 | `ai/evals.py:63`、`:74`；消费者仅 `tests/` | AI 质量门 ↔ 运行时 | 金标集与 `evaluate_prompt/evaluate_design_prompt/evaluate_iterate_prompt` 在**生产代码零引用**（grep 命中仅在 `tests/test_ai_optim_items.py`、`test_evals_schema_coverage.py`、`test_prompt_evals.py`） | 提示词/schema 改动的回归保护只在 CI 里；运行时没有任何"这次输出质量是否退化"的度量，AI 输出退化只能靠用户察觉 | 在 `/api/ai/analyze` 与 design/iterate 后记录 `eval_score`（抽样跑金标），低于阈值进告警；或至少在 CI 里强制跑（现为测试集合，不确定是否 CI 必跑） | P2 |
| E3 | `ai/reviewer.py:60-66`、`:25-33`；`web/api/ai.py:1191` | AI 复盘 → 策略/参数 | 复盘结论只写 `OptimizationLog(kind="review")`；读者只有 reviewer 自己（取上一条做连续性）与 web 列表展示 | "AI 复盘"对交易零影响：不触发参数调整、不进 optimizer 的提示词、不影响模式；一周一次（`ai_review_interval=604800`）的复盘结论沉在展示页 | 复盘结论解析成结构化 `{suggested_params, risk_flags}` 后交给 `validate_and_apply_ai_params`（复用现成验证门），或在 optimizer 提示词里注入最近 3 条复盘 | P2 |
| E4 | `ai/lessons.py:70-83`；`ai/strategy_designer.py:569`、`:718`、`:773`；`ai/iteration.py:566`、`:746` | 教训库 ↔ 面向交易的 AI | 教训只在 designer/iteration 内部读写（按 executor 维度），`market_analyst`、`optimizer`、`decide` 都不读 | "AI 学到的教训"只影响"下一版策略怎么设计"，不影响"这笔单要不要开/怎么调参"；同一个坑（如阈值量纲）在调参/解读路径会重复踩 | 让 `optimizer`/`decide` 的提示词也注入 `safe_block(db, [adapter_name])`；教训增加 `scope`（design/optimize/analyze）字段 | P3 |
| E5 | `ai/iteration.py`；`web/api/ai.py:1003`、`:1102` | 迭代产物 ↔ 当前策略 | `engine.iteration` 只被 `/api/ai/iterate-strategy` 手动端点调用（`ai.py:1102`），无自动循环、无 KV 开关；产物注册为 dynamic 后不会自动成为当前策略 | "AI 自我迭代"实际是"用户点一次跑一代"；产物要生效仍需人工 `select_strategy`（与 C1 同一类"最后一跳靠人"） | 若要走自动迭代：加 KV 开关 + 与 C1 相同的运行时 reload；否则在 UI 上明确"需手动应用"（现在只靠用户理解） | P3 |
| F1 | `web/api/ai_trading.py:336-340` | 决策留痕 → 标的/分析 | `decision = {"mode","reason","source","degraded","indicators","dry_run","at"}`——**没有 symbol、timeframe、analysis_id、confidence、最终生效的 strategy 名**；`at` 是 epoch 秒 | 多标的时无法归因"这条决策是针对哪个标的"；无法与 Analysis 行、Trade 行对齐；事后审计只能靠时间猜 | `decision` 增加 `symbol/timeframe/analysis_id/analysis_ts/confidence/regime/strategy_name/per_symbol_mode` | P2 |
| F2 | `ai/market_analyst.py:147-154`、`:151` | 分析留痕 → 决策 | `Analysis(meta_json={"source","has_program"})`，无 decision_id、无被消费情况、无模型/档案名（profile 切换后无法分辨是哪份模型给的结论） | 分析表只是"展示表"，无法回答"这条结论有没有被用、用在哪单" | `meta_json` 补 `analysis_id(uuid)/profile/model/consumed_by([decision_id…])/snapshot_ts` | P2 |
| F3 | `core/database.py:59-61`；`strategies/ai_trading.py:880` | 成交留痕 → 决策/模式 | `Trade` 只有 `strategy`(64) + `reason`(255)；ai_trader 的 mode 只以 `sig.reason = f"[{self._sub_mode}] {sig.reason}"` 前缀存在，且 reason 可能被 255 截断（长 reason + 前缀） | 只能靠字符串前缀猜"这单是哪个 mode 下的"；无法关联到具体那次 decide；截断后连前缀都可能不可靠 | Trade 增列 `decision_id`/`strategy_version`（或把 mode 写进 `order_id` 旁的独立列）；若不能加列，至少把 `[mode]` 放到 reason **末尾**并保证不被截断 | P2 |
| F4 | `drl/trials_ledger.py:131-135`、`:300-322`；`core/database.py:111-135` | 因子留痕 ↔ 策略/成交 | `REQUIRED_FIELDS` 全是"因子挖掘轮次"维度（round_no/candidate_id/factors/weights/oos_ret/…），**没有** strategy/decision/trade 键；`EvolveRound` 有 round_no/model 但 `Trade` 没有 round_no | 三处留痕（`ai_trading_state.last_decision` / `analyses` 表 / `trials.jsonl`）**无法互相对上**，只能靠时间戳近似；"这个成交来自哪一轮挖掘/哪个配方/哪次决策"答不出 | 见 F5 的统一 id 方案 | P2 |
| F5 | 跨模块（建议项） | 三处留痕 ↔ 同一轮决策 | 现状是三条互不相交的记录链，唯一的"半连接"是 `Trade.reason` 的 `[mode]` 前缀 | 事故复盘时无法回答"AI 当时说了什么 → 选了什么模式 → 下了什么单 → 结果如何" | 引入 `decision_id`：`/decide` 生成 uuid → 写入 `last_decision` + 新 Analysis 行 `meta_json`；`Signal` 增 `decision_id`；`_record_fill` 落 `Trade.decision_id`；`trials.jsonl`/`EvolveRound` 增 `strategy_name+version`。一次改动即可把四条链缝起来 | P2 |

---

## 二、按任务项逐条回答（结论速览）

**1) AI 分析 ↔ 交易：分析结论 → 模式/参数/仓位这条链断在哪？**
- **断在"分析产出之后"**：`bias/confidence/regime/trade_plan/_math` 里，交易主链路只消费 `bias`+`confidence`（且只在人工 `/decide`），`regime`、`trade_plan`、`_math` 全部丢弃（A1/A2）。
- **仓位完全没接**：`confidence` 只做 `>=0.55` 的硬阈值，不映射 `size_pct`；`Signal.confidence` 的消费者只有 `strategies/meta.py`（集成/元策略），引擎风控/仓位不读它。
- **快照不是同一份**：策略 ctx 只有 `indicators`（`trading_engine.py:730-734`），AI/EV 各自重新 `_current_snapshot`；decide 还缺陈旧刷新与 htf（A3/A10）；`trade_on_open` 延后成交时 EV 用的是下一根K线。
- **EV 门**：只拦 buy、方向错配、震荡市 fail-open、不复用 `_math`（A7-A10）。

**2) `/api/ai-trading/decide` 的 mode 是否传到所有 symbol 克隆？**
- **没有。** `_apply_engine_params` 优先 `apply_strategy_params`（`web/api/ai_trading.py:131-133`），后者只改 `self.strategy`（`trading_engine.py:2244-2261`）；`update_strategy_params`（:2198-2205）才有 `for sym in self.symbols` 循环，但 decide/takeover **不走它**。同一根因还影响 AI 优化、验证门应用、策略仓库保存（B1/B2）。
- 附带：规则分支用**新实例**的默认参数做 `_pick`（B3），且 `select_strategy` 会把已调参数打回默认（B4）。

**3) 因子挖掘 ↔ 部署 ↔ 策略是否同源？部署后要不要重启？**
- **数值算法同源**（`compute_factor_matrix` + expanding z 与训练同函数，已核对）。
- **部署后不生效**：`_deploy_factor_strategy` 只注册，无 reload/select；`reload_active_strategy_model` 不支持 `factor_signal` ⇒ **必须手动重选策略或重启**（C1），且运行中实例不会吸收同名新 spec（C2）。
- **同源会被静默破坏**：成员下线/缺列 → 丢列并按剩余列重新归一（C3）；因子定义无版本锁定（C4）。

**4) `ai_trader._ensure(mode)` 对已存在子实例是否也收到更新？**
- **收到（怀疑不成立）**：`update_params` 会把 `stop_pct/tp_pct/size_pct` 重新下发给已存在的 `_sub`（`strategies/ai_trading.py:842-849`），martin 的 `base_size_pct` 映射也正确。
- 但 `mode` 本身不是下发参数，而是每根K线 `_pick` 现读（`:851-862`），**持仓中不生效、要等平仓**（D2）；副标的因 B1 收不到 mode（D3）；重建子实例时只继承 `_restored_entry`（D4）。

**5) 智能体/子代理是否与主链路脱节？**
- 没有 `ai/agents*`/subagent 配置（E1）。断的是**角色之间**：`evals` 只服务测试（E2）、`reviewer` 只写日志（E3）、`lessons` 只在设计/迭代闭环（E4）、`iteration` 仅手动端点（E5）。

**6) 三处留痕能否互相对上？**
- **不能。** `last_decision` 缺 symbol/analysis_id/confidence（F1），`Analysis.meta_json` 缺决策 id（F2），`Trade` 只有 strategy+reason 前缀（F3），`trials.jsonl` 无策略/成交键（F4）。唯一半连接是 `[mode]` 前缀。修法见 F5（一条 `decision_id` 贯穿）。

---

## 三、最值得先修的 3 条

1. **B7｜切换策略丢持仓上下文 → 真实持仓没有策略止损、且被当空仓继续开仓**（`engine/trading_engine.py:2175-2196` + `:473`；`strategies/ai_trading.py:794-806,889-890`）
   `/takeover`、`/decide`、`/drl/combo/apply`、UI 选策略都会 `select_strategy`，新实例 `_entry=None` ⇒ `protective_levels()=None`；paper/simulated 完全裸奔，live 只剩 7%+2% 兜底（且该兜底读的是 `stop_loss_pct`，AI 族用的是 `stop_pct`，见 B11）。**这是唯一会直接放大资金损失的断点**，且修法局部（select 后按 symbol 回填 `_entry/_entry_price/_side`）。

2. **B1+B2｜AI 决策/所有热更新只下发主标的**（`web/api/ai_trading.py:131-133`；`engine/trading_engine.py:2244-2261` vs `:2198-2205`）
   多标的场景下"AI 选模式/调参"对 `engine.strategies[副标的]` 完全无效：同一次决策，主标的跑 trend、副标的跑 auto。修法只需让 `apply_strategy_params` 复用 `update_strategy_params` 的全量循环，并用 2-symbol 回归测试锁死——**投入最小、覆盖面最大**（一处修复同时救活 AI 决策、AI 优化、验证门、策略仓库四条入口）。

3. **A1+A2｜AI 分析结论几乎无人消费（`regime`/`trade_plan`/`_math` 丢弃，`AI_ANALYSIS` 事件零订阅）**（`ai/market_analyst.py:155`；`web/api/ai_trading.py:313-320`）
   这是"AI/因子与交易决策该联动却断开"的**结构性断点**：定时解读对交易零影响，唯一通道只读 bias+confidence，AI 说"震荡"也会被路由到趋势策略。修法是把 `regime` 做一级路由 + `confidence` 映射仓位 + `trade_plan` 的 stop/tp 经校验写入参数，并给 `AI_ANALYSIS` 加订阅者。

> 紧随其后的两条（若还有预算）：**C1 因子部署后需手动重选/重启才生效**、**C3 组合因子成员下线后静默改权重**——都是"看起来在跑、其实跑的不是验证过的那份"。

---

## 四、证据摘录（关键行原文）

**A1 事件无订阅者**
```
ai/market_analyst.py:155
        await self._bus.publish(Event(EventType.AI_ANALYSIS, {"snapshot": snap, "result": result}, source="ai.market_analyst"))
core/events.py:15
    AI_ANALYSIS = "ai.analysis"
# 全仓 grep "AI_ANALYSIS" 仅这两处（+ tests 无）；无 subscribe
```

**A2 只读 bias/confidence**
```
web/api/ai_trading.py:313-317
            direction = str(res.get("bias") or res.get("direction") or "").lower()
            conf = _f(res.get("confidence"), 0.0)
            source = "ai"
            if direction in ("long", "up", "bull", "多", "看多") and conf >= 0.55:
                mode, reason = "trend", f"AI bias={direction} 置信 {conf:.2f} → 趋势 AI"
```

**A7/A8 EV 门写死 buy + 方向取自 math**
```
engine/trading_engine.py:975
                if getattr(_s, "signal_math_ev_gate", False) and getattr(signal, "side", "") == "buy":
engine/trading_engine.py:986-988
                    _allow, _reason = _gate(
                        "buy", _ev, True,
                        float(getattr(_s, "signal_math_ev_min", 0.0) or 0.0))
ai/math_gate.py:28-31
    if side != "buy":
        return True, ""
    if expected_value_pct is None:
        return True, ""
```

**A9 震荡 → EV=None → 放行**
```
ai/math_analysis.py:56-58
        else:
            # 震荡：区间策略——贴近下沿做多 / 上沿做空（同时给两个方案）
            pass  # 区间边界由前端基于 S/R 呈现，这里不强制给单点方案
ai/math_analysis.py:77-78
        ev_pct = None
        if direction in ("long", "short") and entry and stop and tp:
```

**B1 mode 只到主标的**
```
web/api/ai_trading.py:131-133
    fn = getattr(engine, "apply_strategy_params", None)
    if callable(fn):
        return await fn("ai_trader", dict(params))
engine/trading_engine.py:2255-2256      # apply_strategy_params：只主标的
            if self.strategy.name == name:
                applied = self.strategy.update_params(params)
engine/trading_engine.py:2201-2204      # update_strategy_params：全标的（decide 不走这里）
            last = {"params": self.strategy.update_params(params)}
            for sym in self.symbols:
                if sym != self.symbol:
                    self.strategies[sym].update_params(params)
```

**B3 决策用新实例的默认参数**
```
web/api/ai_trading.py:323          # 与 :332 同
                mode = get_strategy("ai_trader")._pick(
                    {"price": price, "indicators": ind})
strategies/__init__.py:229-229
        st = _REGISTRY[name]()        # 全新实例 → params 回到 default_params
```

**B4 select 重建=参数回默认 + 内置策略不落库**
```
engine/trading_engine.py:2183-2185
                clones = {s: get_strategy(name) for s in self.symbols}
            self.strategies = clones
            self.strategy = clones[self.symbol]
engine/trading_engine.py:2220-2223
        from strategies import _DYNAMIC
        spec = _DYNAMIC.get(name)
        if spec is None:
            return
```

**B7 切换不回填持仓**
```
engine/trading_engine.py:473
                await self._restore_live_position_state()
# ↑ 仅 _start_locked 内；select_strategy(:2175-2196) 内无任何回填
strategies/ai_trading.py:794-797
    @property
    def _entry(self) -> Optional[float]:
        if self._sub is not None:
            return getattr(self._sub, "_entry_px", None)
        return self._restored_entry
strategies/ai_trading.py:889-890
    def protective_levels(self, ctx: dict) -> Optional[dict]:
        return self._sub.protective_levels(ctx) if self._sub is not None else None
```

**B11 兜底止损读错键名**
```
engine/trading_engine.py:2358-2359
            self.order_manager.set_stop_pct_source(
                lambda: getattr(self.strategy, "params", {}).get("stop_loss_pct"))
engine/protective_stop.py:52-57
        base = self._default_pct
        if self._stop_pct_source is not None:
            v = self._stop_pct_source()
            if v and float(v) > 0:
                base = float(v)
# ai_* / ai_trader 的参数键是 stop_pct（strategies/ai_trading.py:761-764 等），无 stop_loss_pct ⇒ 恒 7%
```

**C1 部署不接管**
```
drl/evolve_engine.py:1281-1285
        register_dynamic(name, spec)
        await self._upsert_ai_strategy(name, spec)
        log.info("[evolve] 进化组合因子策略 %s %s 已部署（%d 个因子）", ...)
        return {"name": name, "version": version, "spec": spec}
# 无 select_strategy / 无 reload；web/api/evolve.py:438-440 同样只调它
engine/trading_engine.py:2277+       # reload_active_strategy_model：只认 meta_controller / RL，factor_signal → skipped
```

**C3 静默丢成员 + 重新归一**
```
factors/mining.py:317-321
        keys = [k for k in self.weights if k and factor_is_live(k)]
        if not keys:
            log.debug("[factor] 组合因子成员全部下线/不可用，跳过复算: %s", sorted(self.weights))
            return None
factors/mining.py:329
        total = sum(abs(self.weights[c]) for c in cols)     # 只对剩余列归一
```

**D1 已存在子实例**确实**收到参数（核对通过）**
```
strategies/ai_trading.py:842-849
    def update_params(self, params: dict[str, Any]) -> dict[str, Any]:
        applied = super().update_params(params)
        if self._sub is not None:
            overrides = {k: v for k, v in self._sub_overrides().items()
                         if k in self._sub.param_schema}
            self._sub.update_params(overrides)
        return applied
```

**F1 决策留痕缺字段**
```
web/api/ai_trading.py:336-340
    decision = {"mode": mode, "reason": reason, "source": source,
                "degraded": degraded,
                "indicators": {"slope": round(slope, 3), "bb_width": round(width, 4),
                               "rsi": round(rsi, 1), "atr": round(atr, 2)},
                "dry_run": bool(body.dry_run), "at": int(time.time())}
```

**F3 mode 只活在 reason 前缀里**
```
strategies/ai_trading.py:878-880
        if sig is not None:
            sig.strategy = self.name
            sig.reason = f"[{self._sub_mode}] {sig.reason}"
core/database.py:59-61
    strategy: Mapped[str] = mapped_column(String(64), default="")
    order_id: Mapped[str] = mapped_column(String(64), default="")
    reason: Mapped[str] = mapped_column(String(255), default="")
```

---

## 五、核对通过（反证，避免误改）

| # | 怀疑 | 核对结果 | 证据 |
|---|---|---|---|
| V1 | `ai_trader` 的统一覆盖参数只在子策略创建时下发一次，热更不进去 | **不成立**：`update_params` 对已存在 `_sub` 重新下发（含 martin `base_size_pct` 映射） | `strategies/ai_trading.py:816-828`、`:842-849` |
| V2 | `factor_signal` 的 combo 与训练端算法不同源（z 口径/权重归一不一致） | **同源成立**：共用 `compute_factor_matrix`、`CompositeFactorEvaluator` 按 `abs` 归一 + expanding z，与 `composite_factor(z_mode="expanding")` 一致 | `factors/mining.py:274-333`；`strategies/factor_signal.py:162-233` |
| V3 | 因子部署后策略需要"重启进程"才生效 | **比这更轻但同样严重**：只需 `select_strategy(<同名动态策略>)` 即可重建实例；但没有任何代码自动做，故人工必须干预（C1/C2） | `strategies/__init__.py:204-227`；`engine/trading_engine.py:2175-2185` |
| V4 | `math_ev_cached` 多标的仍会串 EV | **已在 10-19 修复**：缓存键已含 `symbol` + 开盘时间戳 | `ai/math_gate.py:56-68` |
| V5 | AI 校验器放过"AI 方向与程序方向矛盾" | **不成立**：`abs(program_score) >= 3` 时打回；弱确认只提示 | `ai/validator.py:182-192` |
| V6 | `decide` 与 `ai_trader` 对 slope/带宽各算一套（单位漂移） | **已统一**：decide 复用 `strategies.ai_trading._ind_vals` | `web/api/ai_trading.py:298-303` |
| V7 | 重启后 AI 接管状态会丢 | **已被并发改动修复**（09:56 新增）：`_restore_contract_and_ai_state()` 按 KV 恢复 select+mode | `engine/trading_engine.py:279-303`、`:459`（注意：它用的是 `update_strategy_params`，能覆盖全标的；B10 的 TTL 问题仍在） |

---

## 六、复现方式（只读，给下一位修的人）

```powershell
# 1) 事件订阅者：应只剩 2 处（定义+publish），说明无消费者
Select-String -Path . -Pattern 'AI_ANALYSIS' -Include *.py

# 2) mode 下发路径：apply_strategy_params 内无 for sym in self.symbols
Select-String -Path engine\trading_engine.py -Pattern 'def apply_strategy_params' -Context 0,28

# 3) 部署后是否 reload：_deploy_factor_strategy 末尾无 select_strategy
Select-String -Path drl\evolve_engine.py -Pattern 'async def _deploy_factor_strategy' -Context 0,70
Select-String -Path web\api\evolve.py -Pattern 'factor/deploy' -Context 0,60

# 4) 留痕字段：decision dict 无 symbol/analysis_id
Select-String -Path web\api\ai_trading.py -Pattern 'decision = \{' -Context 0,8
```

> 注意：本次审计期间 `engine/trading_engine.py` 正被另一代理修改（新增 `_restore_contract_and_ai_state`、
> `_try_protective_exit`、`_prot_levels`）。复现前先确认工作区未变，或以上文函数名定位而非行号。
