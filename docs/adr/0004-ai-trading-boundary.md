# ADR-0004 · AI 交易板块边界：确定性策略 + AI 只做选模式/调参/风控覆盖

- **状态**：Accepted（2026-10-19，2026-10-20 补实盘消费链路）
- **决策人**：项目负责人
- **相关文件**：`strategies/ai_trading.py`、`web/api/ai_trading.py`、`web/static/index.html`、`docs/AI交易板块.md`、`tests/test_ai_trading.py`、`tests/test_engine_protective_levels.py`

## 背景

需求是"由 AI 全权接管交易"，包含四套策略（轻度进取型 / 趋势 AI / 网格 AI / AI 马丁），并要求网格与马丁具备**动态止损**以防"抗单"。

若按字面实现成"大模型逐笔决定买卖"，会立刻遇到三个无法回避的问题：
1. **不可回测**：LLM 输出不确定，无法用历史数据做样本外验证；
2. **不可复现**：同一行情两次运行结论不同，无法定位是策略问题还是采样问题；
3. **不可风控**：模型的"决定"没有可枚举的边界，风控闸门（保证金/强平距离/敞口）无从挂载。

## 决策

1. **执行层确定性**：四套策略全部实现为 `Strategy` 子类（`on_candle` / `on_fill` / `protective_levels`），
   走与内置策略完全相同的撮合、风控、记账链路——因此**可回测、可复现、可被风控约束**。
2. **AI 的职责收窄到三件事**：
   - 选模式（`regime` / `bias` + `confidence` → `light|trend|grid|martin`）；
   - 调参数（`update_strategy_params`，含单策略 `use_short`）；
   - 风控覆盖（`stop_pct`/`tp_pct`/`size_pct` 统一覆盖，避免"想调 ai_grid 的止损只能改代码"）。
3. **`/api/ai-trading/decide` 是唯一的 AI 决策入口**，且必须：
   - `dry_run=True` 可先看结论再应用；
   - AI 不可用时走**确定性降级**，并在 `degraded` 字段明示原因；
   - 把 `regime` / `_math.expected_value_pct` / `trade_plan` 一并写进 `ai_evidence`（**EV<0 时一票否决趋势策略**）。
4. **执行层不读 LLM**：`ai_trader` 的 auto 切换是"趋势强度 + 带宽"的确定性规则，不是模型逐笔决策——
   这一点写进了策略模块 docstring 与用户文档，避免"AI 全权"名不副实。
5. **`protective_levels()` 的消费链路必须打通**：审计发现它此前**只有回测**消费，实盘/纸面只按收盘价判止损。
   现由引擎在每根 K 线记录保护位、下一根按 `high/low` **触价**判定并以触价位平仓（`bypass_risk=True`），
   使 AI 策略的"动态止损"在实盘与回测**同精度**（`tests/test_engine_protective_levels.py`）。

## 后果

**正面**
- 四套策略可用真实历史数据验证（3000 根 × BTC/ETH × 1h/15m）：`ai_trader` 4/4 为正、`ai_grid` 4/4 为正且回撤 <1.2%。
- 参数与模式可热更新、可回滚；决策有留痕（`ai_trading_state.last_decision`）。

**负面 / 风险**
- "AI 全权接管"的**实际边界**是"AI 选模式/调参 + 规则执行"，需要在使用文档里反复说明，否则用户预期会超纲。
- 动态止损依赖撮合内核消费保护位；空头方向的服务端兜底单（buy 方向）已支持，但仍是"触发式市价单"，极端行情滑点不可控。
- LLM 的 `regime` 若长期与真实行情背离，决策质量会下降——**必须有确定性降级兜底**（已实现）。

## 替代方案（未采用）

| 方案 | 未采用原因 |
|---|---|
| LLM 逐笔下单 | 不可回测/不可复现/无法挂风控闸门 |
| 只做一套"AI 综合策略" | 用户明确要求四套（震荡/趋势/网格/马丁）且各有风控侧重 |
| 让 AI 直接改策略代码并上线 | 无人工审核的代码上线风险过高；现有 `strategy_designer` 产物仍需人审门 |

## 实施要点（给改动的人）

1. **新增 AI 策略必须实现三个钩子**：`on_candle`（信号）、`on_fill`（成本/方向/加仓计数）、`protective_levels`（触价保护位）。
   缺 `protective_levels` 的策略在实盘只能按收盘价止损，与回测精度不一致。
2. **策略内部状态机要覆盖六种成交组合**：开多/加多/平多/开空/加空/平空；`on_fill` 用**带符号账本**判断"这笔是平还是开"，
   不能只看 `side`（做空的平仓腿是 `buy`）。
3. **AI 输出必须可降级**：任何读 LLM 结果的地方都要有确定性兜底，并在响应里用 `degraded` 说明原因（禁止静默失败）。
4. **`/decide` 的 `apply` 与 `dry_run` 必须是同一套判定**：先 `dry_run=true` 看结论，再 `dry_run=false` 应用，
   避免"试算说 A、应用跑 B"。
5. **参数透传**：`ai_trader` 的 `stop_pct/tp_pct/size_pct` 是统一覆盖层（0=跟随子策略默认）；新增子策略参数时记得在
   `_ensure()` 的映射里补上，否则面板上调了不生效。

## 验收（可复现）

```powershell
.venv\Scripts\python.exe -m pytest tests/test_ai_trading.py tests/test_short_strategies.py `
  tests/test_engine_protective_levels.py -q      # 策略 + API + 保护位消费
# 真实数据（3000 根，含手续费与滑点）
.venv\Scripts\python.exe .optim\ai_trading_backtest.py
# 线上：POST /api/ai-trading/decide {dry_run:true} → mode/source/ai_evidence 三项齐全
```
