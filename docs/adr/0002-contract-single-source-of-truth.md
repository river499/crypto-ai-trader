# ADR-0002 · 合约与做空：单一真源 `core/contract.py` + `contract_enabled` 总开关

- **状态**：Accepted（2026-10-20，2026-10-21 补 `contract_enabled`）
- **决策人**：项目负责人（用户决策：仅 OKX USDT 本位永续 / 完整建模资金费+维持保证金+强平价 / 全策略默认可空）
- **相关文件**：`core/contract.py`、`config/settings.py`、`exchange/paper.py`、`engine/{order_manager,risk,trading_engine,protective_stop}.py`、`backtest/{engine,_matching}.py`、`docs/全局做空与合约交易-契约.md`

## 背景

做空/合约能力此前是**碎片化**的：保证金与杠杆散落在 `paper.py`/`order_manager.py`/`risk.py`，回测的 `contract_short` 与实盘的 `settings.strategy_short_enabled` 是两套判据，且：
- 回测**不建模强平**（注释明写"实盘需另实现"），资金费只有标量近似；
- 纸面账户的 `mark_price/settle_funding` **只有测试调用**（永不强平、不收资金费）；
- `OKX` swap 下单缺 `contractSize` 换算（BTC 实际名义额只有本地的 **1/100**）；
- 平空回补被记成**幻影多头**，空头持仓在账本里恒为 0（兜底止损被"对齐"撤掉）；
- 风控只看 `settings.contract_short`、下单看 `allow_short(settings, strategy)` ⇒ 旧字段下真开空但闸门短路。

## 决策

1. **单一真源**：`core/contract.py` 提供 `MarginSpec`、`initial_margin`、`maintenance_margin`、`funding_payment`、`liquidation_price`、`liquidation_distance`、`is_liquidated`、`allow_short`、`resolve_spec`。
   **任何模块禁止再写一份保证金/强平/资金费公式**（历史漂移 3 次）。
2. **总开关具执行权**：新增 `settings.contract_enabled`。为 `False` 时 `resolve_spec()` **恒返回 1x/cross**、`allow_short()` 直接 `False`——
   即使 `contract_leverage/contract_short` 还留着旧值也不会生效。
3. **符号约定**：`qty>0` 多头、`qty<0` 空头、`notional=|qty|×price`；空头成本用独立 FIFO 队列 `_live_short_lots`。
4. **交易所边界换算**：内部单位一律"基础币"，`exchange/manager.py::create_contract_order` 在边界做 `contractSize` 换算并把 `amount` 回写为基础币（调用方口径不变）。
5. **双向兜底止损**：`protective_stop.sync(..., side="short")` 挂 **buy** 方向触发单（触发价在现价上方），方向参与对齐判定。
6. **判据统一**：`RiskManager._short_allowed()` 与下单同源（`allow_short`），任一侧说允许即**开启**闸门（闸门多开是保守方向）。
7. **默认值**：全策略 `use_short=True`（可单策略关闭），但真实生效仍需 `contract_enabled=True`。

## 后果

**正面**
- 回测/纸面/实盘/风控/Pine **同一套口径**；端到端实测：50× 逐仓做空触发强平 1 次、资金费方向正确（净空头收取）、保证金峰值可追踪。
- "关掉合约"是真关（`enabled=false` 即回现货 1x），可一键回退。

**负面 / 风险**
- 关闭状态会**丢弃**已填的杠杆值（归一为 1x），重开需重填——前端已提示"杠杆已保存但总开关关闭，实际仍按 1×"。
- 空头服务端兜底止损的触发方向与多头镜像，运维看挂单时要注意 `side=buy` 才是空头止损。
- 保证金/强平公式为 OKX 低杠杆档简化式，高杠杆档位需按交易所档位表校准（已在契约文档标注）。

## 替代方案（未采用）

| 方案 | 未采用原因 |
|---|---|
| 各模块各自实现保证金/强平 | 已证明会漂移（回测与实盘止损精度不一致） |
| 用 ccxt 统一 `amount` 语义（张） | 会污染账本/风控/绩效全部下游口径，改动面更大且更易错 |
| 只做多不做空 | 不满足"全局支持做空"的诉求 |

## 实施要点（给改动的人）

1. **新增合约相关计算前先看 `core/contract.py`**：保证金/强平/资金费/做空许可四类，**只允许调用**，不允许复制公式。
2. **加字段要同步三处**：`config/settings.py`（默认值）、`core/contract.py::resolve_spec`（读取）、
   `tests/test_param_rename_lock.py`（`getattr` 兜底必须等于字段默认值，否则测试立刻红）。
3. **改 `BacktestConfig` 的合约字段时，检查 `web/api/backtest.py` 的请求模型是否透传**（用户面板要能设置才算通）。
4. **实盘切合约前必须先纸面演练**：`POST /api/trading/contract {enabled:true, leverage:3}` → 纸面跑一轮 →
   确认 `liquidation_count` / `funding_paid` / `protective_stop.status()` 三者都对得上，再切 `trading_mode=live`。
5. **回滚顺序**：先 `enabled=false`（引擎立即回 1x）→ 再确认无未平仓空头 → 最后才改代码。

## 验收（可复现）

```powershell
.venv\Scripts\python.exe -m pytest tests/test_contract_core.py tests/test_contract_backtest.py `
  tests/test_contract_paper.py tests/test_contract_engine.py tests/test_contract_api.py `
  tests/test_contract_size.py tests/test_short_bookkeeping.py tests/test_protective_short.py `
  tests/test_risk_short_predicate.py -q     # 全部契约（约 60 条）
# 端到端（HTTP）：开 5x → 跑回测看 liquidations/funding_paid → 复位 enabled=false
```
