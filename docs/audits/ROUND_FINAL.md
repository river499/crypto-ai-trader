# 互联互通收尾（2026-10-21，用户"全都完成"）

## 本轮完成

| # | 断点 | 修法 | 证据 |
|---|---|---|---|
| 10 | **`trade_on_open=False`**：实盘按当根收盘成交，回测恒为次根开盘 ⇒ 回测结论被系统性高估 | 默认改 `True`（与回测口径一致）；`preflight` 新增检查项，显式设为 False 时给出 warning | `tests/test_start_preflight.py`(4) 全绿 |
| 11 | 回测 progress 只把成交放在 `last_item` 里，前端读顶层 ⇒ **实时成交表永久为空** | 载荷同时给顶层 `last_trade`（保留 `last_item` 兼容） | `test_contract_api` / `test_backtest_*`(12 文件) |
| 12 | AI 决策体 `applied.strategy` 键名与后端不一致；接管 `warnings` 不显示 | 前端 `applied.strategy || applied.name`；显示 `d.warnings` | 构建 + check_js 通过 |
| 13 | 合约回测的 `liquidations / funding_paid` 前端一处不展示（10× 做空与 1× 现货结果卡一样） | 结果卡新增「强平次数」「资金费」两项（正=支付/负=收取） | 同上 |
| 14 | 前端不显示生效的 `margin_mode` | 合约卡新增"当前生效：N× · 全仓/逐仓 · 维持保证金 x%"；总开关关闭时提示"杠杆已保存但实际按 1×" | 同上 |
| 15 | AI 决策的 `source / ai_evidence(regime, EV)` 拿到不展示 | 决策块新增三个 pill（AI 决策/规则降级、regime、EV，EV<0 标橙） | 同上 |

## 明确不做（说明理由，避免"看起来漏了"）
- **前端 16 个"功能孤岛"**（cost-scan / backtest/portfolio / multi-window / evolve versions+rollback / ai auto-optimize /
  market+ops overview / factors ic-history / trading alerts / strategy-repo 模板库 / drl models / exchanges contract 等）：
  它们是**独立功能未接入导航**，不是"该通不通的契约断裂"。逐个人工接 UI 属于新增功能排期，不在本次"互联互通"范围内。
  审计报告 `.optim/integration/D_frontend_api.md` 已逐条列出，可直接作为后续需求清单。

## 验证
- 全量 **2509 测试 / 1 失败**（唯一失败 = 既有 `test_runtime_footprint` GC 顺序 flake，单独跑通过）
- `ruff` 干净；前端 `build_frontend.py` + `check_js.py` 通过（737KB，静态引用警告 0）

## 口径变更提醒（用户已批准）
`trade_on_open=True` 后，**实盘/纸面的成交价改为下一根 K 线开盘价**（此前为当根收盘价）。
这意味着：历史成交对比、既有纸面净值序列会有一次性台阶差；如需旧行为，在 `config.yaml` 显式写 `trade_on_open: false`，
preflight 会立刻给出不一致警告。
