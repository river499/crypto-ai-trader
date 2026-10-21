# ADR-0003 · 成交时点口径 `trade_on_open = True`（与回测对齐）

- **状态**：Accepted（2026-10-21）
- **决策人**：项目负责人（用户批准"全部完成"）
- **相关文件**：`config/settings.py`、`config/config.yaml`、`engine/trading_engine.py`、`backtest/_matching.py`、`web/api/trading.py`（preflight）

## 背景

回测内核的成交时点**恒定**为：第 i 根 K 线**收盘**产生信号 → 第 i+1 根**开盘**成交（`backtest/_matching.py`，杜绝前视）。

而实盘/纸面引擎的开关 `trade_on_open` 默认是 `False`，即"信号当根收盘**即时成交**"。
两者差异不是"更快一点"这么简单：

- 回测用的价格是**下一根开盘**，实盘用的是**当根收盘**——实盘拿到的是一个回测里根本拿不到的价格；
- 在 1h/15m 上，收盘到下一开盘的跳空往往就等于策略的全部边际（尤其网格/区间类）；
- 结果是所有"回测通过"的结论被**系统性高估**，且这种高估**无法通过调参发现**（因为两边都在同一份被污染的结论里）。

审计（`docs/audits/B_trading_flow.md` #24）把它列为"回测↔实盘口径漂移"的核心项之一。

## 决策

1. `settings.trade_on_open` 默认改为 **`True`**；`config/config.yaml` 里原先显式写的 `false` 同步改为 `true`
   （仅改代码默认值不够——配置文件优先级更高，实测就是它盖住了代码默认值）。
2. 保留 `False` 作为**显式可选**的旧行为，但 `preflight` 新增检查项 `trade_on_open`：
   一旦被设为 `False`，启动前检查立刻给出 warning（"回测结论会被系统性高估"）。
3. 引擎侧行为不变：`trade_on_open=True` 时把信号挂到 `_pending_signals[symbol]`，下一根开盘按 OHLC 触及规则成交
   （含限价单 3 根未触及则取消，与回测 `_LIMIT_MAX_TRIES` 一致）。

## 后果

**正面**
- 回测结论与实盘行为**同一口径**；此后"回测通过"可以真正作为小仓试单的依据。
- 结构性消除一类前视：信号不可能再用"产生信号的同一根 K 线"的价格成交。

**负面 / 风险**
- 成交延后一根 K 线 → 纸面/实盘的既有净值序列会出现**一次性台阶差**，历史对比需注明切换点。
- 依赖"当根立即成交"的策略（极端短线）表现会变差——这是**回归真实**，不是退化。
- 回退方式：`config.yaml` 写 `trade_on_open: false` 即可（preflight 会告警）。

## 替代方案（未采用）

| 方案 | 未采用原因 |
|---|---|
| 反向对齐：让回测改成"当根收盘成交" | 等于把前视固化进回测内核，比现状更危险 |
| 保持默认 False，仅文档说明 | 默认值才是绝大多数人实际跑的口径；文档挡不住 |
| 引入"混合口径"（部分策略当根成交） | 会让同一份回测结论无法跨策略比较 |

## 实施要点（给改动的人）

1. **改默认值必须同时改 `config/config.yaml`**：配置文件优先级高于代码默认值——本轮就是代码改了 True
   但 yaml 里留着 `false`，实盘仍然按当根收盘成交（preflight 检查项当场抓出来）。
2. **切换点上要留痕**：纸面/实盘的历史净值序列在切换时刻会有台阶差，绩效看板/结项报告引用曲线时须注明切换日期。
3. **不要为"提速"把某类策略单独改回当根成交**：那会让同一份回测无法跨策略比较（见替代方案）。
4. **限价单行为随之一致**：`trade_on_open=True` 下限价单挂在下一根，最多重试 3 根（与 `backtest/_matching.py::_LIMIT_MAX_TRIES` 一致），改任一侧要同步另一侧。

## 验收（可复现）

```powershell
# ① 配置生效
$env:PYTHONIOENCODING="utf-8"; .venv\Scripts\python.exe -c "from config.settings import settings; print(settings.trade_on_open)"   # 期望 True
# ② preflight 检查项存在且 ok
#    GET /api/trading/preflight → checks 里 name=trade_on_open, ok=true
# ③ 引擎行为：信号挂起、下一根开盘成交
.venv\Scripts\python.exe -m pytest tests/test_start_preflight.py tests/test_engine_interconnect.py -q
```
