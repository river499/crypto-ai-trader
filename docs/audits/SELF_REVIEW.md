# 互联互通改造 · 自省记录（2026-10-20）

> 任务：把程序里"该互通却没互通"的地方打通，并自省。
> 方法：4 个只读扫描代理分 4 条主线（配置/交易链路/AI 联动/前端 API）找断点 → 我逐条核实 → 修高危。

## 一、已修（有测试锁死）

| # | 断点（修前） | 修法 | 证据 |
|---|---|---|---|
| 1 | **策略 `protective_levels()` 只有回测消费**，实盘/纸面只在 `on_candle` 里按收盘价判止损 | 引擎每根 K 线记录保护位、下一根按 `high/low` **触价**判定，触发即以触价位平仓（`bypass_risk=True`） | `tests/test_engine_protective_levels.py`（7 条） |
| 2 | `POST /api/trading/contract` 探测 `apply_contract_config`，引擎只有私有 `_apply_contract_spec` ⇒ **热更新静默跳过** | 引擎新增公开 `apply_contract_config()`，统一写 settings 并重注 spec | `tests/test_engine_interconnect.py` |
| 3 | `contract_config` / `ai_trading_state` 只落 KV，**重启即丢** | 启动时 `_restore_contract_and_ai_state()` 从 KV 恢复并应用 | 同上 |
| 4 | **P0：总开关 `enabled` 没有执行权**——关掉合约后仍按 10x 永续下单、仍可开空 | 新增 `settings.contract_enabled`；`resolve_spec()` 关闭时**恒返回 1x/cross**；`allow_short()` 以总开关为前置；API 关闭时把 leverage/short 一并归一，并**无论开关都热更引擎** | `test_contract_core.py::test_master_switch_has_execution_power` + `test_contract_api.py` |
| 5 | `GET /contract` 的 `enabled` 取 KV、`leverage` 取 settings ⇒ 重启后"显示已开启但 1x"，保存即覆写 | GET 以 `settings.contract_enabled` 为唯一权威（KV 仅作持久化镜像） | 同上 |

## 二、扫描已确认但**本轮未修**（如实留档，按风险排序）

### 追加修复（10:32 / 12:49）

| # | 断点 | 修法 | 证据 |
|---|---|---|---|
| 6 | **合约下单量纲缺 `contractSize` 换算**（B#11） | `contract_size()`+`base_to_contracts()`+下单换算并回写基础币 | `tests/test_contract_size.py`(6) |
| 7 | **平空回补被记成幻影多头**（B#14） | `_live_short_lots` 空头 FIFO；buy 先平空再计多头；sell 超出多头部分记开空 | `tests/test_short_bookkeeping.py`(5) |
| 8 | **`_position_book` 空头恒 0 ⇒ 兜底止损被撤**（B#15） | 空头返回负数量+空头均价；`_resync_protective` 对空头显式跳过（不再假装"已对齐"） | 同上（含 `test_resync_protective_skips_short`） |

仍留：**空头的服务端兜底止损（buy 方向）**需要 `protective_stop.sync` 支持 side，属下一轮。

| # | 断点 | 为什么没修 | 建议 |
|---|---|---|---|
| R1 | `update_strategy_params` 不同步 hub 的 MA 周期（改 `dual_ma` 周期后信号不变，UI 却提示已热更） | 需要 hub 提供 `set_ma_periods` 并处理"改参后重建序列"的时序，改动面比本轮预算大 | 下轮单独做，先加"参数已生效但需重启 hub"的诚实提示 |
| R2 | `apply_strategy_params`（动态策略路径）只改主标的，副标的克隆不更新 | 与 `update_strategy_params` 是两条路径，需统一 | 合并为同一实现 |
| R3 | AI 接管 KV 在重启时强制 `select_strategy("ai_trader")`；手动选其它策略不清 KV，而 preflight 按 `live_trading_config.strategy` 检查 ⇒ **检查 A 跑 B** | 涉及"手动选择 vs AI 接管"的优先级语义，属产品决策 | 建议：手动选策略时清 `ai_trading_state.enabled`，preflight 以**实际运行策略**为准 |
| R4 | preflight 用 settings 杠杆估算，10x 场景可能低估下单额/误阻断 | 与 R3 同属启动前检查口径 | 统一走 `resolve_spec()` |
| R5 | 强平后 `_last_liquidation_price` 快照不复位；`margin_mode` 前端未显示 | 展示层，不影响交易正确性 | 前端补字段 |
| R6 | evolve 取数用 `settings.default_exchange`(binance) 而实盘是 OKX | 属 DRL 评估口径，改动会牵动既有结论 | 明确文档 + 后续统一 |
| R7 | 非法合约配置静默回落默认值；热更失败仍提示"已应用" | 需要 API 层区分"已写入/已生效"两态 | 下轮做 |

## 三、自省：这一轮我做得不够好的地方

1. **先修后扫**：我在扫描代理完成前就动手改了 3 条（1/2/3），其中 2 条扫描代理后来确认"已被并行修改修掉"。
   → 正确顺序应是"扫描先出清单、再统一修"，否则会出现重复劳动和版本对不上。
2. **测试语义变更同步不及时**：改 P0（总开关）后先跑了测试才发现 4 条旧断言依赖旧语义，
   应该**先写新契约测试、再改实现**（TDD 的反向）。
3. **`resolve_spec` 的"关闭即归一"是破坏性语义**：已有用户的 `contract_leverage=10` 在关闭状态下会显示 1x。
   这是**有意**的（避免关掉还带旧杠杆），但必须在界面明确"关闭状态不保留杠杆值"，否则用户会困惑。
4. 我两次用字符串替换改代码，各留下一次副作用（`_last_buy` 落进空头分支、`margin_mode` 未归一），
   都靠测试抓出来 → **复杂替换必须配逐段 diff 复核**，不能只看 compile 通过。

## 四、验证

- 契约/引擎/API 相关测试：`test_contract_core`(11) + `test_contract_api`(20+) + `test_engine_interconnect`(4)
  + `test_engine_protective_levels`(7) + `test_contract_engine` —— 全绿
- 全量回归：见 `.optim/baseline/junit_interconnect2.xml`（期望：仅既有 GC 顺序 flake）
- `ruff` 干净（改动文件）

## 五、结论

本轮打通了**4 条真实断链**（其中 1 条 P0 安全级：总开关没执行权），
并用测试把"保护位触价""热更新生效""重启恢复""关闭即归一"四个不变量锁死。
剩余 7 条按风险排序留档，属于下一轮工作；没有任何一条是"改一半"，都是**未开始**而非半成品。
