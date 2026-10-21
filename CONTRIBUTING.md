# CONTRIBUTING

> 本文件是**门禁清单 + 红线**，不是礼仪手册。每条都对应可执行的命令或 CI 检查（`.github/workflows/ci.yml`）。

## 1. 分支规范

| 前缀 | 用途 | 示例 |
|---|---|---|
| `feature/` | 新功能 | `feature/ai-trading-board` |
| `fix/` | 缺陷修复 | `fix/short-protective-stop` |
| `docs/` | 纯文档 | `docs/adr-0002-contract` |
| `refactor/` | 不改行为的重构 | `refactor/order-manager-fifo` |
| `chore/` | 工具链/依赖/CI | `chore/pre-commit` |

命名规则：`<前缀>/<kebab-case-短描述>`，不超过 4 个词；涉及模块可加前缀：`fix/engine-short-fifo`。
**禁止**直接向 `main` 推送；`main` 只接受通过 CI 的合并。

## 2. 提交规范（Conventional Commits）

格式：`<type>(<scope>): <subject>`
- `type`：`feat|fix|docs|refactor|test|perf|chore|polish`
- `scope`：模块名（`engine`/`backtest`/`strategies`/`web`/`drl`/`ai`/`core`/`docs`）
- `subject`：中文或英文均可，**动宾结构**，不超过 50 字；正文写"为什么"，不写"改了什么"

```
fix(engine): 空头持仓在 _position_book 里恒为 0，导致兜底止损被撤

position_book 过去只从 _live_lots（long-only）取数量，空头时返回 (0,0)，
_resync_protective 据此判定"可保护量 0"并 release 掉服务端止损，空头裸奔。
改为空头从 _live_short_lots 取且返回负数量，protective 侧按 side 挂 buy 单。

Refs: docs/audits/B_trading_flow.md#B15
```

```
feat(strategies): 新增 AI 交易板块四策略与元策略

ai_light/ai_trend/ai_grid/ai_martin + ai_trader(auto 切换)，全部确定性实现；
真实数据 3000 根验证：ai_trader 4/4 为正、ai_grid 4/4 为正且回撤 <1.2%。

Refs: .optim/ai_trading_backtest.py
```

**一个提交一件事**：修 bug 与重构不要混在一个提交里；跨模块改动拆成多个提交，便于单点回滚。

## 3. 改动前必读：门禁清单

按顺序跑，**任何一项红都不许提交**：

```powershell
# ① 静态检查（全仓库必须 0 error）
.venv\Scripts\python.exe -m ruff check .

# ② 改动相关的测试子集（先小后大）
.venv\Scripts\python.exe -m pytest tests/test_<相关模块>.py -q

# ③ 若改了前端（web/static/index.html）
.venv\Scripts\python.exe scripts/build_frontend.py
.venv\Scripts\python.exe scripts/check_js.py

# ④ 全量回归（提交前必跑，约 5-6 分钟）
.venv\Scripts\python.exe -m pytest tests -q
```

已知可接受失败（**唯一一条**）：
`tests/test_runtime_footprint.py::test_freeze_gc_moves_objects_to_permanent_generation`
—— GC 顺序 flake，单独运行 3/3 通过。**除它以外的任何红都必须修，不许"下次再说"。**

## 4. 红线（违反必须回退）

1. **改 public API / 配置字段 / 策略 schema / 数据表结构** → 必须先写 ADR（`docs/adr/`）并评审通过，再动代码。
   - 配置字段数有计数锁：`tests/test_param_values_unchanged.py`（71 项基线）、`tests/test_param_rename_lock.py`（`getattr` 兜底值必须等于字段默认值）。
   - `web/api/evolve.py::_CONFIG_KEYS` 有冻结契约：`tests/test_ai_params_api.py::test_config_whitelist_frozen_contract`。
2. **死代码先判定是否为 DRL/历史实现** → 不许直接删。项目里 9 处标记为 `DRL_HISTORICAL` 的代码是历史证据链。
3. **口径唯一**：保证金/强平价/资金费只许走 `core/contract.py`；成交时点只许读 `settings.trade_on_open`；
   任何地方再写一份公式＝引入漂移（历史上发生过 3 次）。
4. **不许把"回测好看"当结论**：任何收益结论必须同时给出相对强基线的增量与样本外区间（见 `docs/结项-因子挖掘路线封存说明-2026-10-13.md` 的方法论）。
5. **不许静默失败**：新增的 `except` 必须 `log.warning` 并带上下文；禁止裸 `except: pass`（存量例外不计）。
6. **实盘相关改动必须可一键回到现货语义**：`contract_enabled=false` + `contract_leverage=1` + `contract_short=false`。

## 5. 回滚规范

- **每步可回滚**：一次提交一个逻辑单元；跨模块改动拆提交。
- **台账先行**：动手前在 `.optim/`（不入库）或 PR 描述里记"改了什么/为什么/如何验证/如何回滚"。
- **配置回滚**：`contract_enabled`、`trade_on_open`、`FACTOR_TRAINING_ENABLED` 等开关型改动，回滚=改回一个布尔/一行常量。
- **数据回滚**：任何写库改动（参数落库、部署记录）必须能在不改代码的情况下撤销（KV 覆盖 / 重新部署）。
- **回滚后必须复跑**：受影响测试子集 + 全量，并记录 junit 结果。

## 6. 文档义务

- 新增/改变行为 → 更新 `CHANGELOG.md`（`[Unreleased]` 段）。
- 新增文档 → 在 `docs/README.md` 索引里登记（CI 的 `check_doc_sync` 会检查引用一致性）。
- 架构级决策 → 新增 `docs/adr/NNNN-*.md`，状态 `Accepted`；被推翻时改状态为 `Superseded by NNNN`，**不删除**。
- 审计结论 → 复制到 `docs/audits/` 入库（`.optim/` 被 `.gitignore` 忽略，放那里等于没留档）。
