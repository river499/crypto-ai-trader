# ADR-0001 · DRL 因子挖掘受控恢复（策略 DRL 维持关闭）

- **状态**：Accepted（2026-10-19）
- **决策人**：项目负责人（用户选项 A："受控恢复"）
- **相关文件**：`drl/evolve_engine.py`、`tests/test_evolve_api_guards.py`、`.optim/e2e_factor_mining.py`、`docs/结项-因子挖掘路线封存说明-2026-10-13.md`

## 背景

2026-10-13 项目对 DRL 路线做过一次**结项封存**，依据 9 份证据文档得出：

- 方向性交易：15m/1h/4h 三周期零成本下仍为负；9.2 年长窗 OOS 中位 **−74.6%**（0/9 为正）；**DSR ≈ 0**；成本是毛收益的 11~19 倍。
- 因子池对收益方向：primary 层 248 个单元最大 |IC| 0.1537 < Bonferroni 阈值 0.1673 ⇒ 通过 0；随机对照下"实测还不如噪声"。
- 因子池对波动率：自身有信息（IC 0.64）但对强基线**无增量**（ΔR² 中位 −0.272）。
- 波动率目标化：12/12 格配对净收益差全负；连 oracle（完美预知波动）都无法改善 Sharpe。

据此，两条训练循环被常量硬关闭：`STRATEGY_TRAINING_ENABLED = False`（2026-10-11）、`FACTOR_TRAINING_ENABLED = False`（2026-10-12）。

## 决策

1. **只恢复因子挖掘**：`FACTOR_TRAINING_ENABLED = True`，`STRATEGY_TRAINING_ENABLED` 维持 `False`
   （任务诉求是"恢复 DRL 因子挖掘"；"放弃策略 DRL 训练"是另一条刻意决策，未被要求推翻）。
2. **封存结论不撤销**：`_factor_miner_view()` 新增 `route_note` 横幅，明示"该路线 2026-10-13 判定无边缘，当前为受控实验性运行；部署仍须过 `oos_ret>0` + PBO/DSR 门"。
3. **端到端可复现**：`.optim/e2e_factor_mining.py` 固定 `random.seed(42)` / `np.random.seed(42)`，跑通一轮真实训练（3.0s），首轮处置 `oos_rejected`（`|rank_ic|=0.0296 < 0.03`）——与封存结论一致，**未伪造边缘**。
4. **契约测试同步**：原 4 条"强制关闭"测试（锁定常量必须为 False）替换为 2 条"受控恢复"测试（常量 True + 状态带 route_note + 循环可被 spawn），安全属性由部署门测试继续覆盖。

## 后果

**正面**
- 恢复能力（可继续做因子研究），同时保留一条**可一键回退**的路径（改回 `False` 一行）。
- 任何人打开状态面板都会看到"无边缘"的结论，不会把实验产出误当已验证收益。

**负面 / 风险**
- 训练循环会消耗 CPU；若长期无产出，需人工再评估是否重新关闭。
- 产出物（候选因子/组合）仍可能被误读为"新发现"，依赖 `route_note` 与部署门两道提示。

**运维提示**：关闭方式 = `FACTOR_TRAINING_ENABLED = False` 一行；配置面/接口**无法**改这个常量（软件强制）。

## 替代方案（未采用）

| 方案 | 未采用原因 |
|---|---|
| 机械恢复（直接改 True 且不提封存） | 会把"已证死"的路线包装成正常能力，误导后续决策 |
| 不恢复，仅交付诊断 | 不满足任务"恢复因子挖掘"的字面要求 |
| 同时恢复策略 DRL | 未被要求；且策略 DRL 的直接证据（OOS −74.6%）更差 |

## 实施要点（给改动的人）

1. **只改常量 + 状态横幅，不改训练逻辑**：`_train_factor_miner_once()` 本体一行未动，保证"回退=改一个布尔"。
2. **横幅必须跟着状态走**：`_factor_miner_view()` 在 `enabled=True` 时附 `route_note`；关闭时不附（避免误导"还在实验"）。
3. **不要在配置面开新入口**：`apply_config` 仍然改不动这个常量（软件强制），这是刻意设计——避免"界面上点一下就把封存结论绕过去"。
4. **新增/修改测试时注意方向**：契约测试锁的是"受控恢复"这个状态；若未来再次关闭，需同时把测试改回"强制关闭"契约（不能只改常量）。

## 验收（可复现）

```powershell
# ① 常量与横幅
.venv\Scripts\python.exe -m pytest tests/test_evolve_api_guards.py -q          # 2 条新契约
# ② 端到端跑通一轮（seed=42，约 3s）
.venv\Scripts\python.exe .optim\e2e_factor_mining.py                          # 期望 E2E_RESULT ok=True, seed=42
# ③ 首轮处置应为 oos_rejected（与封存结论一致；若出现正 OOS 反而是重大发现，需人工复核）
```
