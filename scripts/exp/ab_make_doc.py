"""生成交付文档 docs/drl因子挖掘-周期与成本AB-2026-10-11.md（表格从 JSON 直出）。

数字全部先算进局部变量再插值——避免模板里嵌套表达式（列宽/引号/斜杠都不可控）。
"""
import io
import json
import statistics as st
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".optim"))
sys.path.insert(0, str(ROOT))

import ab_tables_md as T  # noqa: E402

DOC = ROOT / "docs" / "drl因子挖掘-周期与成本AB-2026-10-11.md"


def cap(fn, *a):
    buf = io.StringIO()
    with redirect_stdout(buf):
        fn(*a)
    return buf.getvalue().strip()


def dig(blob, tf, cost, *path):
    """某格某字段的 seed 中位数。"""
    vals = []
    for r in blob["rows"]:
        if r["tf"] != tf or r["cost_per_turn"] != cost:
            continue
        cur = r
        for k in path:
            cur = cur.get(k) if isinstance(cur, dict) else None
            if cur is None:
                break
        if isinstance(cur, (int, float)):
            vals.append(cur)
    return st.median(vals) if vals else None


def npos(blob, tf, cost, *path, thr=0.0):
    rows = [r for r in blob["rows"] if r["tf"] == tf and r["cost_per_turn"] == cost]
    def val(r):
        cur = r
        for k in path:
            cur = cur.get(k) if isinstance(cur, dict) else None
            if cur is None:
                return None
        return cur
    return sum(1 for r in rows if (val(r) or thr - 1) > thr), len(rows)


def pct(v):
    return f"{v:+.2%}" if isinstance(v, float) else "—"


def sci(v):
    return f"{v:.2e}" if isinstance(v, float) else "—"


def main() -> None:
    btc = json.loads((ROOT / ".optim" / "ab_tf_cost_results.json").read_text(encoding="utf-8"))
    eth = json.loads((ROOT / ".optim" / "ab_tf_cost_results_ETH_USDT.json").read_text(encoding="utf-8"))
    proof, seeds = btc["proof"], btc["seeds"]
    n_seed = len(seeds)

    t1 = cap(T.main_table, btc, "表 1：BTC/USDT")
    t2 = cap(T.main_table, eth, "表 2：ETH/USDT")
    t3a = cap(T.per_seed_4h, btc, "表 3a：BTC")
    t3b = cap(T.per_seed_4h, eth, "表 3b：ETH")
    t4 = cap(T.window_sweep)

    # ---- BTC / ETH 关键数 ----
    b4_net, _ = npos(btc, "4h", 0.0004, "val", "net")
    b4_oos, _ = npos(btc, "4h", 0.0004, "oos", "oos_ret")
    e4_net, _ = npos(eth, "4h", 0.0004, "val", "net")
    e4_oos, _ = npos(eth, "4h", 0.0004, "oos", "oos_ret")
    b4_net2, _ = npos(btc, "4h", 0.002, "val", "net")
    b4_oos2, _ = npos(btc, "4h", 0.002, "oos", "oos_ret")
    e4_oos2, _ = npos(eth, "4h", 0.002, "oos", "oos_ret")
    b_valid4, _ = npos(btc, "4h", 0.0004, "oos", "valid", thr=0.5)
    b_valid4b, _ = npos(btc, "4h", 0.002, "oos", "valid", thr=0.5)

    b4_ret = dig(btc, "4h", 0.0004, "oos", "oos_ret")
    b4_ret2 = dig(btc, "4h", 0.002, "oos", "oos_ret")
    e4_ret2 = dig(eth, "4h", 0.002, "oos", "oos_ret")
    b4_netm = dig(btc, "4h", 0.0004, "val", "net")
    b15_gap = dig(btc, "15m", 0.002, "oos_gap", "gap")
    b15_gap2 = dig(btc, "15m", 0.0004, "oos_gap", "gap")
    b15_ret = dig(btc, "15m", 0.002, "oos", "oos_ret")
    b15_cost = dig(btc, "15m", 0.002, "oos", "cost")
    b15_gross0 = dig(btc, "15m", 0.0, "oos", "gross")
    b15_net0 = dig(btc, "15m", 0.0, "val", "net")
    b15_be = dig(btc, "15m", 0.002, "oos", "cost_breakeven")
    b15_be_x = 0.002 / b15_be if b15_be else None
    b1h_gross = dig(btc, "1h", 0.002, "oos", "gross")
    e1h_gross = dig(eth, "1h", 0.002, "oos", "gross")
    b4_gross = dig(btc, "4h", 0.002, "oos", "gross")
    b4_turn = dig(btc, "4h", 0.002, "oos", "turnover")
    b4_cost = dig(btc, "4h", 0.002, "oos", "cost")
    b4_gap = dig(btc, "4h", 0.002, "oos_gap", "gap")
    b4_be = dig(btc, "4h", 0.002, "oos", "cost_breakeven")
    b15_gross = dig(btc, "15m", 0.002, "oos", "gross")
    b15_turn = dig(btc, "15m", 0.002, "oos", "turnover")
    b15_gapm = dig(btc, "15m", 0.002, "oos_gap", "gap")
    b4_gapm = dig(btc, "4h", 0.002, "oos_gap", "gap")
    b4_best = dig(btc, "4h", 0.0004, "best_fitness")
    b15_best = dig(btc, "15m", 0.0004, "best_fitness")
    b4_ic = dig(btc, "4h", 0.0004, "oos", "rank_ic")
    b4_ic_t = dig(btc, "4h", 0.0, "oos", "rank_ic")
    b15_ic = dig(btc, "15m", 0.002, "oos", "rank_ic")
    g15, g4 = 2.078e-3, 8.074e-3                      # σ(fwd)/根（ab_mechanism.py）
    b4_gross0 = dig(btc, "4h", 0.0, "oos", "gross")

    doc = f"""# DRL 因子挖掘：周期 × 成本 A/B —— 能否跨过成本墙（2026-10-11）

> 实验执行：`drl` 子会话（A/B 探针 + 汇总）。**本次未改任何生产源码**，未 commit。
> 原始结果：`.optim/ab_tf_cost_results.json`（BTC）、`.optim/ab_tf_cost_results_ETH_USDT.json`（ETH）、
> `.optim/ab_4h_window_results.json`（4h 数据窗扫描）；复现命令见 §10。

## 1. 结论（先给答案）

1. **成本墙在 4h 被跨过，在 15m / 1h 没有。**
   - **4h + cost=0.0004**：BTC **val_net>0 {b4_net}/{n_seed}**、**oos_ret>0 {b4_oos}/{n_seed}**，
     中位 oos_ret **{pct(b4_ret)}**、val 净收益中位 **{sci(b4_netm)}/根**；ETH 同格 {e4_net}/{n_seed}、{e4_oos}/{n_seed}。
   - **4h + cost=0.002（现状费率）** 也基本跨过：BTC val_net>0 {b4_net2}/{n_seed}、oos_ret>0 {b4_oos2}/{n_seed}（中位 {pct(b4_ret2)}）；
     ETH 处于临界（oos_ret>0 {e4_oos2}/{n_seed}，中位 {pct(e4_ret2)}，OOS 打平成本 {sci(dig(eth, '4h', 0.002, 'oos', 'cost_breakeven'))} ≈ 现成本 0.002）。
   - **15m / 1h 全档为负**：15m/0.002 缺口 **{b15_gap:.1f}×**、oos_ret 中位 {pct(b15_ret)}；
     1h 更差——gross 本身为负（BTC {sci(b1h_gross)}、ETH {sci(e1h_gross)}/根）。
2. **但 4h 这一格不能部署：{n_seed} seed 里 {b_valid4}/{n_seed}（cost=0.002 时 {b_valid4b}/{n_seed}）通过质检门。**
   原因**不是信号不合格**，而是门的 ICIR 判据在 4h 上**结构不可达**：OOS 段只有 163 根 < 180 根
   ⇒ `factor_ic` 恒返回 `icir=0` ⇒ `min_abs_icir=0.1` 永远不满足。把数据窗拉长让 ICIR 可算后，
   **OOS rank_IC 掉到 0.01 量级（<0.03）⇒ 仍然 0/12 过门**（§7）——所以 4h 的正收益**证据很薄**。
3. **15m 不是"降费就能救"**：即使 `cost_per_turn=0`，15m 的 val 净收益中位仍是 **{sci(b15_net0)}/根（负）**、
   oos_ret 中位 {pct(dig(btc, '15m', 0.0, 'oos', 'oos_ret'))}。15m 的 OOS gross 中位 {sci(b15_gross)}/根
   ≈ 噪声量级（σ(fwd)=2.08e-3）⇒ **方向性 edge ≈ 0**，而同段成本 {sci(b15_cost)}/根 是它的
   **{b15_cost / max(b15_gross, 1e-12):.0f} 倍**（缺口中位 {b15_gap:.1f}×）。
4. **下一杠杆的量化排序**：① 挖矿周期切 **4h**（唯一跨墙，且单轮 wall 反而更短）；
   ② 同时把 4h 数据窗拉到 **≥14400 根 15m（≈150 天）**，否则 OOS <180 根、ICIR 判据永远判 0；
   ③ 质检门 ICIR 判据对高周期**自适应**（需产品裁定，属 `factors/analysis.py` 口径）；
   ④ 15m 若必须保留，只能靠"成本降到 {sci(b15_be)}（现值的 1/{b15_be_x:.0f}）"或"换手压到 1/{b15_be_x:.0f}"——不现实。

## 2. 实验设置

| 项 | 取值 |
|---|---|
| 周期 | 15m / 1h / 4h —— **同一段历史、同一日历切分**（train 81 天 / val 27 天 / OOS 27 天，见 §3） |
| `cost_per_turn` | 0.002（现状）/ 0.0004（低费档）/ **0.0（诊断档，非 A/B 矩阵）** |
| seed | **{n_seed} 个**：{seeds} |
| 标的 | BTC/USDT（主）+ ETH/USDT（复用同矩阵） |
| 数据 | `data/klines.db` **只读**；BTC/USDT 15m 载入后重采样；跨度 {proof['span_days']} 天（{proof['aligned_start'][:10]} → {proof['aligned_end'][:10]}） |
| 训练 cfg | 与 `drl/evolve_engine.py` L2843-2883 **逐字一致** |
| 两处必要偏差 | ① `seed` 固定为实验 seed（生产是 `None`=随机）；② `time_budget=0`（生产 300s 上限会在不同格截断到不同 episode 数 ⇒ 不可比）。实测单轮 wall **0.8~1.6s** ⇒ 300s 上限不会截断任何一格 |
| episodes | 生产值 `settings.factor_episodes = {proof['settings']['factor_episodes']}`（8 episode × 8 env，PPO 4 epoch） |
| 运行规模 | 11 格 × {n_seed} seed = **{len(btc['rows'])} 轮**（BTC）；ETH 同规模 |

**口径自证（防"实验与生产漂移"）**：`assert_cfg_keys_match_engine()` 从 `drl/evolve_engine.py`
源码切出真实 `train_factor_miner(...)` 调用块，逐个断言本实验 cfg 的键都出现在其中 ——
缺失键 = `{proof['cfg_keys_deviating_from_engine'] or '无'}`（`seed`/`time_budget` 是有意偏差项，不计入）。

## 3. 数据与重采样自证

```
raw_bars={proof['raw_bars']} → aligned={proof['base_bars']} 根 15m（头对齐 4h 边界 offset={proof['start_offset_from_4h_floor']}）
1h: {proof['resample']['1h']['bars']} 根 = 15m/4  行数精确相等={proof['resample']['1h']['bars_x_per_eq_base']}  间隔一致={proof['resample']['1h']['uniform']}  首/末桶完整={proof['resample']['1h']['first_bucket_full']}/{proof['resample']['1h']['last_bucket_full']}  抽样5桶OHLCV逐根相等={proof['resample']['1h']['sampled_buckets_ohlcv_exact']}
4h: {proof['resample']['4h']['bars']} 根 = 15m/16 行数精确相等={proof['resample']['4h']['bars_x_per_eq_base']}  间隔一致={proof['resample']['4h']['uniform']}  首/末桶完整={proof['resample']['4h']['first_bucket_full']}/{proof['resample']['4h']['last_bucket_full']}  抽样5桶OHLCV逐根相等={proof['resample']['4h']['sampled_buckets_ohlcv_exact']}
帧长：{proof['frames']}
```

- 规则 `O=first, H=max, L=min, C=last, V=sum`；**头对齐 4h 边界 + 尾部取 16 的整数倍**
  ⇒ 不存在半个桶，且 `len(1h)×4 == len(15m) == len(4h)×16` **精确成立**（不是"≈"）。
- 抽样核对用**逐根手工聚合**（不经过 resample）比对 5 个桶的 O/H/L/C/V 与桶内根数，全部逐位相等。
- **三档同跨度、同切分**（`.optim/ab_mechanism.py` 自证）：

| 周期 | n（根） | σ(fwd)/根 | 训练段 | 验证段 | 样本外段 | 总跨度 |
|---|---|---|---|---|---|---|
| 15m | 12992 | 2.078e-03 | 7795 根（81 天） | 2598 根（27 天） | 2599 根（27 天） | 135 天 |
| 1h | 3248 | 4.219e-03 | 1948 根（81 天） | 650 根（27 天） | 650 根（27 天） | 135 天 |
| 4h | 812 | 8.074e-03 | 487 根（81 天） | 162 根（27 天） | 163 根（27 天） | 135 天 |

  即"**同 135 天历史 + 同 81/27/27 天切分，只是每根长度不同**"⇒ 周期效应与数据量效应干净可分。
- **数据源偏差（必须知道）**：引擎实际取数走 `load_klines_cached`（本地不足时会联网回填）；
  本实验**只用 `klines.db`**（离线、可复现）⇒ 窗口起点可能与线上轮次不同，**不要与线上轮次混着比**。
- 锚点行 `15m_5000`（5000 根 15m = 生产 `engine_rolling_window`，val/OOS 各 1000 根 ≈ 10.4 天）用于对标基线。

## 4. 总表（{n_seed} seed 中位数）

{t1}

{t2}

**读表**：`缺口 cost/gross` > 1 即亏（"需改善的倍数"就是该值）；`打平cost` = `gross/turnover`，
即"成本要降到多少才不亏"，是结构性指标（与 seed 噪声无关）。`val_IC*` 由 `decay + oos rank_IC` 反推，仅作参照。

**与父 agent 基线对照**（生产窗 15m/5000/cost=0.002，本实验 {n_seed} seed 中位）：
gross {sci(dig(btc, '15m_5000', 0.002, 'oos', 'gross'))}/根、turnover {dig(btc, '15m_5000', 0.002, 'oos', 'turnover'):.3f}、
cost {sci(dig(btc, '15m_5000', 0.002, 'oos', 'cost'))}/根、缺口 {dig(btc, '15m_5000', 0.002, 'oos_gap', 'gap'):.1f}×、
oos_ret {pct(dig(btc, '15m_5000', 0.002, 'oos', 'oos_ret'))}、rank_IC {dig(btc, '15m_5000', 0.002, 'oos', 'rank_ic'):.4f}、
ICIR {dig(btc, '15m_5000', 0.002, 'oos', 'icir'):.2f} —— 与父 agent 实测（缺口 ~29×、oos −7%~−23%、rank_IC 0.04~0.07、ICIR~1.0）
**同量级、同结论**（信号真实但被成本压死）。

## 5. 4h 是不是 seed 运气？

{t3a}

{t3b}

- BTC：**唯一为负的 seed 是 5**（三个成本档下 val gross 都为负），其余 **8/9 在所有成本档下
  val_net 与 oos_ret 均为正** ⇒ 不是"3 seed 里蒙对 2 个"，而是 8/9 一致为正（超过"3 seed 全正"的门槛），
  且**验证段（162 根 / 27 天）与样本外段（163 根 / 27 天）两段独立为正**。
- ETH：4h/0.0004 同样 8/9 为正；4h/0.002 只有 {e4_oos2}/9（OOS 打平成本 {sci(dig(eth, '4h', 0.002, 'oos', 'cost_breakeven'))} < 0.002 ⇒ 临界）。
- 方差仍大：同格不同 seed 的 oos_ret 从 −5% 到 +19% ⇒ **只有 9 seed 中位可用，单 seed 不可信**。

## 6. 机制：为什么 4h 能跨墙、15m 不能

同一记账 `net = gross − turnover×cost`，跨墙条件 `gross/turnover > cost`：

| 周期 | σ(fwd)/根 | OOS gross/根（实测中位） | OOS turnover | OOS cost/根 | 打平所需 cost | 现成本 0.002 的位置 |
|---|---|---|---|---|---|---|
| 15m | 2.078e-03 | {sci(b15_gross)} | {b15_turn:.3f} | {sci(b15_cost)} | {sci(b15_be)} | **高出打平线 {b15_be_x:.0f}×** |
| 1h | 4.219e-03 | {sci(b1h_gross)}（负） | {dig(btc, '1h', 0.002, 'oos', 'turnover'):.3f} | {sci(dig(btc, '1h', 0.002, 'oos', 'cost'))} | 无解（gross<0） | 方向做反，成本不是主因 |
| 4h | 8.074e-03 | {sci(b4_gross)} | {b4_turn:.3f} | {sci(b4_cost)} | {sci(b4_be)} | **只有打平线的 {0.002 / b4_be:.2f} 倍（余量 {b4_be / 0.002:.1f}×）** |

从 15m 到 4h（周期 ×16）：

- σ(fwd)/根 ×{g4 / g15:.1f}（理论 √16 = 4 ✓ 与 √t 一致）；
- turnover 略降（{b15_turn:.3f} → {b4_turn:.3f}）、cost/根 同幅下降（{sci(b15_cost)} → {sci(b4_cost)}）；
- 而**实测 gross 提升 {b4_gross / max(b15_gross, 1e-12):.0f} 倍**（{sci(b15_gross)} → {sci(b4_gross)}）——
  远快于 σ 的 3.9 倍，因为还叠加了**目标函数效应**：15m 的 net 目标被成本主导（cost 是 gross 的
  {b15_gapm:.0f} 倍）⇒ RL 只能选低换手/无方向配方，实测 gross 只有 `IC×σ` 量级参照值的 ~1/13；
  4h 的成本可承受 ⇒ RL 敢选高 gross 配方（实测 gross 与参照值同量级甚至更高）。
  结果 `gross/cost` 从 1/{b15_gapm:.0f} 变成 {1 / b4_gapm:.1f}/1，**改善约 {b15_gapm / b4_gapm:.0f} 倍**。

**这也解释了 15m 的死结**：不是"成本略高"，而是成本比可达的 gross 高 1~2 个数量级（缺口 {b15_gap:.1f}×），
且 cost=0 时 gross 仍 ≈ 0（{sci(b15_gross0)}/根）⇒ 15m 上"按根 ±1 持有"这个执行方式拿不到方向收益。

## 7. 4h 为什么仍不能部署：ICIR 判据结构不可达

质检门四条判据（`factors/analysis.py::DEFAULT_GATES`）：`min_abs_ic=0.03`、`min_abs_icir=0.1`、
`max_turnover=0.5`、`min_samples=20`。`factor_ic` 的 ICIR 用**非重叠 30 根窗**，
`icir = mean/nw_std if len(ics) > 5 else 0.0` ⇒ **OOS 段不足 6 个窗（<180 根）时 icir 恒 0**。

自证（`.optim/ab_gate_reachability.py`，BTC）：

| 周期 | n | OOS 根数 | ICIR 有效窗 | `min_abs_icir` 可达? |
|---|---|---|---|---|
| 15m | 12992 | 2599 | 86 | 可达 |
| 1h | 3248 | 650 | 21 | 可达 |
| **4h** | **812** | **163** | **5** | **不可达 ⇒ valid 恒 False** |

把 4h 数据窗拉长让 ICIR 可算，结果**仍然全部不过门**：

{t4}

- OOS ≥ 200 根后 ICIR 确实算得出来（窗数 6/8/9），但 **OOS rank_IC 掉到 0.01 量级 < 0.03** ⇒ 被 `min_abs_ic` 拒。
- 即主矩阵里 4h 那 163 根 OOS 的 rank_IC {b4_ic:.4f} **有相当部分是这段窗口的 regime**；
  样本外窗口拉长到 200~300 根（33~50 天）后 IC 回落到 0.01~0.02。
- 结论：**4h 的"跨墙"在验证段与 163 根 OOS 上都成立，但还不构成"可部署因子"**。

## 8. 下一杠杆该压哪个（按性价比排序）

1. **周期切 4h**（收益最大、成本最低）：唯一跨过成本墙的档位
   （@cost=0.0004：BTC val_net>0 {b4_net}/{n_seed}、oos_ret>0 {b4_oos}/{n_seed}；ETH val_net>0 {e4_net}/{n_seed}、oos_ret>0 {e4_oos}/{n_seed}），
   且单轮 wall 0.8s < 15m 的 1.6s。
2. **同时把 4h 数据窗拉到 ≥14400 根 15m（≈150 天）**：否则 OOS <180 根 ⇒ ICIR 判据结构不可达 ⇒ 永远 `valid=False`。
   生产 `engine_rolling_window=5000`（15m）只给 **312 根 4h** ⇒ **按现配置在 4h 上不可能过门**。
3. **质检门 ICIR 判据对高周期自适应**（需产品裁定，本次未改）：`window = min(30, max(10, OOS//6))`，
   或 OOS 不足以估计时判"**不可判定**"而不是写 0——现在的 0 会把"量不出来"误判成"信号不稳"。
4. **不要靠降费救 15m**：0.002→0.0004 只把缺口从 {b15_gap:.1f}× 压到 {b15_gap2:.2f}×（仍 >1）；
   要跨墙需 cost ≤ {sci(b15_be)}（现值的 1/{b15_be_x:.0f}）——做市返佣级别。
   且 15m 在 cost=0 时也不赚（val_net 中位 {sci(b15_net0)}/根）⇒ 15m 的问题是 alpha 本身 ≈0。
5. **1h 建议直接放弃**：两标的 gross 都为负（BTC {sci(b1h_gross)}、ETH {sci(e1h_gross)}/根），
   零成本档同样为负 ⇒ 是方向/奖励问题，与成本无关。

## 9. 诚实的边界与未确证项

- **4h 的正收益只跨了 163 根（27 天）OOS 的检验**；拉长到 200~300 根后 rank_IC 回落（§7）。
  ⇒ "4h 能挖出净收益为正的因子"**未被证伪，但证据很薄**，需 ≥150 天 4h 历史复检才能定论。
- **seed=5 在 BTC 全档为负**（val gross 为负）⇒ 单 seed 方差仍大（oos_ret 跨 seed −5%~+19%），
  报告一律给 {n_seed} seed 中位，**不要用单 seed 决策**。
- `best_fitness`（8 个 episode 的最优）与 `val_*`/`oos_*`（最终 greedy 配方）是**两个不同的决策时点**，
  两者符号可能不一致；明细里两列都在，别混着读。
- **未做**：① 未跑 5m（换手更高，预期更差）；② 未做降换手执行侧改造（`min_hold_bars`/信号平滑）；
  ③ 未改任何生产源码（含质检门 ICIR 口径）；④ 未用线上轮次的真实数据窗（§3 数据源偏差）。
- 本实验中 `factor_fitness_mode=net`、`net_clip=False`（有符号净分）生效：4h 的 `best_fitness` 明显为正
  （0.0004 档中位 **{b4_best:+.3f}**），15m 在现状费率 0.002 下为负（中位 **{dig(btc, '15m', 0.002, 'best_fitness'):+.4f}**）、
  0.0004 档仅在 0 附近（**{b15_best:+.4f}**）——曲线现在能直接看出哪一档真的跨过了成本。

## 10. 复现

```powershell
# 主矩阵（BTC）：11 格 × {n_seed} seed ≈ 2 分钟
.\\.venv\\Scripts\\python.exe .optim\\ab_tf_cost.py
# ETH
.\\.venv\\Scripts\\python.exe .optim\\ab_tf_cost.py --symbol "ETH/USDT"
# 汇总（中位数 / 缺口 / 转正计数 / 每格明细）
.\\.venv\\Scripts\\python.exe .optim\\ab_summary.py
.\\.venv\\Scripts\\python.exe .optim\\ab_summary.py --json .optim/ab_tf_cost_results_ETH_USDT.json
# 质检门可达性自证 + 4h 数据窗扫描 + 机制量化
.\\.venv\\Scripts\\python.exe .optim\\ab_gate_reachability.py BTC/USDT
.\\.venv\\Scripts\\python.exe .optim\\ab_4h_window.py
.\\.venv\\Scripts\\python.exe .optim\\ab_mechanism.py
# 本文件（表格从 JSON 直出，避免手抄）
.\\.venv\\Scripts\\python.exe .optim\\ab_make_doc.py
```

产物：`.optim/ab_tf_cost_results.json`、`.optim/ab_tf_cost_results_ETH_USDT.json`、
`.optim/ab_4h_window_results.json`、`.optim/_ab_btc_summary.txt`、`.optim/_ab_eth_summary.txt`。
"""
    DOC.write_text(doc, encoding="utf-8")
    print(f"已写出 {DOC}（{len(doc)} 字符）")


if __name__ == "__main__":
    main()
