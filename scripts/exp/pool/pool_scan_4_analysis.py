"""因子池能力扫描 · 第 4 步：汇总 / 多重检验 / 样本外 / 成本可行性。

读 `.optim/pool_scan_results.json`（主扫描）+ `.optim/pool_null_results.json`（圆移零分布），
输出：
  * stdout：全部汇总表（原样贴进文档）；
  * `.optim/pool_analysis.json`：机器可读汇总（文档表格由它生成）。

判据（全部预先声明，不做事后调参）：
  * 达标阈值 |rank_ic| ≥ 0.03 —— 与 `factors.analysis.DEFAULT_GATES["min_abs_ic"]` 同值；
  * 单元 t 值：优先用 HAC(Newey-West, lags=20) t（`t_hac`），同时报未修正 `t_naive`；
  * Bonferroni：alpha=0.05 / 单元数（双侧）→ 反解 |IC| 阈值；
  * BH-FDR：alpha=0.05，独立/正相关近似（因子间高度相关 ⇒ 该近似偏保守，见文档 §3）；
  * 经济性：`gross > cost`，cost = turnover × 0.002（与训练奖励同一记账源）；
  * 样本外：前 2/3 与后 1/3 分段点 IC 同号 ⇒ 记为"两段同号"。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from pool_scan_3_null import eff_n  # noqa: E402

SCAN = ROOT / ".optim" / "pool_scan_results.json"
NULL = ROOT / ".optim" / "pool_null_results.json"
OUT = ROOT / ".optim" / "pool_analysis.json"
CACHE = ROOT / ".optim" / "pool_cache.npz"
PROOF = ROOT / ".optim" / "pool_data_proof.json"

PRIMARY = ["4h_native_BTC", "1d_native_BTC"]
PRIMARY_ALT = ["4h_15m_ETH", "1d_15m_ETH", "4h_15m_SOL", "1d_15m_SOL"]
CONTROL = ["4h_15m_BTC", "1d_15m_BTC", "1h_15m_BTC", "1h_native_ETH", "1h_native_SOL",
           "15m_BTC"]
ALT = ["4h_15m_XRP", "1d_15m_XRP", "4h_15m_DOGE", "1d_15m_DOGE",
       "1h_15m_ETH", "1h_15m_SOL", "1h_15m_XRP", "1h_15m_DOGE"]
LAYER = {}
for _n in PRIMARY:
    LAYER[_n] = "primary"
for _n in PRIMARY_ALT:
    LAYER[_n] = "primary_alt"
for _n in CONTROL:
    LAYER[_n] = "control"
for _n in ALT:
    LAYER[_n] = "alt"

THRESH = 0.03
COST_PER_TURN = 0.002
TGT_ORDER = ("ret", "absret", "vol", "vol_s", "dvol", "mae")
# 目标是否"可交易"：ret/absret 的 sign(f) 仓位有方向含义；vol/vol_s/dvol/mae 是
# 非负的幅度类目标 ⇒ sign(f)·y = |y|·1{y>0} 恒 ≥ 0，gross 只是"平均幅度"，
# **不构成任何策略**（成本对比对这三类目标无意义，仅作记账参考）。
TRADABLE_TARGETS = ("ret", "absret")
MIN_N = 200


def bh_fdr(p: np.ndarray, alpha: float = 0.05) -> dict:
    """Benjamini-Hochberg：返回通过数、阈值、以及被拒原假设的最大 p。"""
    ok = np.isfinite(p)
    pv = p[ok]
    m = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    crit = alpha * (np.arange(1, m + 1) / m)
    below = ranked <= crit
    k = int(np.max(np.where(below)[0]) + 1) if below.any() else 0
    return {"m": int(m), "alpha": alpha, "n_pass": k,
            "p_threshold": (float(crit[k - 1]) if k else float(alpha / m)),
            "max_p_rejected": (float(ranked[k - 1]) if k else None),
            "min_p": float(ranked[0]) if m else None}


def t_to_p(t: np.ndarray, df: int = 0) -> np.ndarray:
    """双侧 p（正态近似；样本量均 ≥ 200，t 与正态差异可忽略，且更保守）。

    本 venv 无 scipy ⇒ 用 `.optim/pool_stats.py` 的 erfc 实现。
    """
    from pool_stats import two_sided_p
    return np.array([two_sided_p(float(x)) for x in np.asarray(t, dtype=float)])


def load_rows() -> list[dict]:
    raw = json.loads(SCAN.read_text(encoding="utf-8"))
    rows = raw["rows"]
    for r in rows:
        r["layer"] = LAYER.get(r["dataset"], "other")
        s1, s2 = r.get("seg1", {}).get("rank_ic"), r.get("seg2", {}).get("rank_ic")
        r["_s1"], r["_s2"] = s1, s2
        r["_both"] = (s1 is not None and s2 is not None)
        r["_sgn"] = (None if not r["_both"] else bool(np.sign(s1) == np.sign(s2)
                                                     and s1 != 0 and s2 != 0))
        r["_abs_ic"] = abs(r["rank_ic"])
        r["_hit"] = r["_abs_ic"] >= THRESH
    return rows, raw["meta"]


def emp_null_sd(null: dict) -> dict:
    """每个 dataset 的实测零分布 sd（跨 shift、跨因子的 IC 池）。"""
    pool: dict[str, list[float]] = defaultdict(list)
    for r in null["raw"]:
        pool[r["dataset"]].extend(r["ics"])
    return {k: float(np.std(v)) for k, v in pool.items() if len(v) > 10}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topn", type=int, default=20)
    args = ap.parse_args()

    rows, meta = load_rows()
    null = json.loads(NULL.read_text(encoding="utf-8")) if NULL.exists() else {"raw": [],
                                                                              "summary": {}}
    proof = json.loads(PROOF.read_text(encoding="utf-8"))
    nsd = emp_null_sd(null)
    out: dict = {"meta": meta, "n_units": len(rows), "threshold": THRESH,
                 "null_sd_empirical": {k: round(v, 5) for k, v in nsd.items()}}

    print(f"单元总数 = {len(rows)}")
    print(f"dataset 数 = {len({r['dataset'] for r in rows})}，"
          f"因子数 = {len({r['factor'] for r in rows})}，"
          f"目标×h 组合 = {len({(r['target'], r['h']) for r in rows})}")

    # ---------------- §2 主结果：目标 × h × 数据集 的 IC 中位与达标率
    print("\n" + "=" * 100)
    print("§2 主结果：|rank_ic| 中位 / 达标率（阈值 0.03）/ ICIR 中位 —— 行=目标·h，列=数据集")
    print("=" * 100)
    ds_order = [d for d in (PRIMARY + PRIMARY_ALT + CONTROL + ALT)
                if d in {r["dataset"] for r in rows}]
    tgts = [(t, h) for t in TGT_ORDER for h in (1, 4, 12, 24)]
    table = {}
    for key in tgts:
        tgt, h = key
        line = {}
        for d in ds_order:
            sel = [r for r in rows if r["dataset"] == d and r["target"] == tgt and r["h"] == h]
            if not sel:
                line[d] = None
                continue
            a = np.array([r["_abs_ic"] for r in sel])
            icir = np.array([r["icir"] for r in sel])
            line[d] = {"n": len(sel), "med_abs_ic": round(float(np.median(a)), 4),
                       "mean_ic": round(float(np.mean([r["rank_ic"] for r in sel])), 4),
                       "hit": round(float((a >= THRESH).mean()), 3),
                       "med_abs_icir": round(float(np.median(np.abs(icir))), 3)}
        table[f"{tgt}_h{h}"] = line
    hdr = f"{'目标·h':10s}" + "".join(f"{d[:14]:>16s}" for d in ds_order)
    print(hdr)
    print(f"{'':10s}" + "".join(f"{'中位|达标':>16s}" for _ in ds_order))
    for key in tgts:
        line = table[f"{key[0]}_h{key[1]}"]
        cells = []
        for d in ds_order:
            v = line[d]
            cells.append("      —         " if v is None
                         else f"{v['med_abs_ic']:.4f}|{v['hit']:.2f}   ")
        print(f"{key[0]+' h'+str(key[1]):10s}" + "".join(f"{c:>16s}" for c in cells))
    out["main_table"] = table

    # ---------------- 分层汇总
    print("\n" + "=" * 100)
    print("§2b 分层汇总（层 × 目标类）")
    print("=" * 100)
    layer_tbl = {}
    for layer in ("primary", "primary_alt", "control", "alt"):
        for tgt in TGT_ORDER:
            sel = [r for r in rows if r["layer"] == layer and r["target"] == tgt]
            if not sel:
                continue
            a = np.array([r["_abs_ic"] for r in sel])
            layer_tbl[f"{layer}|{tgt}"] = {
                "n": len(sel), "med_abs_ic": round(float(np.median(a)), 4),
                "p90_abs_ic": round(float(np.percentile(a, 90)), 4),
                "max_abs_ic": round(float(a.max()), 4),
                "hit_rate": round(float((a >= THRESH).mean()), 4),
                "mean_signed_ic": round(float(np.mean([r["rank_ic"] for r in sel])), 4),
                "gross_gt_cost": round(float(np.mean([r["gross_gt_cost"] for r in sel])), 4),
                "both_seg_same_sign": round(float(np.mean(
                    [bool(r["_sgn"]) for r in sel if r["_both"]])), 4),
            }
    print(f"{'层|目标':22s}{'n':>7s}{'|IC|中位':>10s}{'p90':>9s}{'max':>9s}"
          f"{'达标率':>9s}{'带符号均值':>11s}{'gross>cost':>12s}{'两段同号':>10s}")
    for k, v in layer_tbl.items():
        print(f"{k:22s}{v['n']:>7d}{v['med_abs_ic']:>10.4f}{v['p90_abs_ic']:>9.4f}"
              f"{v['max_abs_ic']:>9.4f}{v['hit_rate']:>9.3f}{v['mean_signed_ic']:>11.4f}"
              f"{v['gross_gt_cost']:>12.3f}{v['both_seg_same_sign']:>10.3f}")
    out["layer_table"] = layer_tbl

    # ---------------- §3 多重检验
    print("\n" + "=" * 100)
    print("§3 多重检验")
    print("=" * 100)
    n_all = len(rows)
    n_hit = int(sum(r["_hit"] for r in rows))
    prim = [r for r in rows if r["layer"] == "primary"]
    n_hit_prim = int(sum(r["_hit"] for r in prim))
    p_hac = t_to_p(np.array([r["t_hac"] for r in rows]), 1000)
    p_naive = t_to_p(np.array([r["t_naive"] for r in rows]), 1000)
    bh_hac = bh_fdr(p_hac, 0.05)
    bh_naive = bh_fdr(p_naive, 0.05)
    bonf_p = 0.05 / n_all
    from pool_stats import norm_ppf
    z_thr = float(norm_ppf(1.0 - bonf_p / 2.0))
    # 用实测零分布 sd（按层聚合）反解 Bonferroni |IC| 阈值
    prim_ds = [d for d in PRIMARY if d in nsd]
    sd_prim = float(np.median([nsd[d] for d in prim_ds])) if prim_ds else float("nan")
    ic_thr_bonf = z_thr * sd_prim if math.isfinite(sd_prim) else float("nan")
    mt = {
        "n_units_total": n_all, "n_units_primary": len(prim),
        "n_hit_total": n_hit, "hit_rate_total": round(n_hit / n_all, 5),
        "n_hit_primary": n_hit_prim,
        "hit_rate_primary": round(n_hit_prim / max(len(prim), 1), 5),
        "bonferroni": {"alpha": 0.05, "p_threshold": bonf_p, "z_threshold": round(z_thr, 3),
                       "null_sd_primary_median": round(sd_prim, 5),
                       "implied_abs_ic_threshold": (round(ic_thr_bonf, 4)
                                                    if math.isfinite(ic_thr_bonf) else None)},
        "bh_fdr_hac": bh_hac, "bh_fdr_naive": bh_naive,
        "null": {"summary": null.get("summary", {}),
                 "datasets": sorted({r["dataset"] for r in null["raw"]}),
                 "n_shifts": null.get("meta", {}).get("shifts_per_dataset")},
    }
    print(f"单元总数 {n_all}（primary 层 {len(prim)}）；|IC| ≥ {THRESH} 的单元 "
          f"{n_hit}（{n_hit / n_all:.2%}），其中 primary 层 {n_hit_prim}"
          f"（{n_hit_prim / max(len(prim), 1):.2%}）")
    print(f"Bonferroni(α=0.05, m={n_all})：p 阈值 {bonf_p:.2e}，z 阈值 {z_thr:.3f}，"
          f"由实测零分布 sd={sd_prim:.4f}（primary 中位）反解 |IC| 阈值 "
          f"{ic_thr_bonf:.4f}")
    print(f"BH-FDR(α=0.05, HAC t)：m={bh_hac['m']} 通过 {bh_hac['n_pass']}，"
          f"最小 p={bh_hac['min_p']:.3e}")
    print(f"BH-FDR(α=0.05, naive t)：m={bh_naive['m']} 通过 {bh_naive['n_pass']}，"
          f"最小 p={bh_naive['min_p']:.3e}")
    print("\n实测分布 vs 圆移零分布（|IC| 分位）")
    print(f"{'dataset':18s}{'n':>8s}{'p50':>9s}{'p90':>9s}{'p99':>9s}{'max':>9s}"
          f"{'≥0.03':>9s} | {'null_p50':>9s}{'null_p90':>9s}{'null_p99':>9s}"
          f"{'null_max':>9s}{'null≥.03':>10s}")
    cmp_tbl = {}
    for d in ds_order:
        sel = [r for r in rows if r["dataset"] == d]
        a = np.array([r["_abs_ic"] for r in sel])
        ns = null.get("summary", {}).get(d, {})
        cmp_tbl[d] = {"obs": {"n": len(a), "p50": round(float(np.median(a)), 4),
                              "p90": round(float(np.percentile(a, 90)), 4),
                              "p99": round(float(np.percentile(a, 99)), 4),
                              "max": round(float(a.max()), 4),
                              "ge_0.03": round(float((a >= THRESH).mean()), 4)},
                      "null": {k: ns.get(k) for k in
                               ("abs_ic_p50", "abs_ic_p90", "abs_ic_p99", "abs_ic_max",
                                "share_ge_0.03", "n_eff_median", "n_null_units")}}
        print(f"{d:18s}{len(a):>8d}{np.median(a):>9.4f}{np.percentile(a, 90):>9.4f}"
              f"{np.percentile(a, 99):>9.4f}{a.max():>9.4f}{(a >= THRESH).mean():>9.4f}"
              f" | {ns.get('abs_ic_p50', float('nan')):>9.4f}"
              f"{ns.get('abs_ic_p90', float('nan')):>9.4f}"
              f"{ns.get('abs_ic_p99', float('nan')):>9.4f}"
              f"{ns.get('abs_ic_max', float('nan')):>9.4f}"
              f"{ns.get('share_ge_0.03', float('nan')):>10.4f}")
    out["multiple_testing"] = mt
    out["obs_vs_null"] = cmp_tbl

    # ---------------- top-N 与随机对照
    print("\n" + "=" * 100)
    print(f"§3b top-{args.topn}（primary 层）与「随机对照能有多好」")
    print("=" * 100)
    prim_sorted = sorted(prim, key=lambda r: -r["_abs_ic"])
    top = []
    for r in prim_sorted[:args.topn]:
        top.append({"dataset": r["dataset"], "factor": r["factor"], "target": r["target"],
                    "h": r["h"], "rank_ic": r["rank_ic"], "abs_ic": round(r["_abs_ic"], 4),
                    "icir": r["icir"], "t_hac": r["t_hac"], "t_naive": r["t_naive"],
                    "n": r["n"], "gross": r["gross"], "cost": r["cost"],
                    "turnover": r["turnover"], "gross_gt_cost": r["gross_gt_cost"],
                    "seg1": r["_s1"], "seg2": r["_s2"], "same_sign": r["_sgn"]})
        print(f"  {r['dataset']:14s} {r['factor']:14s} {r['target']:6s} h={r['h']:<3d}"
              f" ic={r['rank_ic']:+.4f} icir={r['icir']:+.3f} t_hac={r['t_hac']:+.2f} "
              f"t_naive={r['t_naive']:+.2f} gross={r['gross']:+.6f} "
              f"cost={r['cost']:.6f} 同号={r['_sgn']} seg=({r['_s1']},{r['_s2']})")
    null_best = {}
    for d, ns in null.get("summary", {}).items():
        null_best[d] = {"null_max_abs_ic": ns.get("abs_ic_max"),
                        "iid_max_q99": ns.get("maxstat", {}).get("stats", {})
                        .get("max_abs_ic_q0.99"),
                        "iid_max_q999": ns.get("maxstat", {}).get("stats", {})
                        .get("max_abs_ic_q0.999"),
                        "obs_max_abs_ic": cmp_tbl.get(d, {}).get("obs", {}).get("max")}
    print("\n随机对照下 top-1 能有多好（圆移实测 max vs iid 近似 99%/99.9% 分位 vs 实测 max）")
    print(f"{'dataset':18s}{'obs_max':>10s}{'null_max':>10s}{'iid_q99':>9s}{'iid_q999':>10s}")
    for d, v in null_best.items():
        print(f"{d:18s}{v['obs_max_abs_ic']:>10.4f}{v['null_max_abs_ic']:>10.4f}"
              f"{v['iid_max_q99']:>9.4f}{v['iid_max_q999']:>10.4f}")
    out["top_primary"] = top
    out["null_best"] = null_best

    # ---------------- §4 样本外一致性
    print("\n" + "=" * 100)
    print("§4 样本外一致性（前 2/3 vs 后 1/3）")
    print("=" * 100)
    oos = {}
    for layer in ("primary", "primary_alt", "control", "alt"):
        for tgt in TGT_ORDER:
            sel = [r for r in rows if r["layer"] == layer and r["target"] == tgt
                   and r["_both"]]
            if not sel:
                continue
            same = float(np.mean([r["_sgn"] for r in sel]))
            hit_sel = [r for r in sel if r["_hit"]]
            same_hit = (float(np.mean([r["_sgn"] for r in hit_sel]))
                        if hit_sel else None)
            oos[f"{layer}|{tgt}"] = {"n": len(sel), "same_sign_rate": round(same, 4),
                                     "n_hit": len(hit_sel),
                                     "same_sign_rate_of_hits": (round(same_hit, 4)
                                                                if same_hit is not None
                                                                else None)}
    print(f"{'层|目标':22s}{'n':>7s}{'两段同号率':>12s}{'其中达标数':>12s}{'达标且同号率':>14s}")
    for k, v in oos.items():
        print(f"{k:22s}{v['n']:>7d}{v['same_sign_rate']:>12.4f}{v['n_hit']:>12d}"
              f"{(v['same_sign_rate_of_hits'] if v['same_sign_rate_of_hits'] is not None else float('nan')):>14.4f}")
    out["oos"] = oos

    # ---------------- §5 成本可行性
    print("\n" + "=" * 100)
    print(f"§5 成本可行性（gross > cost，cost = turnover × {COST_PER_TURN}）——"
          f"注意 vol/vol_s/dvol/mae 目标的 gross 只是「平均幅度」、不构成策略，"
          f"可交易判据只看 {TRADABLE_TARGETS}")
    print("=" * 100)
    cost_tbl = {}
    for layer in ("primary", "primary_alt", "control", "alt"):
        for tgt in TGT_ORDER:
            sel = [r for r in rows if r["layer"] == layer and r["target"] == tgt]
            if not sel:
                continue
            g = np.array([r["gross"] for r in sel])
            c = np.array([r["cost"] for r in sel])
            cost_tbl[f"{layer}|{tgt}"] = {
                "n": len(sel), "tradable": tgt in TRADABLE_TARGETS,
                "share_gross_gt_cost": round(float((g > c).mean()), 4),
                "med_gross_per_bar": float(f"{np.median(g):.3e}"),
                "med_cost_per_bar": float(f"{np.median(c):.3e}"),
                "med_turnover": round(float(np.median([r["turnover"] for r in sel])), 4),
                "n_gross_gt_cost": int((g > c).sum()),
                "best_gross": float(f"{g.max():.3e}"),
                "share_gross_gt_0": round(float((g > 0).mean()), 4),
            }
    print(f"{'层|目标':22s}{'n':>6s}{'可交易':>7s}{'gross>cost':>12s}{'gross>0':>9s}"
          f"{'gross中位':>13s}{'cost中位':>12s}{'换手中位':>10s}{'最好gross':>13s}")
    for k, v in cost_tbl.items():
        print(f"{k:22s}{v['n']:>6d}{('是' if v['tradable'] else '否'):>7s}"
              f"{v['share_gross_gt_cost']:>12.4f}{v['share_gross_gt_0']:>9.4f}"
              f"{v['med_gross_per_bar']:>13.3e}{v['med_cost_per_bar']:>12.3e}"
              f"{v['med_turnover']:>10.4f}{v['best_gross']:>13.3e}")
    out["cost"] = cost_tbl

    # 可交易目标 × 周期 的逐格成本达标率（诚实：全部格子都给出）
    print("\n§5b 可交易目标（ret / absret）在各 dataset × h 上的 gross>cost 达标率")
    print(f"{'dataset':18s}" + "".join(f"{t + ' h' + str(h):>14s}"
                                       for t in TRADABLE_TARGETS for h in (1, 4, 12, 24)))
    grid = {}
    for d in ds_order:
        cells = []
        for t in TRADABLE_TARGETS:
            for h in (1, 4, 12, 24):
                sel = [r for r in rows if r["dataset"] == d and r["target"] == t
                       and r["h"] == h]
                if not sel:
                    cells.append("—")
                    continue
                v = float(np.mean([r["gross_gt_cost"] for r in sel]))
                grid[f"{d}|{t}|{h}"] = round(v, 4)
                cells.append(f"{v:.2f}")
        print(f"{d:18s}" + "".join(f"{c:>14s}" for c in cells))
    out["cost_grid_tradable"] = grid

    # ---------------- 因子排名（全部单元，不挑）
    print("\n" + "=" * 100)
    print("§6 因子总览（primary 层，全部 31 因子按 |IC| 中位排序，不挑不删）")
    print("=" * 100)
    fac = {}
    for k in sorted({r["factor"] for r in prim}):
        sel = [r for r in prim if r["factor"] == k]
        a = np.array([r["_abs_ic"] for r in sel])
        fac[k] = {"n": len(sel), "med_abs_ic": round(float(np.median(a)), 4),
                  "max_abs_ic": round(float(a.max()), 4),
                  "hit_rate": round(float((a >= THRESH).mean()), 4),
                  "same_sign_rate": round(float(np.mean([bool(r["_sgn"]) for r in sel
                                                         if r["_both"]])), 4),
                  "gross_gt_cost_rate": round(float(np.mean(
                      [r["gross_gt_cost"] for r in sel])), 4),
                  "by_target": {}}
        for tgt in TGT_ORDER:
            s2 = [r for r in sel if r["target"] == tgt]
            if s2:
                fac[k]["by_target"][tgt] = round(
                    float(np.median([r["_abs_ic"] for r in s2])), 4)
    print(f"{'factor':16s}{'n':>5s}{'|IC|中位':>10s}{'max':>9s}{'达标率':>9s}"
          f"{'两段同号':>10s}{'gross>cost':>12s}   {'ret':>7s}{'absret':>8s}"
          f"{'vol':>7s}{'dvol':>7s}{'mae':>7s}")
    for k, v in sorted(fac.items(), key=lambda x: -x[1]["med_abs_ic"]):
        bt = v["by_target"]
        print(f"{k:16s}{v['n']:>5d}{v['med_abs_ic']:>10.4f}{v['max_abs_ic']:>9.4f}"
              f"{v['hit_rate']:>9.3f}{v['same_sign_rate']:>10.3f}"
              f"{v['gross_gt_cost_rate']:>12.3f}   "
              f"{bt.get('ret', float('nan')):>7.4f}{bt.get('absret', float('nan')):>8.4f}"
              f"{bt.get('vol', float('nan')):>7.4f}{bt.get('dvol', float('nan')):>7.4f}"
              f"{bt.get('mae', float('nan')):>7.4f}")
    out["factors"] = fac

    # ---------------- §6b 只看"方向性"目标（ret）时 top 能有多好
    print("\n" + "=" * 100)
    print("§6b 方向性目标（ret，唯一有方向含义的可交易目标）的 top-15（primary 层）")
    print("=" * 100)
    ret_prim = sorted([r for r in prim if r["target"] == "ret"], key=lambda r: -r["_abs_ic"])
    ret_top = []
    for r in ret_prim[:15]:
        ret_top.append({"dataset": r["dataset"], "factor": r["factor"], "h": r["h"],
                        "rank_ic": r["rank_ic"], "icir": r["icir"], "t_hac": r["t_hac"],
                        "gross": float(f"{r['gross']:.3e}"), "cost": float(f"{r['cost']:.3e}"),
                        "turnover": r["turnover"], "gross_gt_cost": r["gross_gt_cost"],
                        "seg1": r["_s1"], "seg2": r["_s2"], "same_sign": r["_sgn"],
                        "n": r["n"]})
        print(f"  {r['dataset']:14s} {r['factor']:14s} h={r['h']:<3d} ic={r['rank_ic']:+.4f} "
              f"icir={r['icir']:+.3f} t_hac={r['t_hac']:+.2f} gross={r['gross']:+.3e} "
              f"cost={r['cost']:.3e} turnover={r['turnover']:.3f} "
              f"gross>cost={r['gross_gt_cost']} seg=({r['_s1']},{r['_s2']})")
    out["top_ret_primary"] = ret_top

    # ---------------- §6c 分层单调性（primary 层 ret 目标）
    print("\n" + "=" * 100)
    print("§6c 5 分层单调性（primary 层，ret 目标；monotonic=5 组均值严格单调）")
    print("=" * 100)
    mono = {}
    for r in prim:
        g = r.get("groups")
        if not g or r["target"] != "ret":
            continue
        key = f"{r['dataset']}|{r['factor']}|h{r['h']}"
        mono[key] = {"monotonic": g.get("monotonic"), "spread": g.get("spread"),
                     "g1": g.get("g1"), "g5": g.get("g5")}
    if mono:
        rate = float(np.mean([bool(v["monotonic"]) for v in mono.values()]))
        sp_all = [v["spread"] for v in mono.values()]
        sp_fin = np.array([v for v in sp_all
                           if v is not None and np.isfinite(v)], dtype=float)
        n_nan = len(sp_all) - sp_fin.size
        print(f"单元数 {len(mono)}；单调单元占比 {rate:.3f}（纯噪声期望 ≈ 2/5! = "
              f"{2 / 120:.4f}，即 1/60）")
        print(f"spread 有效 {sp_fin.size} 个（{n_nan} 个因并列值导致分位桶为空 ⇒ NaN，"
              f"与 factors.analysis.factor_group_returns 同源）")
        if sp_fin.size:
            print(f"  中位 {np.median(sp_fin):+.3e}，|spread| 中位 "
                  f"{np.median(np.abs(sp_fin)):.3e}，正 spread 占比 "
                  f"{float((sp_fin > 0).mean()):.3f}")
        out["monotonic"] = {"n": len(mono), "rate": round(rate, 4),
                            "n_nan_spread": n_nan,
                            "null_expectation": round(2 / 120, 4),
                            "spread_median": (float(f"{np.median(sp_fin):.3e}")
                                              if sp_fin.size else None),
                            "positive_spread_share": (round(float((sp_fin > 0).mean()), 4)
                                                      if sp_fin.size else None),
                            "spread_abs_median": (float(f"{np.median(np.abs(sp_fin)):.3e}")
                                                  if sp_fin.size else None)}

    # ---------------- §5c "gross>cost" 有多少只是买入持有漂移（beta）？
    print("\n" + "=" * 100)
    print("§5c gross vs 无条件漂移（|mean(fwd_ret)|）——分辨「信号」与「长期做多漂移」")
    print("=" * 100)
    zz = np.load(CACHE, allow_pickle=True)
    drift_tbl = {}
    print(f"{'dataset':18s}{'h':>3s}{'mean(fwd)':>12s}{'|drift|':>12s}"
          f"{'gross中位':>12s}{'gross>|drift|占比':>16s}{'turnover中位':>12s}")
    for d in ds_order:
        close = zz[f"close__{d}"].astype(float)
        for h in (1, 4, 12, 24):
            fwd = np.full(close.size, np.nan)
            if h < close.size:
                fwd[:-h] = close[h:] / close[:-h] - 1.0
            sel = [r for r in rows if r["dataset"] == d and r["target"] == "ret"
                   and r["h"] == h]
            if not sel or int(np.isfinite(fwd).sum()) < MIN_N:
                continue
            drift = float(np.nanmean(fwd))
            g = np.array([r["gross"] for r in sel])
            tk = np.array([r["turnover"] for r in sel])
            drift_tbl[f"{d}|h{h}"] = {
                "mean_fwd": float(f"{drift:.3e}"), "abs_drift": float(f"{abs(drift):.3e}"),
                "med_gross": float(f"{np.median(g):.3e}"),
                "share_gross_gt_abs_drift": round(float((g > abs(drift)).mean()), 3),
                "med_turnover": round(float(np.median(tk)), 4),
                "n_zero_turnover": int((tk == 0).sum()),
            }
            v = drift_tbl[f"{d}|h{h}"]
            print(f"{d:18s}{h:>3d}{v['mean_fwd']:>12.3e}{v['abs_drift']:>12.3e}"
                  f"{v['med_gross']:>12.3e}{v['share_gross_gt_abs_drift']:>16.3f}"
                  f"{v['med_turnover']:>12.4f}")
    del zz
    out["drift"] = drift_tbl

    # ---------------- §5d 去漂移（excess）经济性：因子有没有**方向性**信息
    print("\n" + "=" * 100)
    print("§5d 去漂移口径（gross_ex = mean(sign(f)·(y − ȳ))，只含 target=ret）")
    print("=" * 100)
    exc_path = ROOT / ".optim" / "pool_excess_results.json"
    if exc_path.exists():
        ex = json.loads(exc_path.read_text(encoding="utf-8"))["rows"]
        ex_prim = [r for r in ex if LAYER.get(r["dataset"]) == "primary"]
        exa = np.array([r["gross_ex"] for r in ex])
        exc = np.array([r["cost"] for r in ex])
        exg = np.array([r["gross"] for r in ex])
        exseg = [r for r in ex if r["ex_both_seg_same"] is not None]
        exc_tbl = {
            "n_units": len(ex),
            "share_gross_gt_cost_raw": round(float((exg > exc).mean()), 4),
            "share_gross_ex_gt_cost": round(float((exa > exc).mean()), 4),
            "share_gross_ex_gt_0": round(float((exa > 0).mean()), 4),
            "med_gross_ex": float(f"{np.median(exa):.3e}"),
            "mean_gross_ex": float(f"{exa.mean():.3e}"),
            "max_gross_ex": float(f"{exa.max():.3e}"),
            "min_gross_ex": float(f"{exa.min():.3e}"),
            "both_seg_same_sign_share": round(float(np.mean(
                [r["ex_both_seg_same"] for r in exseg])), 4),
            "n_both_seg": len(exseg),
            "primary": {
                "n": len(ex_prim),
                "share_gross_ex_gt_cost": round(float(np.mean(
                    [r["ex_gt_cost"] for r in ex_prim])), 4) if ex_prim else None,
                "med_gross_ex": (float(f"{np.median([r['gross_ex'] for r in ex_prim]):.3e}")
                                 if ex_prim else None),
                "max_gross_ex": (float(f"{max(r['gross_ex'] for r in ex_prim):.3e}")
                                 if ex_prim else None),
                "share_gross_ex_gt_0": (round(float(np.mean(
                    [r["gross_ex"] > 0 for r in ex_prim])), 4) if ex_prim else None),
            },
        }
        print(f"单元 {len(ex)}（target=ret，全部层）；原始口径 gross>cost "
              f"{exc_tbl['share_gross_gt_cost_raw']:.4f} → "
              f"去漂移 gross_ex>cost {exc_tbl['share_gross_ex_gt_cost']:.4f}")
        print(f"gross_ex>0 占比 {exc_tbl['share_gross_ex_gt_0']:.4f}；中位 "
              f"{exc_tbl['med_gross_ex']:+.3e}，均值 {exc_tbl['mean_gross_ex']:+.3e}，"
              f"范围 [{exc_tbl['min_gross_ex']:+.3e}, {exc_tbl['max_gross_ex']:+.3e}]")
        print(f"两段 gross_ex 同号占比 {exc_tbl['both_seg_same_sign_share']:.4f}"
              f"（n={exc_tbl['n_both_seg']}）")
        print(f"primary 层：n={exc_tbl['primary']['n']}，gross_ex>cost "
              f"{exc_tbl['primary']['share_gross_ex_gt_cost']}，gross_ex>0 "
              f"{exc_tbl['primary']['share_gross_ex_gt_0']}，中位 "
              f"{exc_tbl['primary']['med_gross_ex']}，最大 {exc_tbl['primary']['max_gross_ex']}")
        out["excess"] = exc_tbl
    else:
        print(f"（缺 {exc_path.name}，先跑 .optim/pool_scan_5_excess.py）")

    # ---------------- 数据规模与有效样本
    print("\n" + "=" * 100)
    print("§1b 数据规模 / 单元有效性")
    print("=" * 100)
    print(f"{'dataset':18s}{'bars':>9s}{'n_min':>9s}{'n_max':>9s}{'n_eff(h=1)':>12s}"
          f"{'n_eff(h=24)':>13s}")
    z = np.load(CACHE, allow_pickle=True)
    neff_tbl = {}
    for d in ds_order:
        close = z[f"close__{d}"].astype(float)
        r1 = np.full(close.size, np.nan)
        r1[1:] = close[1:] / close[:-1] - 1.0
        f1 = np.full(close.size, np.nan)
        f1[:-1] = close[1:] / close[:-1] - 1.0
        f24 = np.full(close.size, np.nan)
        f24[:-24] = close[24:] / close[:-24] - 1.0
        sel = [r for r in rows if r["dataset"] == d and r["target"] == "ret" and r["h"] == 1]
        neff_tbl[d] = {"bars": int(close.size),
                       "n_min": int(min(r["n"] for r in sel)) if sel else None,
                       "n_max": int(max(r["n"] for r in sel)) if sel else None,
                       "n_eff_h1": round(eff_n(f1), 1),
                       "n_eff_h24": round(eff_n(f24), 1),
                       "null_sd_emp": round(nsd.get(d, float("nan")), 5)}
        v = neff_tbl[d]
        print(f"{d:18s}{v['bars']:>9d}{v['n_min']:>9d}{v['n_max']:>9d}"
              f"{v['n_eff_h1']:>12.1f}{v['n_eff_h24']:>13.1f}")
    del z
    out["sizes"] = neff_tbl
    out["data_proof"] = proof

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str),
                   encoding="utf-8")
    print(f"\n[analysis] → {OUT}")


if __name__ == "__main__":
    main()
