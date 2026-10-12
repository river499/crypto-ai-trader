"""补充：primary 层 top-IC(null) 与 top-IC(excess) 的对照 —— 回答"随机对照下 top-N 能有多好"
在**经济性口径**上是什么样。

只读已落盘结果，不重算：
  * pool_scan_results.json（含 t_hac、gross、cost、rank_ic）
  * pool_null_results.json（圆移零分布里"抽 248 个单元取最大 |IC|"的经验分布）
  * pool_excess_results.json（去漂移 gross）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from pool_stats import max_abs_ic_quantile  # noqa: E402

SCAN = ROOT / ".optim" / "pool_scan_results.json"
NULL = ROOT / ".optim" / "pool_null_results.json"
EXC = ROOT / ".optim" / "pool_excess_results.json"
PRIMARY = {"4h_native_BTC", "1d_native_BTC"}


def main() -> None:
    rows = json.loads(SCAN.read_text(encoding="utf-8"))["rows"]
    null = json.loads(NULL.read_text(encoding="utf-8"))
    prim = [r for r in rows if r["dataset"] in PRIMARY]
    print(f"primary 层单元 {len(prim)}")

    # 零分布里"抽 N 个单元取最大 |IC|"的经验分布：按 dataset 分层的 shift max 池
    print("\n[1] 单 dataset 口径：实测 max vs 圆移零 max（同 dataset 同单元数）")
    for ds in sorted(PRIMARY):
        obs = [abs(r["rank_ic"]) for r in rows if r["dataset"] == ds]
        ns = null["summary"][ds]
        per_shift = ns["per_shift_max_abs_ic"]
        print(f"  {ds}: 实测 max={max(obs):.4f} | 零 max 均值={np.mean(per_shift):.4f} "
              f"中位={np.median(per_shift):.4f} 最大={max(per_shift):.4f} "
              f"（iid 近似 q99={ns['maxstat']['stats']['max_abs_ic_q0.99']:.4f}）")

    # 把两个 dataset 的零 shift max 合并成"primary 层"的对照（每 shift 取两者的 max）
    a = null["summary"]["4h_native_BTC"]["per_shift_max_abs_ic"]
    b = null["summary"]["1d_native_BTC"]["per_shift_max_abs_ic"]
    k = min(len(a), len(b))
    pooled = [max(a[i], b[i]) for i in range(k)]
    print(f"\n[2] primary 层合并口径（每 shift 取两个 dataset 的 max）n={k}")
    print(f"  实测 max|IC| = {max(abs(r['rank_ic']) for r in prim):.4f}")
    print(f"  零分布 max 均值 {np.mean(pooled):.4f}、最大 {max(pooled):.4f}；"
          f"iid 近似（K={2 * 744}，sd 取两 dataset 几何平均）")
    sd_a = null["summary"]["4h_native_BTC"]["maxstat"]["sd_ic"]
    sd_b = null["summary"]["1d_native_BTC"]["maxstat"]["sd_ic"]
    sd = float(np.sqrt(sd_a * sd_b))
    for q in (0.5, 0.9, 0.95, 0.99, 0.999):
        print(f"    q{q}: iid 近似 {max_abs_ic_quantile(q, 2 * 744, sd):.4f}")

    # top-K 均值口径
    print("\n[3] top-K 均值 |IC|（实测）vs 零分布同 K")
    srt = np.sort([abs(r["rank_ic"]) for r in prim])[::-1]
    for K in (1, 5, 10, 20):
        print(f"  top-{K:2d} 实测均值 = {srt[:K].mean():.4f}")
    # 零分布：对每个 shift 的 744 个单元取 top-K 均值，再对 primary 两个 dataset 取 max
    print("  零分布 top-K 均值（按 dataset，取所有 shift 的分布）：")
    for ds in sorted(PRIMARY):
        ics = np.abs(np.array([x for r in null["raw"] if r["dataset"] == ds
                               for x in r["ics"]], dtype=float))
        # 每个 shift 的单元数 = r['n_units']；按 shift 分组算 top-K
        per = []
        for r in null["raw"]:
            if r["dataset"] != ds:
                continue
            v = np.sort(np.abs(np.array(r["ics"], dtype=float)))[::-1]
            per.append(v)
        m = min(x.size for x in per)
        mat = np.vstack([x[:m] for x in per])
        for K in (1, 5, 10, 20):
            print(f"    {ds} K={K:2d}: 零 top-K 均值 中位={np.median(mat[:, :K].mean(axis=1)):.4f} "
                  f"最大={mat[:, :K].mean(axis=1).max():.4f}")
        del ics

    # 经济性口径
    print("\n[4] 经济性口径的 top（去漂移）")
    ex = json.loads(EXC.read_text(encoding="utf-8"))["rows"]
    ex_prim = [r for r in ex if r["dataset"] in PRIMARY]
    ex_prim.sort(key=lambda r: -r["gross_ex"])
    for r in ex_prim[:8]:
        print(f"  {r['dataset']:14s} {r['factor']:12s} h={r['h']:<3d} "
              f"rank_ic={r['rank_ic']:+.4f} gross_ex={r['gross_ex']:+.3e} "
              f"cost={r['cost']:.3e} ex>cost={r['ex_gt_cost']} "
              f"seg=({r['seg1_gross_ex']:+.2e},{r['seg2_gross_ex']:+.2e})")
    g = np.array([r["gross_ex"] for r in ex_prim])
    c = np.array([r["cost"] for r in ex_prim])
    print(f"  primary 去漂移：n={len(ex_prim)} gross_ex>cost 占比={float((g > c).mean()):.4f} "
          f"gross_ex>0 占比={float((g > 0).mean()):.4f} 中位={np.median(g):+.3e} "
          f"最大={g.max():+.3e}")


if __name__ == "__main__":
    main()
