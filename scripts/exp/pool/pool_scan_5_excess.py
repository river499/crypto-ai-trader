"""补充扫描：**去漂移 gross**（gross_ex = mean(sign(f) · (y − ȳ))）。

动机：`gross = mean(sign(f)·y)` 把"无条件漂移 β"也算了进去——一个恒做多的因子
（`trend_regime` 在牛市里恒为 +1）会白拿 drift 而几乎不付换手成本。要判断
"因子有没有**方向性信息**"，必须把漂移扣掉：

    gross_ex = mean(sign(f) · (y − mean(y))) = gross − mean(sign(f)) · mean(y)

只用已缓存的 fwd 序列与因子矩阵重算，不重跑滚动 IC。
输出 `.optim/pool_excess_results.json`（每个单元：gross_ex / gross_ex>cost / 两段 gross_ex）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factors.analysis import factor_turnover  # noqa: E402

CACHE = ROOT / ".optim" / "pool_cache.npz"
SCAN = ROOT / ".optim" / "pool_scan_results.json"
OUT = ROOT / ".optim" / "pool_excess_results.json"
COST_PER_TURN = 0.002
HS = (1, 4, 12, 24)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    t0 = time.time()
    rows = json.loads(SCAN.read_text(encoding="utf-8"))["rows"]
    by_ds: dict[str, list[dict]] = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    z = np.load(CACHE, allow_pickle=True)
    out_rows = []
    for ds, rs in by_ds.items():
        F = z[f"F__{ds}"].astype(float)
        cols = [str(c) for c in z[f"cols__{ds}"]]
        idx = {c: i for i, c in enumerate(cols)}
        n = F.shape[0]
        split = int(n * 2 / 3)
        fwd_cache = {h: z[f"fwd{h}__{ds}"].astype(float) for h in HS}
        for r in rs:
            h = r["h"]
            if r["target"] != "ret":
                continue
            f = F[:, idx[r["factor"]]]
            y = fwd_cache[h]
            fin = np.isfinite(f) & np.isfinite(y)
            if int(fin.sum()) < 200:
                continue
            yy = y[fin]
            mu = float(np.mean(yy))
            pos = np.nan_to_num(np.sign(f), nan=0.0)
            gross = float(np.mean(pos * np.nan_to_num(y, nan=0.0)))
            gross_ex = gross - float(np.mean(pos)) * mu
            turn = float(factor_turnover(pd.Series(f)))
            cost = turn * COST_PER_TURN
            # 两段去漂移 gross
            segs = {}
            for tag, (lo, hi) in (("seg1", (0, split)), ("seg2", (split, n))):
                fs, ys = f[lo:hi], y[lo:hi]
                fin2 = np.isfinite(fs) & np.isfinite(ys)
                if int(fin2.sum()) < 100:
                    segs[tag] = None
                    continue
                p2 = np.nan_to_num(np.sign(fs), nan=0.0)
                g2 = float(np.mean(p2 * np.nan_to_num(ys, nan=0.0)))
                segs[tag] = g2 - float(np.mean(p2)) * float(np.mean(ys[fin2]))
            out_rows.append({
                "dataset": ds, "factor": r["factor"], "h": h, "n": int(fin.sum()),
                "rank_ic": r["rank_ic"], "turnover": round(turn, 4),
                "gross": round(gross, 10), "gross_ex": round(gross_ex, 10),
                "cost": round(cost, 10), "drift_mu": round(mu, 10),
                "mean_pos": round(float(np.mean(pos)), 4),
                "ex_gt_cost": bool(gross_ex > cost), "gross_gt_cost": bool(gross > cost),
                "seg1_gross_ex": (None if segs["seg1"] is None else round(segs["seg1"], 10)),
                "seg2_gross_ex": (None if segs["seg2"] is None else round(segs["seg2"], 10)),
                "ex_both_seg_same": (None if segs["seg1"] is None or segs["seg2"] is None
                                     else bool(np.sign(segs["seg1"]) == np.sign(segs["seg2"]))),
            })
    payload = {"meta": {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "n_units": len(out_rows), "cost_per_turn": COST_PER_TURN,
                        "note": "只覆盖 target=ret（有方向含义）；gross_ex = gross − "
                                "mean(pos)·mean(y)",
                        "wall_sec": round(time.time() - t0, 1)},
               "rows": out_rows}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    a = np.array([r["gross_ex"] for r in out_rows])
    c = np.array([r["cost"] for r in out_rows])
    g = np.array([r["gross"] for r in out_rows])
    print(f"单元 {len(out_rows)}（target=ret）")
    print(f"  原始口径   gross > cost 占比 = {float((g > c).mean()):.4f}")
    print(f"  去漂移口径 gross_ex > cost 占比 = {float((a > c).mean()):.4f}")
    print(f"  gross_ex 中位 {np.median(a):+.3e}，均值 {a.mean():+.3e}，"
          f"最大 {a.max():+.3e}，最小 {a.min():+.3e}")
    print(f"  gross_ex > 0 占比 = {float((a > 0).mean()):.4f}")
    seg = [r for r in out_rows if r["ex_both_seg_same"] is not None]
    print(f"  两段 gross_ex 同号占比 = "
          f"{float(np.mean([r['ex_both_seg_same'] for r in seg])):.4f}（n={len(seg)}）")
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
