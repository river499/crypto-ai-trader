# -*- coding: utf-8 -*-
"""PBO 第 1b 步：**重建保真度自检**（证明我重建的配方收益 = 引擎落库的那个东西）。

对每个可用轮次的胜出配方，按生产同款嵌套切分（n=5000 时 A=3000 / B1=500 /
B2=250 / C=1250，见 drl/factor_env.split_bounds）算：
  * B1（选择段）net → 对比 evolve_rounds.fitness / 500
  * C（OOS 段）net  → 对比 evolve_rounds.oos_ret
逐位口径与 factor_env.segment_parts → _score_slice → net_pnl_parts 一致。

口径说明（重要）：本自检用**等权**组合，而引擎选择时用**决策时点滚动 IC 加权**。
两者不是同一条数值路径，所以这里看的不是"逐位相等"，而是：
  ① 符号一致率（n* 选对了没有）
  ② 秩相关（排序对不对）
并如实报告系统性偏差。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

import pbo_run  # noqa: E402

N_BARS = 5000
N_TRAIN = 3000
SEG = {"train": (0, 3000), "select": (3000, 3500), "report": (3500, 3750),
       "oos": (3750, 5000)}


def seg_net(s: np.ndarray, fwd: np.ndarray, lo: int, hi: int, cost_per_turn: float):
    x, f = s[lo:hi], fwd[lo:hi]
    pos = np.nan_to_num(np.sign(x), nan=0.0)
    fa = np.nan_to_num(f, nan=0.0)
    gross = float(np.mean(pos * fa)) if len(fa) else 0.0
    to = pbo_run.turnover_of(x)
    return {"gross": gross, "turnover": to, "cost": to * cost_per_turn,
            "net": gross - to * cost_per_turn}


def main():
    import logging
    logging.basicConfig(level=logging.ERROR)
    rows = pbo_run.load_rounds()
    out = {"window_end_ms": pbo_run.WINDOW_END_MS,
           "window_end_iso": pbo_run.WINDOW_END_ISO,
           "segments": SEG, "cost_per_turn": pbo_run.COST_PRIMARY, "by_symbol": {}}
    for symbol in ("BTC/USDT", "ETH/USDT"):
        mat, close = pbo_run.build_mat(symbol)
        fwd = np.nan_to_num((close.shift(-1) / close - 1.0).to_numpy(float), nan=0.0)
        idx = list(mat.index)
        rs = [r for r in rows if r["symbol"] == symbol and (r["fitness"] or 0) != 0
              and r["factors"]]
        rs.sort(key=lambda r: r["round_no"])
        print("\n=== %s  窗口 %s → %s (n=%d) ===" % (
            symbol, idx[0], idx[-1], len(idx)))
        print("%-6s %-10s %11s %12s %10s %13s %13s" % (
            "round", "status", "db_fit", "db_net=fit/500", "db_oos",
            "recon_B1_net", "recon_C_net"))
        recs = []
        for r in rs:
            cols = [c for c in r["factors"] if c in mat.columns]
            s = np.mean(np.vstack([pbo_run.zexp(mat[c]) for c in cols]), axis=0)
            b1 = seg_net(s, fwd, *SEG["select"], pbo_run.COST_PRIMARY)
            cc = seg_net(s, fwd, *SEG["oos"], pbo_run.COST_PRIMARY)
            recs.append({"round_no": r["round_no"], "status": r["status"],
                         "db_fitness": r["fitness"], "db_net": r["fitness"] / 500.0,
                         "db_oos_ret": r["oos_ret"],
                         "recon_b1_net": b1["net"], "recon_oos_net": cc["net"],
                         "recon_b1_turnover": b1["turnover"],
                         "n_factors_resolved": len(cols)})
            print("%-6d %-10s %11.4f %12.3e %10.5f %13.3e %13.3e" % (
                r["round_no"], r["status"], r["fitness"], r["fitness"] / 500.0,
                r["oos_ret"] or 0.0, b1["net"], cc["net"]))
        a = np.array([x["db_net"] for x in recs])
        b = np.array([x["recon_b1_net"] for x in recs])
        dbo = np.array([x["db_oos_ret"] or 0.0 for x in recs])
        c_ = np.array([x["recon_oos_net"] for x in recs])
        summ = {
            "n": len(recs),
            "B1_sign_agree": int(np.sum(np.sign(a) == np.sign(b))),
            "B1_spearman": _sp(a, b), "B1_pearson": _pe(a, b),
            "B1_median_abs_diff": float(np.median(np.abs(a - b))),
            "B1_median_ratio_recon_over_db": float(np.median(b / a)) if np.all(a != 0) else None,
            "C_sign_agree": int(np.sum(np.sign(dbo) == np.sign(c_))),
            "C_spearman": _sp(dbo, c_), "C_pearson": _pe(dbo, c_),
            "C_median_abs_diff": float(np.median(np.abs(dbo - c_))),
            "rows": recs,
        }
        print("B1: n=%d 同号 %d/%d  Spearman=%s  Pearson=%s  中位绝对差=%.3e  "
              "重建/落库 中位比=%.3f" % (
                  len(recs), summ["B1_sign_agree"], len(recs), summ["B1_spearman"],
                  summ["B1_pearson"], summ["B1_median_abs_diff"],
                  summ["B1_median_ratio_recon_over_db"] or float("nan")))
        print("C : n=%d 同号 %d/%d  Spearman=%s  Pearson=%s  中位绝对差=%.3e" % (
            len(recs), summ["C_sign_agree"], len(recs), summ["C_spearman"],
            summ["C_pearson"], summ["C_median_abs_diff"]))
        out["by_symbol"][symbol] = summ
    (OUT / "pbo_fidelity.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写 pbo_fidelity.json")


def _rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def _sp(x, y):
    if len(x) < 3:
        return None
    rx, ry = _rank(x), _rank(y)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _pe(x, y):
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


if __name__ == "__main__":
    main()
