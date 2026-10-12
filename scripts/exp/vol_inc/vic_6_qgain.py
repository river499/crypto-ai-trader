"""波动率增量价值 · 第 6 步：预测质量增益的显著性（bootstrap + HAC）。

回答一个具体问题：第 2 步里 HAR_FXB 的 rank IC 比 HAR/EWMA97 高一点点
（0.6200 vs 0.5966 / 0.5909）——这点差异是**真信号**还是**噪声**？

方法（块 bootstrap，保自相关）：
  * 以长度 L = h 的非重叠块重采样 OOS 段（块内保序）→ 重算 rank IC → 得 IC 差的分布；
  * 同时给 Newey-West HAC 的 IC 差 t 检验（IC 序列按块计算，lag=h-1）。
写 `.optim/vic_qgain.json` + `.optim/vic_qgain_log.txt`。
"""
from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vic_lib import find_root  # noqa: E402
import vic_2_inc as V  # noqa: E402
import vic_4_bt as B  # noqa: E402

ROOT = find_root(HERE)
CACHE = HERE / "vic_cache.npz"
OUT = HERE / "vic_qgain.json"
LOG = HERE / "vic_qgain_log.txt"
L: list[str] = []


def say(s: str = "") -> None:
    try:
        print(s, flush=True)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode("ascii"), flush=True)
    L.append(s)
    LOG.write_text("\n".join(L), encoding="utf-8")


def rank_ic_np(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = sqrt(float(ra @ ra) * float(rb @ rb))
    return float(ra @ rb / den) if den > 0 else float("nan")


def main() -> None:
    z = np.load(CACHE, allow_pickle=True)
    pred, oos, _ = B.build_forecasts(z, B.DS, B.H, B.FIRST_FRAC)
    y = np.log(z[f"rv{B.H}__{B.DS}"].astype(float) + V.EPS)[oos]
    n = oos.size
    say("=" * 100)
    say(f"§2b 预测质量增益的显著性 · {B.DS} · h={B.H} · OOS n={n}")
    say("=" * 100)
    ps = {m: pred[m][oos] for m in B.FORECASTS}
    say(f"  {'模型':11s} {'rankIC':>8s} {'Spearman与HAR_FXB的差':>22s}")
    base_ic = {}
    for m in B.FORECASTS:
        base_ic[m] = rank_ic_np(ps[m], y)
    for m in B.FORECASTS:
        say(f"  {m:11s} {base_ic[m]:+8.4f} "
            f"{base_ic[m] - base_ic['HAR_FXB']:+22.4f}")

    # 逐块 IC（用于 HAC）
    Lb = B.H
    nb = n // Lb
    say("")
    say(f"  逐块 rank IC（非重叠 {Lb} 根块，共 {nb} 块）与配对检验：")
    ic_blk = {}
    for m in B.FORECASTS:
        v = np.full(nb, np.nan)
        for i in range(nb):
            sl = slice(i * Lb, (i + 1) * Lb)
            a, b = ps[m][sl], y[sl]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 6:
                v[i] = rank_ic_np(a[ok], b[ok])
        ic_blk[m] = v
    say(f"  {'模型':11s} {'逐块IC均值':>10s} {'逐块IC中位':>10s} {'IC>0 块占比':>11s}")
    for m in B.FORECASTS:
        v = ic_blk[m][np.isfinite(ic_blk[m])]
        say(f"  {m:11s} {v.mean():+10.4f} {np.median(v):+10.4f} "
            f"{np.mean(v > 0) * 100:10.1f}%")

    # 配对：HAR_FXB - 每个基线（逐块 IC 差，HAC lag=h-1）
    say("")
    say("  配对（逐块 IC 差，Newey-West HAC lag=h-1）：")
    pairs = {}
    for m in ("EWMA97", "HAR", "HAR180_FX"):
        d = ic_blk["HAR_FXB"] - ic_blk[m]
        ok = np.isfinite(d)
        t, p, nn = V.hac_tstat(d[ok], B.H - 1)
        pairs[f"HAR_FXB-{m}"] = {"mean_ic_diff": float(np.mean(d[ok])),
                                 "hac_t": t, "p": p, "n_blocks": nn}
        say(f"    HAR_FXB - {m:11s} 平均 IC 差 {np.mean(d[ok]):+.4f}  "
            f"HAC t={t:+.2f} p={p:.4f}（{nn} 块）")

    # 块 bootstrap：整体 rank IC 差的零分布
    rng = np.random.default_rng(20261012)
    n_rep = 2000
    say("")
    say(f"  块 bootstrap（{n_rep} 次，块长 {Lb} 根）：")
    boot = {m: np.full(n_rep, np.nan) for m in ("EWMA97", "HAR", "HAR180_FX")}
    for r_i in range(n_rep):
        pick = rng.integers(0, nb, nb)
        sel = np.concatenate([np.arange(k * Lb, (k + 1) * Lb) for k in pick])
        yy = y[sel]
        icb = rank_ic_np(ps["HAR_FXB"][sel], yy)
        for m in boot:
            boot[m][r_i] = icb - rank_ic_np(ps[m][sel], yy)
    bootsum = {}
    for m, arr in boot.items():
        a = arr[np.isfinite(arr)]
        lo, hi = np.percentile(a, [2.5, 97.5])
        bootsum[m] = {"mean": float(a.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                      "frac_gt_0": float((a > 0).mean())}
        say(f"    ΔIC(HAR_FXB - {m:11s})：均值 {a.mean():+.4f}  "
            f"95%CI [{lo:+.4f}, {hi:+.4f}]  >0 占比 {np.mean(a > 0) * 100:.1f}%"
            f"  ⇒ {'CI 跨 0，与噪声不可区分' if lo < 0 < hi else 'CI 不跨 0'}")

    OUT.write_text(json.dumps({
        "dataset": B.DS, "h": B.H, "n_oos": int(n), "block_len": Lb,
        "rank_ic": base_ic,
        "block_ic_mean": {m: float(np.nanmean(ic_blk[m])) for m in B.FORECASTS},
        "paired_hac": pairs, "bootstrap": bootsum,
        "n_boot": n_rep}, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"\n[qgain] → {OUT.name}")


if __name__ == "__main__":
    main()
