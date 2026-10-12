"""波动率增量价值 · 第 7 步：量纲稳健性（level 空间指标 + 多口径重算）。

检查"结论是否依赖 log 空间"：
  * 用 `.optim/vic_cache.npz` 里的**冻结预测**不可行（第 2 步没存逐点预测），
    故这里就地重算一遍 OOS 逐点预测，在 **RV 水平空间**（Σr²）上算
    RMSE / MAE / R²，并同样做 HAC 配对检验。
  * 同时给 **√RV 空间**（即已实现波动水平）指标。

写 `.optim/vic_space.json` + `.optim/vic_space_log.txt`。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vic_lib import find_root  # noqa: E402
import vic_2_inc as V  # noqa: E402
import vic_4_bt as B  # noqa: E402

ROOT = find_root(HERE)
CACHE = HERE / "vic_cache.npz"
OUT = HERE / "vic_space.json"
LOG = HERE / "vic_space_log.txt"
L: list[str] = []


def say(s: str = "") -> None:
    try:
        print(s, flush=True)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode("ascii"), flush=True)
    L.append(s)
    LOG.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    z = np.load(CACHE, allow_pickle=True)
    pred, oos, _ = B.build_forecasts(z, B.DS, B.H, B.FIRST_FRAC)
    rv = z[f"rv{B.H}__{B.DS}"].astype(float)[oos]
    ylog = np.log(rv + V.EPS)
    rvw = np.sqrt(rv)
    out = {"dataset": B.DS, "h": B.H, "n_oos": int(oos.size), "models": {}}
    say("=" * 104)
    say(f"§2c 量纲稳健性 · {B.DS} · h={B.H} · OOS n={oos.size}")
    say(f"  目标 RV = Σ_{{i=1..{B.H}}} r²（r 为百分比对数收益）；RV 中位 = "
        f"{np.median(rv):.2f}，√RV 中位 = {np.median(rvw):.3f}%")
    say("=" * 104)
    say(f"  {'模型':11s} | {'log 空间':^30s} | {'RV 水平空间':^34s} | "
        f"{'√RV 空间':^30s}")
    say(f"  {'':11s} | {'RMSE':>8s} {'MAE':>8s} {'R²':>11s} | {'RMSE':>9s} "
        f"{'MAE':>9s} {'R²':>11s} | {'RMSE':>8s} {'MAE':>8s} {'R²':>11s}")
    ms = {}
    for m in B.FORECASTS:
        p = pred[m][oos]
        ok = np.isfinite(p) & np.isfinite(rv)
        pl = np.log(p[ok] + V.EPS)
        pv = p[ok] - V.EPS
        pw = np.sqrt(np.maximum(pv, 0))
        yl, yv, yw = ylog[ok], rv[ok], rvw[ok]
        r = {}
        for tag, yt, pt in (("log", yl, pl), ("rv", yv, pv), ("sqrt", yw, pw)):
            e = yt - pt
            sst = float(np.sum((yt - yt.mean()) ** 2))
            sse = float(np.sum(e ** 2))
            r[tag] = {"rmse": float(np.sqrt(np.mean(e ** 2))),
                      "mae": float(np.mean(np.abs(e))),
                      "r2": float(1 - sse / sst),
                      "bias": float(np.mean(e))}
        ms[m] = r
        say(f"  {m:11s} | {r['log']['rmse']:8.4f} {r['log']['mae']:8.4f} "
            f"{r['log']['r2']:+11.4f} | {r['rv']['rmse']:9.3f} {r['rv']['mae']:9.3f} "
            f"{r['rv']['r2']:+11.4f} | {r['sqrt']['rmse']:8.4f} "
            f"{r['sqrt']['mae']:8.4f} {r['sqrt']['r2']:+11.4f}")

    say("")
    say("  RV 水平空间 HAC 配对检验（平方误差差，lag=h-1）：")
    ok0 = np.isfinite(pred["EWMA97"][oos])
    base = pred["EWMA97"][oos]
    e_b = (rv[ok0] - (base[ok0] - V.EPS)) ** 2
    pairs = {}
    for m in B.FORECASTS:
        if m == "EWMA97":
            continue
        p = pred[m][oos]
        ok = ok0 & np.isfinite(p)
        e_m = (rv[ok] - (p[ok] - V.EPS)) ** 2
        d = e_b[ok] - e_m
        t, pv_, nn = V.hac_tstat(d, B.H - 1)
        dr2 = float(1 - e_m.sum() / e_b[ok].sum())
        pairs[f"{m}-EWMA97"] = {"dR2_rv_space": dr2, "hac_t": t, "p": pv_, "n": nn}
        say(f"    {m:11s} vs EWMA97：ΔR²(RV 水平) = {dr2:+.4f}  HAC t={t:+.2f} "
            f"p={pv_:.4f}")

    # log 空间的同一检验（对照）
    say("")
    say("  log 空间 HAC 配对检验（对照，与第 2 步一致）：")
    e_bl = (ylog[ok0] - np.log(base[ok0] + V.EPS)) ** 2
    for m in B.FORECASTS:
        if m == "EWMA97":
            continue
        p = pred[m][oos]
        ok = ok0 & np.isfinite(p)
        e_m = (ylog[ok] - np.log(p[ok] + V.EPS)) ** 2
        d = e_bl[ok] - e_m
        t, pv_, nn = V.hac_tstat(d, B.H - 1)
        dr2 = float(1 - e_m.sum() / e_bl[ok].sum())
        pairs[f"{m}-EWMA97_log"] = {"dR2_log_space": dr2, "hac_t": t, "p": pv_}
        say(f"    {m:11s} vs EWMA97：ΔR²(log) = {dr2:+.4f}  HAC t={t:+.2f} "
            f"p={pv_:.4f}")

    # 逐折一致性：ΔR²(log) 在 6 折里几折为正
    say("")
    say("  逐折一致性（把 OOS 按时间 6 等分，ΔR²(log) vs EWMA97 每段符号）：")
    okE = np.isfinite(pred["EWMA97"][oos])
    nseg = 6
    seg = oos.size // nseg
    say(f"  {'模型':11s} " + " ".join(f"{'段' + str(i + 1):>9s}" for i in range(nseg))
        + f" {'正号段数':>8s}")
    fold_sig = {}
    for m in B.FORECASTS:
        if m == "EWMA97":
            continue
        vals = []
        for i in range(nseg):
            sl = slice(i * seg, (i + 1) * seg if i < nseg - 1 else oos.size)
            okl = okE[sl] & np.isfinite(pred[m][oos][sl])
            eb = (ylog[sl][okl] - np.log(pred["EWMA97"][oos][sl][okl] + V.EPS)) ** 2
            em = (ylog[sl][okl] - np.log(pred[m][oos][sl][okl] + V.EPS)) ** 2
            vals.append(float(1 - em.sum() / eb.sum()))
        fold_sig[m] = vals
        say(f"  {m:11s} " + " ".join(f"{v:+9.4f}" for v in vals)
            + f" {sum(1 for v in vals if v > 0):8d}")
    out["models"] = ms
    out["paired_rv_space"] = pairs
    out["fold_dR2_log_vs_EWMA97"] = fold_sig
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"\n[space] → {OUT.name}")


if __name__ == "__main__":
    main()
