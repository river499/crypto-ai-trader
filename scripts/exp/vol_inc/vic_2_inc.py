"""波动率增量价值 · 第 2 步：增量预测力（严格 walk-forward OOS）。

读 `.optim/vic_cache.npz`（vic_1_data.py 产出），写 `.optim/vic_inc_results.json`。

目标：`RV(h) = Σ_{i=1..h} r²_{t+i}`（r = 100·Δln close，**从 t+1 起算**），h ∈ {6,24,72}。
主指标在 **log RV** 上算（量纲稳定），同时报原始 RV 水平空间的 RMSE/MAE。

基线（只用 t 收盘及以前信息）：
  PERSIST_R2    当期 r²（"明天=今天"）
  PERSIST_ATR   生产因子 atr_pct（ATR(14)/close，训练段 log-log 定标）
  EWMA94/97     RiskMetrics EWMA 方差（λ=0.94/0.97）
  STD20/60/120  滚动窗 r² 均值
  HAR / HAR180  Corsi 式 OLS：log RV(h) ~ [log RVbar1, log RVbar6, log RVbarW]
  HAR_E97       HAR + log EWMA0.97
  HAR_D         HAR + 原生 1h 日 RV 的 1/7/30 日滞后均值（严格滞后 1 整日）

候选（atr_pct / vol_10 / vol_20 / bb_width）：
  FX          4 因子当期值
  FX_LAG      + (t-1,t-2) 滞后
  FX_LAG_D    + 一阶差分
  HAR_FX      HAR + 4 因子当期值（**增量回归**，主看 ΔR²）
  HAR_FX_LAG  HAR + 因子滞后与差分
  HAR_FXB     HAR + 因子在 6/36/180 根窗上的均值（HAR 式分量）
  HAR180_FX   HAR180 + 因子 6/180 根窗均值
  HARFXB180   HAR180 + 因子 6/36/180 根窗均值

walk-forward：6 折**扩窗**（首折训练占前 40%）；训练集尾部切掉 h+WARM 根防标签泄漏。
统计：Newey-West HAC（带宽 h-1）配对 t 检验（平方误差差）；rank IC；前/后两段一致性。
"""
from __future__ import annotations

import json
import sys
import time
from math import erf, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vic_lib import find_root  # noqa: E402

ROOT = find_root(HERE)
CACHE = HERE / "vic_cache.npz"
OUT = HERE / "vic_inc_results.json"
NULL_OUT = HERE / "vic_null_results.json"

MAIN = ["4h_native_BTC", "4h_rs1h_ETH", "4h_rs1h_SOL", "4h_rs1h_XRP", "4h_rs1h_DOGE"]
CROSS = ["4h_rs1h_BTC"]
DAILY = ["1d_joint_BTC"]
HS = (6, 24, 72)
FKEYS = ["atr_pct", "vol_10", "vol_20", "bb_width"]
WARM = 200          # 最长 HAR 分量 = 180 根窗 + 6 根 lag；+余量
N_SPLITS = 6
FIRST_FRAC = 0.40
EPS = 1e-12

BASE_META = ["PERSIST_R2", "PERSIST_ATR", "EWMA94", "EWMA97", "STD20", "STD60", "STD120"]
BASE_HAR = ["HAR", "HAR36", "HAR_LAG6", "HAR_E94", "HAR_E97", "HAR_E94E97", "HAR_D"]
CANDIDATES = ["FX", "FX_LAG", "FX_LAG_D", "HAR_FX", "HAR36_FX", "HAR_FX_LAG",
              "HAR_FXM1", "HAR_FXB", "HAR180_FX", "HARFXB180"]
MODELS = BASE_HAR + BASE_META + CANDIDATES


# ------------------------------------------------------------------ 统计工具
def hac_tstat(d: np.ndarray, lag: int) -> tuple[float, float, int]:
    """Newey-West(Bartlett) HAC 均值 t 检验（d = 损失差）。返回 (t, 双侧 p, n)。"""
    x = d[np.isfinite(d)]
    n = x.size
    if n < 10:
        return float("nan"), float("nan"), n
    mu = float(x.mean())
    e = x - mu
    s0 = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        s0 += 2.0 * w * float(e[k:] @ e[:-k]) / n
    if s0 <= 0:
        s0 = float(e @ e) / n
    se = sqrt(s0 / n)
    if se <= 0:
        return float("nan"), float("nan"), n
    t = mu / se
    p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t) / sqrt(2.0))))
    return float(t), float(p), n


def bh_fdr(p: np.ndarray, alpha: float = 0.05) -> dict:
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return {"m": 0, "k_reject": 0, "p_cut": None, "min_p": None, "alpha": alpha}
    ps = np.sort(p[ok])
    cut = alpha * np.arange(1, m + 1) / m
    passed = ps <= cut
    k = int(np.max(np.nonzero(passed)[0]) + 1) if passed.any() else 0
    return {"m": m, "k_reject": k, "p_cut": float(ps[k - 1]) if k else None,
            "min_p": float(ps[0]), "alpha": alpha,
            "p_bonferroni_cut": float(alpha / m)}


def rank_ic(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 20:
        return float("nan")
    ra = np.argsort(np.argsort(x[m])).astype(float)
    rb = np.argsort(np.argsort(y[m])).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = sqrt(float(ra @ ra) * float(rb @ rb))
    return float(ra @ rb / den) if den > 0 else float("nan")


# ------------------------------------------------------------------ 特征工具
def roll_mean_nan(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate(([0.0], np.nancumsum(np.nan_to_num(x, nan=0.0))))
    n = np.concatenate(([0], np.cumsum(np.isfinite(x).astype(np.int64))))
    out = np.full(x.size, np.nan)
    if x.size >= w:
        s, m = c[w:] - c[:-w], n[w:] - n[:-w]
        out[w - 1:] = np.where(m == w, s / w, np.nan)
    return out


def ewma_var(r2: np.ndarray, lam: float) -> np.ndarray:
    """EWMA 方差：v_t = λ·v_{t-1} + (1-λ)·r²_t（含当期，无前视）。"""
    x = np.nan_to_num(r2, nan=0.0)
    out = np.full(x.size, np.nan)
    v = float("nan")
    for i in range(x.size):
        v = x[i] if not np.isfinite(v) else lam * v + (1.0 - lam) * x[i]
        out[i] = v
    return out


def shift_fill(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(x.size, np.nan)
    if k == 0:
        return x.copy()
    if k < x.size:
        out[k:] = x[:-k]
    return out


def roll_mean_prev(x: np.ndarray, w: int, end_off: int) -> np.ndarray:
    """**在上一个 bar 上**取窗：`mean(x[t-end_off-w+1 : t-end_off])`。

    `end_off=1` ⇒ 窗 = [t-w, t-1]（上一根收盘即可算，不含 t）；
    `end_off=0` ⇒ 窗 = [t-w+1, t]（含当期，无前视，但与 t+1 起算的目标窗相邻）。
    """
    m = roll_mean_nan(x, w)
    return m if end_off <= 0 else shift_fill(m, end_off)


def roll_mean_lag(x: np.ndarray, w: int, lag: int) -> np.ndarray:
    """窗右端 = `t-lag` 的 `w` 根均值 = mean(x[t-lag-w+1 : t-lag])。

    lag=0 时退化为 `roll_mean_nan(x, w)`（窗 [t-w+1, t]）。
    """
    return roll_mean_prev(x, w, lag)


# ------------------------------------------------------------------ 模型矩阵
def make_X(name: str, ctx: dict) -> tuple[np.ndarray, list[str]]:
    rvbar, fx = ctx["rvbar"], ctx["fx"]
    cols: list[np.ndarray] = []
    names: list[str] = []

    def add(v, nm):
        cols.append(np.asarray(v, dtype=float))
        names.append(nm)

    lgv = lambda v: np.log(np.maximum(v, 1e-8))  # noqa: E731
    lg = lambda v: np.log(v + EPS)               # noqa: E731

    if name.startswith("HAR"):
        sfx = "_lag6" if name in ("HAR_LAG6", "HARFXB180_LAG6") else ""
        add(lg(rvbar["d" + sfx]), f"log_rv6{sfx}")
        add(lg(rvbar["w" + sfx]), f"log_rv42{sfx}")
        wkey, wnm = (("m36", "log_rv36") if name in ("HAR36", "HAR36_FX")
                     else (("m180" + sfx, f"log_rv180{sfx}")))
        add(lg(rvbar[wkey]), wnm)
        if name == "HAR_E94":
            add(lg(ctx["e94"]), "log_ewma94")
        if name == "HAR_E97":
            add(lg(ctx["e97"]), "log_ewma97")
        if name == "HAR_E94E97":
            add(lg(ctx["e94"]), "log_ewma94")
            add(lg(ctx["e97"]), "log_ewma97")
        if name == "HAR_D":
            for j, nm in enumerate(("log_rvd1", "log_rvd7", "log_rvd30")):
                add(lg(ctx["dcomp"][:, j]), nm)
        if name in ("HAR_FX", "HAR36_FX"):
            for k in FKEYS:
                add(lgv(fx[k]), f"log_{k}")
        if name == "HAR_FX_LAG":
            for k in FKEYS:
                add(lgv(fx[k]), f"log_{k}")
            for k in FKEYS:
                add(lgv(ctx["fxm1"][k]), f"log_{k}_m1")
                add(lgv(ctx["fxm2"][k]), f"log_{k}_m2")
            for k in FKEYS:
                add(ctx["fxd1"][k], f"d_{k}_m1")
                add(ctx["fxd2"][k], f"d_{k}_m2")
        if name == "HAR_FXM1":
            # 只用 **滞后 1 根** 的因子（去掉当期）⇒ 检验"当期那根是否就是全部增量"
            for k in FKEYS:
                add(lgv(ctx["fxm1"][k]), f"log_{k}_m1")
        if name in ("HAR_FXB", "HAR180_FX", "HARFXB180", "HARFXB180_LAG6"):
            ws = (6, 180) if name == "HAR180_FX" else (6, 36, 180)
            for w in ws:
                for k in FKEYS:
                    add(lgv(ctx["hb"][w][k]), f"log_{k}_b{w}")
    elif name.startswith("FX"):
        for k in FKEYS:
            add(lgv(fx[k]), f"log_{k}")
        if name in ("FX_LAG", "FX_LAG_D"):
            for k in FKEYS:
                add(lgv(ctx["fxm1"][k]), f"log_{k}_m1")
                add(lgv(ctx["fxm2"][k]), f"log_{k}_m2")
        if name == "FX_LAG_D":
            for k in FKEYS:
                add(ctx["fxd1"][k], f"d_{k}_m1")
                add(ctx["fxd2"][k], f"d_{k}_m2")
    else:
        raise ValueError(f"未知模型 {name}")
    return np.column_stack(cols), names


def ols_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack([np.ones(X.shape[0]), X]), y, rcond=None)[0]


def ols_pred(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(X.shape[0]), X]) @ beta


# ------------------------------------------------------------------ 单数据集
def run_dataset(ds: str, z, hs=HS, n_splits=N_SPLITS) -> dict:
    close = z[f"close__{ds}"].astype(float)
    n = close.size
    r2 = z[f"r__{ds}"].astype(float) ** 2
    raw = {w: z[f"rvbar{w}__{ds}"].astype(float) for w in (1, 6, 36, 180)}
    # HAR 分量（标准 Corsi 三尺度，全部**只用 t 及以前**，且预测子窗与 h 根目标窗不重叠）：
    #   "d"/"w"/"m180"：窗右端 = t-1（上一根收盘即可算）——与目标窗 [t+1, t+h] 天然不重叠
    #   "d_lag6"…     ：更保守的窗右端 = t-6（滞后整整一日）——用于鲁棒性对照
    rvbar = {
        "d": roll_mean_prev(r2, 6, 1), "w": roll_mean_prev(r2, 42, 1),
        "m180": roll_mean_prev(r2, 180, 1), "m36": roll_mean_prev(r2, 36, 1),
        "d_lag6": roll_mean_lag(r2, 6, 6), "w_lag6": roll_mean_lag(r2, 42, 6),
        "m180_lag6": roll_mean_lag(r2, 180, 6),
        "raw1": raw[1],
    }
    F = z[f"F__{ds}"].astype(float)
    cols = [str(c) for c in z[f"cols__{ds}"]]
    fx = {k: F[:, cols.index(k)] for k in FKEYS}
    ctx0 = {
        "rvbar": rvbar, "fx": fx,
        "fxm1": {k: shift_fill(fx[k], 1) for k in FKEYS},
        "fxm2": {k: shift_fill(fx[k], 2) for k in FKEYS},
        "e94": ewma_var(r2, 0.94),
        "e97": ewma_var(r2, 0.97),
        "hb": {w: {k: roll_mean_nan(fx[k], w) for k in FKEYS} for w in (6, 36, 180)},
    }
    ctx0["fxd1"] = {k: fx[k] - ctx0["fxm1"][k] for k in FKEYS}
    ctx0["fxd2"] = {k: ctx0["fxm1"][k] - ctx0["fxm2"][k] for k in FKEYS}
    rvd = z[f"rvd__{ds}"].astype(float)
    ctx0["dcomp"] = np.column_stack([
        rvd,
        np.array([np.nanmean(rvd[max(0, i - 7):i]) if i >= 7
                  and np.isfinite(rvd[max(0, i - 7):i]).all() else np.nan
                  for i in range(n)]),
        np.array([np.nanmean(rvd[max(0, i - 30):i]) if i >= 30
                  and np.isfinite(rvd[max(0, i - 30):i]).all() else np.nan
                  for i in range(n)]),
    ])

    out: dict = {"dataset": ds, "bars": int(n), "cells": []}
    Xs = {m: make_X(m, ctx0) for m in (BASE_HAR + CANDIDATES)}
    for h in hs:
        y = z[f"rv{h}__{ds}"].astype(float)
        ylog = np.log(y + EPS)
        # d0/w0/m0 只有 lag6 版本需要再退 6 根（HAR_NL 用不着）——统一用最严的可用性
        valid = np.isfinite(ylog) & np.isfinite(rvbar["m180"]) & np.isfinite(ctx0["e97"])
        for k in FKEYS:
            valid &= np.isfinite(fx[k]) & np.isfinite(ctx0["fxm2"][k])
        for X, _nm in Xs.values():
            valid &= np.isfinite(X).all(axis=1)
        idx = np.nonzero(valid)[0]
        idx = idx[idx >= WARM]
        cell: dict = {"h": h, "n_valid": int(idx.size)}
        if idx.size < 500:
            cell["error"] = "样本不足"
            out["cells"].append(cell)
            continue
        n_idx = idx.size
        first = int(n_idx * FIRST_FRAC)
        seg = (n_idx - first) // n_splits
        if seg < 60:
            cell["error"] = "折内样本不足"
            out["cells"].append(cell)
            continue
        folds = [(first + i * seg, first + (i + 1) * seg) for i in range(n_splits)]
        folds[-1] = (folds[-1][0], n_idx)

        pred = {m: np.full(n, np.nan) for m in MODELS}
        fold_id = np.full(n, -1, dtype=int)
        for fi, (a, b) in enumerate(folds):
            tr = idx[:a]
            te = idx[a:b]
            cut_ts = idx[a - 1] - (h + WARM)
            tr_ok = tr[tr <= cut_ts]
            if tr_ok.size < 200:
                tr_ok = tr[: max(200, int(tr.size * 0.8))]
            fold_id[te] = fi
            for m in MODELS:
                if m in Xs:
                    X = Xs[m][0]
                    fin = np.isfinite(X[tr_ok]).all(axis=1) & np.isfinite(ylog[tr_ok])
                    if fin.sum() < 100:
                        continue
                    beta = ols_fit(X[tr_ok][fin], ylog[tr_ok][fin])
                    res = ylog[tr_ok][fin] - ols_pred(beta, X[tr_ok][fin])
                    # lognormal 均值修正：E[RV] = exp(μ+σ²/2)（σ² 封顶防爆）
                    corr = float(np.exp(min(float(np.var(res)) / 2.0, 3.0)))
                    pred[m][te] = ols_pred(beta, X[te]) + np.log(corr)
                else:
                    v = {"PERSIST_R2": r2, "PERSIST_ATR": fx["atr_pct"],
                         "EWMA94": ewma_var(r2, 0.94), "EWMA97": ctx0["e97"],
                         "STD20": roll_mean_nan(r2, 20), "STD60": roll_mean_nan(r2, 60),
                         "STD120": roll_mean_nan(r2, 120)}[m]
                    lv = np.log(np.maximum(v, 1e-12))
                    both = np.isfinite(ylog[tr_ok]) & np.isfinite(lv[tr_ok])
                    if both.sum() < 100:
                        continue
                    beta = ols_fit(lv[tr_ok][both][:, None], ylog[tr_ok][both])
                    pred[m][te] = beta[0] + beta[1] * lv[te]

        te_all = idx[fold_id[idx] >= 0]
        ylv = ylog[te_all]
        yv = y[te_all]
        sst = float(np.sum((ylv - ylv.mean()) ** 2))
        cell.update({"n_oos": int(te_all.size), "n_folds": len(folds),
                     "oos_start_idx": int(te_all[0]), "oos_end_idx": int(te_all[-1]),
                     "models": {}})
        for m in MODELS:
            p = pred[m][te_all]
            ok = np.isfinite(p)
            if ok.sum() < 100:
                continue
            e_log = ylv[ok] - p[ok]
            sse = float(e_log @ e_log)
            pv = np.exp(p[ok]) - EPS
            e_lvl = yv[ok] - pv
            cell["models"][m] = {
                "n": int(ok.sum()), "r2_log": float(1 - sse / sst),
                "rmse_log": float(sqrt(sse / ok.sum())),
                "mae_log": float(np.mean(np.abs(e_log))),
                "bias_log": float(np.mean(e_log)),
                "rmse_lvl": float(sqrt(float(np.mean(e_lvl ** 2)))),
                "mae_lvl": float(np.mean(np.abs(e_lvl))),
                "mean_pred_lvl": float(pv.mean()), "mean_actual_lvl": float(yv[ok].mean()),
                "rank_ic": rank_ic(p[ok], ylv[ok]),
                "sse_log": sse,
            }
        # 折级最佳基线
        fold_rows = []
        base_all = BASE_HAR + BASE_META
        for fi in range(len(folds)):
            sel = te_all[fold_id[te_all] == fi]
            if sel.size < 30:
                continue
            yl = ylog[sel]
            sc = {}
            for m in base_all:
                p = pred[m][sel]
                ok = np.isfinite(p) & np.isfinite(yl)
                if ok.sum() >= 30:
                    sc[m] = float(np.mean((yl[ok] - p[ok]) ** 2))
            if not sc:
                continue
            best = min(sc, key=lambda k: sc[k])
            fold_rows.append({"fold": fi, "n": int(sel.size), "best_baseline": best,
                              "mse": {k: round(v, 6) for k, v in sc.items()},
                              "n_candidates_compared": len(sc)})
        cell["folds"] = fold_rows
        cell["baseline_fold_wins"] = {
            m: sum(1 for r in fold_rows if r["best_baseline"] == m) for m in base_all}
        gm = {m: cell["models"][m]["sse_log"] / cell["models"][m]["n"]
              for m in base_all if m in cell["models"]}
        best_base = min(gm, key=lambda k: gm[k])
        cell["best_baseline_global"] = best_base
        b = pred[best_base][te_all]
        e_b = (ylv - b) ** 2
        # 折内最佳基线拼接序列
        pin = np.full(te_all.size, np.nan)
        for r in fold_rows:
            sel = te_all[fold_id[te_all] == r["fold"]]
            pos = np.searchsorted(te_all, sel)
            pin[pos] = pred[r["best_baseline"]][sel]
        e_pin = (ylv - pin) ** 2
        for m in CANDIDATES:
            if m not in cell["models"]:
                continue
            em = (ylv - pred[m][te_all]) ** 2
            ok = np.isfinite(em) & np.isfinite(e_b)
            t1, p1, ne = hac_tstat(e_b[ok] - em[ok], max(h - 1, 1))
            dr2 = float(1 - em[ok].sum() / e_b[ok].sum())
            ok2 = np.isfinite(em) & np.isfinite(e_pin)
            t2, p2, _ = hac_tstat(e_pin[ok2] - em[ok2], max(h - 1, 1))
            dr2p = float(1 - em[ok2].sum() / e_pin[ok2].sum())
            half = int(ok.sum()) // 2
            d1 = float(1 - em[ok][:half].sum() / e_b[ok][:half].sum())
            d2 = float(1 - em[ok][half:].sum() / e_b[ok][half:].sum())
            cell["models"][m].update({
                "vs_best_baseline": best_base,
                "dR2_vs_best_log": dr2, "t_hac": t1, "p_hac": p1, "n_eff": ne,
                "dR2_vs_pinned_log": dr2p, "t_hac_pinned": t2, "p_hac_pinned": p2,
                "seg_first_dR2": d1, "seg_second_dR2": d2,
                "seg_same_sign": bool(np.isfinite(d1) and np.isfinite(d2)
                                      and np.sign(d1) == np.sign(d2)),
            })
        out["cells"].append(cell)
    return out


# ------------------------------------------------------------------ 随机对照
def run_null(ds: str, z, h: int, n_rep: int = 200, seed: int = 20261012) -> dict:
    """圆移随机对照：因子与目标**各自**圆移（保自相关、断关系），重算 ΔR²。

    口径与主分析一致（同一 walk-forward 最后一折之后的 OOS 段），但对齐：
    先把因子矩阵整体圆移 Δ_f、目标圆移 Δ_y（互不相同），再跑**同一**流程。
    """
    close = z[f"close__{ds}"].astype(float)
    n = close.size
    r2 = z[f"r__{ds}"].astype(float) ** 2
    hd = roll_mean_lag(r2, 6, 6)
    hw = roll_mean_lag(r2, 42, 6)
    hm = roll_mean_lag(r2, 180, 6)
    F = z[f"F__{ds}"].astype(float)
    cols = [str(c) for c in z[f"cols__{ds}"]]
    y = z[f"rv{h}__{ds}"].astype(float)
    ylog = np.log(y + EPS)
    rng = np.random.default_rng(seed)
    out = {"dataset": ds, "h": h, "n_rep": n_rep, "dr2_fx_vs_har": [],
           "dr2_harfx_vs_har": [],
           "note": "圆移保自相关；Δ_f 与 Δ_y 均 ≥ 500 根且互不相同"}
    Xh_all = np.column_stack([np.log(hd + EPS), np.log(hw + EPS), np.log(hm + EPS)])
    for _ in range(n_rep):
        d_f = int(rng.integers(500, n - 500))
        d_y = int(rng.integers(500, n - 500))
        while abs(d_f - d_y) < 500:
            d_y = int(rng.integers(500, n - 500))
        fr = np.roll(F, d_f, axis=0)
        yr = np.roll(ylog, d_y, axis=0)
        Xf_all = np.column_stack([np.log(np.maximum(fr[:, cols.index(k)], 1e-8))
                                  for k in FKEYS])
        fin = np.isfinite(yr) & np.isfinite(Xh_all).all(axis=1) & np.isfinite(Xf_all).all(axis=1)
        fin[: WARM + max(d_f, d_y)] = False
        idx = np.nonzero(fin)[0]
        if idx.size < 900:
            continue
        first = int(idx.size * FIRST_FRAC)
        seg = (idx.size - first) // 2
        tr, te = idx[:first], idx[first: first + seg]
        cut = idx[first - 1] - (h + WARM)
        tr = tr[tr <= cut]
        if tr.size < 300:
            continue
        b_h = ols_fit(Xh_all[tr], yr[tr])
        b_f = ols_fit(Xf_all[tr], yr[tr])
        b_hf = ols_fit(np.column_stack([Xh_all[tr], Xf_all[tr]]), yr[tr])
        yte = yr[te]
        e_h = (yte - ols_pred(b_h, Xh_all[te])) ** 2
        e_f = (yte - ols_pred(b_f, Xf_all[te])) ** 2
        e_hf = (yte - ols_pred(b_hf, np.column_stack([Xh_all[te], Xf_all[te]]))) ** 2
        out["dr2_fx_vs_har"].append(float(1 - e_f.sum() / e_h.sum()))
        out["dr2_harfx_vs_har"].append(float(1 - e_hf.sum() / e_h.sum()))
    for k in ("dr2_fx_vs_har", "dr2_harfx_vs_har"):
        a = np.asarray(out[k], dtype=float)
        out[k + "_summary"] = {
            "n": int(a.size), "mean": float(a.mean()) if a.size else None,
            "p50": float(np.percentile(a, 50)) if a.size else None,
            "p95": float(np.percentile(a, 95)) if a.size else None,
            "p99": float(np.percentile(a, 99)) if a.size else None,
            "max": float(a.max()) if a.size else None,
            "frac_gt_0": float((a > 0).mean()) if a.size else None,
        }
    return out


def main() -> None:
    t0 = time.time()
    LOG = HERE / "vic_inc_log.txt"
    lines: list[str] = []

    def say(s: str) -> None:
        print(s, flush=True)
        lines.append(s)
        try:
            LOG.write_text("\n".join(lines), encoding="utf-8")
        except OSError:
            pass

    z = np.load(CACHE, allow_pickle=True)
    results: dict = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "cache": CACHE.name, "models": MODELS,
                     "candidates": CANDIDATES, "baselines": BASE_HAR + BASE_META,
                     "target": "RV(h)=sum_{i=1..h} r^2_{t+i}, r=100*dln(close)",
                     "primary_space": "log RV", "datasets": {}}
    for ds in MAIN + CROSS:
        if f"close__{ds}" not in z:
            continue
        say(f"\n[inc] {ds}")
        results["datasets"][ds] = run_dataset(ds, z)
        for c in results["datasets"][ds]["cells"]:
            if "error" in c:
                say(f"   h={c['h']}: {c['error']}")
                continue
            bb = c["best_baseline_global"]
            say(f"   h={c['h']:2d} n_oos={c['n_oos']:5d} n_folds={c['n_folds']} "
                f"最佳基线={bb}（折内胜出次数 {c['baseline_fold_wins']}）")
            say(f"   {'模型':13s} {'R2log':>8s} {'ΔR2':>8s} {'t_HAC':>7s} {'p':>8s} "
                f"{'rankIC':>7s} {'rmse_log':>8s} {'bias':>8s} {'分段同号':>7s}")
            order = BASE_HAR + BASE_META + CANDIDATES
            for m in order:
                if m not in c["models"]:
                    continue
                d = c["models"][m]
                dr2 = d.get("dR2_vs_best_log", float("nan"))
                th = d.get("t_hac", float("nan"))
                ph = d.get("p_hac", float("nan"))
                say(f"   {m:13s} {d['r2_log']:+8.4f} {dr2:+8.4f} {th:+7.2f} "
                    f"{ph:8.4f} {d['rank_ic']:+7.4f} {d['rmse_log']:8.4f} "
                    f"{d['bias_log']:+8.4f} {str(d.get('seg_same_sign', '-')):>7s}")
    results["wall_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str),
                   encoding="utf-8")
    say(f"\n[inc] → {OUT.name} in {results['wall_sec']}s")

    t1 = time.time()
    nulls = []
    for h in (6, 24, 72):
        say(f"[null] 4h_native_BTC h={h} ...")
        nulls.append(run_null("4h_native_BTC", z, h))
        s = nulls[-1]["dr2_harfx_vs_har_summary"]
        s2 = nulls[-1]["dr2_fx_vs_har_summary"]
        say(f"   圆移 HAR+FX vs HAR：p50={s['p50']:+.4f} p95={s['p95']:+.4f} "
            f"max={s['max']:+.4f} >0占比={s['frac_gt_0']:.2f}")
        say(f"   圆移 FX     vs HAR：p50={s2['p50']:+.4f} p95={s2['p95']:+.4f} "
            f"max={s2['max']:+.4f} >0占比={s2['frac_gt_0']:.2f}")
    NULL_OUT.write_text(json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "results": nulls,
                                    "wall_sec": round(time.time() - t1, 1)},
                                   ensure_ascii=False, indent=1, default=str),
                        encoding="utf-8")
    say(f"[null] → {NULL_OUT.name}")


if __name__ == "__main__":
    main()
