"""波动率增量价值 · 第 4 步：波动率目标化回测（增量能不能变成钱）。

读 `.optim/vic_cache.npz`，写 `.optim/vic_bt_results.json` + `.optim/vic_bt_log.txt`。

**设计要点（写死，不做事后挑选）**
  头寸信号  (a) 买入持有（恒 +1）  (b) 200 根均线多空（close>MA200 ⇒ +1 否则 -1）
           **不用**已被否决的因子池方向信号。
  仓位      raw = sign · clip(目标年化波动 / 预测年化波动, 0, cap)
  决策时点  bar t 收盘算仓位，作用于 **t+1** 的收益（`shift` 一位，无前视）。
  成本      换手 × 0.002（单边）；毛/净两套都报。

**公平比较的关键（上一版踩的坑）**：`clip` 会把低波动期的仓位截到 cap，
  使不同预测的平均暴露**不同**。若直接比 Sharpe，赢家只是"平均拿了更多风险"。
  处理：
    * `fixed` 的固定仓位按 **平均 |仓位| 与 VT(EWMA97) 相等** 定标（"同平均风险"）；
    * 另报 **风险归一版**（把每个策略仓位等比放大到平均 |仓位| = 1）的 Sharpe/回撤/波动
      —— 这一列与仓位尺度完全无关，是判断"预测更好的波动是否真的改善风险收益"的正解。

  目标年化波动取 {30%, 45%, 60%}（BTC 年化 ≈54%，30% 太紧会被 cap 长期钉住）。
  cap 取 {1x, 2x}。

  指标：年化波动、Sharpe（毛/净）、最大回撤、换手、净收益、平均暴露、成本拖累；
        **波动贴合度**：组合单根已实现波动 / 目标单根波动 的比值分布（中位、IQR、
        非重叠 24 根块的比值标准差、±25% 内占比）。
  配对检验：VT(候选) - VT(基线) 的逐 bar 净收益差，Newey-West HAC（带宽 h-1）。
"""
from __future__ import annotations

import json
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vic_lib import find_root  # noqa: E402
import vic_2_inc as V  # noqa: E402

ROOT = find_root(HERE)
CACHE = HERE / "vic_cache.npz"
OUT = HERE / "vic_bt_results.json"
LOG = HERE / "vic_bt_log.txt"

DS = "4h_native_BTC"
BARS_PER_YEAR = 365.25 * 24 / 4
H = 24
COST = 0.002
TARGETS = (0.30, 0.45, 0.60)
CAPS = (1.0, 2.0)
MA_WIN = 200
FIRST_FRAC = 0.40
WARM = 200
FKEYS = V.FKEYS
FORECASTS = ("EWMA97", "HAR", "HAR_FXB", "HAR180_FX")

L: list[str] = []


def say(s: str = "") -> None:
    try:
        print(s, flush=True)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode("ascii"), flush=True)
    L.append(s)
    LOG.write_text("\n".join(L), encoding="utf-8")


def metrics(x: np.ndarray, pos: np.ndarray, cost: float,
            expand: float = 1.0) -> dict:
    """x = 每根 bar 百分比对数收益；pos = 作用在该 bar 上的仓位。

    `expand`：把仓位整体等比放大（风险归一用）。
    """
    x = np.asarray(x, dtype=float)
    p = np.asarray(pos, dtype=float) * expand
    ok = np.isfinite(x) & np.isfinite(p)
    x, p = x[ok], p[ok]
    if x.size < 100:
        return {}
    turn = np.abs(np.diff(p, prepend=0.0))
    gross = p * x
    net = gross - turn * cost * 100.0
    rg, rn = gross / 100.0, net / 100.0
    sd_g, sd_n = float(np.std(rg, ddof=1)), float(np.std(rn, ddof=1))
    eq = np.cumsum(rn)
    dd = eq - np.maximum.accumulate(eq)
    t_g, _pg, _ = V.hac_tstat(rg, H - 1)
    t_n, _pn, _ = V.hac_tstat(rn, H - 1)
    yr = x.size / BARS_PER_YEAR
    return {
        "n": int(x.size),
        "ann_vol_gross_pct": sd_g * sqrt(BARS_PER_YEAR) * 100.0,
        "ann_vol_net_pct": sd_n * sqrt(BARS_PER_YEAR) * 100.0,
        "ann_ret_gross_pct": float(np.sum(gross) / 100.0 / yr),
        "ann_ret_net_pct": float(np.sum(net) / 100.0 / yr),
        "sharpe_gross": float(np.mean(rg) / sd_g * sqrt(BARS_PER_YEAR)) if sd_g else None,
        "sharpe_net": float(np.mean(rn) / sd_n * sqrt(BARS_PER_YEAR)) if sd_n else None,
        "maxdd_net_pct": float(dd.min() * 100.0),
        "turnover_per_year": float(np.sum(turn) / yr),
        "avg_abs_pos": float(np.mean(np.abs(p))),
        "cost_drag_ann_pct": float(np.sum(turn * cost * 100.0) / yr),
        "hac_t_net": t_n,
    }


def vol_fit(rv_act: np.ndarray, pos: np.ndarray, x: np.ndarray, tgt_pct: float,
            h: int) -> dict:
    """波动贴合度（两种口径，都是"越低越贴合"）：

    ① `block_vol_std_pct`（**主口径**）：把组合净收益切成**非重叠** h 根块，
       算每块的已实现波动（%），再对全段取均值与标准差 —— 即"块间波动离散度"。
       目标是把块间波动压平；越接近 0 越好。
       对完美预知（oracle）它不是 0，因为 h 根块的已实现波动本身仍有噪声。
    ② `ratio_*`：逐 bar 的 `|仓位| × 已实现波动 / 目标单根波动` 分布。
       ⚠ 对完美预知该比值的期望**不是 1**（`p_t ∝ 1/√v_t` ⇒ 比值 ∝ 1/√v_t 的
       随机性进入了比值本身），所以它只作辅助，主看 ①。
       `ratio_std_nonoverlap` 用非重叠抽样，可作相对比较。
    """
    ok = np.isfinite(rv_act) & np.isfinite(pos) & np.isfinite(x) & (np.abs(pos) > 1e-9)
    if ok.sum() < 200:
        return {}
    rvv = np.sqrt(rv_act[ok] / h)
    ratio = np.abs(pos[ok]) * rvv / tgt_pct
    ab = np.abs(pos[ok])
    idx = np.arange(0, ratio.size, h)
    ro = ratio[idx]
    rp = pos[ok] * x[ok]                       # 组合每根收益（%）
    nb = rp.size // h
    blk = rp[: nb * h].reshape(nb, h)
    blk_vol = np.std(blk, axis=1, ddof=1) * 100.0
    return {
        "n": int(ok.sum()),
        "block_vol_mean_pct": float(np.mean(blk_vol)),
        "block_vol_std_pct": float(np.std(blk_vol, ddof=1)),
        "block_vol_cv": float(np.std(blk_vol, ddof=1) / np.mean(blk_vol)),
        "block_vol_iqr_pct": float(np.percentile(blk_vol, 75)
                                   - np.percentile(blk_vol, 25)),
        "exposure_cv": float(np.std(ab, ddof=1) / np.mean(ab)),
        "ratio_median": float(np.median(ratio)),
        "ratio_q25": float(np.percentile(ratio, 25)),
        "ratio_q75": float(np.percentile(ratio, 75)),
        "ratio_std_nonoverlap": float(np.std(ro, ddof=1)),
        "ratio_mad_pct": float(np.mean(np.abs(ratio - 1.0)) * 100.0),
        "frac_within_25pct": float(np.mean(np.abs(ratio - 1.0) <= 0.25)),
    }


def build_forecasts(z, ds: str, h: int, first_frac: float, n_splits: int = 6):
    """与 vic_2_inc 完全同一套 walk-forward 设定，产出各模型对 RV(h) 的 OOS 预测。"""
    close = z[f"close__{ds}"].astype(float)
    n = close.size
    r2 = z[f"r__{ds}"].astype(float) ** 2
    rvbar = {"d": V.roll_mean_prev(r2, 6, 1), "w": V.roll_mean_prev(r2, 42, 1),
             "m180": V.roll_mean_prev(r2, 180, 1)}
    F = z[f"F__{ds}"].astype(float)
    cols = [str(c) for c in z[f"cols__{ds}"]]
    fx = {k: F[:, cols.index(k)] for k in FKEYS}
    ctx = {
        "rvbar": rvbar, "fx": fx,
        "fxm1": {k: V.shift_fill(fx[k], 1) for k in FKEYS},
        "fxm2": {k: V.shift_fill(fx[k], 2) for k in FKEYS},
        "e94": V.ewma_var(r2, 0.94), "e97": V.ewma_var(r2, 0.97),
        "hb": {w: {k: V.roll_mean_nan(fx[k], w) for k in FKEYS} for w in (6, 36, 180)},
    }
    ctx["fxd1"] = {k: fx[k] - ctx["fxm1"][k] for k in FKEYS}
    ctx["fxd2"] = {k: ctx["fxm1"][k] - ctx["fxm2"][k] for k in FKEYS}
    rvd = z[f"rvd__{ds}"].astype(float)
    ctx["dcomp"] = np.column_stack([rvd, rvd, rvd])
    y = z[f"rv{h}__{ds}"].astype(float)
    ylog = np.log(y + V.EPS)
    models = ["HAR", "HAR_FXB", "HAR180_FX"]
    Xs = {m: V.make_X(m, ctx) for m in models}
    valid = np.isfinite(ylog) & np.isfinite(rvbar["m180"]) & np.isfinite(ctx["e97"])
    for k in FKEYS:
        valid &= np.isfinite(fx[k]) & np.isfinite(ctx["fxm2"][k])
    for X, _nm in Xs.values():
        valid &= np.isfinite(X).all(axis=1)
    idx = np.nonzero(valid)[0]
    idx = idx[idx >= WARM]
    n_idx = idx.size
    first = int(n_idx * first_frac)
    seg = (n_idx - first) // n_splits
    folds = [(first + i * seg, first + (i + 1) * seg) for i in range(n_splits)]
    folds[-1] = (folds[-1][0], n_idx)
    pred = {m: np.full(n, np.nan) for m in models + ["EWMA97"]}
    fold_id = np.full(n, -1, dtype=int)
    for fi, (a, b) in enumerate(folds):
        tr, te = idx[:a], idx[a:b]
        cut = idx[a - 1] - (h + WARM)
        tr_ok = tr[tr <= cut]
        if tr_ok.size < 200:
            tr_ok = tr[: max(200, int(tr.size * 0.8))]
        fold_id[te] = fi
        for m in models:
            X = Xs[m][0]
            fin = np.isfinite(X[tr_ok]).all(axis=1) & np.isfinite(ylog[tr_ok])
            beta = V.ols_fit(X[tr_ok][fin], ylog[tr_ok][fin])
            res = ylog[tr_ok][fin] - V.ols_pred(beta, X[tr_ok][fin])
            corr = float(np.exp(min(float(np.var(res)) / 2.0, 3.0)))
            pred[m][te] = np.exp(V.ols_pred(beta, X[te]) + np.log(corr))
        lv = np.log(np.maximum(ctx["e97"], 1e-12))
        both = np.isfinite(ylog[tr_ok]) & np.isfinite(lv[tr_ok])
        beta = V.ols_fit(lv[tr_ok][both][:, None], ylog[tr_ok][both])
        pred["EWMA97"][te] = np.exp(beta[0] + beta[1] * lv[te])
    return pred, idx[fold_id[idx] >= 0], fold_id


def main() -> None:
    t0 = time.time()
    z = np.load(CACHE, allow_pickle=True)
    close = z[f"close__{DS}"].astype(float)
    r = z[f"r__{DS}"].astype(float)
    n = close.size
    ts = pd.to_datetime(z[f"ts__{DS}"], unit="ms", utc=True)
    ma = pd.Series(close).rolling(MA_WIN).mean().to_numpy()
    sign_trend = np.where(close > ma, 1.0, -1.0)
    sign_trend[~np.isfinite(ma)] = np.nan
    pred, oos, _fid = build_forecasts(z, DS, H, FIRST_FRAC)
    rv_act = z[f"rv{H}__{DS}"].astype(float)

    def lag(p: np.ndarray) -> np.ndarray:
        """bar t 收盘决策 → 作用于 t+1 的收益。"""
        out = np.full(n, np.nan)
        out[1:] = p[:-1]
        return out

    say("=" * 104)
    say(f"§4 波动率目标化回测 · {DS} · 预测视界 h={H} 根（=4 天）· 成本 {COST} 单边")
    say(f"    样本 {ts[0]} → {ts[-1]}（{n} 根 4h，{n / BARS_PER_YEAR:.2f} 年）")
    say(f"    OOS 段 {ts[oos[0]]} → {ts[oos[-1]]}（{oos.size} 根，"
        f"{oos.size / BARS_PER_YEAR:.2f} 年）")
    say(f"    BTC OOS 段已实现年化波动（单根 rv×√{BARS_PER_YEAR:.1f}）= "
        f"{np.nanstd(r[oos], ddof=1) * sqrt(BARS_PER_YEAR) * 100:.1f}%"
        f"（固定仓位下）")
    say("")

    say("  预测质量（OOS 段，log RV 空间）：")
    say(f"  {'模型':11s} {'RMSE_log':>9s} {'MAE_log':>8s} {'bias_log':>9s} "
        f"{'corr(pred,act)':>14s} {'rankIC':>7s}")
    ylog_act = np.log(rv_act + V.EPS)
    pq = {}
    for m in FORECASTS:
        p = pred[m][oos]
        ok = np.isfinite(p) & np.isfinite(ylog_act[oos])
        e = ylog_act[oos][ok] - np.log(p[ok] + V.EPS)
        pq[m] = {"rmse_log": float(np.sqrt(np.mean(e ** 2))),
                 "mae_log": float(np.mean(np.abs(e))),
                 "bias_log": float(np.mean(e)),
                 "corr": float(np.corrcoef(p[ok], rv_act[oos][ok])[0, 1]),
                 "rank_ic": V.rank_ic(p[ok], ylog_act[oos][ok])}
        say(f"  {m:11s} {pq[m]['rmse_log']:9.4f} {pq[m]['mae_log']:8.4f} "
            f"{pq[m]['bias_log']:+9.4f} {pq[m]['corr']:14.4f} {pq[m]['rank_ic']:+7.4f}")
    say("")

    say("")
    say("  机制诊断（为什么波动目标化在本样本里未必改善 Sharpe）：")
    for label, mask in (("全样本", np.ones(n, bool)),
                        ("OOS 段", np.isin(np.arange(n), oos))):
        rr = r[mask]
        vv = rv_act[mask]
        ok = np.isfinite(rr) & np.isfinite(vv)
        # 只在 OOS 段用已实现波动；全样本段用 24 根滚动已实现波动代替
        if label == "全样本":
            rs = pd.Series(r * r).rolling(H).sum().to_numpy()
            vv = np.sqrt(rs / H)
            ok = np.isfinite(rr) & np.isfinite(vv)
        q = np.quantile(vv[ok], [0.25, 0.5, 0.75])
        bins = [(-np.inf, q[0]), (q[0], q[1]), (q[1], q[2]), (q[2], np.inf)]
        say(f"    [{label}] 按预测前波动分 4 档的平均**后续**收益"
            f"（单根 %，n={int(ok.sum())}）")
        for lo, hi in bins:
            m2 = ok & (vv >= lo) & (vv < hi)
            if m2.sum() < 50:
                continue
            say(f"      波动 ∈ [{lo:.3f},{hi:.3f}) n={int(m2.sum()):5d} "
                f"平均收益={np.mean(rr[m2]):+.5f}%  "
                f"年化={np.mean(rr[m2]) / 100.0 * BARS_PER_YEAR * 100:+.2f}%")
        c = float(np.corrcoef(vv[ok], rr[ok])[0, 1])
        say(f"      corr(波动, 当期收益) = {c:+.4f}"
            f"  ⇒ {'高波动伴随高收益（波动目标化会削减收益）' if c > 0 else '高波动伴随低收益'}")
    say("")

    results: dict = {
        "config": {"dataset": DS, "h": H, "cost": COST, "targets": TARGETS,
                   "caps": CAPS, "ma_w": MA_WIN, "bars_per_year": BARS_PER_YEAR,
                   "oos_start": str(ts[oos[0]]), "oos_end": str(ts[oos[-1]]),
                   "n_oos": int(oos.size), "forecasts": list(FORECASTS)},
        "pred_quality": pq, "grid": []}

    r_oos = r[oos]
    for tg in TARGETS:
        for cap in CAPS:
            tgt_pct = tg / sqrt(BARS_PER_YEAR) * 100.0
            say("=" * 104)
            say(f"  目标年化波动 {tg * 100:.0f}%（单根 {tgt_pct:.4f}%）· cap {cap:.0f}x")
            say("=" * 104)
            for sig_name, sig in (("buyhold", np.ones(n)), ("trend200", sign_trend)):
                say(f"\n  --- 信号 {sig_name} ---")
                raw = {}
                for m in FORECASTS:
                    pv = np.full(n, np.nan)
                    pv[oos] = np.clip(tgt_pct / np.sqrt(pred[m][oos]), 0, cap)
                    raw[f"VT({m})"] = pv
                pv = np.full(n, np.nan)
                pv[oos] = np.clip(tgt_pct / np.sqrt(rv_act[oos]), 0, cap)
                raw["VT(oracle)"] = pv
                # 固定仓位：定标到与 VT(EWMA97) 相同的平均 |仓位|（同平均风险）
                pos_ew = lag(sig * raw["VT(EWMA97)"])
                av_ew = float(np.nanmean(np.abs(pos_ew[oos])))
                raw["fixed(同风险)"] = np.full(n, av_ew)

                say(f"  {'策略':15s} {'年化波动':>8s} {'毛年化':>8s} {'净年化':>8s} "
                    f"{'Sharpe毛':>9s} {'Sharpe净':>9s} {'最大回撤':>9s} "
                    f"{'换手/年':>8s} {'平均|仓|':>8s} {'成本拖累':>8s}")
                rows, fit, pos_store = {}, {}, {}
                for name, rw in raw.items():
                    pos = lag(sig * rw)
                    pos_store[name] = pos
                    m = metrics(r_oos, pos[oos], COST)
                    if not m:
                        continue
                    rows[name] = m
                    fit[name] = vol_fit(rv_act[oos], pos[oos], r_oos, tgt_pct, H)
                    say(f"  {name:15s} {m['ann_vol_net_pct']:8.2f} "
                        f"{m['ann_ret_gross_pct']:8.2f} {m['ann_ret_net_pct']:8.2f} "
                        f"{m['sharpe_gross']:9.3f} {m['sharpe_net']:9.3f} "
                        f"{m['maxdd_net_pct']:9.2f} {m['turnover_per_year']:8.1f} "
                        f"{m['avg_abs_pos']:8.4f} {m['cost_drag_ann_pct']:8.2f}")

                say(f"\n  {'（风险归一：平均|仓位|→1）':26s} {'年化波动':>8s} "
                    f"{'Sharpe毛':>9s} {'Sharpe净':>9s} {'最大回撤':>9s} {'净年化':>8s}")
                norm = {}
                for name, m in rows.items():
                    if m["avg_abs_pos"] <= 0:
                        continue
                    m2 = metrics(r_oos, pos_store[name][oos], COST,
                                 expand=1.0 / m["avg_abs_pos"])
                    norm[name] = m2
                    say(f"  {name:26s} {m2['ann_vol_net_pct']:8.2f} "
                        f"{m2['sharpe_gross']:9.3f} {m2['sharpe_net']:9.3f} "
                        f"{m2['maxdd_net_pct']:9.2f} {m2['ann_ret_net_pct']:8.2f}")

                say(f"\n  {'波动贴合度':15s} {'|仓|CV':>7s} {'块间波动std':>11s} "
                    f"{'块间波动IQR':>11s} {'块间CV':>8s} {'比值中位':>9s} "
                    f"{'非重叠std':>10s} {'±25%内':>8s}")
                for name in rows:
                    f = fit.get(name)
                    if not f:
                        continue
                    say(f"  {name:15s} {f['exposure_cv']:7.3f} "
                        f"{f['block_vol_std_pct']:11.3f} "
                        f"{f['block_vol_iqr_pct']:11.3f} {f['block_vol_cv']:8.3f} "
                        f"{f['ratio_median']:9.3f} "
                        f"{f['ratio_std_nonoverlap']:10.3f} "
                        f"{f['frac_within_25pct'] * 100:7.1f}%")
                say("  （**块间波动 std 是主口径**：把组合净收益按 24 根非重叠块切分、"
                    "算每块已实现波动，再取块间标准差 —— 越小=波动越平；"
                    "fixed 的仓位恒定，其块间波动完全来自波动本身不可预测的部分。"
                    "`比值中位` 对完美预知也不为 1，仅作辅助。）")

                pairs = {}
                for base in ("fixed(同风险)", "VT(EWMA97)"):
                    p1 = pos_store["VT(HAR_FXB)"][oos]
                    p0 = pos_store[base][oos]
                    ok = np.isfinite(p1) & np.isfinite(p0) & np.isfinite(r_oos)
                    a, b = p1[ok], p0[ok]
                    x = r_oos[ok]
                    d = (a * x - np.abs(np.diff(a, prepend=0.0)) * COST * 100.0) \
                        - (b * x - np.abs(np.diff(b, prepend=0.0)) * COST * 100.0)
                    tt, pp, _ = V.hac_tstat(d, H - 1)
                    k = f"VT(HAR_FXB)-{base}"
                    pairs[k] = {"ann_diff_pct": float(np.mean(d) / 100.0 * BARS_PER_YEAR),
                                "hac_t": tt, "p": pp, "n": int(ok.sum())}
                    say(f"  配对（净收益）VT(HAR_FXB) - {base}：年化差 "
                        f"{pairs[k]['ann_diff_pct']:+.3f}pp  HAC t={tt:+.2f} p={pp:.4f}")
                # 波动贴合度的配对比较：|ratio-1| 的差
                for base in ("fixed(同风险)", "VT(EWMA97)"):
                    f1 = vol_fit(rv_act[oos], pos_store["VT(HAR_FXB)"][oos], r_oos,
                                 tgt_pct, H)
                    f0 = vol_fit(rv_act[oos], pos_store[base][oos], r_oos, tgt_pct, H)
                    say(f"  贴合度 VT(HAR_FXB) vs {base}：块间波动 std "
                        f"{f1['block_vol_std_pct']:.3f}% vs "
                        f"{f0['block_vol_std_pct']:.3f}%")
                results["grid"].append({
                    "target_ann_vol": tg, "cap": cap, "signal": sig_name,
                    "perf": rows, "perf_risk_normalized": norm,
                    "vol_target_fit": fit, "paired_net_vs_baseline": pairs})
    results["wall_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str),
                   encoding="utf-8")
    say(f"\n[bt] → {OUT.name} in {results['wall_sec']}s")


if __name__ == "__main__":
    main()
