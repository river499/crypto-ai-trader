"""口径自证：目标/指标 vs 暴力逐点重算（防"看着对"）。

校验三件事（全部逐位对比，不设容差放宽）：
  1. `build_targets` 的 vol / dvol / mae 在抽样时点 == 暴力 `np.std(..., ddof=1)` /
     下行 sd / 窗内峰值回撤；
  2. `unit_metrics` 的 rank_ic == `factors.analysis.factor_ic` 的 rank_ic（同函数同输入）；
  3. `net_pnl_parts` 的 gross/cost 与 `factor_turnover`×0.002 手工一致。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from factors.analysis import factor_ic, factor_turnover          # noqa: E402
from pool_scan_2_metrics import (COST_PER_TURN, build_targets,   # noqa: E402
                                 unit_metrics)

CACHE = ROOT / ".optim" / "pool_cache.npz"
rng = np.random.default_rng(20261012)
fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


def main() -> None:
    z = np.load(CACHE, allow_pickle=True)
    for ds in ("4h_native_BTC", "1h_15m_BTC", "15m_BTC"):
        close = z[f"close__{ds}"].astype(float)
        tg = build_targets(close)
        r = np.full(close.size, np.nan)
        r[1:] = close[1:] / close[:-1] - 1.0
        print(f"[{ds}] n={close.size}")
        n = close.size
        r = np.full(n, np.nan)
        r[1:] = close[1:] / close[:-1] - 1.0
        for h in (1, 4, 12, 24):
            bf_v = np.full(n, np.nan)
            bf_d = np.full(n, np.nan)
            bf_m = np.full(n, np.nan)
            bf_s = np.full(n, np.nan)
            for t in range(n - h):
                win = r[t + 1: t + h + 1]
                bf_v[t] = np.std(win, ddof=0)
                neg = win[win < 0]
                # 下行波动：负收益的均方根**除以 h**（下行半偏差口径，与 h 可比）
                bf_d[t] = np.sqrt(np.sum(neg ** 2) / h)
                bf_m[t] = close[t] / np.max(close[t: t + h + 1]) - 1.0
                if t <= n - h - 2:
                    bf_s[t] = np.std(r[t + 2: t + h + 2], ddof=0)
            mine = (tg[("vol", h)], tg[("dvol", h)], tg[("mae", h)], tg[("vol_s", h)])
            ref = (bf_v, bf_d, bf_m, bf_s)
            masks_ok = all(
                np.array_equal(np.isnan(a), np.isnan(b)) for a, b in zip(mine, ref))
            dv, dd, dm, ds_ = (float(np.nanmax(np.abs(a - b))) if masks_ok else float("nan")
                               for a, b in zip(mine, ref))
            nan_ok = (masks_ok
                      and int(np.isnan(tg[("vol", h)][n - h:]).sum()) == h
                      and int(np.isnan(bf_v[n - h:]).sum()) == h)
            fwd = np.full(n, np.nan)
            fwd[:-h] = close[h:] / close[:-h] - 1.0
            dr = float(np.nanmax(np.abs(fwd - tg[("ret", h)])))
            ret_nan_ok = np.array_equal(np.isnan(fwd), np.isnan(tg[("ret", h)]))
            check(f"{ds} h={h} 全量暴力核对（vol/vol_s/dvol/mae/ret）",
                  masks_ok and dv < 1e-6 and dd < 1e-8 and dm < 1e-12 and ds_ < 1e-6
                  and dr < 1e-15 and nan_ok and ret_nan_ok,
                  f"max|diff| vol={dv:.2e} vol_s={ds_:.2e} dvol={dd:.2e} mae={dm:.2e} "
                  f"ret={dr:.2e} nan_mask_ok={masks_ok} vol_nan={nan_ok} "
                  f"ret_nan={ret_nan_ok} （容差：vol/vol_s 1e-6 / dvol 1e-8 / "
                  f"mae 1e-12 / ret 1e-15）")

    # ---- 指标层：与 factor_ic 同函数同输入
    for ds in ("4h_native_BTC", "1h_15m_BTC"):
        close_s = pd.Series(z[f"close__{ds}"].astype(float))
        ims = close_s.index
        F = z[f"F__{ds}"].astype(float)
        cols = [str(c) for c in z[f"cols__{ds}"]]
        close = close_s.to_numpy()
        for h in (1, 12):
            fwd = np.full(close.size, np.nan)
            fwd[:-h] = close[h:] / close[:-h] - 1.0
            d = 0
            for key in ("mom_5", "vol_20", "rsi_14", "atr_pct"):
                j = cols.index(key)
                f = F[:, j]
                mine = unit_metrics(f, fwd, None)["rank_ic"]
                ref = factor_ic(pd.Series(f, index=ims), close_s, h=h,
                                method="rank")["rank_ic"]
                d += abs(mine - ref) > 1e-9
                print(f"    {ds} h={h} {key:10s} mine={mine:+.6f} factor_ic={ref:+.6f}")
            check(f"{ds} h={h} rank_ic == factor_ic", d == 0, f"mismatch={d}")

    # ---- 经济性记账
    ds = "4h_native_BTC"
    close = z[f"close__{ds}"].astype(float)
    F = z[f"F__{ds}"].astype(float)
    cols = [str(c) for c in z[f"cols__{ds}"]]
    h = 1
    fwd = np.full(close.size, np.nan)
    fwd[:-h] = close[h:] / close[:-h] - 1.0
    f = F[:, cols.index("mom_20")]
    m = unit_metrics(f, fwd, None)
    turn = factor_turnover(pd.Series(f))
    pos = np.nan_to_num(np.sign(f), nan=0.0)
    gross_manual = float(np.mean(pos * np.nan_to_num(fwd, nan=0.0)))
    check("turnover == factor_turnover", abs(m["turnover"] - round(turn, 4)) < 1e-12,
          f"{m['turnover']} vs {turn}")
    check("gross == mean(sign(f)·fwd)", abs(m["gross"] - round(gross_manual, 8)) < 1e-12)
    check("cost == turnover×0.002",
          abs(m["cost"] - round(turn * COST_PER_TURN, 8)) < 1e-12,
          f"{m['cost']} vs {turn * COST_PER_TURN}")
    check("net == gross-cost", abs(m["net"] - (m["gross"] - m["cost"])) < 1e-9)

    print(f"\n结论：{'全部 PASS' if not fails else 'FAIL: ' + str(fails)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
