"""校准：HAC 的"有效独立样本"（方差膨胀比）在真实/噪声单元上的分布。

ratio = se_hac / se_iid = t_naive / t_hac；n_eff = n / ratio²。
用途：小样本下 HAC t 是否可信（n=163 / h=24 的假阳性单元 ratio≈18~23 ⇒ n_eff<1）。
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from backtest import kline_store                                    # noqa: E402
from factors.analysis import (_newey_west_std, _rank_std, _spearman,  # noqa: E402
                              forward_returns)
from factors.engine import compute_factor_matrix                    # noqa: E402
from pool_scan_2_metrics import build_targets                       # noqa: E402

H = 24
uri = "file:" + str(ROOT / "data" / "klines.db").replace("\\", "/") + "?mode=ro"
kline_store._local.conn = sqlite3.connect(uri, uri=True)
df = kline_store.load_df("binance", "BTC/USDT", "4h")
mat = compute_factor_matrix(df)
cols = list(mat.columns)
close = df["close"]
labels = {"ret24": np.asarray(forward_returns(close, H)),
          "vol24": build_targets(close.to_numpy(dtype=float))[("vol", H)]}


def stats(f, y, lags):
    ic = float(_spearman(f, y))
    a = _rank_std(f) * _rank_std(y)
    a = a[np.isfinite(a)]
    if a.size < 3:
        return ic, 0.0, 0.0
    iid = float(np.std(a, ddof=1) / np.sqrt(a.size))
    hac = float(_newey_west_std(a, max_lags=lags))
    t_iid = ic / (iid + 1e-12)
    t_hac = ic / (hac / np.sqrt(a.size) + 1e-12)
    return ic, t_hac, (hac / iid if iid > 0 else 0.0), t_iid


for lname, y_all in labels.items():
    print(f"\n===== label={lname} h={H} =====")
    print(f"{'n':>7s} {'lags':>5s} | 真实单元：median ratio, median n_eff, "
          f"max|t_hac|处 ratio/n_eff | 噪声(20 位移)：max|t_hac| ratio n_eff")
    for n in (163, 300, 1000, 4000, 20042):
        sl = slice(len(df) - n, len(df))
        yv = y_all[sl]
        lags = max(20, H)
        ratios, neffs = [], []
        best = (0.0, 0.0, 0.0)
        for c in cols:
            f = mat[c].iloc[sl].to_numpy(dtype=float)
            ic, t, ratio, _ = stats(f, yv, lags)
            ratios.append(ratio)
            neffs.append(n / (ratio ** 2) if ratio > 0 else float("inf"))
            if abs(t) > abs(best[0]):
                best = (t, ratio, n / (ratio ** 2) if ratio > 0 else float("inf"))
        shifts = sorted({int(round(k * n / 24)) for k in range(3, 23)})
        nb = (0.0, 0.0, 0.0)
        for s in shifts:
            yrot = np.roll(yv, s)
            for c in cols:
                f = mat[c].iloc[sl].to_numpy(dtype=float)
                ic, t, ratio, _ = stats(f, yrot, lags)
                if abs(t) > abs(nb[0]):
                    nb = (t, ratio, n / (ratio ** 2) if ratio > 0 else float("inf"))
        print(f"{n:7d} {lags:5d} | real med_ratio={np.median(ratios):6.2f} "
              f"med_n_eff={np.median(neffs):8.1f} | max|t|={best[0]:+7.2f} "
              f"ratio={best[1]:6.2f} n_eff={best[2]:8.1f} || noise max|t|={nb[0]:+7.2f} "
              f"ratio={nb[1]:6.2f} n_eff={nb[2]:8.1f}")
