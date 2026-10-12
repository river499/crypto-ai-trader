"""设计探针：多尺度 IC 的统计结构（真实单元 vs 圆移噪声），用于定窗长集合/阈值。

复用仓库函数：_spearman（点 IC）、_rolling_ic（逐尺度窗 IC）、_newey_west_std（HAC）。
数据：.optim/pool_cache.npz（4h 原生 BTC，与 pool_scan 同一份缓存）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from factors.analysis import (_newey_west_std, _numpy_rank, _rolling_ic,  # noqa: E402
                              _spearman)
from pool_scan_2_metrics import build_targets                             # noqa: E402

z = np.load(ROOT / ".optim" / "pool_cache.npz", allow_pickle=True)
DS = "4h_native_BTC"
close = z[f"close__{DS}"].astype(float)
F = z[f"F__{DS}"].astype(float)
cols = [str(c) for c in z[f"cols__{DS}"]]
targets = build_targets(close)
n = close.size
WINDOWS = (30, 60, 120, 240, 500, 1000, 2000, 4000, 6668, 10000)


def rank_std(a):
    r = _numpy_rank(a)
    fin = np.isfinite(r)
    out = np.full(r.size, np.nan)
    if fin.sum() < 2:
        return out
    out[fin] = (r[fin] - r[fin].mean()) / (r[fin].std() + 1e-12)
    return out


def hac_t(f, y, ic, lags=20):
    a = rank_std(f) * rank_std(y)
    a = a[np.isfinite(a)]
    if a.size < 3:
        return 0.0
    return float(ic / (_newey_west_std(a, max_lags=lags) / np.sqrt(a.size) + 1e-12))


def scale_ics(f, y, windows):
    out = {}
    for w in windows:
        if w * 2 > n:
            continue
        v = _rolling_ic(pd.Series(f), pd.Series(np.zeros(f.size)), h=1, window=w,
                        step=w, fwd=pd.Series(y)).dropna().to_numpy()
        out[w] = (float(v.mean()) if v.size else 0.0, int(v.size))
    return out


def segments(f, y, k=4):
    m = f.size // k
    return [float(_spearman(f[i * m:(i + 1) * m], y[i * m:(i + 1) * m])) for i in range(k)]


CASES = [("atr_pct", "vol", 24), ("vol_20", "vol", 24), ("atr_pct", "vol_s", 24),
         ("atr_pct", "vol", 4), ("mom_20", "ret", 4), ("rsi_14", "ret", 12),
         ("mfi_14", "ret", 24), ("atr_pct", "absret", 24)]
NOISE_SHIFTS = (1000, 5000, 9000, 13000, 17000)

print(f"n={n}  windows={WINDOWS}")
for key, tgt, h in CASES:
    f = F[:, cols.index(key)].astype(float)
    y = targets[(tgt, h)]
    ic = float(_spearman(f, y))
    t = hac_t(f, y, ic)
    sc = scale_ics(f, y, WINDOWS)
    seg = segments(f, y)
    agree = sum(1 for _, v in sc.items() if np.sign(v[0]) == np.sign(ic))
    print(f"\n[{key}->{tgt} h={h}]  IC={ic:+.4f} t_hac={t:+.2f} "
          f"seg={['%+.3f' % s for s in seg]} seg_agree="
          f"{sum(1 for s in seg if np.sign(s) == np.sign(ic))}/{len(seg)}")
    print("   " + "  ".join(f"w{w}:{v:+.3f}({k})" for w, (v, k) in sc.items())
          + f"   agree={agree}/{len(sc)}")

print("\n" + "=" * 78)
print("噪声对照：圆移 label（保持自相关），同一批因子")
for key, tgt, h in CASES[:4]:
    f = F[:, cols.index(key)].astype(float)
    y = targets[(tgt, h)]
    for sh in NOISE_SHIFTS:
        yn = np.roll(y, sh)
        ic = float(_spearman(f, yn))
        t = hac_t(f, yn, ic)
        sc = scale_ics(f, yn, WINDOWS)
        agree = sum(1 for _, v in sc.items() if np.sign(v[0]) == np.sign(ic))
        seg = segments(f, yn)
        sa = sum(1 for s in seg if np.sign(s) == np.sign(ic))
        print(f"[{key}->{tgt} h={h} shift={sh:6d}] IC={ic:+.4f} t={t:+.2f} "
              f"agree={agree}/{len(sc)} seg_agree={sa}/{len(seg)}")
