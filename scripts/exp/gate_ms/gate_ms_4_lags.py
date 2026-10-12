"""HAC 滞后选择敏感性：点 rank IC 的 HAC t 值随 lags 的变化（确认口径不是挑出来的）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from factors.analysis import _newey_west_std, _numpy_rank, _spearman   # noqa: E402
from pool_scan_2_metrics import build_targets                          # noqa: E402

z = np.load(ROOT / ".optim" / "pool_cache.npz", allow_pickle=True)
DS = "4h_native_BTC"
close = z[f"close__{DS}"].astype(float)
F = z[f"F__{DS}"].astype(float)
cols = [str(c) for c in z[f"cols__{DS}"]]
targets = build_targets(close)


def rank_std(a):
    r = _numpy_rank(a)
    fin = np.isfinite(r)
    out = np.full(r.size, np.nan)
    if fin.sum() < 2:
        return out
    out[fin] = (r[fin] - r[fin].mean()) / (r[fin].std() + 1e-12)
    return out


for key, tgt, h in (("atr_pct", "vol", 24), ("mom_20", "ret", 4), ("rsi_14", "ret", 12)):
    f = F[:, cols.index(key)].astype(float)
    y = targets[(tgt, h)]
    ic = float(_spearman(f, y))
    a = rank_std(f) * rank_std(y)
    a = a[np.isfinite(a)]
    line = []
    for L in (6, 12, 20, 24, 48, 96, 200):
        se = float(_newey_west_std(a, max_lags=L))
        line.append(f"L={L}:{ic / (se / np.sqrt(a.size) + 1e-12):+.2f}")
    print(f"[{key}->{tgt} h={h}] IC={ic:+.4f} n={a.size}  " + "  ".join(line))
