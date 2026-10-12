"""核验：为什么多数单元 icir 的符号与全样本 rank_ic 相反（口径差异，不是 bug）。

对一个单元同时打印：
  * 全样本点 rank_ic（一次性 spearman）；
  * 滚动窗 rank IC 序列（window=60, step=30）的均值 / 中位 / 后 1/3 均值 / 前 1/3 均值；
  * 分段点 IC。
若"滚动均值 ≈ 0 或反号、而全样本点为强正"，说明信息集中在早期/分散在长尺度上，
滚动窗（60 根）看不到——这正是 ICIR 与点 IC 符号相反的原因。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from factors.analysis import _rolling_ic, _spearman  # noqa: E402
from pool_scan_2_metrics import build_targets        # noqa: E402

z = np.load(ROOT / ".optim" / "pool_cache.npz", allow_pickle=True)
CASES = [("4h_native_BTC", "atr_pct", "vol", 24),
         ("1d_native_BTC", "mfi_14", "ret", 24),
         ("1d_native_BTC", "rsi_14", "ret", 24),
         ("4h_native_BTC", "mom_20", "ret", 4),
         ("4h_native_BTC", "rsi_14", "ret", 12)]
for ds, key, tgt, h in CASES:
    close = z[f"close__{ds}"].astype(float)
    F = z[f"F__{ds}"].astype(float)
    cols = [str(c) for c in z[f"cols__{ds}"]]
    f = F[:, cols.index(key)]
    y = build_targets(close)[(tgt, h)]
    ic = float(_spearman(f, y))
    ics = _rolling_ic(pd.Series(f), pd.Series(np.zeros(f.size)), h=1, window=60,
                      step=30, fwd=pd.Series(y))
    v = ics.dropna().to_numpy()
    n = v.size
    print(f"\n[{ds}] {key} → {tgt} h={h}")
    print(f"  全样本点 rank_ic = {ic:+.4f}")
    print(f"  滚动窗序列 n={n}：均值 {v.mean():+.4f} 中位 {np.median(v):+.4f} "
          f"std {v.std(ddof=1):.4f} 正比例 {(v > 0).mean():.3f}")
    if n >= 30:
        k = n // 3
        print(f"    前 1/3 均值 {v[:k].mean():+.4f} | 中 1/3 {v[k:2 * k].mean():+.4f} "
              f"| 后 1/3 {v[2 * k:].mean():+.4f}")
    m = f.size
    s = m * 2 // 3
    print(f"  分段点 IC：seg1(前2/3) {float(_spearman(f[:s], y[:s])):+.4f} | "
          f"seg2(后1/3) {float(_spearman(f[s:], y[s:])):+.4f}")
    # 逐年点 IC（看信息是否只在某几年）
    ts = z[f"ts__{ds}"]
    yr = pd.to_datetime(ts, unit="ns", utc=True).year.to_numpy()
    line = []
    for yy in sorted(set(yr.tolist())):
        msk = yr == yy
        line.append(f"{yy}:{float(_spearman(f[msk], y[msk])):+.3f}")
    print("  逐年点 IC：" + " ".join(line))
