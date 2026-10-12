"""关键复核：fwd_vol 的高 IC 是否来自"窗内包含了当期那根收益"（t→t+1）。

定义对比：
  * vol  （当前实现）= std(r_{t+1..t+h})  —— 窗**含** t→t+1（真实收益，无前视，
    但"当期那根"的收益与因子共享 close[t]，会带来机制性的易预测性）；
  * vol_s（严格未来）= std(r_{t+2..t+h+1}) —— 窗**不含** t→t+1，只用 t+1 之后的信息。
两者 IC 一比即可判定"波动率可预测"里有多少是接近恒等式。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from factors.analysis import _spearman  # noqa: E402

CACHE = ROOT / ".optim" / "pool_cache.npz"


def roll_std_strict(close: np.ndarray, h: int) -> np.ndarray:
    """std(r_{t+2..t+h+1})（ddof=0）：窗完整落在 t+1 之后，时点 t 起共 h 根。"""
    n = close.size
    r = np.full(n, np.nan)
    r[1:] = close[1:] / close[:-1] - 1.0
    rn = np.nan_to_num(r, nan=0.0)
    c1 = np.concatenate(([0.0], np.cumsum(rn)))
    c2 = np.concatenate(([0.0], np.cumsum(rn * rn)))
    out = np.full(n, np.nan)
    nv = n - h - 1
    if nv > 0:
        # 窗 = r_{t+2..t+h+1} = c1[t+h+2]-c1[t+2]，t = 0..n-h-2（共 n-h-1 个）
        s = c1[h + 2: n + 1] - c1[2: n - h + 1]
        s2 = c2[h + 2: n + 1] - c2[2: n - h + 1]
        m = min(s.size, nv)
        var = np.maximum(s2[:m] / h - (s[:m] / h) ** 2, 0.0)
        out[:m] = np.sqrt(var)
    return out


def roll_ac1(x: np.ndarray) -> float:
    a = x[np.isfinite(x)]
    return float(np.corrcoef(a[:-1], a[1:])[0, 1])


def main() -> None:
    z = np.load(CACHE, allow_pickle=True)
    for ds in ("4h_native_BTC", "1d_native_BTC", "15m_BTC"):
        close = z[f"close__{ds}"].astype(float)
        F = z[f"F__{ds}"].astype(float)
        cols = [str(c) for c in z[f"cols__{ds}"]]
        from pool_scan_2_metrics import build_targets
        tg = build_targets(close)
        r = np.full(close.size, np.nan)
        r[1:] = close[1:] / close[:-1] - 1.0
        print(f"\n[{ds}] n={close.size}  lag1 自相关(r)={roll_ac1(r):+.4f}")
        for h in (1, 4, 24):
            vs = roll_std_strict(close, h)
            v = tg[("vol", h)]
            print(f"  h={h}: 两个口径重叠 {int((np.isfinite(v) & np.isfinite(vs)).sum())} 点")
            for key in ("atr_pct", "vol_20", "bb_width", "vol_10", "risk_regime"):
                j = cols.index(key)
                f = F[:, j]
                a = float(_spearman(f, v))
                b = float(_spearman(f, vs))
                print(f"    {key:12s} ic(vol 含当期)={a:+.4f}   ic(vol_s 严格未来)={b:+.4f}"
                      f"   比值={b / a if a else float('nan'):+.2f}")
            # 基准：当期收益 r_t 本身对 vol 的 IC（"用已实现收益预测已实现波动"）
            rr_prev = np.roll(r, 1)
            rr_prev[0] = np.nan
            print(f"    {'|r_t|(当期)':12s} ic(vol)={float(_spearman(np.abs(r), v)):+.4f}"
                  f"   ic(vol_s)={float(_spearman(np.abs(r), vs)):+.4f}")


if __name__ == "__main__":
    main()
