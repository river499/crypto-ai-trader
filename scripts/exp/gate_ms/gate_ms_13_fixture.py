"""选夹具种子：长尺度关系夹具里 |icir|（30 根窗口径）要小到旧门拒绝。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factors.analysis import factor_ic, factor_scale_ic              # noqa: E402


def build(n, seed, block=6, noise=1.5, amp=3.0):
    rng = np.random.default_rng(seed)
    lvl = np.zeros(n)
    for i in range(1, n):
        lvl[i] = 0.997 * lvl[i - 1] + rng.normal(0, 1)
    lvl = (lvl - lvl.mean()) / lvl.std()
    eps = rng.normal(0, 1, n)
    sign = np.repeat(rng.choice([-1.0, 1.0], size=n // block + 2), block)[:n]
    f = amp * lvl + noise * eps
    y = amp * lvl - noise * sign * eps + 0.5 * rng.normal(0, 1, n)
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))), index=idx)
    return pd.Series(f, index=idx), close, pd.Series(y, index=idx)


SEEDS = (23, 3, 7, 11, 19, 31, 41, 53, 67, 79, 97, 101, 109, 127, 149, 173)
for n in (2400, 6000):
    for seed in SEEDS:
        f, close, y = build(n, seed)
        r = factor_ic(f, close, h=1, fwd=y)
        ms = factor_scale_ic(f, close, h=1, fwd=y)
        ic30 = ms["ic_scales"].get("30", {}).get("ic")
        print(f"n={n:5d} seed={seed:4d} IC={r['rank_ic']:+.4f} icir={r['icir']:+.4f} "
              f"ic30={ic30} t={ms['t_hac']:+.2f} cons={ms['scale_consistency']} "
              f"seg={ms['segment_agreement']} wins={list(ms['ic_scales'])} "
              f"n_scales={ms['n_scales']}")
