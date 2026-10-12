"""检查既有测试夹具在新判据下的证据（判断改动的爆炸半径）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import factors.analysis as fa                                       # noqa: E402
from factors.analysis import factor_quality_gate                    # noqa: E402


def fixture(neg: bool = False, n: int = 400, roll: int = 5,
            vol: float = 0.0002, seed: int = 11):
    """与 tests/test_gate_publish_single_source.py::_fixture 逐位一致。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))), index=idx)
    fwd = close.shift(-1) / close - 1.0
    s = (fwd.rolling(roll).mean() + rng.normal(0, vol, n)).fillna(0.0)
    return (-s if neg else s), close


for neg in (False, True):
    s, close = fixture(neg=neg)
    fa.MULTISCALE_IC_GATE = True
    g = factor_quality_gate(s, close, h=1)
    fa.MULTISCALE_IC_GATE = False
    go = factor_quality_gate(s, close, h=1)
    fa.MULTISCALE_IC_GATE = True
    print(f"neg={neg}: ON valid={g['valid']} reason={g['reason']!r} "
          f"t={g.get('t_hac')} cons={g.get('scale_consistency')} "
          f"seg={g.get('segment_agreement')} usable={g.get('multiscale_usable')} "
          f"rank_ic={g['rank_ic']} icir={g['icir']} turn={g['turnover']}")
    print(f"        OFF valid={go['valid']} reason={go['reason']!r} keys={len(go)}")

# 其他会用到门的既有测试夹具
from backtest.data_loader import generate_demo                      # noqa: E402
from factors.engine import compute_factor_matrix                    # noqa: E402

df = generate_demo(n=2000, seed=5)
mat = compute_factor_matrix(df)
fa.MULTISCALE_IC_GATE = True
n_on = sum(factor_quality_gate(mat[c], df["close"], h=1)["valid"] for c in mat.columns)
fa.MULTISCALE_IC_GATE = False
n_off = sum(factor_quality_gate(mat[c], df["close"], h=1)["valid"] for c in mat.columns)
fa.MULTISCALE_IC_GATE = True
print(f"\ngenerate_demo(n=2000): 旧门通过 {n_off}/{len(mat.columns)}，"
      f"新门通过 {n_on}/{len(mat.columns)}")
for c in mat.columns:
    fa.MULTISCALE_IC_GATE = True
    g = factor_quality_gate(mat[c], df["close"], h=1)
    fa.MULTISCALE_IC_GATE = False
    go = factor_quality_gate(mat[c], df["close"], h=1)
    fa.MULTISCALE_IC_GATE = True
    if g["valid"] != go["valid"]:
        print(f"  {c:16s} 旧={go['valid']} 新={g['valid']} | 新reason={g['reason'][:80]}")
