"""诊断：n=163 档上唯一那个"新门放行的圆移标签"单元——HAC t 的小样本行为。

复现 gate_ms_6_null.py 的 n=163 / ret24 单元网格，找出新门（new_nofb）放行的那一个，
打印 IC / 各滞后 HAC t / iid t / HAC÷iid 标准误比，定位是"NW 小样本伪影"还是真结构。
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from backtest import kline_store                                    # noqa: E402
import factors.analysis as fa                                       # noqa: E402
from factors.analysis import (_newey_west_std, _rank_std, _spearman,  # noqa: E402
                              forward_returns)
from factors.engine import compute_factor_matrix                    # noqa: E402

H = 24
uri = "file:" + str(ROOT / "data" / "klines.db").replace("\\", "/") + "?mode=ro"
kline_store._local.conn = sqlite3.connect(uri, uri=True)
df = kline_store.load_df("binance", "BTC/USDT", "4h")
mat = compute_factor_matrix(df)
cols = list(mat.columns)[:24]
y_all = np.asarray(forward_returns(df["close"], H))

fa.MULTISCALE_IC_GATE = True
fa.MULTISCALE_FALLBACK_ICIR = False
for n in (163, 300, 1000):
    sl = slice(len(df) - n, len(df))
    close = df["close"].iloc[sl]
    yv = y_all[sl]
    shifts = sorted({int(round(k * n / 24)) for k in range(3, 23)})
    print(f"\n===== n={n} shifts={len(shifts)} =====")
    for s in shifts:
        yrot = pd.Series(np.roll(yv, s), index=close.index)
        for c in cols:
            g = fa.factor_quality_gate(mat[c].iloc[sl], close, h=H, fwd=yrot)
            if g["valid"]:
                f = mat[c].iloc[sl].to_numpy(dtype=float)
                yy = np.asarray(yrot, dtype=float)
                ic = float(_spearman(f, yy))
                a = _rank_std(f) * _rank_std(yy)
                a = a[np.isfinite(a)]
                iid = float(np.std(a, ddof=1) / np.sqrt(a.size))
                line = []
                for L in (2, 5, 10, 12, 16, 24, 32):
                    se = float(_newey_west_std(a, max_lags=L))
                    line.append(f"L={L}:t={ic / (se / np.sqrt(a.size) + 1e-12):+.2f}"
                                f"(se/iid={se / iid:.2f})")
                print(f"  shift={s:4d} factor={c:16s} IC={ic:+.4f} t_gate={g['t_hac']:+.2f} "
                      f"lags={g['hac_lags']} icir={g['icir']:+.3f} | " + " ".join(line))
