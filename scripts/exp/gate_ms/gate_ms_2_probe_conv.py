"""诊断：报告里的 icir=-0.311 / 逐窗数字到底对应哪种 (window, step) 口径。

同一单元 `.optim/pool_scan_results.json` 里 atr_pct→vol h=24 @4h_native_BTC 的
落盘数字 vs 用不同 step 约定重算：
  * 非重叠 step=window（factor_ic 的 icir 口径，window=30）
  * 半重叠 step=30（pool_scan_2_metrics 的 IC_WINDOW=60/IC_STEP=30 口径）
  * step=1（全重叠）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from factors.analysis import (_newey_west_std, _rolling_ic, _spearman,  # noqa: E402
                              factor_ic)

z = np.load(ROOT / ".optim" / "pool_cache.npz", allow_pickle=True)
DS, KEY, TGT, H = "4h_native_BTC", "atr_pct", "vol", 24
close = z[f"close__{DS}"].astype(float)
F = z[f"F__{DS}"].astype(float)
cols = [str(c) for c in z[f"cols__{DS}"]]
f = pd.Series(F[:, cols.index(KEY)])
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))
from pool_scan_2_metrics import build_targets  # noqa: E402
y = build_targets(close)[(TGT, H)]
close_s = pd.Series(close, index=f.index)
n = f.size

print(f"[cache] {DS} {KEY}->{TGT} h={H} n={n}  pointIC={_spearman(f.to_numpy(), y):+.4f}")

rows = json.loads((ROOT / ".optim" / "pool_scan_results.json").read_text(encoding="utf-8"))["rows"]
hit = [r for r in rows if r["dataset"] == DS and r["factor"] == KEY
       and r["target"] == TGT and r["h"] == H]
for r in hit:
    print("[json ] " + json.dumps({k: r[k] for k in
          ("n", "n_win", "rank_ic", "icir", "ic_mean", "ic_std", "ic_std_nw",
           "ic_win_rate", "t_hac", "t_naive", "turnover")}, ensure_ascii=False))

r = factor_ic(f, close_s, h=H, method="rank", fwd=pd.Series(y))
print(f"[gate ] factor_ic(window=30,step=30) icir={r['icir']:+.4f} "
      f"ic_mean={r['ic_mean']:+.4f} n_ic={r['n']}")

for w, step in ((30, 30), (30, 15), (30, 1), (60, 30), (60, 60), (120, 120),
                (240, 240), (500, 500), (2000, 2000)):
    ics = _rolling_ic(f, close_s, h=H, method="rank", window=w, step=step,
                      fwd=pd.Series(y)).dropna().to_numpy()
    nw20 = float(_newey_west_std(ics, max_lags=20)) if ics.size > 2 else 0.0
    nwdef = float(_newey_west_std(ics)) if ics.size > 2 else 0.0
    print(f"[win  ] w={w:5d} step={step:5d} n_win={ics.size:6d} mean={ics.mean():+.4f} "
          f"icir(lags20)={ics.mean() / (nw20 + 1e-12):+.4f} "
          f"icir(lags默认)={ics.mean() / (nwdef + 1e-12):+.4f}")
