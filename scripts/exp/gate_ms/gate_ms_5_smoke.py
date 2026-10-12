"""冒烟：新判据在真实 4h BTC 单元上的行为 + 与旧口径对照 + 小样本可用性。

用仓库函数（compute_factor_matrix / factor_quality_gate / factor_scale_ic）。
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from backtest import kline_store                                    # noqa: E402
import factors.analysis as fa                                       # noqa: E402
from factors.engine import compute_factor_matrix                    # noqa: E402
from pool_scan_2_metrics import build_targets                       # noqa: E402

DB = ROOT / "data" / "klines.db"
uri = "file:" + str(DB).replace("\\", "/") + "?mode=ro"
kline_store._local.conn = sqlite3.connect(uri, uri=True)
df = kline_store.load_df("binance", "BTC/USDT", "4h")
print(f"bars={len(df)} {df.index[0]} → {df.index[-1]}")
f = compute_factor_matrix(df, keys=["atr_pct"])["atr_pct"]
close = df["close"]
y = pd.Series(build_targets(close.to_numpy(dtype=float))[("vol", 24)], index=df.index)

ms = fa.factor_scale_ic(f, close, h=24, fwd=y)
print("\n[证据包] " + json.dumps({k: v for k, v in ms.items() if k != "ic_scales"},
                                ensure_ascii=False))
print("ic_scales: " + json.dumps(ms["ic_scales"], ensure_ascii=False))

for label, gate_on in (("ON(新)", True), ("OFF(旧)", False)):
    fa.MULTISCALE_IC_GATE = gate_on
    g = fa.factor_quality_gate(f, close, h=24, fwd=y)
    print(f"\n[{label}] valid={g['valid']} publish_ok={g['publish_ok']} "
          f"valid_signal_only={g['valid_signal_only']} icir={g['icir']:+.4f}")
    print(f"        reason = {g['reason']}")
    if gate_on:
        print(f"        t_hac={g['t_hac']:+.2f} cons={g['scale_consistency']} "
              f"seg={g['segment_agreement']} usable={g['multiscale_usable']}")
fa.MULTISCALE_IC_GATE = True

print("\n[小样本可用性] 同一单元（fwd=vol 标签）截断到不同 n")
for n in (200, 300, 600, 1200, 2500, 5000, 10000, len(f)):
    ff, cc, yy = f.iloc[-n:], close.iloc[-n:], y.iloc[-n:]
    m = fa.factor_scale_ic(ff, cc, h=24, fwd=yy)
    fa.MULTISCALE_IC_GATE = True
    g = fa.factor_quality_gate(ff, cc, h=24, fwd=yy)
    fa.MULTISCALE_IC_GATE = False
    g_old = fa.factor_quality_gate(ff, cc, h=24, fwd=yy)
    fa.MULTISCALE_IC_GATE = True
    print(f"  n={n:6d} usable={m['usable']} floor={m['horizon_floor']:4d} "
          f"wins={list(m['ic_scales'])} cons={m['scale_consistency']} "
          f"seg={m['segment_agreement']} t={m['t_hac']:+.2f} IC={m['point_ic']:+.4f} "
          f"→ 新={g['valid']}({g['reason'][:48]}) 旧={g_old['valid']}({g_old['reason'][:40]})")
