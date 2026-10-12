"""最终判据（含 MULTISCALE_MIN_LEVEL_IC）在**留出集问题格**上的复核。

问题格（BTC-1h，旧门 0 通过、新门 t6 版本有通过）：h=24/vol24/n=80104（3 个）、
h=1/vol1/n=80104（1 个）。打印"新门独有放行"单元的完整证据 + 新旧通过数。
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from backtest import kline_store                                    # noqa: E402
import factors.analysis as fa                                       # noqa: E402
from factors.analysis import factor_ic, factor_scale_ic, forward_returns  # noqa: E402
from factors.engine import compute_factor_matrix                    # noqa: E402
from pool_scan_2_metrics import build_targets                       # noqa: E402

OUT = ROOT / ".optim" / "_gate_ms_final_check.json"
uri = "file:" + str(ROOT / "data" / "klines.db").replace("\\", "/") + "?mode=ro"
kline_store._local.conn = sqlite3.connect(uri, uri=True)
df = kline_store.load_df("binance", "BTC/USDT", "1h")
mat_all = compute_factor_matrix(df)
cols = list(mat_all.columns)[:24]
res: dict = {}
for h in (24, 1):
    labels = {f"ret{h}": np.asarray(forward_returns(df["close"], h)),
              f"vol{h}": build_targets(df["close"].to_numpy(dtype=float))[("vol", h)]}
    for lname, y_all in labels.items():
        for n in (16000, 80104):
            sl = slice(len(df) - n, len(df))
            close = df["close"].iloc[sl]
            mat = mat_all[cols].iloc[sl]
            yv = y_all[sl]
            shifts = sorted({int(round(k * n / 20)) for k in range(3, 19)})
            row = {"units": len(cols) * len(shifts), "old": 0, "new": 0, "new_only": []}
            for s in shifts:
                yrot = pd.Series(np.roll(yv, s), index=close.index)
                for c in cols:
                    fa.MULTISCALE_IC_GATE = False
                    go = fa.factor_quality_gate(mat[c], close, h=h, fwd=yrot)["valid"]
                    fa.MULTISCALE_IC_GATE = True
                    gn = fa.factor_quality_gate(mat[c], close, h=h, fwd=yrot)["valid"]
                    row["old"] += int(go)
                    row["new"] += int(gn)
                    if gn and not go:
                        icr = factor_ic(mat[c], close, h=h, fwd=yrot)
                        ms = factor_scale_ic(mat[c], close, h=h, fwd=yrot)
                        row["new_only"].append(
                            {"shift": s, "factor": c, "rank_ic": icr["rank_ic"],
                             "icir": icr["icir"], "t": ms["t_hac"], "cons": ms["scale_consistency"],
                             "seg": ms["segment_agreement"], "scales":
                             {k: v["ic"] for k, v in ms["ic_scales"].items()}})
            res[f"h{h}_{lname}_{n}"] = row
            print(f"[h={h} {lname} n={n}] units={row['units']} old={row['old']} "
                  f"new={row['new']} new_only={len(row['new_only'])} "
                  f"{json.dumps(row['new_only'], ensure_ascii=False)[:400]}", flush=True)
            OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
fa.MULTISCALE_IC_GATE = True
print(f"→ {OUT}")
