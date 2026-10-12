"""留出集残留假阳性定位：BTC-1h / h=24 / vol24 上"新门放行但旧门拒绝"的单元。

打印每个放行单元的完整证据（IC / icir / t_hac / 一致性 / 分段 / 逐尺度），
用于判断"抬 t 阈值"能否在不损失真实单元的前提下关掉它们。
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
from factors.analysis import factor_ic, factor_scale_ic             # noqa: E402
from factors.engine import compute_factor_matrix                    # noqa: E402
from pool_scan_2_metrics import build_targets                       # noqa: E402

H = 24
OUT = ROOT / ".optim" / "_gate_ms_holdout_fp.json"
uri = "file:" + str(ROOT / "data" / "klines.db").replace("\\", "/") + "?mode=ro"
kline_store._local.conn = sqlite3.connect(uri, uri=True)
df = kline_store.load_df("binance", "BTC/USDT", "1h")
mat_all = compute_factor_matrix(df)
cols = list(mat_all.columns)[:24]
y_all = build_targets(df["close"].to_numpy(dtype=float))[("vol", H)]
OUT.write_text("{}", encoding="utf-8")
found: list[dict] = []
for n in (16000, 80104):
    sl = slice(len(df) - n, len(df))
    close = df["close"].iloc[sl]
    mat = mat_all[cols].iloc[sl]
    yv = y_all[sl]
    shifts = sorted({int(round(k * n / 20)) for k in range(3, 19)})
    for s in shifts:
        yrot = pd.Series(np.roll(yv, s), index=close.index)
        for c in cols:
            f = mat[c]
            fa.MULTISCALE_IC_GATE = False
            g_old = fa.factor_quality_gate(f, close, h=H, fwd=yrot)
            fa.MULTISCALE_IC_GATE = True
            g_new = fa.factor_quality_gate(f, close, h=H, fwd=yrot)
            if g_new["valid"] and not g_old["valid"]:
                icr = factor_ic(f, close, h=H, fwd=yrot)
                ms = factor_scale_ic(f, close, h=H, fwd=yrot)
                rec = {"n": n, "shift": s, "factor": c, "rank_ic": icr["rank_ic"],
                       "icir": icr["icir"], "t_hac": ms["t_hac"], "cons": ms["scale_consistency"],
                       "seg": ms["segment_agreement"], "longest": ms["longest_ic"],
                       "usable": ms["usable"], "old_reason": g_old["reason"],
                       "scales": {k: v["ic"] for k, v in ms["ic_scales"].items()}}
                found.append(rec)
                print(json.dumps(rec, ensure_ascii=False), flush=True)
fa.MULTISCALE_IC_GATE = True
OUT.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n新门独有放行（假阳性）：{len(found)} 个；"
      f"t 分布：{sorted(round(r['t_hac'], 2) for r in found)}")
