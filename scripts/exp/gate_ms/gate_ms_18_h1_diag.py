"""h=1 网格的两个问题定位：(a) 离线规则 vs 真门 7 处不一致；(b) vol1/n=20042 新门 10 > 旧门 1。"""
from __future__ import annotations

import gzip
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from backtest import kline_store                                    # noqa: E402
import factors.analysis as fa                                       # noqa: E402
from factors.analysis import forward_returns                        # noqa: E402
from factors.engine import compute_factor_matrix                    # noqa: E402
from gate_ms_9_evidence import rule_new, rule_old                   # noqa: E402
from pool_scan_2_metrics import build_targets                       # noqa: E402

H = 1
store = json.load(gzip.open(ROOT / ".optim" / "_gate_ms_evidence_h1.json.gz", "rt",
                            encoding="utf-8"))
uri = "file:" + str(ROOT / "data" / "klines.db").replace("\\", "/") + "?mode=ro"
kline_store._local.conn = sqlite3.connect(uri, uri=True)
df = kline_store.load_df("binance", "BTC/USDT", "4h")
mat_all = compute_factor_matrix(df)
labels = {"ret1": pd.Series(np.asarray(forward_returns(df["close"], H)), index=df.index),
          "vol1": pd.Series(build_targets(df["close"].to_numpy(dtype=float))[("vol", H)],
                            index=df.index)}

# ---- (a) 真门 vs 离线规则：逐单元核对（全量，不只抽样）----
bad = []
for lname, per_n in store["labels"].items():
    for n, blk in per_n.items():
        n = int(n)
        sl = slice(len(df) - n, len(df))
        close = df["close"].iloc[sl]
        y_all = labels[lname].to_numpy()[sl]
        for e in blk["null"]:
            f = mat_all[e["factor"]].iloc[sl]
            y = pd.Series(np.roll(y_all, e["shift"]), index=close.index)
            fa.MULTISCALE_IC_GATE = False
            g_old = bool(fa.factor_quality_gate(f, close, h=H, fwd=y)["valid"])
            fa.MULTISCALE_IC_GATE = True
            fa.MULTISCALE_FALLBACK_ICIR = False
            g_new = bool(fa.factor_quality_gate(f, close, h=H, fwd=y)["valid"])
            fa.MULTISCALE_IC_GATE = False
            r_old, r_new = rule_old(e), rule_new(e, 4.0, False)
            if g_old != r_old or g_new != r_new:
                bad.append((lname, n, e["factor"], e["shift"], g_old, r_old, g_new, r_new,
                            e["t_hac"], e["usable"], e["consistency"], e["seg"], e["wins"],
                            e["rank_ic"], e["icir"]))
fa.MULTISCALE_IC_GATE = True
fa.MULTISCALE_FALLBACK_ICIR = True
print(f"(a) 全量核对：不一致 {len(bad)} 处")
for r in bad[:12]:
    print("   " + str(r))

# ---- (b) vol1/n=20042 新门放行的单元 ----
print("\n(b) vol1 n=20042 新门(t4_fb)放行 / 旧门放行 的单元：")
blk = store["labels"]["vol1"]["20042"]
newp = [e for e in blk["null"] if rule_new(e, 4.0, True)]
oldp = [e for e in blk["null"] if rule_old(e)]
print(f"   新门 {len(newp)} / 旧门 {len(oldp)}；新门独有的："
      f"{len([e for e in newp if not rule_old(e)])}")
for e in newp[:12]:
    print(f"   {e['factor']:14s} s={e['shift']:6d} IC={e['rank_ic']:+.4f} icir={e['icir']:+.4f} "
          f"t={e['t_hac']:+.2f} cons={e['consistency']} seg={e['seg']} "
          f"long={e['longest_agree']} wins={e['wins']} old={rule_old(e)}")
