"""**留出集**假阳性对照：阈值/判据在 BTC-4h 上标定，在**别的周期/标的**上复核。

  * BTC/USDT **1h**（同一标的、不同采样频率，80,224 根）
  * ETH/USDT 1h → **4h 重采样**（不同标的，与 BTC 同套因子/门）
  * SOL/USDT 1h → 4h（第三个标的）

每个 (标的, label, n) 用**圆移 label** 造噪声单元，跑真门（旧 / 新）比较通过率。
新门判据使用最终代码（MIN_ABS_T_HAC / MULTISCALE_* / MULTISCALE_FALLBACK_ICIR）。
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from backtest import kline_store                                    # noqa: E402
import factors.analysis as fa                                       # noqa: E402
from factors.analysis import forward_returns                        # noqa: E402
from factors.engine import compute_factor_matrix                    # noqa: E402
from pool_scan_2_metrics import build_targets                       # noqa: E402

OUT = ROOT / ".optim" / "_gate_ms_holdout.json"
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
N_SHIFT = 16
MAX_FACTORS = 24


def load_ro(sym: str, tf: str) -> pd.DataFrame:
    uri = "file:" + str(ROOT / "data" / "klines.db").replace("\\", "/") + "?mode=ro"
    kline_store._local.conn = sqlite3.connect(uri, uri=True)
    return kline_store.load_df("binance", sym, tf)


def run(df: pd.DataFrame, name: str, out: dict) -> None:
    mat_all = compute_factor_matrix(df)
    cols = list(mat_all.columns)[:MAX_FACTORS]
    close_all = df["close"]
    y24 = build_targets(close_all.to_numpy(dtype=float))[("vol", 24)]
    for h, labels in ((24, {"ret24": np.asarray(forward_returns(close_all, 24)),
                            "vol24": y24}),
                      (1, {"ret1": np.asarray(forward_returns(close_all, 1)),
                           "vol1": build_targets(close_all.to_numpy(dtype=float))[("vol", 1)]})):
        for lname, y_all in labels.items():
            for n in (1000, 4000, 16000, len(df)):
                if n > len(df):
                    continue
                sl = slice(len(df) - n, len(df))
                close = close_all.iloc[sl]
                mat = mat_all[cols].iloc[sl]
                yv = y_all[sl]
                shifts = sorted({int(round(k * n / (N_SHIFT + 4))) for k in range(3, N_SHIFT + 3)})
                row = {"units": len(cols) * len(shifts), "old": 0, "new": 0}
                t0 = time.time()
                for s in shifts:
                    yrot = pd.Series(np.roll(yv, s), index=close.index)
                    for c in cols:
                        fa.MULTISCALE_IC_GATE = False
                        row["old"] += int(fa.factor_quality_gate(mat[c], close, h=h, fwd=yrot)["valid"])
                        fa.MULTISCALE_IC_GATE = True
                        row["new"] += int(fa.factor_quality_gate(mat[c], close, h=h, fwd=yrot)["valid"])
                fa.MULTISCALE_IC_GATE = True
                # 正对照（真实 label）
                pos = 0
                for c in cols:
                    pos += int(fa.factor_quality_gate(mat[c], close, h=h, fwd=pd.Series(yv, index=close.index))["valid"])
                row["positive"] = pos
                row["n_pos"] = len(cols)
                row["secs"] = round(time.time() - t0, 1)
                out.setdefault(name, {}).setdefault(f"h{h}_{lname}", {})[str(n)] = row
                print(f"[{name} h={h} {lname}] n={n:6d} units={row['units']:5d} "
                      f"null old={row['old']:4d} new={row['new']:4d} | "
                      f"positive new={pos}/{len(cols)} | {row['secs']}s", flush=True)
                OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    out: dict = {}
    run(load_ro("BTC/USDT", "1h"), "BTC_1h", out)
    eth = load_ro("ETH/USDT", "1h")
    run(eth.resample("4h", label="left", closed="left").agg(AGG).dropna(), "ETH_1h_to_4h", out)
    sol = load_ro("SOL/USDT", "1h")
    run(sol.resample("4h", label="left", closed="left").agg(AGG).dropna(), "SOL_1h_to_4h", out)
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
