"""假阳性对照：**打乱的 label**（圆移，保自相关）上跑旧门 / 新门（两种兜底），比较通过率。

设计：
  * 数据：data/klines.db（只读）binance BTC/USDT 4h 原生，取**最后 n 根**（含所有 n 档）。
  * 因子：仓库 compute_factor_matrix 全量因子（真实因子的自相关结构保留）。
  * label：真实前瞻标签（ret=h 收益 / vol=h 已实现波动率），**圆移 s 位**破坏对齐
    （保 label 自身自相关）⇒ 该单元上任何"通过"都是假阳性。
  * 阈值：每档 n 下跑 N_SHIFT 个位移 × 全部因子 ⇒ 单元数 = n_factors × N_SHIFT。
  * 三条配置（都用**真门** factor_quality_gate）：
      old      : MULTISCALE_IC_GATE=False（现行生产判据）
      new_fb   : 新判据 + 多尺度不可用时退回旧 icir（保守兜底）
      new_nofb : 新判据 + 多尺度不可用时只用显著性层（修掉"短样本 icir≡0 恒拒"）
  * 正对照：真实（未移位）单元在新/旧门下的结论。

输出：.optim/_gate_ms_null.json + stdout 表。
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

OUT = ROOT / ".optim" / "_gate_ms_null.json"
H = 24
NS = [163, 300, 1000, 4000]        # OOS 常见长度 → 长样本；20042 单列
NS_BIG = [20042]
N_SHIFT = 20
MAX_FACTORS = 24


def load_ro():
    uri = "file:" + str(ROOT / "data" / "klines.db").replace("\\", "/") + "?mode=ro"
    kline_store._local.conn = sqlite3.connect(uri, uri=True)
    return kline_store.load_df("binance", "BTC/USDT", "4h")


def set_cfg(cfg: str) -> None:
    if cfg == "old":
        fa.MULTISCALE_IC_GATE = False
    else:
        fa.MULTISCALE_IC_GATE = True
        fa.MULTISCALE_FALLBACK_ICIR = (cfg == "new_fb")


def run(df: pd.DataFrame, labels: dict[str, pd.Series]) -> dict:
    close_all = df["close"]
    mat_all = compute_factor_matrix(df)
    cols = list(mat_all.columns)[:MAX_FACTORS]
    out: dict = {"configs": {}, "n_factors": len(cols),
                 "factors": cols, "h": H, "n_shift": N_SHIFT}
    for lname, y in labels.items():
        out["configs"][lname] = {}
        for n in NS + NS_BIG:
            sl = slice(len(df) - n, len(df))
            close = close_all.iloc[sl]
            mat = mat_all[cols].iloc[sl]
            yv = np.asarray(y)[sl]
            shifts = sorted({int(round(k * n / (N_SHIFT + 4))) for k in range(3, N_SHIFT + 3)})
            row = {"n": n, "n_units": len(cols) * len(shifts), "shifts": shifts}
            t0 = time.time()
            # 正对照（真实标签，未移位）
            for cfg in ("old", "new_fb", "new_nofb"):
                set_cfg(cfg)
                pos = 0
                for c in cols:
                    g = fa.factor_quality_gate(mat[c], close, h=H, fwd=pd.Series(yv, index=close.index))
                    pos += int(g["valid"])
                row.setdefault("positive_pass", {})[cfg] = pos
            # 假阳性（圆移标签）
            for cfg in ("old", "new_fb", "new_nofb"):
                set_cfg(cfg)
                hits = 0
                for s in shifts:
                    yrot = pd.Series(np.roll(yv, s), index=close.index)
                    for c in cols:
                        g = fa.factor_quality_gate(mat[c], close, h=H, fwd=yrot)
                        hits += int(g["valid"])
                row.setdefault("null_pass", {})[cfg] = hits
            row["secs"] = round(time.time() - t0, 1)
            out["configs"][lname][str(n)] = row
            print(f"[{lname}] n={n:6d} units={row['n_units']:5d} "
                  f"null: old={row['null_pass']['old']:3d} "
                  f"new_fb={row['null_pass']['new_fb']:3d} "
                  f"new_nofb={row['null_pass']['new_nofb']:3d} | "
                  f"positive: old={row['positive_pass']['old']:3d} "
                  f"new_fb={row['positive_pass']['new_fb']:3d} "
                  f"new_nofb={row['positive_pass']['new_nofb']:3d} | {row['secs']}s",
                  flush=True)
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main() -> None:
    df = load_ro()
    print(f"bars={len(df)} {df.index[0]} → {df.index[-1]}", flush=True)
    labels = {"ret24": forward_returns(df["close"], H),
              "vol24": pd.Series(build_targets(df["close"].to_numpy(dtype=float))[("vol", H)],
                                 index=df.index)}
    run(df, labels)
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
