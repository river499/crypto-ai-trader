"""口径敏感性：同一 (因子, 目标) 的 IC 结论随**时间尺度**翻转（仓库闸门口径的隐含约束）。

对同一个单元，报告 4 个尺度上的 IC：
  * 全样本点 IC（一次性 spearman，9.2 年尺度）；
  * 逐年点 IC；
  * 60 根滚动窗 IC 均值（仓库 factor_ic 的 icir 分子用的就是这个口径）；
  * 半窗/四分之一窗点 IC。
用途：说明"点 IC 强、滚动 IC 反号"不是 bug，而是**尺度选择**；仓库的
`factor_publish_verdict` 用 icir（⇒ 60 根窗），因此它对这类长尺度关系一律拒绝。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from factors.analysis import factor_ic, _spearman  # noqa: E402
from pool_scan_2_metrics import build_targets      # noqa: E402

z = np.load(ROOT / ".optim" / "pool_cache.npz", allow_pickle=True)
REPORT = ROOT / ".optim" / "_pool_timescale.txt"
lines: list[str] = []


def emit(s: str) -> None:
    print(s)
    lines.append(s)


CASES = [("4h_native_BTC", "atr_pct", "vol", 24), ("4h_native_BTC", "vol_20", "vol", 24),
         ("1d_native_BTC", "atr_pct", "vol", 24), ("1d_native_BTC", "rsi_14", "ret", 24),
         ("1d_native_BTC", "mfi_14", "ret", 24), ("4h_native_BTC", "mom_20", "ret", 4)]
for ds, key, tgt, h in CASES:
    close = z[f"close__{ds}"].astype(float)
    F = z[f"F__{ds}"].astype(float)
    cols = [str(c) for c in z[f"cols__{ds}"]]
    f = pd.Series(F[:, cols.index(key)])
    y = build_targets(close)[(tgt, h)]
    close_s = pd.Series(close, index=f.index)
    full = float(_spearman(f.to_numpy(), y))
    # 仓库口径：factor_ic（内部滚动窗 30，icir 用其 mean/NW-std）
    r = factor_ic(f, close_s, h=h, method="rank", fwd=pd.Series(y))
    n = f.size
    emit(f"\n[{ds}] {key} → {tgt} h={h}   n={n}")
    emit(f"  仓库 factor_ic 口径：rank_ic={r['rank_ic']:+.4f} icir={r['icir']:+.3f} "
         f"ic_mean(滚30)={r['ic_mean']:+.4f} ic_win_rate={r['ic_win_rate']:.3f} "
         f"n_ic={r['n']}")
    emit(f"  全样本点 IC = {full:+.4f}")
    for frac, label in ((2, "1/2 段"), (4, "1/4 段")):
        seg = n // frac
        vals = [float(_spearman(f.to_numpy()[i * seg:(i + 1) * seg],
                                y[i * seg:(i + 1) * seg]))
                for i in range(frac)]
        emit(f"  {label}点 IC：" + " ".join(f"{v:+.3f}" for v in vals))
    if ds in ("1d_native_BTC",):
        # 滚动窗敏感性：窗长 30 / 60 / 120 / 240（根），非重叠（step=window）
        for w in (30, 60, 120, 240):
            if w * 2 > n:
                continue
            vals = [float(_spearman(f.to_numpy()[i:i + w], y[i:i + w]))
                    for i in range(0, n - w + 1, w)]
            v = np.array(vals)
            emit(f"  非重叠滚窗 w={w:3d}：n_win={v.size:3d} 均值 {v.mean():+.4f} "
                 f"中位 {np.median(v):+.4f} 正比例 {(v > 0).mean():.3f}")
    else:
        for w in (60, 120, 500, 2000):
            if w * 2 > n:
                continue
            vals = [float(_spearman(f.to_numpy()[i:i + w], y[i:i + w]))
                    for i in range(0, n - w + 1, w)]
            v = np.array(vals)
            emit(f"  非重叠滚窗 w={w:4d}：n_win={v.size:4d} 均值 {v.mean():+.4f} "
                 f"中位 {np.median(v):+.4f} 正比例 {(v > 0).mean():.3f}")

REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"\n→ {REPORT}")
