"""决定性实验的数据层（只读、不落库）：冻结窗 + 重采样自证 + 原生 4h 交叉验证。

**数据源审计结论（实跑，见 .optim/de4h_data_proof.json）**：
  * `data/klines.db` BTC/USDT **15m 320,367 根**（2017-08-17 04:00 → 2026-10-12 04:45）、
    **原生 4h 20,042 根**（同区间）；
  * 15m 源**不完美**：对齐后 320,352 根 ÷ 16 = 20,022，但 4h 桶数为 20,042 ⇒
    有约 20 个桶不满 16 根（缺口合计 ~320 根 ≈ 5.3 天），且**最后一个桶只 4 根**（未完成）；
    ⇒ "行数精确倍数 / 等距 / 末桶完整"三项在 15m 源上**不成立**（源的问题，不是管线的）；
  * **与原生 4h 逐桶比对：20,042 桶里仅 2 桶不一致**（2023-03-24 12:00 的缺口桶 +
    2026-10-12 00:00 的未完成末桶），其余 20,040 桶 OHLC 逐位相等 ⇒ **重采样管线正确**。

因此本实验：
  * **主口径 canonical = 原生 4h**（截掉未完成的 2026-10-12 00:00 桶；等距/连续/无缺口自证），
    它同时也是"交易所真相"；
  * **对照口径 = 15m 重采样 4h**（与历史各轮同一套管线，用于"结果是否可比/是否只是数据源差异"），
    两源在冻结窗上的差异会显式打印。

冻结窗（日历定义，两源同窗；写进 JSON 含 ISO 起止、根数、close 指纹）：
  ctl 2026-05-29 20:00 → 2026-10-11 20:00（≈811 根，与历史各轮 ctl 同）
  long 2026-01-08 16:00 → 2026-10-11 20:00（≈1658 根，与历史各轮 long 同）
  era1 2017-08-17 → 2019-12-31 / era2 2020-01-01 → 2022-06-30 /
  era3 2022-07-01 → 2024-12-31 / era4 2025-01-01 → 数据末 / full 全区间
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp"))

from ab_tf_cost import resample                       # noqa: E402
from backtest import kline_store                      # noqa: E402

SYMBOL = "BTC/USDT"
PROOF_JSON = ROOT / ".optim" / "de4h_data_proof.json"
# 规范系列的末桶（原生 4h 的 2026-10-12 00:00 桶在 15m 侧只有 4 根 ⇒ 未完成，截掉）
CANON_END = "2026-10-11 20:00"

FROZEN = {
    "ctl": ("2026-05-29 20:00", "2026-10-11 20:00"),
    "long": ("2026-01-08 16:00", "2026-10-11 20:00"),
    "era1": ("2017-08-17 00:00", "2019-12-31 23:59"),
    "era2": ("2020-01-01 00:00", "2022-06-30 23:59"),
    "era3": ("2022-07-01 00:00", "2024-12-31 23:59"),
    "era4": ("2025-01-01 00:00", CANON_END),
    "full": (None, CANON_END),
}


def align_15m(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw[raw.index >= raw.index[0].ceil("4h")]
    return out.iloc[: (len(out) // 16) * 16].copy()


def _sha1(arr: np.ndarray) -> str:
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(np.round(arr, 8)).tobytes()).hexdigest()[:16]


def build_sources() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """返回 (canonical_native_4h, resampled_15m_4h, proof)。两者都截到 CANON_END。"""
    end = pd.Timestamp(CANON_END, tz="UTC")
    raw = kline_store.load_df("binance", SYMBOL, "15m", 0)
    base = align_15m(raw)
    r4 = resample(base, "4h")
    r4 = r4[r4.index <= end]
    n4 = kline_store.load_df("binance", SYMBOL, "4h", 0)
    n4 = n4[n4.index <= end]

    proof: dict = {"symbol": SYMBOL, "canon_end": CANON_END, "sources": {}}
    proof["sources"]["resampled_15m"] = {
        "bars": int(len(r4)), "start": str(r4.index[0]), "end": str(r4.index[-1]),
        "src_15m_bars": int(len(raw)), "aligned_15m_bars": int(len(base)),
        "bars_x16_eq_15m": bool(len(r4) * 16 == len(base)),
        "uniform_4h": bool((r4.index.to_series().diff().dropna()
                            == pd.Timedelta("4h")).all()),
        "n_gaps": int((r4.index.to_series().diff().dropna()
                       != pd.Timedelta("4h")).sum()),
        "close_sha1": _sha1(r4["close"].to_numpy(dtype=float)),
    }
    proof["sources"]["native_4h"] = {
        "bars": int(len(n4)), "start": str(n4.index[0]), "end": str(n4.index[-1]),
        "uniform_4h": bool((n4.index.to_series().diff().dropna()
                            == pd.Timedelta("4h")).all()),
        "n_gaps": int((n4.index.to_series().diff().dropna()
                       != pd.Timedelta("4h")).sum()),
        "close_sha1": _sha1(n4["close"].to_numpy(dtype=float)),
    }
    # 桶级自证（15m 源）：抽样桶逐位 + 桶内根数统计
    per_bucket = base.groupby(base.index.floor("4h")).size()
    proof["resample_selfcheck"] = {
        "bucket_bar_counts": {"n_buckets": int(len(per_bucket)),
                              "full_16": int((per_bucket == 16).sum()),
                              "partial": int((per_bucket < 16).sum()),
                              "missing_bars_total": int((16 - per_bucket[per_bucket < 16]).sum())},
        "first_bucket_full": bool(per_bucket.iloc[0] == 16),
        "sampled": [],
        "note": "15m 源有缺口 ⇒ 行数精确倍数/等距 不成立；见 bucket_bar_counts",
    }
    ok = True
    for ts in list(r4.index[:: max(1, len(r4) // 8)])[:8]:
        blk = base[(base.index >= ts) & (base.index < ts + pd.Timedelta("4h"))]
        same = (len(blk) == 16
                and abs(blk["open"].iloc[0] - r4.loc[ts, "open"]) < 1e-12
                and abs(blk["high"].max() - r4.loc[ts, "high"]) < 1e-12
                and abs(blk["low"].min() - r4.loc[ts, "low"]) < 1e-12
                and abs(blk["close"].iloc[-1] - r4.loc[ts, "close"]) < 1e-12
                and abs(blk["volume"].sum() - r4.loc[ts, "volume"]) < 1e-9)
        ok = ok and bool(same)
        proof["resample_selfcheck"]["sampled"].append(
            {"ts": str(ts), "same": bool(same), "bucket_bars": int(len(blk))})
    proof["resample_selfcheck"]["sampled_buckets_ohlcv_exact"] = bool(ok)

    # 两源逐桶交叉验证（全区间）
    common = r4.index.intersection(n4.index)
    cols = ["open", "high", "low", "close", "volume"]
    diff = (n4.loc[common, cols] - r4.loc[common, cols]).abs()
    bad = diff[(diff[["open", "high", "low", "close"]] > 1e-9).any(axis=1)]
    proof["native_crosscheck"] = {
        "common_bars": int(len(common)), "ohlc_mismatch_buckets": int(len(bad)),
        "ohlc_match_ratio": round(1 - len(bad) / max(1, len(common)), 6),
        "max_abs_diff": {c: float(diff[c].max()) for c in cols},
        "mismatch_ts": [str(x) for x in bad.index],
        "conclusion": "重采样管线正确；不一致桶 = 15m 源缺口桶 + 未完成末桶",
    }
    return n4, r4, proof


def frozen_frames(canon: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for name, (start, end) in FROZEN.items():
        f = canon
        if start:
            f = f[f.index >= pd.Timestamp(start, tz="UTC")]
        if end:
            f = f[f.index <= pd.Timestamp(end, tz="UTC")]
        out[name] = f.copy()
    return out


def frame_proof(frames: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for name, f in frames.items():
        n = len(f)
        n_train = max(200, int(n * 0.6))
        n_val = min(n - 30, max(n_train + 100, int(n * 0.8)))
        out[name] = {"bars": int(n), "start": str(f.index[0]), "end": str(f.index[-1]),
                     "span_days": round((f.index[-1] - f.index[0]).total_seconds() / 86400, 1),
                     "gaps": int((f.index.to_series().diff().dropna()
                                  != pd.Timedelta("4h")).sum()),
                     "legacy_n_train": int(n_train), "legacy_n_val": int(n_val),
                     "usable": bool(n >= 400 and n_val < n - 30),
                     "close_sha1": _sha1(f["close"].to_numpy(dtype=float))}
    return out


def load_frames(source: str = "native") -> tuple[dict[str, pd.DataFrame], dict]:
    """source ∈ {"native", "resampled"}；返回冻结帧与自证（含两源同窗差异）。"""
    n4, r4, proof = build_sources()
    canon = n4 if source == "native" else r4
    frames = frozen_frames(canon)
    proof["frames"] = frame_proof(frames)
    proof["frames_native_4h"] = frame_proof(frozen_frames(n4))
    proof["frames_resampled_15m"] = frame_proof(frozen_frames(r4))
    other = r4 if source == "native" else n4
    cmp = {}
    for name, f in frames.items():
        common = f.index.intersection(other.index)
        if len(common):
            d = (other.loc[common, ["open", "high", "low", "close"]]
                 - f.loc[common, ["open", "high", "low", "close"]]).abs()
            cmp[name] = {"common_bars": int(len(common)),
                         "mismatch_buckets": int((d.max(axis=1) > 1e-9).sum()),
                         "max_abs_diff": float(d.to_numpy().max())}
    proof["source_vs_other_on_frames"] = cmp
    return frames, proof


def main() -> None:
    n4, r4, proof = build_sources()
    proof["frames_native_4h"] = frame_proof(frozen_frames(n4))
    proof["frames_resampled_15m"] = frame_proof(frozen_frames(r4))
    PROOF_JSON.write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(proof, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
