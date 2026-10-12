"""因子池能力扫描 · 第 1 步：数据层（只读 klines.db，不训练 RL）。

产出 `.optim/pool_cache.npz` + `.optim/pool_data_proof.json`：

数据源（全部只读，库内已有序列，绝无写入）：
  * `binance BTC/USDT 4h` **原生** 20,042 根（交易所真相）→ 主口径 4h；
  * `binance BTC/USDT 15m` → 对齐 4h 边界后重采样 4h / 1h / 1d（对照口径 + 1d 唯一来源）；
  * `binance ETH/USDT 15m`（30,653 根）与 `SOL/XRP/DOGE 15m`（≈20k 根）→ 重采样 4h / 1d；
  * `binance {ETH,SOL}/USDT 1h`（30,317 根）→ 原生 1h 对照 + 重采样 4h/1d 交叉验证。

重采样自证（`resample_proof`，每个 dataset 一份）：
  bars × per == base 行数、等距（所有相邻间隔 == 周期）、首桶完整、末桶完整、
  抽样桶 OHLCV 逐位相等、行数 == 桶数（无空桶/无缺口）。

声明（口径选择，见文档 §1）：
  * 1d 由 4h/15m **UTC 日历日**重采样（resample label=left, closed=left），
    日界 = UTC 00:00；o=first H=max L=min C=last V=sum；
  * 末根未收盘 K 一律剔除（kline_store 默认行为 + 显式 drop_unclosed 复核）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from backtest import kline_store                      # noqa: E402
from factors.engine import compute_factor_matrix      # noqa: E402
from factors.library import factor_keys               # noqa: E402
from exchange.symbols import parse_symbol  # 红线 B8：统一符号解析  # noqa: E402
CACHE = ROOT / ".optim" / "pool_cache.npz"
PROOF = ROOT / ".optim" / "pool_data_proof.json"

EXCH = "binance"
SPAN_15M = 104_000          # 15m 基准窗（4h 桶整数倍），≈1083 天 ≈ 2.97 年
PER = {"1h": 4, "4h": 16}   # 15m → 该周期每个桶的根数
STEP = {"1h": pd.Timedelta("1h"), "4h": pd.Timedelta("4h"), "1d": pd.Timedelta("1d")}
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def _sha1(arr: np.ndarray) -> str:
    import hashlib
    a = np.ascontiguousarray(np.round(np.asarray(arr, dtype=float), 8))
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


def resample_ohlcv(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """与 scripts/exp/ab_tf_cost.py::resample 同一套规则（label=left, closed=left）。"""
    return df.resample(tf, label="left", closed="left").agg(AGG).dropna()


def drop_partial_bucket(out: pd.DataFrame, base: pd.DataFrame, tf: str,
                        per: int | None) -> tuple[pd.DataFrame, int]:
    """剔除**可证不完整**的末桶（桶内根数 < per）：这类桶的 C/V 随后续行情变动。

    只对"重采样 + 已知每桶根数"的 dataset 生效（15m→4h/1h/1d）；原生序列不动
    ——原生 4h 的末根由 kline_store 的 closed 判定保证（实测 max ts 的那根
    ts+4h <= now ⇒ 已收盘）。
    """
    if per is None or not len(out):
        return out, 0
    step = STEP[tf]
    last = out.index[-1]
    n = int(((base.index >= last) & (base.index < last + step)).sum())
    if n < per:
        return out.iloc[:-1], 1
    return out, 0


def verify_resample(base: pd.DataFrame, out: pd.DataFrame, tf: str,
                    per: int | None, raw_bars: int | None = None) -> dict:
    """重采样自证：行数 / 等距 / 首末桶完整 / 抽样桶逐位 / 无空桶。

    raw_bars：**丢末桶之前**的桶数（用于 bars×per == base 的行数关系核对；
    末桶不完整时该关系只在丢桶前成立）。
    """
    step = STEP[tf]
    d = out.index.to_series().diff().dropna()
    buckets = base.index.floor(step) if tf != "1d" else base.index.floor("1D")
    uniq = pd.Index(buckets.unique())
    info = {
        "tf": tf, "bars": int(len(out)),
        "base_bars": int(len(base)),
        "raw_buckets": (None if raw_bars is None else int(raw_bars)),
        "bars_x_per_eq_base": (None if per is None or raw_bars is None
                               else bool(int(raw_bars) * per == len(base))),
        "per": per,
        "uniform": bool((d == step).all()) if len(d) else False,
        "n_gaps": int((d != step).sum()) if len(d) else -1,
        "increasing": bool(out.index.is_monotonic_increasing),
        "no_empty_bucket": bool(len(out) == len(uniq)),
        "n_buckets": int(len(uniq)),
        "first_bucket_full": None, "last_bucket_full": None,
        "sampled_buckets_ohlcv_exact": None, "sampled": [],
    }
    if per is not None:
        info["first_bucket_full"] = bool(
            ((base.index >= out.index[0]) & (base.index < out.index[0] + step)).sum() == per)
        info["last_bucket_full"] = bool(
            ((base.index >= out.index[-1]) & (base.index < out.index[-1] + step)).sum() == per)
    ok, sampled = True, []
    n = len(out)
    for i in ([n // 4, n // 2, (3 * n) // 4] if n else []):
        ts = out.index[i]
        blk = base[(base.index >= ts) & (base.index < ts + step)]
        same = (len(blk) > 0
                and abs(blk["open"].iloc[0] - out.loc[ts, "open"]) < 1e-9
                and abs(blk["high"].max() - out.loc[ts, "high"]) < 1e-9
                and abs(blk["low"].min() - out.loc[ts, "low"]) < 1e-9
                and abs(blk["close"].iloc[-1] - out.loc[ts, "close"]) < 1e-9
                and abs(blk["volume"].sum() - out.loc[ts, "volume"]) < 1e-6)
        if per is not None:
            same = same and len(blk) == per
        ok = ok and bool(same)
        sampled.append({"ts": str(ts), "same": bool(same), "bucket_bars": int(len(blk))})
    info["sampled_buckets_ohlcv_exact"] = bool(ok)
    info["sampled"] = sampled
    return info


def align_15m(raw: pd.DataFrame, span: int | None = None) -> pd.DataFrame:
    """头部对齐到 4h 边界 + 尾部取 16 的整数倍 ⇒ 每个 4h 桶都是完整的 16 根。"""
    if span:
        raw = raw.iloc[-span:]
    start = raw.index[0].ceil("4h")
    base = raw[raw.index >= start]
    base = base.iloc[: (len(base) // 16) * 16]
    return base.copy()


def load_15m(symbol: str) -> pd.DataFrame:
    """15m 基准窗（读 + drop_unclosed 复核 + 对齐），含源侧自证。"""
    raw = kline_store.load_df(EXCH, symbol, "15m", 0)
    rows = kline_store.load_rows(EXCH, symbol, "15m", 0)
    keep, dropped = kline_store.drop_unclosed(rows, "15m")
    base = align_15m(raw, SPAN_15M)
    d = base.index.to_series().diff().dropna()
    return base, {
        "symbol": symbol, "src_rows": int(len(raw)),
        "drop_unclosed_now": int(dropped), "src_bars_after_drop": int(len(keep)),
        "aligned_start": str(base.index[0]), "aligned_end": str(base.index[-1]),
        "base_bars": int(len(base)), "base_x16": int(len(base) // 16),
        "uniform_15m": bool((d == pd.Timedelta("15min")).all()),
        "n_gaps_15m": int((d != pd.Timedelta("15min")).sum()),
        "start_offset_from_4h_floor": str(base.index[0] - base.index[0].floor("4h")),
        "span_days": round((base.index[-1] - base.index[0]).total_seconds() / 86400, 2),
    }


def add_dataset(store: dict, proof: dict, name: str, frame: pd.DataFrame,
                base: pd.DataFrame | None, tf: str, per: int | None,
                symbol: str, source: str) -> None:
    dropped_partial = 0
    raw_bars = int(len(frame))
    if base is not None and per is not None:
        frame, dropped_partial = drop_partial_bucket(frame, base, tf, per)
    mat = compute_factor_matrix(frame)
    fwd_ret = {h: (frame["close"].shift(-h) / frame["close"] - 1.0).to_numpy(dtype=float)
               for h in (1, 4, 12, 24)}
    store[f"F__{name}"] = mat.to_numpy(dtype=np.float32)
    store[f"ts__{name}"] = frame.index.to_numpy(dtype="datetime64[ns]").astype("int64")
    store[f"close__{name}"] = frame["close"].to_numpy(dtype=float)
    for h, arr in fwd_ret.items():
        store[f"fwd{h}__{name}"] = arr.astype(np.float32)
    store[f"cols__{name}"] = np.array(mat.columns, dtype=object)
    proof["datasets"][name] = {
        "symbol": symbol, "tf": tf, "source": source,
        "bars": int(len(frame)), "factors": int(mat.shape[1]),
        "start": str(frame.index[0]), "end": str(frame.index[-1]),
        "span_days": round((frame.index[-1] - frame.index[0]).total_seconds() / 86400, 1),
        "close_sha1": _sha1(frame["close"].to_numpy(dtype=float)),
        "dropped_partial_last_bucket": int(dropped_partial),
        "all_nan_cols": [c for c in mat.columns if mat[c].notna().sum() == 0],
        "min_notna": int(mat.notna().sum().min()), "max_notna": int(mat.notna().sum().max()),
    }
    if base is not None:
        proof["resample_proof"][name] = verify_resample(base, frame, tf, per, raw_bars)


def main() -> None:
    t0 = time.time()
    proof: dict = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "datasets": {},
                   "resample_proof": {}, "sources_15m": {}, "cross_check": {}}
    store: dict = {}

    # ---------- BTC：原生 4h（主口径） + 15m 基准窗（对照 + 1h + 1d 来源）
    n4 = kline_store.load_df(EXCH, "BTC/USDT", "4h", 0)
    d4 = n4.index.to_series().diff().dropna()
    proof["sources_native_4h"] = {
        "bars": int(len(n4)), "start": str(n4.index[0]), "end": str(n4.index[-1]),
        "uniform": bool((d4 == pd.Timedelta("4h")).all()),
        "n_gaps": int((d4 != pd.Timedelta("4h")).sum()),
        "close_sha1": _sha1(n4["close"].to_numpy(dtype=float)),
    }
    # 末根未收盘（close_time > now）复核：4h 表内末根若未收盘则截掉
    rows4 = kline_store.load_rows(EXCH, "BTC/USDT", "4h", 0)
    keep4, drop4 = kline_store.drop_unclosed(rows4, "4h")
    proof["sources_native_4h"]["drop_unclosed_now"] = int(drop4)
    if drop4:
        n4 = n4.iloc[: len(keep4)]

    base15, s15 = load_15m("BTC/USDT")
    proof["sources_15m"]["BTC/USDT"] = s15
    # 15m 基准窗 → 4h 对照（与原生 4h 逐桶交叉验证）
    r4_15 = resample_ohlcv(base15, "4h")
    r4_15 = r4_15[r4_15.index <= base15.index[-1].floor("4h")]
    common = r4_15.index.intersection(n4.index)
    diff = (n4.loc[common, ["open", "high", "low", "close"]]
            - r4_15.loc[common, ["open", "high", "low", "close"]]).abs()
    mismatch = diff[(diff > 1e-9).any(axis=1)]
    proof["cross_check"]["btc_resampled15m_vs_native4h"] = {
        "common_bars": int(len(common)), "mismatch_buckets": int(len(mismatch)),
        "match_ratio": round(1 - len(mismatch) / max(1, len(common)), 6),
        "mismatch_ts": [str(x) for x in mismatch.index][:20],
    }

    # ---------- 组装数据集
    def add(name, frame, base, tf, per, symbol, source):
        add_dataset(store, proof, name, frame, base, tf, per, symbol, source)

    # 主口径
    add("4h_native_BTC", n4, None, "4h", None, "BTC/USDT", "native")
    add("1d_native_BTC", resample_ohlcv(n4, "1D"), n4, "1d", 6, "BTC/USDT", "resample_4h")
    # 对照口径
    add("4h_15m_BTC", r4_15, base15, "4h", 16, "BTC/USDT", "resample_15m")
    add("1h_15m_BTC", resample_ohlcv(base15, "1h"), base15, "1h", 4, "BTC/USDT", "resample_15m")
    add("1d_15m_BTC", resample_ohlcv(base15, "1D"), base15, "1d", 96, "BTC/USDT", "resample_15m")
    add("15m_BTC", base15, None, "15m", None, "BTC/USDT", "native")

    for sym in ("ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT"):
        tag = parse_symbol(sym)[0]
        b, s = load_15m(sym)
        proof["sources_15m"][sym] = s
        r4 = resample_ohlcv(b, "4h")
        r4 = r4[r4.index <= b.index[-1].floor("4h")]
        add(f"4h_15m_{tag}", r4, b, "4h", 16, sym, "resample_15m")
        add(f"1d_15m_{tag}", resample_ohlcv(b, "1D"), b, "1d", 96, sym, "resample_15m")
        add(f"1h_15m_{tag}", resample_ohlcv(b, "1h"), b, "1h", 4, sym, "resample_15m")

    # ETH/SOL 原生 1h（对照 + 重采样交叉验证）
    for sym in ("ETH/USDT", "SOL/USDT"):
        tag = parse_symbol(sym)[0]
        h1 = kline_store.load_df(EXCH, sym, "1h", 0)
        add(f"1h_native_{tag}", h1, None, "1h", None, sym, "native")
        r1 = resample_ohlcv(align_15m(kline_store.load_df(EXCH, sym, "15m", 0)), "1h")
        c = r1.index.intersection(h1.index)
        dd = (h1.loc[c, ["close"]] - r1.loc[c, ["close"]]).abs()
        proof["cross_check"][f"{tag}_resampled15m_vs_native1h"] = {
            "common_bars": int(len(c)),
            "mismatch_buckets": int((dd["close"] > 1e-9).sum()),
            "match_ratio": round(1 - float((dd["close"] > 1e-9).mean()), 6)}

    np.savez_compressed(CACHE, **store)
    proof["factor_keys"] = factor_keys()
    proof["cache_bytes"] = int(CACHE.stat().st_size)
    proof["wall_sec"] = round(time.time() - t0, 1)
    PROOF.write_text(json.dumps(proof, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    print(f"[data] {len(proof['datasets'])} datasets → {CACHE.name} "
          f"({proof['cache_bytes'] / 1e6:.1f} MB) in {proof['wall_sec']}s")
    for k, v in proof["datasets"].items():
        print(f"  {k:18s} {v['tf']:4s} {v['source']:12s} bars={v['bars']:7d} "
              f"days={v['span_days']:8.1f} factors={v['factors']:3d} "
              f"{v['start'][:16]} → {v['end'][:16]}")
    for k, v in proof["resample_proof"].items():
        print(f"  [proof] {k:18s} uniform={v['uniform']} gaps={v['n_gaps']} "
              f"no_empty={v['no_empty_bucket']} first_full={v['first_bucket_full']} "
              f"last_full={v['last_bucket_full']} sampled_exact="
              f"{v['sampled_buckets_ohlcv_exact']} bars_x_per={v['bars_x_per_eq_base']}")
    for k, v in proof["cross_check"].items():
        print(f"  [xcheck] {k}: common={v['common_bars']} mismatch={v['mismatch_buckets']} "
              f"ratio={v['match_ratio']}")


if __name__ == "__main__":
    main()
