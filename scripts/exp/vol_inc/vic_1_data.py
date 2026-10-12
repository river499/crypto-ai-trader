"""波动率增量价值 · 第 1 步：数据层（只读 klines.db）。

产出 `.optim/vic_cache.npz` + `.optim/vic_data_proof.json`。

数据集（全部 **4h 网格**，主口径）：
  * `4h_native_BTC`  —— 库内**原生** 4h，2017-08-17 → 2026-10-12，≈9.15 年（主）
  * `4h_rs1h_ETH`    —— 原生 1h 重采样 4h，2023-04-17 → 2026-10-01，≈3.46 年
  * `4h_rs1h_SOL` / `4h_rs1h_XRP` / `4h_rs1h_DOGE` —— 原生 1h 重采样（XRP/DOGE 仅 ≈1.7 年）
  * `4h_rs1h_BTC`    —— 原生 1h 重采样，**仅作交叉验证**（库内 1h 段有 120 处重复时间戳，
                        重采样会失真，故不进主分析）

重采样自证（`resample_proof`，逐 dataset）：
  完整桶数 ×4 == 参与重采样的 1h 根数、桶起点等距、首/末桶完整、
  抽样桶 OHLCV 逐位相等、缺根桶清单。

口径声明（写死，供文档 §1 引用）：
  * 因子：直接用生产因子库 `factors.engine.compute_factor_matrix`
    （`atr_pct`=ATR(14)/close×100、`vol_10`/`vol_20`=收益滚动 std×100、`bb_width`=4×std/mean×100），
    **一律只用截至 t 收盘的信息**（rolling/shift 均为后视）；
  * 目标：`rv = sqrt(Σ_{i=1..h} r_{t+i}²)`，`r = 100·Δln close`（**从 t+1 起算，不含 t**）；
  * HAR 基准的日内分量用**原生 1h**（BTC/ETH/SOL 有）；1h 缺失时回落到当前 4h 收益。
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from vic_lib import (  # noqa: E402
    find_root, load_kline_store, resample_1h_to_4h_independent)

ROOT = find_root(HERE)                        # 位置无关：向上找含 .git 的目录
sys.path.insert(0, str(ROOT))
kline_store = load_kline_store(ROOT)          # 绕过被并行会话改坏的 backtest/__init__
from factors.engine import compute_factor_matrix      # noqa: E402

CACHE = HERE / "vic_cache.npz"
PROOF = HERE / "vic_data_proof.json"

EXCH = "binance"
HOUR_MS = 3_600_000
BAR_MS = 4 * HOUR_MS
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
PCT = 100.0

# (dataset, symbol, source, tf_src)
DATASETS = [
    ("4h_native_BTC", "BTC/USDT", "native", "4h"),
    ("4h_rs1h_BTC", "BTC/USDT", "resample_1h", "1h"),
    ("4h_rs1h_ETH", "ETH/USDT", "resample_1h", "1h"),
    ("4h_rs1h_SOL", "SOL/USDT", "resample_1h", "1h"),
    ("4h_rs1h_XRP", "XRP/USDT", "resample_1h", "1h"),
    ("4h_rs1h_DOGE", "DOGE/USDT", "resample_1h", "1h"),
]
MAIN = ["4h_native_BTC", "4h_rs1h_ETH", "4h_rs1h_SOL", "4h_rs1h_XRP", "4h_rs1h_DOGE"]
CROSSCHECK_ONLY = ["4h_rs1h_BTC"]


def sha1(a: np.ndarray) -> str:
    x = np.ascontiguousarray(np.round(np.asarray(a, dtype=float), 8))
    return hashlib.sha1(x.tobytes()).hexdigest()[:16]


def resample_1h_to_4h(h1: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """1h → 4h（label=left, closed=left，桶起点 = ts.floor('4h')）。

    返回 (4h 帧, 自证 dict)。**不用位置切分**（1h 有缺根时位置法会错位），
    一律按 timestamp.floor('4h') 分桶。

    时间戳先**去重**（(exchange,symbol,timeframe,ts) 不是主键，库内 BTC 1h 有
    重复 ts），否则 "桶内根数 == 4" 会被重复行污染，出现假完整桶。
    """
    if h1.empty:
        return h1, {"error": "empty"}
    # kline_store.load_df 内部已按时间戳建索引（重复 ts 会被 pandas 建索引时保留为
    # 重复标签）；此处显式去重，保证每条 1h 只计一次。
    n_src = len(h1)
    h1 = h1[~h1.index.duplicated(keep="first")]
    ts = h1.index
    bucket = ts.floor("4h")
    grp = h1.groupby(bucket)
    out = grp.agg(AGG)
    cnt = grp.size()
    grid = ts == bucket
    complete = cnt.index[cnt == 4]
    in_complete = bucket.isin(complete)
    proof: dict = {
        "src_1h_rows": int(n_src),
        "dup_ts_removed": int(n_src - len(h1)),
        "distinct_1h_ts": int(len(h1)),
        "on_grid_1h_ts": int(grid.sum()),
        "off_grid_1h_ts": int((~grid).sum()),
        "raw_buckets": int(len(cnt)),
        "complete_buckets": int((cnt == 4).sum()),
        "incomplete_buckets": int((cnt != 4).sum()),
        "incomplete_detail": [
            {"ts": str(t), "n_1h": int(n)} for t, n in cnt[cnt != 4].items()
        ][:30],
    }
    # 行数精确倍数自证：保留下的 1h 时间戳**全部且仅**落在完整桶内，
    # 且 完整桶数×4 == 这些时间戳数 == 产出行数
    proof["kept_ts_outside_complete_buckets"] = int((~in_complete).sum())
    proof["kept_ts_in_complete_buckets"] = int(in_complete.sum())
    proof["complete_buckets_on_4h_grid"] = int(complete.isin(
        complete.floor("4h")).sum()) if len(complete) else 0
    keep = cnt.index[cnt.values == 4]
    out = out.loc[out.index.isin(keep)]
    proof["bars_eq_complete_buckets"] = bool(len(out) == int(len(keep)))
    proof["bars_x4_eq_kept"] = bool(
        len(keep) == len(out) and 4 * len(out) == int(in_complete.sum()))
    d = out.index.to_series().diff().dropna()
    proof.update({
        "bars": int(len(out)),
        "uniform": bool((d == pd.Timedelta("4h")).all()) if len(d) else False,
        "n_gaps": int((d != pd.Timedelta("4h")).sum()) if len(d) else -1,
        "increasing": bool(out.index.is_monotonic_increasing),
        "first_bucket_ts_aligned": bool(out.index[0] == out.index[0].floor("4h")),
        "first_bucket_full": bool(cnt.get(out.index[0], -1) == 4),
        "last_bucket_full": bool(cnt.get(out.index[-1], -1) == 4),
    })
    ok, sampled = True, []
    n = len(out)
    for i in ([n // 4, n // 2, (3 * n) // 4] if n else []):
        t = out.index[i]
        blk = h1[(h1.index >= t) & (h1.index < t + pd.Timedelta("4h"))]
        same = bool(
            len(blk) == 4
            and abs(blk["open"].iloc[0] - out.loc[t, "open"]) < 1e-9
            and abs(blk["high"].max() - out.loc[t, "high"]) < 1e-9
            and abs(blk["low"].min() - out.loc[t, "low"]) < 1e-9
            and abs(blk["close"].iloc[-1] - out.loc[t, "close"]) < 1e-9
            and abs(blk["volume"].sum() - out.loc[t, "volume"]) < 1e-6)
        ok = ok and same
        sampled.append({"ts": str(t), "n_1h": int(len(blk)), "exact": same})
    proof["sampled_buckets_exact"] = bool(ok)
    proof["sampled"] = sampled
    return out, proof


def logret_pct(close: np.ndarray) -> np.ndarray:
    r = np.full(close.size, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[1:] = PCT * np.log(close[1:] / close[:-1])
    return r


def roll_mean_nan(x: np.ndarray, w: int) -> np.ndarray:
    """窗口 [i-w+1, i] 均值；窗内有 NaN 则整窗 NaN（严格，不忽略缺根）。"""
    c = np.concatenate(([0.0], np.nancumsum(np.nan_to_num(x, nan=0.0))))
    n = np.concatenate(([0], np.cumsum(np.isfinite(x).astype(np.int64))))
    out = np.full(x.size, np.nan)
    if x.size >= w:
        s = c[w:] - c[:-w]
        m = n[w:] - n[:-w]
        v = s / w
        out[w - 1:] = np.where(m == w, v, np.nan)
    return out


def roll_sum_nan(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate(([0.0], np.nancumsum(np.nan_to_num(x, nan=0.0))))
    n = np.concatenate(([0], np.cumsum(np.isfinite(x).astype(np.int64))))
    out = np.full(x.size, np.nan)
    if x.size >= w:
        s = c[w:] - c[:-w]
        m = n[w:] - n[:-w]
        out[w - 1:] = np.where(m == w, s, np.nan)
    return out


def build_intraday_daily_rv(symbol: str) -> tuple[pd.DataFrame, dict]:
    """原生 1h → 每 UTC 日 RV（Σr², r=100·Δln close）与根数。"""
    h1 = kline_store.load_df(EXCH, symbol, "1h", 0)
    info = {"bars_1h": int(len(h1))}
    if h1.empty:
        return pd.DataFrame(columns=["rv_d"]), info
    r = logret_pct(h1["close"].to_numpy(dtype=float))
    day = h1.index.floor("1D")
    dfr = pd.DataFrame({"day": day, "r2": r * r})
    # 重复时间戳：按时间戳去重（保留首条），避免重复计入 RV
    n_dup = int(h1.index.duplicated(keep="first").sum())
    info["dup_ts_removed"] = n_dup
    dfr = dfr[~h1.index.duplicated(keep="first")]
    g = dfr.groupby("day")
    agg = pd.DataFrame({"rv_d": g["r2"].sum(), "n_1h": g["r2"].size()})
    info.update({
        "days": int(len(agg)), "n_1h_min": int(agg["n_1h"].min()),
        "n_1h_max": int(agg["n_1h"].max()),
        "n_1h_eq24": int((agg["n_1h"] == 24).sum()),
        "n_1h_other": int((agg["n_1h"] != 24).sum()),
        "start": str(agg.index[0]), "end": str(agg.index[-1]),
    })
    return agg, info


def daily_rv_from_4h(base: pd.DataFrame, r2: np.ndarray) -> np.ndarray:
    """只用 4h 网格自算的日 RV（Δln close），要求该 UTC 日 6 根 4h 齐全。

    **严格口径**：该日 RV 只有在整日结束后才可用（见 main 里的 1 日 shift）。
    """
    day = base.index.floor("1D")
    cnt = pd.Series(1, index=day).groupby(level=0).sum()
    rv = pd.Series(r2, index=day).groupby(level=0).sum()
    ok = cnt[cnt == 6].index
    rv = rv.where(rv.index.isin(ok))
    return rv  # index = 日（UTC 00:00）


def build_daily_frame(base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """把 4h 网格聚成**完整 UTC 日**（6 根）的 1d 帧，作日频对照口径。"""
    day = base.index.floor("1D")
    cnt = base.groupby(day).size()
    full = cnt.index[cnt == 6]
    keep = day.isin(full)
    sub = base[keep]
    out = sub.groupby(day[keep]).agg(AGG)
    d = out.index.to_series().diff().dropna()
    info = {
        "days": int(len(out)), "incomplete_days": int((cnt != 6).sum()),
        "uniform": bool((d == pd.Timedelta("1D")).all()) if len(d) else False,
        "n_gaps": int((d != pd.Timedelta("1D")).sum()) if len(d) else -1,
        "start": str(out.index[0]), "end": str(out.index[-1]),
        "src_4h_bars_kept": int(keep.sum()), "src_4h_bars_total": int(len(base)),
    }
    return out, info


def main() -> None:
    import sqlite3
    t0 = time.time()
    db = ROOT / "data" / "klines.db"
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    con.execute("PRAGMA query_only=ON")
    sig = con.execute(
        "SELECT symbol, timeframe, COUNT(*), MIN(ts), MAX(ts), "
        "ROUND(SUM(open),4), ROUND(SUM(high),4), ROUND(SUM(low),4), "
        "ROUND(SUM(close),4), ROUND(SUM(volume),4) "
        "FROM klines GROUP BY symbol, timeframe ORDER BY symbol, timeframe"
    ).fetchall()
    con.close()
    fp_payload = json.dumps(sig, default=str, separators=(",", ":"))
    db_fp = {
        "path": str(db), "bytes": int(db.stat().st_size),
        "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(db.stat().st_mtime)),
        "series": len(sig),
        "sha1": hashlib.sha1(fp_payload.encode()).hexdigest()[:20],
        "total_rows": int(sum(r[2] for r in sig)),
    }
    proof: dict = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "root": str(ROOT),
        "db_fingerprint": db_fp,
        "kline_store_default": "drop_unclosed=True（只读已收盘 K）",
        "factor_source": "factors.engine.compute_factor_matrix（生产因子库）",
        "target": "rv(h)=sqrt(sum_{i=1..h} r_{t+i}^2), r=100*dln(close), 从 t+1 起算",
        "datasets": {}, "resample_proof": {}, "intraday_1h": {},
    }
    store: dict = {}

    for name, sym, source, tf in DATASETS:
        rows = kline_store.load_rows(EXCH, sym, tf, 0)
        df = kline_store.load_df(EXCH, sym, tf, 0)
        _keep, dropped = kline_store.drop_unclosed(rows, tf)
        if tf == "4h":
            base = df
        else:
            base, rp = resample_1h_to_4h(df)
            proof["resample_proof"][name] = rp

        if base.empty:
            proof["datasets"][name] = {"error": "empty"}
            continue

        mat = compute_factor_matrix(base, keys=["atr_pct", "vol_10", "vol_20", "bb_width"])
        cols = [str(c) for c in mat.columns]
        close = base["close"].to_numpy(dtype=float)
        r = logret_pct(close)
        r2 = r * r
        ts_ms = base.index.to_numpy(dtype="datetime64[ns]").astype("int64") // 10**6

        store[f"F__{name}"] = mat.to_numpy(dtype=np.float64)
        store[f"cols__{name}"] = np.array(cols, dtype=object)
        store[f"ts__{name}"] = ts_ms
        store[f"close__{name}"] = close
        store[f"open__{name}"] = base["open"].to_numpy(dtype=float)
        store[f"high__{name}"] = base["high"].to_numpy(dtype=float)
        store[f"low__{name}"] = base["low"].to_numpy(dtype=float)
        store[f"vol__{name}"] = base["volume"].to_numpy(dtype=float)
        store[f"r__{name}"] = r
        for w in (1, 6, 36, 180):
            store[f"rvbar{w}__{name}"] = roll_mean_nan(r2, w)
        # 目标：fwd_rv[h] = sqrt(Σ_{i=1..h} r²_{t+i})
        for h in (6, 24, 72):
            fwd = np.full(close.size, np.nan)
            if close.size > h:
                rs = roll_sum_nan(r2, h)
                fwd[: close.size - h] = rs[h:]
            store[f"rv{h}__{name}"] = fwd

        dfr, i1 = build_intraday_daily_rv(sym)
        day_index = base.index.floor("1D")
        if len(dfr):
            rv_d_same = dfr["rv_d"].reindex(day_index).to_numpy(dtype=float)
            n_1h = dfr["n_1h"].reindex(day_index).to_numpy(dtype=float)
        else:
            rv_d_same = np.full(close.size, np.nan)
            n_1h = np.full(close.size, np.nan)
        # **严格无前视**：t 时刻只能知道**前一日**（整日已收盘）的 RV。
        # 做法：把日 RV 的索引整体 +1 日再 reindex 到 4h 网格（t 落在 D 日 ⇒ 取 D-1 日的 RV）。
        def lag_day(vals: np.ndarray) -> np.ndarray:
            sr = pd.Series(vals, index=day_index)
            sr = sr.groupby(level=0).first()
            sr.index = sr.index + pd.Timedelta("1D")
            return sr.reindex(day_index, method="ffill").to_numpy(dtype=float)

        rv_d = lag_day(rv_d_same)
        store[f"rvd__{name}"] = rv_d
        store[f"rvd_same_day__{name}"] = rv_d_same
        store[f"n1h__{name}"] = n_1h
        # 4h 网格自算日 RV（6 根齐全的日），同一套 1 日滞后
        try:
            rv4_d = daily_rv_from_4h(base, r2)
            rv_d4 = lag_day(rv4_d.reindex(day_index).to_numpy(dtype=float))
        except Exception:                                    # noqa: BLE001
            rv_d4 = np.full(close.size, np.nan)
        store[f"rvd4__{name}"] = rv_d4
        i1["used_in_datasets"] = [name]
        i1["rvd_lag"] = "1 个 UTC 日（t 时刻只用前一整日 RV，无前视）"
        proof["intraday_1h"][f"{sym}"] = i1

        # ---- 日频对照口径（完整 UTC 日，6 根 4h 齐全）
        if name == "4h_native_BTC":
            dbase, dinfo = build_daily_frame(base)
            proof["daily_frame"] = dinfo
            dmat = compute_factor_matrix(dbase, keys=["atr_pct", "vol_10", "vol_20", "bb_width"])
            dclose = dbase["close"].to_numpy(dtype=float)
            dr = logret_pct(dclose)
            dr2 = dr * dr
            dname = "1d_joint_BTC"
            store[f"F__{dname}"] = dmat.to_numpy(dtype=np.float64)
            store[f"cols__{dname}"] = np.array([str(c) for c in dmat.columns], dtype=object)
            store[f"ts__{dname}"] = (dbase.index.to_numpy(dtype="datetime64[ns]")
                                     .astype("int64") // 10**6)
            store[f"close__{dname}"] = dclose
            store[f"open__{dname}"] = dbase["open"].to_numpy(dtype=float)
            store[f"high__{dname}"] = dbase["high"].to_numpy(dtype=float)
            store[f"low__{dname}"] = dbase["low"].to_numpy(dtype=float)
            store[f"vol__{dname}"] = dbase["volume"].to_numpy(dtype=float)
            store[f"r__{dname}"] = dr
            for w in (1, 6, 36, 180):
                store[f"rvbar{w}__{dname}"] = roll_mean_nan(dr2, w)
            for h in (1, 2, 3):
                fwd = np.full(dclose.size, np.nan)
                if dclose.size > h:
                    rs = roll_sum_nan(dr2, h)
                    fwd[: dclose.size - h] = rs[h:]
                store[f"rv{h}__{dname}"] = fwd
            # 日频下"前一整日 RV"就是 r²_{t-1}：与 4h 网格同口径
            store[f"rvd__{dname}"] = np.concatenate(([np.nan], dr2[:-1]))
            store[f"rvd4__{dname}"] = np.concatenate(([np.nan], dr2[:-1]))
            store[f"n1h__{dname}"] = np.full(dclose.size, np.nan)
            proof["datasets"][dname] = {
                "symbol": sym, "tf": "1d", "source": "joint_4h_to_1d", "src_tf": "4h",
                "bars": int(len(dbase)), "start": str(dbase.index[0]),
                "end": str(dbase.index[-1]),
                "span_days": round((dbase.index[-1] - dbase.index[0]).total_seconds() / 86400, 1),
                "years": round((dbase.index[-1] - dbase.index[0]).total_seconds()
                               / 86400 / 365.25, 2),
                "uniform": dinfo["uniform"], "n_gaps": dinfo["n_gaps"], "dup_ts": 0,
                "close_sha1": sha1(dclose),
                "factor_cols": [str(c) for c in dmat.columns],
                "rv_d_notna": int(np.isfinite(store[f"rvd__{dname}"]).sum()),
                "target_notna": {f"rv{h}": int(np.isfinite(store[f"rv{h}__{dname}"]).sum())
                                 for h in (1, 2, 3)},
                "in_main": False, "role": "daily_secondary",
            }

        d = base.index.to_series().diff().dropna()
        proof["datasets"][name] = {
            "symbol": sym, "tf": "4h", "source": source, "src_tf": tf,
            "bars": int(len(base)),
            "start": str(base.index[0]), "end": str(base.index[-1]),
            "span_days": round((base.index[-1] - base.index[0]).total_seconds() / 86400, 1),
            "years": round((base.index[-1] - base.index[0]).total_seconds() / 86400 / 365.25, 2),
            "uniform": bool((d == pd.Timedelta("4h")).all()) if len(d) else False,
            "n_gaps": int((d != pd.Timedelta("4h")).sum()) if len(d) else -1,
            "dup_ts": int(base.index.duplicated().sum()),
            "src_rows": int(len(rows)), "src_drop_unclosed_now": int(dropped),
            "close_sha1": sha1(close),
            "factor_cols": cols,
            "factor_sha1": {c: sha1(mat[c].to_numpy(dtype=float)) for c in cols},
            "factor_notna": {c: int(mat[c].notna().sum()) for c in cols},
            "rv_d_notna": int(np.isfinite(rv_d).sum()),
            "n1h_eq24_frac": (round(float(np.nanmean(n_1h == 24)), 4)
                              if np.isfinite(n_1h).any() else None),
            "target_notna": {f"rv{h}": int(np.isfinite(store[f"rv{h}__{name}"]).sum())
                             for h in (6, 24, 72)},
            "in_main": name in MAIN, "role": ("crosscheck_only"
                                              if name in CROSSCHECK_ONLY else "main"),
        }

    # 交叉验证：1h 重采样的 BTC 4h vs 原生 4h（重叠段逐位比较）
    proof["cross_check"] = {}
    # 独立实现 vs 生产实现的 1h→4h 逐位比对（防"调用的实现本身有 bug"）
    try:
        h1 = kline_store.load_df(EXCH, "BTC/USDT", "1h", 0)
        ind = resample_1h_to_4h_independent(h1)
        ind.index = ind.index.as_unit("ms")      # 与 prod 对齐量纲
        prod_ts = pd.to_datetime(store["ts__4h_rs1h_BTC"], unit="ms", utc=True)
        prod = pd.DataFrame({
            "ts": prod_ts, "open": store["open__4h_rs1h_BTC"],
            "high": store["high__4h_rs1h_BTC"], "low": store["low__4h_rs1h_BTC"],
            "close": store["close__4h_rs1h_BTC"], "volume": store["vol__4h_rs1h_BTC"],
        }).set_index("ts")
        common = prod.index.intersection(ind.index)
        ohlc = ["open", "high", "low", "close"]
        dd = (prod.loc[common, ohlc] - ind.loc[common, ohlc]).abs()
        dv = (prod.loc[common, "volume"] - ind.loc[common, "volume"]).abs()
        proof["cross_check"]["resample_independent_vs_production"] = {
            "only_prod": int(len(prod.index.difference(ind.index))),
            "only_independent": int(len(ind.index.difference(prod.index))),
            "common_bars": int(len(common)),
            "mismatch_ohlc": int((dd > 1e-9).any(axis=1).sum()),
            "mismatch_volume": int((dv > 1e-6).sum()),
            "n_1h_all_4": bool((ind["n_1h"] == 4).all()),
        }
    except Exception as e:                                    # noqa: BLE001
        proof["cross_check"]["resample_independent_vs_production"] = {"error": repr(e)}

    if "4h_native_BTC" in proof["datasets"] and "4h_rs1h_BTC" in proof["datasets"]:
        a = pd.DataFrame({
            "ts": store["ts__4h_native_BTC"], "c": store["close__4h_native_BTC"],
            "o": store["open__4h_native_BTC"], "h": store["high__4h_native_BTC"],
            "l": store["low__4h_native_BTC"]}).set_index("ts")
        b = pd.DataFrame({
            "ts": store["ts__4h_rs1h_BTC"], "c": store["close__4h_rs1h_BTC"],
            "o": store["open__4h_rs1h_BTC"], "h": store["high__4h_rs1h_BTC"],
            "l": store["low__4h_rs1h_BTC"]}).set_index("ts")
        common = a.index.intersection(b.index)
        diff = (a.loc[common, ["o", "h", "l", "c"]]
                - b.loc[common, ["o", "h", "l", "c"]]).abs()
        bad = int((diff > 1e-9).any(axis=1).sum())
        proof["cross_check"]["btc_1h_resampled_vs_native_4h"] = {
            "common_bars": int(len(common)), "mismatch_bars": bad,
            "match_ratio": round(1 - bad / max(1, len(common)), 6),
            "note": "1h 段有 120 处重复时间戳 ⇒ 重采样 4h 有 30 个桶失真，故仅作交叉验证",
        }

    np.savez_compressed(CACHE, **store)
    proof["cache_bytes"] = int(CACHE.stat().st_size)
    proof["main_datasets"] = MAIN
    # 前视自证：rvd[t] == rvd_same_day[t-1day]
    lag_proof = {}
    for name in list(proof["datasets"]):
        if f"rvd_same_day__{name}" not in store or name.startswith("1d_"):
            continue
        # 4h 网格：把 same_day 的日索引整体 +1 日再 ffill 到 4h 网格，逐位比对
        ts_ms = store[f"ts__{name}"]
        idx = pd.to_datetime(ts_ms, unit="ms", utc=True)
        day = idx.floor("1D")
        same = pd.Series(store[f"rvd_same_day__{name}"], index=day)
        same = same.groupby(level=0).first()
        same.index = same.index + pd.Timedelta("1D")
        want = same.reindex(day, method="ffill").to_numpy(dtype=float)
        got = store[f"rvd__{name}"]
        fin = np.isfinite(want) & np.isfinite(got)
        lag_proof[name] = {
            "cmp": int(fin.sum()),
            "max_abs_diff": (float(np.max(np.abs(got[fin] - want[fin])))
                             if fin.any() else None),
            "exact": bool(fin.sum() > 0 and np.allclose(got[fin], want[fin],
                                                       rtol=0, atol=0)),
        }
    proof["rvd_lag_proof"] = lag_proof
    proof["wall_sec"] = round(time.time() - t0, 1)
    PROOF.write_text(json.dumps(proof, ensure_ascii=False, indent=1, default=str),
                     encoding="utf-8")

    print(f"[data] root={ROOT}")
    print(f"[data] db_fp sha1={db_fp['sha1']} rows={db_fp['total_rows']} "
          f"series={db_fp['series']} mtime={db_fp['mtime']}")
    print(f"[data] {len(proof['datasets'])} datasets → {CACHE.name} "
          f"({proof['cache_bytes'] / 1e6:.1f} MB) in {proof['wall_sec']}s")
    for k, v in proof["datasets"].items():
        if "error" in v:
            print(f"  {k}: ERROR {v['error']}")
            continue
        print(f"  {k:16s} {v['symbol']:9s} {v['source']:12s} bars={v['bars']:6d} "
              f"({v['years']:5.2f}y) uniform={str(v['uniform']):5s} gaps={v['n_gaps']:3d} "
              f"{v['start'][:16]} → {v['end'][:16]}  rvd_notna={v['rv_d_notna']}")
    for k, v in proof["resample_proof"].items():
        print(f"  [rs-proof] {k:16s} src={v['src_1h_rows']:6d} dup={v['dup_ts_removed']:4d} "
              f"ongrid={v['on_grid_1h_ts']:6d} complete={v['complete_buckets']:6d} "
              f"incomplete={v['incomplete_buckets']:3d} "
              f"bars==complete:{v['bars_eq_complete_buckets']} "
              f"x4==kept:{v['bars_x4_eq_kept']} "
              f"kept_outside={v['kept_ts_outside_complete_buckets']} "
              f"on4hgrid={v['complete_buckets_on_4h_grid']} "
              f"uniform={v['uniform']} gaps={v['n_gaps']} "
              f"sampled_exact={v['sampled_buckets_exact']}")
    for k, v in proof["cross_check"].items():
        if "error" in v:
            print(f"  [xcheck] {k}: ERROR {v['error']}")
            continue
        if "common_bars" in v and "mismatch_ohlc" in v:
            print(f"  [xcheck] {k}: common={v['common_bars']} "
                  f"mismatch_ohlc={v['mismatch_ohlc']} "
                  f"mismatch_vol={v['mismatch_volume']} "
                  f"only_prod={v['only_prod']} only_ind={v['only_independent']} "
                  f"n1h_all4={v['n_1h_all_4']}")
        else:
            print(f"  [xcheck] {k}: common={v['common_bars']} "
                  f"mismatch={v['mismatch_bars']} ratio={v['match_ratio']}")
    for k, v in proof["intraday_1h"].items():
        print(f"  [1h] {k:9s} bars={v['bars_1h']:6d} days={v['days']:5d} "
              f"n_1h==24: {v['n_1h_eq24']}/{v['days']} "
              f"非24根日={v['n_1h_other']} dup_removed={v['dup_ts_removed']}")
    for k, v in proof.get("rvd_lag_proof", {}).items():
        print(f"  [lag] {k:16s} 比较点={v['cmp']:6d} 逐位相等={v['exact']} "
              f"max|Δ|={v['max_abs_diff']}")
    if "daily_frame" in proof:
        df_ = proof["daily_frame"]
        print(f"  [1d ] 完整日={df_['days']} 不完整日={df_['incomplete_days']} "
              f"uniform={df_['uniform']} gaps={df_['n_gaps']} "
              f"4h 用掉 {df_['src_4h_bars_kept']}/{df_['src_4h_bars_total']}")


if __name__ == "__main__":
    main()
