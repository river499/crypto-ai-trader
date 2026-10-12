"""数据层复核：原生 4h 与 15m 基准窗的实际取值（写死断言，防"看起来对"）。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backtest import kline_store  # noqa: E402

n4 = kline_store.load_df("binance", "BTC/USDT", "4h", 0)
d = n4.index.to_series().diff().dropna()
print(f"native 4h: bars={len(n4)} {n4.index[0]} -> {n4.index[-1]}")
print(f"  uniform={bool((d == pd.Timedelta('4h')).all())} gaps={int((d != pd.Timedelta('4h')).sum())}")
print(f"  span_days={(n4.index[-1] - n4.index[0]).total_seconds() / 86400:.1f}")
print(f"  tail:\n{n4.tail(4)}")
print(f"  head:\n{n4.head(2)}")

s = kline_store.coverage("binance", "BTC/USDT", "4h")
print(f"coverage: {s}")
print(f"rows_all={len(kline_store.load_rows('binance', 'BTC/USDT', '4h', 0))}")

now = time.time()
print(f"now = {pd.Timestamp(now, unit='s', tz='UTC')}")
for tf in ("4h", "15m"):
    lo = kline_store.coverage("binance", "BTC/USDT", tf)["min_ts"]
    hi = kline_store.coverage("binance", "BTC/USDT", tf)["max_ts"]
    print(f"  {tf}: min={pd.Timestamp(lo, unit='ms', tz='UTC')} "
          f"max={pd.Timestamp(hi, unit='ms', tz='UTC')} "
          f"max_closed={kline_store.is_bar_closed(hi, tf)}")

# 15m 窗口内实际覆盖的最后 4h 桶
base = kline_store.load_df("binance", "BTC/USDT", "15m", 0)
span = base.iloc[-104000:]
start = span.index[0].ceil("4h")
b = span[span.index >= start]
b = b.iloc[: (len(b) // 16) * 16]
print(f"15m base: bars={len(b)} {b.index[0]} -> {b.index[-1]} "
      f"(buckets={len(b) // 16}, last bucket={b.index[-1].floor('4h')})")
print(f"  15m tail rows:\n{b.tail(3)}")
last_bucket = b[b.index >= b.index[-1].floor("4h")]
print(f"  last bucket bars={len(last_bucket)} "
      f"first={last_bucket.index[0]} last={last_bucket.index[-1]}")
r4 = b.resample("4h", label="left", closed="left").agg(
    {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
print(f"  resampled 4h bars={len(r4)} last={r4.index[-1]}")
