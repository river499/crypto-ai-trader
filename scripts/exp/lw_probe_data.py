"""探路：本地 15m 覆盖 + 项目取数路径（币安公开数据域）是否可用。

只读探针：不写 klines.db（直接调 _fetch_binance_public 取回，不落库）。
"""
import asyncio
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backtest import kline_store  # noqa: E402

print("=== 1) 本地 klines.db 覆盖（只读） ===")
for s in kline_store.all_series():
    if s["symbol"] in ("BTC/USDT", "ETH/USDT") and s["timeframe"] in ("15m", "4h"):
        days = (pd.Timestamp(s["end"]) - pd.Timestamp(s["start"])).total_seconds() / 86400
        print(f"  {s['symbol']:9s} {s['timeframe']:4s} {s['count']:6d} 根 "
              f"{s['start'][:16]} → {s['end'][:16]}  ≈{days:.0f} 天  "
              f"→ 4h {s['count'] // 16 if s['timeframe'] == '15m' else s['count']} 根")

print("\n=== 2) 项目取数路径探活（_fetch_binance_public，免代理直连） ===")
from backtest.data_loader import _fetch_binance_public  # noqa: E402


async def probe():
    for tf, limit, since_ms in (("15m", 5, None), ("4h", 5, None)):
        t0 = time.time()
        try:
            rows = await _fetch_binance_public("BTC/USDT", tf, since_ms, limit)
            span = (f"{pd.to_datetime(rows[0][0], unit='ms', utc=True)} → "
                    f"{pd.to_datetime(rows[-1][0], unit='ms', utc=True)}") if rows else "-"
            print(f"  {tf}: OK  {len(rows)} 根  {span}  ({time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            print(f"  {tf}: FAIL ({type(e).__name__}) {e}  ({time.time() - t0:.1f}s)")

    # 原生 4h 一次请求能拿多少（用于与重采样交叉验证）
    t0 = time.time()
    try:
        rows = await _fetch_binance_public("BTC/USDT", "4h", None, 1000)
        d0 = pd.to_datetime(rows[0][0], unit="ms", utc=True)
        d1 = pd.to_datetime(rows[-1][0], unit="ms", utc=True)
        print(f"  原生 4h limit=1000: OK {len(rows)} 根 {d0} → {d1} "
              f"≈{(d1 - d0).days} 天 ({time.time() - t0:.1f}s)")
    except Exception as e:  # noqa: BLE001
        print(f"  原生 4h limit=1000: FAIL ({type(e).__name__}) {e}")


asyncio.run(probe())
