"""数据完整性审计：本地 klines.db 的 15m 与币安原生 4h 全区间逐桶比对。

结论用于判定：本地 15m 历史是否可信、哪些时间段脏、脏数据对 4h 结果的影响面。
只读（不写任何库）。
"""
import asyncio
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _c in (ROOT / "scripts" / "exp", ROOT / ".optim"):
    if (_c / "ab_tf_cost.py").is_file():
        sys.path.insert(0, str(_c))
        break

from backtest import kline_store                        # noqa: E402
from backtest.data_loader import _fetch_binance_public   # noqa: E402
from ab_tf_cost import resample                         # noqa: E402


async def fetch_native(tf: str, want: int, end_ms: int | None = None) -> pd.DataFrame:
    rows: list = []
    cur_end = end_ms
    while len(rows) < want:
        batch = await _fetch_binance_public("BTC/USDT", tf, None, min(1000, want - len(rows)),
                                            end_ms=cur_end)
        if not batch:
            break
        rows = list(batch) + rows
        cur_end = int(batch[0][0]) - 1
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp").astype(float)


async def main() -> None:
    raw = kline_store.load_df("binance", "BTC/USDT", "15m", 0)
    base = raw[raw.index >= raw.index[0].ceil("4h")]
    base = base.iloc[: (len(base) // 16) * 16]
    mine = resample(base, "4h")
    print(f"本地 15m {len(raw)} 根 → 对齐 {len(base)} 根 → 4h {len(mine)} 根 "
          f"{mine.index[0]} → {mine.index[-1]}")

    # 原生 4h 覆盖整个本地区间（endTime 向前翻页）
    nat = await fetch_native("4h", len(mine) + 50, end_ms=int(base.index[-1].timestamp() * 1000))
    common = nat.index.intersection(mine.index)
    print(f"原生 4h {len(nat)} 根 {nat.index[0]} → {nat.index[-1]}；重叠 {len(common)} 根")

    diffs = (nat.loc[common, ["open", "high", "low", "close", "volume"]]
             - mine.loc[common, ["open", "high", "low", "close", "volume"]]).abs()
    print("\n各列（重叠区）：完全相等桶数 / 总数、max、mean")
    for c in diffs.columns:
        s = diffs[c]
        print(f"  {c:7s} {int((s == 0).sum())}/{len(s)}  max={s.max():.6g}  mean={s.mean():.6g}")

    dirty = diffs[(diffs[["open", "high", "low", "close"]] > 1e-9).any(axis=1)]
    print(f"\nOHLC 不一致的桶：{len(dirty)}/{len(diffs)}（{len(dirty) / len(diffs):.1%}）")
    if len(dirty):
        idx = dirty.index
        # 连续块归并
        blocks, start, prev = [], idx[0], idx[0]
        for ts in idx[1:]:
            if (ts - prev) > pd.Timedelta("4h"):
                blocks.append((start, prev))
                start = ts
            prev = ts
        blocks.append((start, prev))
        print("不一致时间块（连续段）：")
        for a, b in blocks:
            n = len([t for t in idx if a <= t <= b])
            print(f"  {a} → {b}  ({n} 桶, 约 {(b - a).days + 1} 天)")
    # 分月统计脏桶比例
    if len(dirty):
        m = pd.Series(1, index=dirty.index).resample("ME").sum()
        tot = pd.Series(1, index=diffs.index).resample("ME").sum()
        print("\n按月脏桶比例：")
        for ts in tot.index:
            print(f"  {ts:%Y-%m}: {int(m.get(ts, 0))}/{int(tot[ts])} "
                  f"({m.get(ts, 0) / tot[ts]:.0%})")
    # 关键：最近 332 / 163 根（本轮实验的 OOS 窗）里脏桶占比
    for n in (163, 332, 367):
        tail = diffs.tail(n)
        bad = int((tail[["open", "high", "low", "close"]] > 1e-9).any(axis=1).sum())
        print(f"  最近 {n} 根 4h（OOS 窗）内 OHLC 脏桶 = {bad}/{len(tail)} ({bad / len(tail):.0%})")


asyncio.run(main())
