"""拉取 OKX 永续合约资金费历史并缓存（供回测 funding_series 使用）。

用法：
    python scripts/fetch_funding_history.py                       # 默认 BTC-USDT-SWAP 全历史
    python scripts/fetch_funding_history.py --inst ETH-USDT-SWAP
    python scripts/fetch_funding_history.py --inst BTC-USDT-SWAP --since 2019-01-01

要点：
- 走仓库统一代理通道（`ccxt_async_proxy_cfg` 注入 config.yaml 的 proxy_url，SOCKS5 也可）；
- 缓存到 `data/funding/<exchange>_<instId>.json`：{"inst":..., "fetched_at":..., "rows":[[ts_ms, rate], ...]}；
- 只取公开市场数据（无需 API Key）；OKX 单次上限 100 条，8h 一次 ⇒ 每年约 1095 条，需分页；
- 重复运行会增量续拉（从缓存最后一条之后开始）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import ccxt_async_proxy_cfg, settings   # noqa: E402  (需先设 sys.path)

CACHE_DIR = ROOT / "data" / "funding"
PAGE_LIMIT = 100
EIGHT_HOURS_MS = 8 * 3600 * 1000


def _cache_path(exchange_id: str, inst: str) -> Path:
    return CACHE_DIR / f"{exchange_id}_{inst.replace('/', '-')}.json"


def _load_rows(path: Path) -> list[list[float]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [[int(r[0]), float(r[1])] for r in data.get("rows", [])]
    except Exception:  # noqa: BLE001
        return []


async def fetch(inst: str, since_ms: int, exchange_id: str = "okx") -> list[list[float]]:
    import ccxt.async_support as ccxt

    cfg: dict = {"enableRateLimit": True}
    cfg.update(ccxt_async_proxy_cfg(getattr(settings, "proxy_url", None)))
    ex_cls = getattr(ccxt, exchange_id, None)
    if ex_cls is None:
        raise SystemExit(f"ccxt 不支持交易所 {exchange_id}")
    ex = ex_cls(cfg)
    rows: list[list[float]] = []
    try:
        cursor = since_ms
        while True:
            batch = await ex.fetch_funding_rate_history(inst, since=cursor, limit=PAGE_LIMIT)
            if not batch:
                break
            for item in batch:
                ts = int(item.get("timestamp") or 0)
                rate = item.get("fundingRate")
                if ts and rate is not None:
                    rows.append([ts, float(rate)])
            last_ts = int(batch[-1].get("timestamp") or 0)
            if len(batch) < PAGE_LIMIT or last_ts <= cursor:
                break
            cursor = last_ts + 1
            if len(rows) % 1000 < PAGE_LIMIT:      # 少量进度输出
                print(f"  ...已取 {len(rows)} 条（{batch[-1].get('datetime')}）", flush=True)
    finally:
        await ex.close()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="拉取资金费历史并缓存")
    ap.add_argument("--inst", default="BTC-USDT-SWAP", help="OKX 合约 instId（如 BTC-USDT-SWAP）")
    ap.add_argument("--exchange", default="okx")
    ap.add_argument("--since", default="2019-01-01", help="起始日期 YYYY-MM-DD（默认 2019-01-01）")
    ap.add_argument("--full", action="store_true", help="忽略缓存，全量重拉")
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(args.exchange, args.inst)
    rows = [] if args.full else _load_rows(path)
    since_ms = int(time.mktime(time.strptime(args.since, "%Y-%m-%d")) * 1000)
    if rows:
        since_ms = max(since_ms, int(rows[-1][0]) + EIGHT_HOURS_MS)
        print(f"[funding] 缓存 {len(rows)} 条，从 {since_ms} 续拉")
    new_rows = asyncio.run(fetch(args.inst, since_ms, args.exchange))
    merged = {int(r[0]): float(r[1]) for r in rows}
    for ts, rate in new_rows:
        merged[int(ts)] = float(rate)
    out = sorted(merged.items())
    payload = {"inst": args.inst, "exchange": args.exchange, "fetched_at": int(time.time()),
               "rows": [[ts, rate] for ts, rate in out]}
    path.write_text(json.dumps(payload), encoding="utf-8")
    if out:
        rates = [r for _, r in out]
        pos = sum(1 for r in rates if r > 0) / len(rates)
        print(f"[funding] {args.inst}: 共 {len(out)} 条 → {path}")
        print(f"[funding] 费率区间 [{min(rates)*100:.4f}%, {max(rates)*100:.4f}%]/8h，"
              f"正费率占比 {pos*100:.1f}%，均值 {sum(rates)/len(rates)*100:.4f}%")
        print(f"[funding] 时间范围 {out[0][0]} ~ {out[-1][0]}（ms）")
    else:
        print("[funding] 未取到数据（网络/代理不可达或参数有误）；空缓存已写入占位")
    return 0 if out else 1


if __name__ == "__main__":
    raise SystemExit(main())
