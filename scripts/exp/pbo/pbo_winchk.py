# -*- coding: utf-8 -*-
"""窗口终点语义核查：end_ms 到底切到哪里？DROP_UNCLOSED 是否吃掉了窗口？"""
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import logging  # noqa: E402
logging.basicConfig(level=logging.ERROR)
from backtest import kline_store  # noqa: E402

print("DB 覆盖：")
for s in ("BTC/USDT", "ETH/USDT", "SOL/USDT"):
    c = kline_store.coverage("binance", s, "15m")
    print("   %-9s count=%d  %s → %s" % (
        s, c["count"],
        datetime.fromtimestamp(c["min_ts"] / 1000, timezone.utc),
        datetime.fromtimestamp(c["max_ts"] / 1000, timezone.utc)))

END = 1786508700000
print("\n（下方 END 是历史遗留的错误常量，保留仅作对照：它其实落在 2026-08-12）")
print("END = %d -> %s UTC" % (END, datetime.fromtimestamp(END / 1000, timezone.utc)))
for label, kw in (("无 end_ms", {}), ("end_ms=END(错)", {"end_ms": END})):
    d = kline_store.load_df("binance", "BTC/USDT", "15m", 5000, **kw)
    print("  %-16s n=%d  %s → %s" % (label, len(d), d.index[0], d.index[-1]))

print("\n各窗口终点实测（正确毫秒值由 ISO 现算）：")
import pbo_run  # noqa: E402
for iso in ("2026-10-11T08:00:00", "2026-10-11T20:00:00", "2026-10-12T00:00:00",
            pbo_run.WINDOW_END_ISO, "2026-10-12T06:00:00"):
    e = pbo_run.epoch_ms(iso)
    d = kline_store.load_df("binance", "BTC/USDT", "15m", 5000, end_ms=e)
    print("  %-22s (%d) n=%d  %s → %s" % (iso, e, len(d), d.index[0], d.index[-1]))
