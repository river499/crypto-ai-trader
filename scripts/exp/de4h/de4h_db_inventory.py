"""库内清单（只读）：klines.db 里有哪些 (symbol, timeframe)、根数、起止。

决定 4h 数据来源：原生 4h（若有）优先做交叉验证；15m 用于重采样 + 桶完整性自证。
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
DB = ROOT / "data" / "klines.db"
OUT = ROOT / ".optim" / "_de4h_db_inventory.txt"
L = []


def say(s=""):
    print(s)
    L.append(str(s))


con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
tables = [r[0] for r in con.execute(
    "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
say(f"[db] {DB} 表={tables}")
for t in tables:
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})").fetchall()]
    n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    say(f"  - {t}: rows={n} cols={cols[:12]}")
    if n and "symbol" in cols and "timeframe" in cols:
        tcol = "ts" if "ts" in cols else ("timestamp" if "timestamp" in cols else None)
        if tcol is None:
            say("    找不到时间列")
            continue
        try:
            rows = con.execute(
                f"SELECT symbol, timeframe, COUNT(*), MIN({tcol}), MAX({tcol}) "
                f"FROM {t} GROUP BY symbol, timeframe ORDER BY symbol, timeframe"
            ).fetchall()
        except sqlite3.Error as e:  # noqa: BLE001
            say(f"    分组失败: {e}")
            continue
        for sym, tf, c, mn, mx in rows:
            unit = "ms" if float(mx) > 1e11 else "s"
            say(f"    {sym:9s} {tf:4s} n={c:<8d} "
                f"{pd.to_datetime(mn, unit=unit, utc=True)} → "
                f"{pd.to_datetime(mx, unit=unit, utc=True)}")
con.close()
OUT.write_text("\n".join(L), encoding="utf-8")
