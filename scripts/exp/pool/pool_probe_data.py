"""因子池能力扫描：数据探查（只读）。

输出 .optim/_pool_probe_data.txt：klines.db 里所有 (exchange, symbol, interval) 的行数/区间，
以及因子池清单（keys/categories）。
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

OUT = ROOT / ".optim" / "_pool_probe_data.txt"
DB = ROOT / "data" / "klines.db"


def main() -> None:
    lines: list[str] = []
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    tables = [r[0] for r in con.execute(
        "select name from sqlite_master where type='table' order by name")]
    lines.append(f"tables: {tables}")
    for t in tables:
        cols = [r[1] for r in con.execute(f"pragma table_info({t})")]
        lines.append(f"  {t} cols: {cols}")
    # 行数概览
    try:
        rows = con.execute(
            "select exchange, symbol, timeframe, count(*) n, min(ts) a, max(ts) b "
            "from klines group by exchange, symbol, timeframe order by symbol, timeframe"
        ).fetchall()
        lines.append("")
        lines.append(f"klines groups = {len(rows)}")
        for ex, sym, itv, n, a, b in rows:
            lines.append(f"  {ex:10s} {sym:12s} {itv:4s} n={n:8d}  [{a} -> {b}]")
    except Exception as e:  # noqa: BLE001
        lines.append(f"klines group query failed: {e!r}")
    con.close()

    from factors import library  # noqa: E402
    keys = library.factor_keys()
    lines.append("")
    lines.append(f"factor_keys = {len(keys)}")
    for f in library.list_factors():
        lines.append(f"  {f.key:16s} {f.category:12s} {f.name}  params={f.default_params}")
    lines.append("")
    lines.append(json.dumps([{"key": f.key, "category": f.category} for f in library.list_factors()],
                            ensure_ascii=False))
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
