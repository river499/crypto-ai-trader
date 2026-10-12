# -*- coding: utf-8 -*-
"""样本分层统计（写文档用，只读）。"""
import json
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
con = sqlite3.connect("file:%s?mode=ro" % (ROOT / "data/trader.db").as_posix(), uri=True)
con.row_factory = sqlite3.Row
rows = [dict(r) for r in con.execute(
    "SELECT round_no, ts, symbol, timeframe, data_source, fitness, oos_ret, decay,"
    " status, selected_factors FROM evolve_rounds WHERE model='factor_miner' ORDER BY id")]
con.close()
for d in rows:
    try:
        d["factors"] = [str(f) for f in json.loads(d["selected_factors"] or "[]")
                        if str(f).strip()]
    except ValueError:
        d["factors"] = []

print("factor_miner 总行数 = %d" % len(rows))
print("  按 status: %s" % dict(Counter(r["status"] for r in rows)))
print("  按 symbol: %s" % dict(Counter(r["symbol"] for r in rows)))
print("  按 timeframe: %s" % dict(Counter(r["timeframe"] for r in rows)))
print("  按 data_source: %s" % dict(Counter(r["data_source"] for r in rows)))
print("  按 因子数: %s" % dict(Counter(len(r["factors"]) for r in rows)))
print("  按 是否含跨标: %s" % dict(Counter(
    "含跨标" if any("/" in f for f in r["factors"]) else "本标only" for r in rows)))
print("  fitness==0 行数 = %d" % sum(1 for r in rows if (r["fitness"] or 0) == 0))
print("  fitness!=0 行数 = %d" % sum(1 for r in rows if (r["fitness"] or 0) != 0))
print("  fitness!=0 且 配方非空 = %d" % sum(
    1 for r in rows if (r["fitness"] or 0) != 0 and r["factors"]))
print("  fitness!=0 且 配方为空 = %d (rollback)" % sum(
    1 for r in rows if (r["fitness"] or 0) != 0 and not r["factors"]))
nz = [r for r in rows if (r["fitness"] or 0) != 0]
print("\nfitness!=0 明细（%d 行）：" % len(nz))
print("%-6s %-9s %-10s %-6s %6s %10s %10s  %s" % (
    "round", "symbol", "status", "n_f", "含跨标", "fitness", "oos_ret", "ts"))
for r in sorted(nz, key=lambda x: x["round_no"]):
    print("%-6d %-9s %-10s %-6d %6s %10.4f %10.5f  %s" % (
        r["round_no"], r["symbol"], r["status"], len(r["factors"]),
        "Y" if any("/" in f for f in r["factors"]) else "-",
        r["fitness"], r["oos_ret"] or 0.0, r["ts"]))

print("\n按 status × timeframe 交叉（fitness!=0）：")
print(" ", dict(Counter((r["status"], r["timeframe"]) for r in nz)))
print("按 symbol（fitness!=0 且配方非空）：")
print(" ", dict(Counter(r["symbol"] for r in nz if r["factors"])))
print("\n结论分界：round_no <= 1996 的 %d 行 fitness 全为 0" % sum(
    1 for r in rows if r["round_no"] <= 1996))
