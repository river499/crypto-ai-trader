# -*- coding: utf-8 -*-
"""写文档前的最后核对：当前 DB 轮次/可用样本/面板规模（数值只在这里读一次）。"""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pbo_run  # noqa: E402

con = sqlite3.connect("file:%s?mode=ro" % (ROOT / "data/trader.db").as_posix(), uri=True)
con.row_factory = sqlite3.Row
rows = [dict(r) for r in con.execute(
    "SELECT model, status, symbol, fitness, round_no, ts, selected_factors "
    "FROM evolve_rounds WHERE model='factor_miner' ORDER BY id")]
con.close()
for d in rows:
    try:
        d["factors"] = [str(f) for f in json.loads(d["selected_factors"] or "[]")
                        if str(f).strip()]
    except ValueError:
        d["factors"] = []

nz = [r for r in rows if (r["fitness"] or 0) != 0]
use = [r for r in nz if r["factors"]]
print("== DB 现状（本次分析快照）==")
print("factor_miner 总轮次 = %d   round_no %d..%d   ts %s → %s" % (
    len(rows), min(r["round_no"] for r in rows), max(r["round_no"] for r in rows),
    rows[0]["ts"], rows[-1]["ts"]))
print("fitness!=0        = %d   round_no %s" % (len(nz), sorted(r["round_no"] for r in nz)))
print("fitness!=0 且配方非空 = %d" % len(use))
print("  其中 本标only = %d   含跨标 = %d" % (
    sum(1 for r in use if not any("/" in f for f in r["factors"])),
    sum(1 for r in use if any("/" in f for f in r["factors"]))))
for sym in ("BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT", "XRP/USDT", "XAUT/USDT"):
    s = [r for r in use if r["symbol"] == sym]
    print("  %-10s %d 轮" % (sym, len(s)))
res = json.loads((Path(__file__).resolve().parent / "pbo_results.json").read_text("utf-8"))
print("\n== 面板 ==")
for sym in ("BTC/USDT", "ETH/USDT"):
    e = res["panels"][sym]["runs"]["eq|cost=0.002"]
    print("%-10s N=%d T=%d  窗口 %s → %s" % (
        sym, e["n_combos"], e["T"], res["panels"][sym]["window"][0],
        res["panels"][sym]["window"][1]))
print("\n窗口终点：%s (%d)" % (pbo_run.WINDOW_END_ISO, pbo_run.WINDOW_END_MS))
print("成本档：%s   S：%s   置换次数：%d" % (
    pbo_run.COST_RUNS, pbo_run.S_LIST, pbo_run.N_PERM))
