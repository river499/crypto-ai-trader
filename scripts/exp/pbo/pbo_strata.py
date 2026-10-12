# -*- coding: utf-8 -*-
"""PBO 第 1c 步：可用样本分层明细（只读 trader.db）。

回答：到底有多少轮真的能用？按 symbol / status / data_source / 因子数 / 跨标 分层。
"""
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path


def _span(ts):
    a = datetime.fromisoformat(ts[0])
    b = datetime.fromisoformat(ts[-1])
    return str(b - a)


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
con = sqlite3.connect("file:%s?mode=ro" % (ROOT / "data/trader.db").as_posix(), uri=True)
con.row_factory = sqlite3.Row

rows = [dict(r) for r in con.execute(
    "SELECT * FROM evolve_rounds WHERE model='factor_miner' ORDER BY id")]
con.close()
for d in rows:
    try:
        d["factors"] = [str(f) for f in json.loads(d["selected_factors"] or "[]") if str(f).strip()]
    except ValueError:
        d["factors"] = []


def show(title, c):
    print("\n== %s ==" % title)
    for k, v in c.most_common():
        print("   %-28s %5d" % (k, v))


print("factor_miner 总行数 = %d" % len(rows))
show("按 data_source", Counter(r["data_source"] for r in rows))
show("按 symbol", Counter(r["symbol"] for r in rows))
show("按 timeframe", Counter(r["timeframe"] for r in rows))
show("按 status", Counter(r["status"] for r in rows))
show("按 fitness 是否为 0", Counter("fitness==0" if (r["fitness"] or 0) == 0 else "fitness!=0"
                                    for r in rows))
show("按 oos_ret 哨兵/零/非零", Counter(
    "None" if r["oos_ret"] is None else ("-9.0哨兵" if r["oos_ret"] == -9.0
                                         else ("0.0" if r["oos_ret"] == 0 else "非零"))
    for r in rows))
show("按 decay 哨兵/零/非零", Counter(
    "None" if r["decay"] is None else ("-9.0哨兵" if r["decay"] == -9.0
                                       else ("0.0" if r["decay"] == 0 else "非零"))
    for r in rows))
show("按因子个数", Counter(r["len"] if False else len(r["factors"]) for r in rows))
show("按是否含跨标因子", Counter("含跨标" if any("/" in f for f in r["factors"]) else "本标only"
                                 for r in rows))

usable = [r for r in rows if (r["fitness"] or 0) != 0 and r["factors"]]
print("\n== 可用（fitness!=0 且配方非空）n=%d 的分层 ==" % len(usable))
show("按 symbol", Counter(r["symbol"] for r in usable))
show("按 data_source", Counter(r["data_source"] for r in usable))
show("按 status", Counter(r["status"] for r in usable))
show("按因子个数", Counter(len(r["factors"]) for r in usable))
show("按是否含跨标", Counter("含跨标" if any("/" in f for f in r["factors"]) else "本标only"
                             for r in usable))
show("按 timeframe", Counter(r["timeframe"] for r in usable))
show("按 round_no 区段", Counter(
    "1997-2000" if r["round_no"] <= 2000 else
    "2001-2010" if r["round_no"] <= 2010 else
    "2011-2020" if r["round_no"] <= 2020 else
    "2021-2030" if r["round_no"] <= 2030 else "2031-2038" for r in usable))
print("\n  ts 范围: %s → %s" % (usable[0]["ts"], usable[-1]["ts"]))
print("  跨标明细：")
for r in usable:
    if any("/" in f for f in r["factors"]):
        print("     #%d %s fit=%s factors=%s" % (r["round_no"], r["symbol"], r["fitness"],
                                                 r["factors"]))

# 唯一配方
uniq = {}
for r in usable:
    uniq.setdefault(tuple(sorted(r["factors"])), []).append(r["round_no"])
print("\n  唯一配方数 = %d" % len(uniq))
print("  重复出现的配方：")
for k, v in uniq.items():
    if len(v) > 1:
        print("     rounds=%s n_f=%d %s" % (v, len(k), list(k)))

# 早期(clip bug 前后)分界
z = [r for r in rows if (r["fitness"] or 0) == 0]
print("\n  fitness==0 的轮数 = %d，round_no 范围 %s..%s" % (
    len(z), min(r["round_no"] for r in z), max(r["round_no"] for r in z)))
nz = [r for r in rows if (r["fitness"] or 0) != 0]
print("  fitness!=0 的轮数 = %d，round_no 范围 %s..%s" % (
    len(nz), min(r["round_no"] for r in nz), max(r["round_no"] for r in nz)))

# 覆盖的行情日历跨度（decisions）
print("\n== 关键时间事实 ==")
ts = [r["ts"] for r in usable]
print("  可用轮次 ts: %s → %s（跨度 %s）" % (ts[0], ts[-1], _span(ts)))
print("  全部轮次 ts: %s → %s" % (rows[0]["ts"], rows[-1]["ts"]))
