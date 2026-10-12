# -*- coding: utf-8 -*-
"""PBO 体检 - 第 0 步：只读探查 trader.db / klines.db 结构与样本量。

只读：sqlite3 以 mode=ro 打开，绝不写入。
"""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def ro(db):
    return sqlite3.connect("file:%s?mode=ro" % db.as_posix(), uri=True)


def main():
    rep = {}

    # ---------- trader.db ----------
    db = ROOT / "data" / "trader.db"
    con = ro(db)
    cur = con.cursor()
    tabs = [r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    rep["trader_db_tables"] = tabs

    schema = {}
    for t in tabs:
        try:
            schema[t] = [dict(cid=r[0], name=r[1], type=r[2], notnull=r[3], pk=r[5])
                         for r in cur.execute("PRAGMA table_info(%s)" % t)]
        except Exception as e:  # noqa: BLE001
            schema[t] = "ERR %s" % e
    rep["trader_db_schema"] = schema

    counts = {}
    for t in tabs:
        try:
            counts[t] = cur.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]
        except Exception as e:  # noqa: BLE001
            counts[t] = "ERR %s" % e
    rep["trader_db_counts"] = counts

    # evolve_rounds 分层
    if "evolve_rounds" in tabs:
        cols = [r[1] for r in cur.execute("PRAGMA table_info(evolve_rounds)")]
        rep["evolve_rounds_cols"] = cols
        strat = cur.execute(
            "SELECT model, status, COUNT(*) FROM evolve_rounds "
            "GROUP BY model, status ORDER BY model, status").fetchall()
        rep["evolve_rounds_by_model_status"] = [list(r) for r in strat]

        # fitness != 0 统计
        for label, cond in [
            ("all", "1=1"),
            ("fitness_not_zero", "fitness IS NOT NULL AND fitness <> 0"),
            ("fitness_gt0", "fitness IS NOT NULL AND fitness > 0"),
        ]:
            rows = cur.execute(
                "SELECT model, COUNT(*) FROM evolve_rounds WHERE %s GROUP BY model "
                "ORDER BY model" % cond).fetchall()
            rep["evolve_rounds_%s" % label] = [list(r) for r in rows]

        # 时间范围
        rep["evolve_rounds_ts_range"] = cur.execute(
            "SELECT MIN(ts), MAX(ts), MIN(round_no), MAX(round_no) FROM evolve_rounds"
        ).fetchone()

        # 5 行样例（含 selected_factors）
        sample = cur.execute(
            "SELECT round_no, model, symbol, fitness, oos_ret, decay, position_ratio,"
            " status, selected_factors, ts FROM evolve_rounds "
            "ORDER BY round_no DESC LIMIT 8").fetchall()
        rep["evolve_rounds_sample_tail"] = [list(r) for r in sample]

        # 非零 fitness 且 factor_miner 的所有行
        fm = cur.execute(
            "SELECT round_no, symbol, fitness, oos_ret, decay, position_ratio, status,"
            " selected_factors, ts FROM evolve_rounds "
            "WHERE model='factor_miner' AND fitness IS NOT NULL AND fitness<>0 "
            "ORDER BY round_no").fetchall()
        rep["factor_miner_usable_n"] = len(fm)
        rep["factor_miner_usable"] = [list(r) for r in fm]

    con.close()

    # ---------- klines.db ----------
    kdb = ROOT / "data" / "klines.db"
    con2 = ro(kdb)
    cur2 = con2.cursor()
    ktabs = [r[0] for r in cur2.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    rep["klines_db_tables"] = ktabs
    kschema = {}
    for t in ktabs:
        try:
            kschema[t] = [r[1] for r in cur2.execute("PRAGMA table_info(%s)" % t)]
        except Exception as e:  # noqa: BLE001
            kschema[t] = "ERR %s" % e
    rep["klines_db_schema"] = kschema
    for t in ktabs:
        try:
            rep["klines_count_%s" % t] = cur2.execute(
                "SELECT COUNT(*) FROM %s" % t).fetchone()[0]
        except Exception as e:  # noqa: BLE001
            rep["klines_count_%s" % t] = "ERR %s" % e
    if "klines" in ktabs:
        rep["klines_symbol_tf"] = [list(r) for r in cur2.execute(
            "SELECT symbol, timeframe, COUNT(*), MIN(ts), MAX(ts) FROM klines "
            "GROUP BY symbol, timeframe ORDER BY symbol, timeframe")]
    con2.close()

    (OUT / "pbo_probe_out.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2, default=str)[:20000])


if __name__ == "__main__":
    sys.exit(main())
