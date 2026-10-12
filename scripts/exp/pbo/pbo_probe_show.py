# -*- coding: utf-8 -*-
"""PBO 第 0b 步：读取 pbo_probe_out.json，只打印关键摘要（分行，避免超长截断）。"""
import json
from pathlib import Path

P = Path(__file__).resolve().parent / "pbo_probe_out.json"
d = json.loads(P.read_text(encoding="utf-8"))


def sec(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


sec("trader.db 表 / 行数")
print(d["trader_db_counts"])

sec("evolve_rounds 字段")
print(d.get("evolve_rounds_cols"))

sec("evolve_rounds 按 model+status")
for r in d.get("evolve_rounds_by_model_status", []):
    print("   ", r)

sec("fitness 分层")
for k in ("evolve_rounds_all", "evolve_rounds_fitness_not_zero", "evolve_rounds_fitness_gt0"):
    print(f"  {k}: {d.get(k)}")

sec("ts / round_no 范围")
print(d.get("evolve_rounds_ts_range"))

sec("factor_miner 可用（fitness<>0）条数")
print(d.get("factor_miner_usable_n"))

sec("klines 表")
print(d.get("klines_db_tables"))
print(d.get("klines_db_schema"))

sec("klines symbol x timeframe")
for r in d.get("klines_symbol_tf", []):
    print("   ", r)

sec("factor_miner 可用行明细")
for r in d.get("factor_miner_usable", []):
    print("   ", json.dumps(r, ensure_ascii=False))

sec("尾部样例")
for r in d.get("evolve_rounds_sample_tail", []):
    print("   ", json.dumps(r, ensure_ascii=False))
