"""A/B 结果聚合：每格 seed 中位数 + 成本墙缺口 + 是否有任何一格转正。

用法：python .optim/ab_summary.py [--json .optim/ab_tf_cost_results.json]
"""
import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MEDIAN_KEYS = [
    ("best_fitness", ("best_fitness",)),
    ("final_fitness", ("final_fitness",)),
    ("val_turnover", ("val", "turnover")),
    ("val_gross/根", ("val", "gross")),
    ("val_cost/根", ("val", "cost")),
    ("val_net/根", ("val", "net")),
    ("oos_turnover", ("oos", "turnover")),
    ("oos_gross/根", ("oos", "gross")),
    ("oos_cost/根", ("oos", "cost")),
    ("oos_ret", ("oos", "oos_ret")),
    ("rank_ic", ("oos", "rank_ic")),
    ("icir", ("oos", "icir")),
    ("quality", ("oos", "quality_fitness")),
    ("decay", ("decay",)),
    ("gap_oos", ("oos_gap", "gap")),
    ("cost_be_oos", ("oos", "cost_breakeven")),
]


def dig(row, path):
    cur = row
    for k in path:
        if cur is None:
            return None
        cur = cur.get(k) if isinstance(cur, dict) else None
    return cur


def med(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    return round(st.median(v), 6) if v else None


def fmt(v, nd=6):
    if v is None:
        return "—"
    if isinstance(v, float) and (abs(v) < 1e-3 and v != 0):
        return f"{v:.2e}"
    return f"{v:.{nd}g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=".optim/ab_tf_cost_results.json")
    args = ap.parse_args()
    blob = json.loads((ROOT / args.json).read_text(encoding="utf-8"))
    rows, proof = blob["rows"], blob["proof"]
    print(f"# {proof['symbol']}  frames={proof['frames']}  seeds={blob['seeds']}")
    print(f"# cfg 偏差键={proof['cfg_keys_deviating_from_engine']} "
          f"（逐字副本自证: {proof['cfg_engine_verbatim_copy_of']}）")
    order = [("15m", 0.002), ("15m", 0.0004), ("15m", 0.0),
             ("1h", 0.002), ("1h", 0.0004), ("1h", 0.0),
             ("4h", 0.002), ("4h", 0.0004), ("4h", 0.0),
             ("15m_5000", 0.002), ("15m_5000", 0.0004)]
    hdr = ["格（周期/cost）", "n"] + [k for k, _ in MEDIAN_KEYS] + [
        "net>0", "oos_ret>0", "valid", "best>0"]
    print("\n| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    detail = {}
    for tf, cost in order:
        sub = [r for r in rows if r["tf"] == tf and r["cost_per_turn"] == cost]
        if not sub:
            continue
        cells = [med([dig(r, p) for r in sub]) for _, p in MEDIAN_KEYS]
        n_net = sum(1 for r in sub if (dig(r, ("val", "net")) or 0) > 0)
        n_oos = sum(1 for r in sub if (dig(r, ("oos", "oos_ret")) or -9) > 0)
        n_val = sum(1 for r in sub if dig(r, ("oos", "valid")))
        n_best = sum(1 for r in sub if (dig(r, ("best_fitness",)) or -9) > 0)
        label = f"{tf}/{cost}"
        print("| " + " | ".join(
            [label, str(len(sub))] + [fmt(c) for c in cells]
            + [f"{n_net}/{len(sub)}", f"{n_oos}/{len(sub)}",
               f"{n_val}/{len(sub)}", f"{n_best}/{len(sub)}"]) + " |")
        detail[label] = {"n": len(sub), "median": dict(zip([k for k, _ in MEDIAN_KEYS], cells)),
                         "n_val_net_pos": n_net, "n_oos_ret_pos": n_oos,
                         "n_valid": n_val, "n_best_pos": n_best,
                         "per_seed": [{**{k: dig(r, p) for k, p in MEDIAN_KEYS},
                                       "seed": r["seed"], "wall_sec": r["wall_sec"]}
                                      for r in sorted(sub, key=lambda x: x["seed"])]}
    print("\n## 是否有任何一格转正（周期格，不含生产锚点行）")
    anypos = []
    for tf, c in order:
        if tf == "15m_5000":
            continue
        sub = [r for r in rows if r["tf"] == tf and r["cost_per_turn"] == c]
        n_net = sum(1 for r in sub if (r["val"]["net"] or 0) > 0)
        n_oos = sum(1 for r in sub if (r["oos"]["oos_ret"] or -9) > 0)
        if n_net or n_oos:
            anypos.append(f"{tf}/cost={c}: val_net>0 {n_net}/{len(sub)}，"
                          f"oos_ret>0 {n_oos}/{len(sub)}")
    print("  " + ("\n  ".join(anypos) if anypos else "全部为负"))
    print("\n## 每格明细（seed → best_fitness / val_net / oos_ret / rank_ic / cost_breakeven）")
    for tf, cost in order:
        sub = sorted([r for r in rows if r["tf"] == tf and r["cost_per_turn"] == cost],
                     key=lambda x: x["seed"])
        if not sub:
            continue
        print(f"\n### {tf} / cost={cost}（{len(sub)} seed）")
        for r in sub:
            print(f"  seed={r['seed']:<3d} best={r['best_fitness']:+.5f} "
                  f"val: turn={fmt(r['val']['turnover'])} gross={fmt(r['val']['gross'])} "
                  f"cost={fmt(r['val']['cost'])} net={fmt(r['val']['net'])} "
                  f"be={fmt(r['val']['cost_breakeven'])} | "
                  f"oos: turn={fmt(r['oos']['turnover'])} gross={fmt(r['oos']['gross'])} "
                  f"ret={fmt(r['oos']['oos_ret'])} ic={fmt(r['oos']['rank_ic'])} "
                  f"icir={fmt(r['oos']['icir'])} valid={r['oos']['valid']} "
                  f"gap={fmt(r['oos_gap']['gap'])} be={fmt(r['oos']['cost_breakeven'])} "
                  f"| {r['wall_sec']}s")
    print(f"\n## wall 时间（生产 300s 上限是否会截断）")
    ws = [r["wall_sec"] for r in rows]
    print(f"  min={min(ws)}s max={max(ws)}s median={st.median(ws)}s "
          f"（> 300s 的行数 = {sum(1 for w in ws if w > 300)}）")


if __name__ == "__main__":
    main()
