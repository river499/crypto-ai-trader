"""读上一轮 15m/1h/4h A/B 归档（.optim/ab_tf_cost_results*.json），供"此线终结"对照汇总。

只读，不改任何东西。输出：各 (timeframe, cost) 的 oos_ret/rank_ic/valid 的中位数与为正数。
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / ".optim" / "_de4h_tf_compare.txt"
L = []


def dig(d, *path):
    cur = d
    for k in path:
        cur = cur.get(k) if isinstance(cur, dict) else None
    return cur if isinstance(cur, (int, float)) else None


def med(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return None if not v else round(st.median(v), 4)


for fname in ("ab_tf_cost_results.json", "ab_tf_cost_results_ETH_USDT.json"):
    p = ROOT / ".optim" / fname
    if not p.is_file():
        L.append(f"[missing] {fname}")
        continue
    b = json.loads(p.read_text(encoding="utf-8"))
    rows = b.get("rows", [])
    L.append(f"== {fname}（{len(rows)} 行；proof={b.get('proof', {}).get('symbol')}）")
    if rows:
        L.append(f"   keys: {sorted(rows[0].keys())}")
    tfs = sorted({r.get("tf") for r in rows if r.get("tf")})
    for tf in tfs:
        for cost in sorted({r.get("cost_per_turn") for r in rows if r.get("tf") == tf},
                           reverse=True):
            sub = [r for r in rows if r.get("tf") == tf and r.get("cost_per_turn") == cost]
            if not sub:
                continue
            oos = [dig(r, "oos", "oos_ret") for r in sub]
            ric = [dig(r, "oos", "rank_ic") for r in sub]
            val = [dig(r, "val", "net") for r in sub]
            L.append(f"  {tf:4s} cost={cost:<7} n={len(sub):<3d} "
                     f"oos_ret 中位={med(oos)} 为正 "
                     f"{sum(1 for x in oos if x and x > 0)}/{len(oos)}｜"
                     f"rank_ic 中位={med(ric)}｜val_net 中位={med(val)}")
L.append("")
L.append("注：这些是**旧选择机制**下的读数（归档于上一轮），仅作「与 4h 的横向对照」；")
L.append("4h 的决定性复检见 .optim/de4h_summary.txt（nested + 选择外口径）。")
OUT.write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
