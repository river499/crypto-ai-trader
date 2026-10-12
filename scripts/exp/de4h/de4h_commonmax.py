"""补充口径：最大零重叠公共窗（比 last163 更长）上的收益中位，作为稳健性对照。"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
B = json.loads((ROOT / ".optim" / "de4h_results.json").read_text(encoding="utf-8"))
L = []


def med(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return None if not v else round(st.median(v), 4)


L.append("# 最大零重叠公共窗（阶梯里通过的最大 size）上的收益中位")
L.append("")
L.append("| 窗 | 公共窗 | 臂 | cost | 该窗中位（为正） | B2 中位 | C(oos_ret) 中位 |")
L.append("|---|---|---|---|---|---|---|")
for frame, w in B["windows"].items():
    lo, hi = w["windows"]["common_max"]
    size = hi - lo
    for nested in (True, False):
        for cost in (0.002, 0.0004, 0.0):
            rows = [r for r in B["runs"] if r["frame"] == frame and r["nested"] is nested
                    and r["cost"] == cost]
            if not rows:
                continue
            key = f"last{size}" if f"last{size}" in rows[0]["rets"] else "common_max"
            v = [r["rets"].get(key) for r in rows]
            L.append(f"| {frame} | [{lo},{hi}]={size} 根 | "
                     f"{'nested' if nested else 'legacy'} | {cost} | "
                     f"{med(v)} ({sum(1 for x in v if x and x > 0)}/{len(v)}) | "
                     f"{med([r['B2'] for r in rows])} | "
                     f"{med([r['oos_ret'] for r in rows])} |")
L.append("")
L.append("注：long/ctl 的公共窗受「两臂都零重叠」限制（ctl 只 163 根）；"
         "长窗上公共窗可达 2000 根，读数与 C 同向（均负）。")
(ROOT / ".optim" / "_de4h_commonmax.txt").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
