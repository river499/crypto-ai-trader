"""de4h_results.json 的二次分析（写文档用）：B2↔C 关系、成本分解、窗口嵌套检查。

回答三件事：
  1) **B2（选择外）能不能预测 C（真正的 OOS）？**——若不能，"用 B2 做选择"这条下一轮
     建议也不成立；若能，是可用的中间量。
  2) **成本是不是"没有边缘"的原因？**——用 cost=0.0 与 0.002 的 C 中位对照（零成本下仍负
     ⇒ 不是成本问题，是信号问题）。
  3) **ctl 的正值是不是短窗/嵌套效应？**——显式给出各窗的 OOS 日历区间，检查 ctl 的 OOS
     是否被 era4/full 的 OOS **包含**（同一段行情在不同窗框下的读数差）。
"""
import json
import statistics as st
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BLOB = json.loads((ROOT / ".optim" / "de4h_results.json").read_text(encoding="utf-8"))
TXT = ROOT / ".optim" / "de4h_analyze.txt"
L = []


def say(s=""):
    print(s)
    L.append(str(s))


def med(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return None if not v else round(st.median(v), 4)


def rank(v):
    n = len(v)
    order = sorted(range(n), key=lambda i: v[i])
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spear(x, y):
    if len(x) < 4:
        return None
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return None if dx == 0 or dy == 0 else round(num / (dx * dy), 3)


runs = BLOB["runs"]
say(f"# de4h 二次分析（{len(runs)} 次运行；source={BLOB['source']}）")
say("")
say("## 1) B2（选择外）vs C（OOS）：同一批 nested 运行内，B2 能否预测 C")
say("")
say("| 窗 | cost | n | B2 中位 | C 中位 | Spearman(B2, C) | 同号率 |")
say("|---|---|---|---|---|---|---|")
for frame in BLOB["frames"]:
    for cost in BLOB["costs"]:
        rows = [r for r in runs if r["frame"] == frame and r["nested"]
                and r["cost"] == cost and r["B2"] is not None]
        if not rows:
            continue
        b2 = [r["B2"] for r in rows]
        C = [r["oos_ret"] for r in rows]
        same = sum(1 for a, b in zip(b2, C) if (a > 0) == (b > 0))
        say(f"| {frame} | {cost} | {len(rows)} | {med(b2)} | {med(C)} | "
            f"{spear(b2, C)} | {same}/{len(rows)} |")
say("")
say("## 2) 成本分解（C 的 oos_ret 中位；零成本仍负 ⇒ 不是成本问题）")
say("")
say("| 窗 | 臂 | c=0.0 | c=0.0004 | c=0.002 |")
say("|---|---|---|---|---|")
for frame in BLOB["frames"]:
    for nested in (True, False):
        cells = []
        for cost in (0.0, 0.0004, 0.002):
            rows = [r for r in runs if r["frame"] == frame and r["nested"] is nested
                    and r["cost"] == cost]
            cells.append(str(med([r["oos_ret"] for r in rows])) if rows else "n/a")
        say(f"| {frame} | {'nested' if nested else 'legacy'} | " + " | ".join(cells) + " |")
say("")
say("## 3) 窗口嵌套检查：ctl 的 OOS 是否被更大窗的 OOS 包含（同一段行情，不同窗框）")
say("")
from de4h_data import load_frames                                  # noqa: E402
frames, _proof = load_frames("native")
for name, f in frames.items():
    n = len(f)
    n_train = max(200, int(n * 0.6))
    n_val = min(n - 30, max(n_train + 100, int(n * 0.8)))
    say(f"- {name}: OOS=[{f.index[n_val]}, {f.index[-1]}]（{n - n_val} 根 ≈ "
        f"{(f.index[-1] - f.index[n_val]).days} 天）；val=[{f.index[n_train]}, "
        f"{f.index[n_val]}]")
say("")
ctl = frames["ctl"]
for name in ("era4", "full"):
    f = frames[name]
    n = len(f)
    n_train = max(200, int(n * 0.6))
    n_val = min(n - 30, max(n_train + 100, int(n * 0.8)))
    oos = f.index[n_val:]
    inside = sum(1 for ts in ctl.index if ts in set(oos))
    say(f"- ctl 全部 {len(ctl)} 根中，落在 {name} 的 OOS 内的有 {inside} 根"
        f"（{inside / len(ctl):.1%}）")
say("")
say("## 4) 逐窗 B2/C 符号汇总（cost=0.002，nested）")
say("")
pos_b2 = pos_c = tot = 0
for frame in BLOB["frames"]:
    rows = [r for r in runs if r["frame"] == frame and r["nested"] and r["cost"] == 0.002]
    if not rows:
        continue
    b2, C = med([r["B2"] for r in rows]), med([r["oos_ret"] for r in rows])
    tot += 1
    pos_b2 += int(b2 is not None and b2 > 0)
    pos_c += int(C is not None and C > 0)
    gate = sum(1 for r in rows if r["gate"]["valid"])
    say(f"- {frame}: B2 {b2:+} | C {C:+} | 门通过 {gate}/{len(rows)} | "
        f"rank_ic 中位 {med([r['gate']['rank_ic'] for r in rows])}")
say(f"- **合计：B2 为正的窗 {pos_b2}/{tot}；C 为正的窗 {pos_c}/{tot}**")
say("")
say("## 5) 轮内分布与胜出边际（cost=0.002，nested）：赢家是从多宽的分布里挑出来的")
say("")
for frame in BLOB["frames"]:
    rows = [r for r in runs if r["frame"] == frame and r["nested"] and r["cost"] == 0.002]
    if not rows:
        continue
    say(f"- {frame}: 轮内 min={med([r['disc'].get('min') for r in rows])} "
        f"中位={med([r['disc'].get('median') for r in rows])} "
        f"max={med([r['disc'].get('max') for r in rows])} "
        f"σ={med([r['disc'].get('std') for r in rows])} "
        f"胜出边际={med([r['disc'].get('winner_margin') for r in rows])}")
say("")
say("## 6) 三口径排序（曲线 vs B2 vs C；曲线≥B2≥C 的窗数）")
say("")
ladder = 0
tot2 = 0
for frame in BLOB["frames"]:
    rows = [r for r in runs if r["frame"] == frame and r["nested"] and r["cost"] == 0.002]
    if not rows:
        continue
    cu = med([r["curve_fitness"] for r in rows])
    b2 = med([r["B2"] for r in rows])
    C = med([r["oos_ret"] for r in rows])
    tot2 += 1
    ok = (cu is not None and b2 is not None and C is not None and cu >= b2 >= C)
    ladder += int(ok)
    say(f"- {frame}: 曲线 {cu:+} ≥ B2 {b2:+} ≥ C {C:+} ? {ok}")
say(f"- **满足 曲线≥B2≥C 的窗 {ladder}/{tot2}**")
TXT.write_text("\n".join(L), encoding="utf-8")
say(f"\n→ {TXT}")
