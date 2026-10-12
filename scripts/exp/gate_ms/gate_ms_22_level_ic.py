"""变体评估：在多尺度路径上追加"水平关系强度"下限 |rank_ic| ≥ 0.10 的收益/代价。

动机（留出集实测）：BTC-1h / h=24 / vol24 / n=80104 上，新门独有的 3 个伪回归单元
IC=0.0913~0.0999、t=6.27~6.97、一致性 1.0、分段 0.75（旧门只因 |icir|=0.073~0.088<0.1 拒绝，
是刀锋而非鲁棒）——单靠 t 阈值分不开，但"水平关系强度"能分开（真实波动率关系 IC≈0.4~0.6）。
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from gate_ms_9_evidence import rule_new, rule_old                   # noqa: E402


def rule_v(e: dict, t_min=6.0, level_ic=0.0, fallback=True) -> bool:
    """在 rule_new 之上追加：多尺度可用时点 IC 必须 ≥ level_ic（绝对值）。"""
    if not rule_new(e, t_min, fallback):
        return False
    if e["usable"] and abs(e["rank_ic"]) < level_ic:
        return False
    return True


TS = (6.0,)
for H, name in ((24, "_gate_ms_evidence.json.gz"), (1, "_gate_ms_evidence_h1.json.gz")):
    store = json.load(gzip.open(ROOT / ".optim" / name, "rt", encoding="utf-8"))
    for lname, per_n in store["labels"].items():
        print(f"\n=== h={H} label={lname} ===")
        print(f"{'n':>7s} | {'old':>9s} | " + " ".join(
            f"{'t6,IC>=' + str(li):>13s}" for li in (0.0, 0.10)) +
            " | 正对照通过数（t6 / t6+IC≥0.1）及被后者拒掉的单元")
        for n, blk in sorted(per_n.items(), key=lambda kv: int(kv[0])):
            nu, po = blk["null"], blk["positive"]
            cells = []
            for li in (0.0, 0.10):
                cells.append(f"{sum(1 for e in nu if rule_v(e, 6.0, li)):4d}/{len(nu):<7d}")
            p0 = [e for e in po if rule_v(e, 6.0, 0.0)]
            p1 = [e for e in po if rule_v(e, 6.0, 0.10)]
            lost = [f"{e['factor']}(IC={e['rank_ic']:+.3f})" for e in p0 if e not in p1]
            print(f"{n:>7s} | {sum(1 for e in nu if rule_old(e)):4d}/{len(nu):<4d} | "
                  + " ".join(cells) + f" | {len(p0):2d} / {len(p1):2d}  丢掉={lost[:6]}")
