"""t 阈值标定：t∈{4,5,6,8} 下的假阳性（圆移 label）与正对照（真实 label）通过数。

数据：.optim/_gate_ms_evidence_h{1,24}.json.gz（每个 (label,n) 744 个噪声单元 + 31 个真实单元）。
规则：与真门逐位一致（离线评估器已验证 0 不一致）。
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

TS = (4.0, 5.0, 6.0, 8.0)
for H in (24, 1):
    cand = [ROOT / ".optim" / f"_gate_ms_evidence_h{H}.json.gz",
            ROOT / ".optim" / "_gate_ms_evidence.json.gz"] if H == 24 else \
           [ROOT / ".optim" / f"_gate_ms_evidence_h{H}.json.gz"]
    path = next(p for p in cand if p.exists())
    store = json.load(gzip.open(path, "rt", encoding="utf-8"))
    for lname, per_n in store["labels"].items():
        print(f"\n=== h={H} label={lname} ===")
        print(f"{'n':>7s} {'units':>6s} | {'old':>10s} | " +
              " ".join(f"{'t>=' + str(t):>12s}" for t in TS) +
              " | 正对照（真实 label）通过数 / 最小|t|")
        for n, blk in sorted(per_n.items(), key=lambda kv: int(kv[0])):
            nu, po = blk["null"], blk["positive"]
            cells, pos_cells = [], []
            for t in TS:
                cells.append(f"{sum(1 for e in nu if rule_new(e, t, True)):5d}/{len(nu):<6d}")
                ps = [e for e in po if rule_new(e, t, True)]
                ts_min = (f"{min(abs(e['t_hac']) for e in ps):.2f}" if ps else "-")
                pos_cells.append(f"{len(ps):2d}/{len(po):<2d}({ts_min})")
            print(f"{n:>7s} {len(nu):6d} | {sum(1 for e in nu if rule_old(e)):5d}/{len(nu):<6d} | "
                  + " ".join(cells) + " | " + " ".join(pos_cells))
    # 正对照里 t∈[4,6) 的单元（抬阈值会丢掉的）
    lost = [(lname, n, e["factor"], e["rank_ic"], e["t_hac"])
            for lname, per_n in store["labels"].items() for n, blk in per_n.items()
            for e in blk["positive"] if rule_new(e, 4.0, True) and not rule_new(e, 6.0, True)]
    print(f"  抬阈值 4→6 会丢掉的真实单元：{len(lost)}")
    for r in lost:
        print("    " + str(r))
