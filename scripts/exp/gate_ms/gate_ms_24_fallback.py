"""兜底策略标定：多尺度不可用时，"退回旧 icir"(fb=True) vs "只用显著性层"(fb=False)。

最终显著性阈值 t=6.0 + 多尺度路径 |IC|≥0.10；两个网格的全部 23,808 个噪声单元 + 正对照。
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


def rule_final(e, fallback=True, level_ic=0.10, t_min=6.0):
    if not rule_new(e, t_min, fallback):
        return False
    return not (e["usable"] and abs(e["rank_ic"]) < level_ic)


tot = {"old": 0, "fb": 0, "nofb": 0, "units": 0, "pos_fb": 0, "pos_nofb": 0, "pos": 0}
for H, name in ((24, "_gate_ms_evidence.json.gz"), (1, "_gate_ms_evidence_h1.json.gz")):
    store = json.load(gzip.open(ROOT / ".optim" / name, "rt", encoding="utf-8"))
    for lname, per_n in store["labels"].items():
        for n, blk in per_n.items():
            nu, po = blk["null"], blk["positive"]
            a = sum(1 for e in nu if rule_old(e))
            b = sum(1 for e in nu if rule_final(e, True))
            c = sum(1 for e in nu if rule_final(e, False))
            pa = sum(1 for e in po if rule_final(e, True))
            pb = sum(1 for e in po if rule_final(e, False))
            tot["old"] += a
            tot["fb"] += b
            tot["nofb"] += c
            tot["units"] += len(nu)
            tot["pos"] += len(po)
            tot["pos_fb"] += pa
            tot["pos_nofb"] += pb
            flag = "" if b <= a and c <= a else "  ← 新门更松"
            print(f"h={H:2d} {lname:7s} n={n:>6s} 单元={len(nu):4d} | 旧={a:4d} "
                  f"fb={b:3d} nofb={c:3d} | 正对照 旧口径? fb={pa:2d} nofb={pb:2d}{flag}")
print(f"\n合计：单元 {tot['units']}（正对照 {tot['pos']}）| 旧门 {tot['old']} "
      f"| 新(fb) {tot['fb']} | 新(nofb) {tot['nofb']} | 正对照 fb={tot['pos_fb']} nofb={tot['pos_nofb']}")
