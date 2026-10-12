"""从证据库找"旧门拒绝 / 新门通过"的**真实**单元（以及反向单元），用于报告与测试选型。"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from gate_ms_9_evidence import rule_new, rule_old       # noqa: E402

store = json.load(gzip.open(ROOT / ".optim" / "_gate_ms_evidence.json.gz", "rt", encoding="utf-8"))
print("真实标签（正对照）单元上 旧门 vs 新门 的分歧：")
for lname, per_n in store["labels"].items():
    for n, blk in sorted(per_n.items(), key=lambda kv: int(kv[0])):
        rows = []
        for e in blk["positive"]:
            o, nw = rule_old(e), rule_new(e, 4.0, True)
            if o != nw:
                rows.append(f"    {e['factor']:16s} old={o} new={nw} IC={e['rank_ic']:+.4f} "
                            f"t={e['t_hac']:+.2f} icir={e['icir']:+.4f} usable={e['usable']} "
                            f"cons={e['consistency']} seg={e['seg']} wins={e['wins']}")
        if rows:
            print(f"  [{lname} n={n}]")
            print("\n".join(rows))
print("\n噪声单元上 新门放行 的样本（vol24，t4_fb）：")
for lname, per_n in store["labels"].items():
    for n, blk in sorted(per_n.items(), key=lambda kv: int(kv[0])):
        hits = [e for e in blk["null"] if rule_new(e, 4.0, True)]
        for e in hits:
            print(f"  [{lname} n={n}] {e['factor']:16s} shift={e['shift']:5d} "
                  f"IC={e['rank_ic']:+.4f} t={e['t_hac']:+.2f} icir={e['icir']:+.4f} "
                  f"usable={e['usable']} cons={e['consistency']} seg={e['seg']} wins={e['wins']}")
