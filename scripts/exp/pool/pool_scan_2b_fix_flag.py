"""就地修正已落盘结果里的 `gross_gt_cost`：改为按**落盘后**的 gross/cost 判定。

为什么需要：初版 `gross_gt_cost` 在四舍五入前判定（bool(gross > cost)），而两个数
各自按 1e-8 落盘 ⇒ 有 428 个单元出现自相矛盾的显示（flag=True 但 gross==cost）。
本脚本把这 428 行的 flag 重算成与落盘数字一致（定义改为"落盘数字下 gross > cost"），
并在文件 meta 里记账。**不改任何数值**。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCAN = ROOT / ".optim" / "pool_scan_results.json"


def main() -> None:
    payload = json.loads(SCAN.read_text(encoding="utf-8"))
    rows = payload["rows"]
    n_fix = 0
    for r in rows:
        want = bool(r["gross"] > r["cost"])
        if r["gross_gt_cost"] != want:
            r["gross_gt_cost"] = want
            n_fix += 1
    payload["meta"]["gross_gt_cost_fixup"] = {
        "n_fixed": n_fix,
        "reason": "初版 flag 在 round(.,8) 之前判定；改为按落盘后的 gross/cost 判定",
    }
    SCAN.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"修正 {n_fix} 行 → {SCAN}")


if __name__ == "__main__":
    main()
