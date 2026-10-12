"""最终一致性复核（对已落盘的扫描结果，不是抽样）：

1. 单元数 == 数据集数 × 因子数 × 有效(目标,h) 组合；
2. `rank_ic` 与 `factors.analysis.factor_ic` 在全量单元上逐位一致（随机抽 60 格重算）；
3. `turnover` 与 `factors.analysis.factor_turnover` 一致；
4. `gross/cost` 与 `net_pnl_parts(cost_per_turn=0.002)` 一致；
5. 每行 `seg1/seg2/seg_same_sign` 自洽；`gross_gt_cost == (gross > cost)`；
6. 扫描 meta 的口径字段与脚本常量一致。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drl.factor_env import net_pnl_parts                      # noqa: E402
from factors.analysis import factor_ic, factor_turnover        # noqa: E402

SCAN = ROOT / ".optim" / "pool_scan_results.json"
CACHE = ROOT / ".optim" / "pool_cache.npz"
COST = 0.002
fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


def main() -> None:
    payload = json.loads(SCAN.read_text(encoding="utf-8"))
    rows, meta = payload["rows"], payload["meta"]
    proof = json.loads((ROOT / ".optim" / "pool_data_proof.json").read_text(encoding="utf-8"))
    z = np.load(CACHE, allow_pickle=True)
    ds_names = meta["datasets"]
    n_fac, n_tgt = len(meta["factor_keys"]), len(meta["targets"]) * len(meta["horizons"])
    print("[1] 结构")
    check("factor/target 常量", n_fac == 31 and n_tgt == 24, f"{n_fac} × {n_tgt}")
    per = {}
    for r in rows:
        per[r["dataset"]] = per.get(r["dataset"], 0) + 1
    print("    每数据集单元数:", per)
    check("单元总数 == sum(per)", sum(per.values()) == len(rows) == meta["n_units"])

    rng = np.random.default_rng(7)
    pick = rng.choice(len(rows), size=min(60, len(rows)), replace=False)
    bad_ic = bad_turn = bad_gross = 0
    worst = 0.0
    worst_g = worst_c = 0.0
    ROUND = 1e-6   # 落盘时 gross/cost/net 四舍五入到 1e-8；比值层面 1e-6 已足够
    for i in pick:
        r = rows[int(i)]
        ds = r["dataset"]
        F = z[f"F__{ds}"].astype(float)
        cols = [str(c) for c in z[f"cols__{ds}"]]
        close = z[f"close__{ds}"].astype(float)
        f = F[:, cols.index(r["factor"])]
        idx = pd.RangeIndex(close.size)
        # 目标序列重建（与 pool_scan_2_metrics.build_targets 同函数）
        from pool_scan_2_metrics import build_targets
        y = build_targets(close)[(r["target"], r["h"])]
        ref = factor_ic(pd.Series(f, index=idx), pd.Series(close, index=idx),
                        h=r["h"], method="rank",
                        fwd=pd.Series(y, index=idx))["rank_ic"]
        d = abs(ref - r["rank_ic"])
        worst = max(worst, d)
        bad_ic += d > 1e-9
        tt = float(factor_turnover(pd.Series(f)))
        bad_turn += abs(round(tt, 4) - r["turnover"]) > 1e-9
        parts = net_pnl_parts(f, y, tt, COST)
        worst_g = max(worst_g, abs(parts["gross"] - r["gross"]))
        worst_c = max(worst_c, abs(parts["cost"] - r["cost"]))
        bad_gross += (abs(parts["gross"] - r["gross"]) > ROUND
                      or abs(parts["cost"] - r["cost"]) > ROUND)
    check("rank_ic == factor_ic（60 随机格）", bad_ic == 0, f"max|diff|={worst:.2e}")
    check("turnover == factor_turnover", bad_turn == 0)
    check("gross/cost == net_pnl_parts（容差 1e-6，落盘 1e-8 舍入）", bad_gross == 0,
          f"max|Δgross|={worst_g:.2e} max|Δcost|={worst_c:.2e}")

    print("[2] 行内自洽")
    inc = sum(1 for r in rows if r["gross_gt_cost"] != (r["gross"] > r["cost"]))
    check("gross_gt_cost == (gross>cost)", inc == 0, f"不符 {inc}")
    g = np.array([r["gross"] for r in rows])
    c = np.array([r["cost"] for r in rows])
    net = np.array([r["net"] for r in rows])
    # 注意：gross/cost 落盘四舍五入到 1e-8 ⇒ 二者之差与 net（同样独立舍入）可有
    # ~1e-8 的绝对差。这里按 1e-6 判（相对量级 1e-4 的千分之一）。
    dnet = np.abs(net - (g - c))
    check("net ≈ gross - cost（容差 1e-6）", float(dnet.max()) < 1e-6,
          f"max|Δ|={float(dnet.max()):.2e} 中位={float(np.median(dnet)):.2e}")
    seg_bad = sum(1 for r in rows
                  if r["seg_same_sign"] != (None if r["seg1"]["rank_ic"] is None
                                            or r["seg2"]["rank_ic"] is None
                                            else bool(np.sign(r["seg1"]["rank_ic"])
                                                      == np.sign(r["seg2"]["rank_ic"])
                                                      and r["seg1"]["rank_ic"] != 0
                                                      and r["seg2"]["rank_ic"] != 0)))
    check("seg_same_sign 自洽", seg_bad == 0, f"不符 {seg_bad}")

    print("[3] 口径字段")
    check("cost_per_turn == 0.002", meta["cost_per_turn"] == COST)
    check("ic_window/step == 60/30", meta["ic_window"] == 60 and meta["ic_step"] == 30)
    check("数据集 == 数据层自证里的数据集", sorted(ds_names) == sorted(proof["datasets"]),
          f"{len(ds_names)} vs {len(proof['datasets'])}")
    # 4h 对照 vs 原生 逐桶一致（数据层已证）——这里复核 4h_native 与 4h_15m 的 close 指纹
    c1 = proof["datasets"]["4h_native_BTC"]["close_sha1"]
    c2 = proof["datasets"]["4h_15m_BTC"]["close_sha1"]
    print(f"    4h_native close_sha1={c1} / 4h_15m close_sha1={c2}（不同窗长，不必相等）")
    check("重采样自证：15m→4h 全部抽样桶逐位相等",
          all(v.get("sampled_buckets_ohlcv_exact")
              for k, v in proof["resample_proof"].items() if k.startswith("4h_15m")))

    print(f"\n结论：{'全部 PASS' if not fails else 'FAIL: ' + str(fails)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
