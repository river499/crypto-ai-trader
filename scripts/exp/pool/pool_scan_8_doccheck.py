"""报告口径终检：把文档里的"头条数字"逐条从原始 JSON 重算，防止手抄错误。

每条断言都在这里用原始产物重算一遍；不一致就 FAIL。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SCAN = ROOT / ".optim" / "pool_scan_results.json"
NULL = ROOT / ".optim" / "pool_null_results.json"
EXC = ROOT / ".optim" / "pool_excess_results.json"
PRIMARY = {"4h_native_BTC", "1d_native_BTC"}
fails: list[str] = []


def check(name: str, got, want, tol=5e-4) -> None:
    ok = (abs(got - want) <= tol) if isinstance(want, (int, float)) else (got == want)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}")
    if not ok:
        fails.append(name)


def main() -> None:
    rows = json.loads(SCAN.read_text(encoding="utf-8"))["rows"]
    null = json.loads(NULL.read_text(encoding="utf-8"))
    exc = json.loads(EXC.read_text(encoding="utf-8"))["rows"]
    prim = [r for r in rows if r["dataset"] in PRIMARY]

    print("[A] 规模")
    check("单元总数", len(rows), 12958, 0)
    check("primary 单元数", len(prim), 1488, 0)

    print("[B] 达标计数")
    a = np.abs([r["rank_ic"] for r in rows])
    check("全池 |IC|>=0.03 占比", round(float((a >= 0.03).mean()), 5), 0.56097)
    ap = np.abs([r["rank_ic"] for r in prim])
    check("primary |IC|>=0.03 占比", round(float((ap >= 0.03).mean()), 5), 0.44691)

    print("[C] 零分布关键值")
    for ds, want_max, want_ge in (("4h_native_BTC", 0.13294, 0.19648),
                                  ("1d_native_BTC", 0.2746, 0.3922)):
        s = null["summary"][ds]
        check(f"{ds} 零 max|IC|", s["abs_ic_max"], want_max, 1e-3)
        check(f"{ds} 零 >=0.03 占比", s["share_ge_0.03"], want_ge, 1e-3)
        check(f"{ds} iid q99", s["maxstat"]["stats"]["max_abs_ic_q0.99"],
              {"4h_native_BTC": 0.1047, "1d_native_BTC": 0.2534}[ds], 1e-3)

    print("[D] 方向性目标的结论")
    ret_prim = [r for r in prim if r["target"] == "ret"]
    check("primary ret 单元数", len(ret_prim), 248, 0)
    check("primary ret max|IC|", round(max(abs(r["rank_ic"]) for r in ret_prim), 4), 0.1537)
    top20 = sorted(prim, key=lambda r: -abs(r["rank_ic"]))[:20]
    check("top-20 里 ret 类个数", sum(1 for r in top20 if r["target"] == "ret"), 0, 0)
    check("top-20 |IC| 均值", round(float(np.mean([abs(r["rank_ic"]) for r in top20])), 4),
          0.5651)
    # 分析脚本用的是**圆移实测零分布的合并 sd**（nsd），不是 iid 近似推导的 sd_ic
    # （=1/√(n_eff−1)）。两者相差 ~1.6%，本检查必须用同一个量。
    pool: dict[str, list[float]] = {}
    for r in null["raw"]:
        pool.setdefault(r["dataset"], []).extend(r["ics"])
    sd_emp = {k: float(np.std(v)) for k, v in pool.items()}
    bonf = 4.619 * float(np.median([sd_emp[d] for d in PRIMARY]))
    check("Bonferroni 反解 |IC| 阈值（primary 圆移合并 sd）", round(bonf, 4), 0.1673, 2e-3)

    print("[E] 经济性")
    exa = np.array([r["gross_ex"] for r in exc])
    exc_ = np.array([r["cost"] for r in exc])
    exg = np.array([r["gross"] for r in exc])
    check("去漂移 n（target=ret）", len(exc), 2161, 0)
    check("原始 gross>cost 占比", round(float((exg > exc_).mean()), 4), 0.5636, 1e-3)
    check("去漂移 gross_ex>cost 占比", round(float((exa > exc_).mean()), 4), 0.3165, 1e-3)
    check("去漂移 gross_ex>0 占比", round(float((exa > 0).mean()), 4), 0.4928, 1e-3)
    seg = [r for r in exc if r["ex_both_seg_same"] is not None]
    check("去漂移两段同号占比", round(float(np.mean([r["ex_both_seg_same"] for r in seg])), 4),
          0.3710, 1e-3)
    g = np.array([r["gross"] for r in ret_prim])
    c = np.array([r["cost"] for r in ret_prim])
    check("primary ret gross>cost 占比", round(float((g > c).mean()), 4), 0.8548, 1e-3)
    check("primary ret gross 中位", round(float(np.median(g)), 6), 0.001762, 1e-5)

    print("[F] 样本外")
    check("primary ret 两段同号率",
          round(float(np.mean([bool(r["seg_same_sign"]) for r in ret_prim])), 4), 0.6532, 1e-3)
    dvol_prim = [r for r in prim if r["target"] == "dvol"]
    check("primary dvol 两段同号率",
          round(float(np.mean([bool(r["seg_same_sign"]) for r in dvol_prim])), 4), 0.7944, 1e-3)

    print("[G] 波动率目标的确证")
    ap_vol = [abs(r["rank_ic"]) for r in prim if r["target"] in ("vol", "vol_s")]
    check("primary vol/vol_s 达标率", round(float((np.array(ap_vol) >= 0.03).mean()), 3), 0.464)
    t = [r for r in prim if r["target"] == "vol" and r["factor"] == "atr_pct"
         and r["h"] == 24 and r["dataset"] == "4h_native_BTC"][0]
    check("atr_pct→vol h=24 4h_native IC", t["rank_ic"], 0.6422, 1e-3)
    check("atr_pct→vol h=24 4h_native t_hac", t["t_hac"], 22.81, 0.05)
    print("\n结论：" + ("全部 PASS" if not fails else "FAIL: " + str(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
