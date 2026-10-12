"""波动率增量价值 · 第 3 步：汇总 + 多重检验把关。

读 `.optim/vic_inc_results.json` / `vic_null_results.json`，
写 `.optim/vic_verdict.json` + `.optim/vic_verdict_log.txt`。

把关口径（写死，不做事后挑选）：
  * 主指标 = log RV 空间的 **ΔR² = 1 - MSE(候选)/MSE(基线)**；基线 = 折内最佳基线**拼接**序列
    （每个 OOS 点都用它所在折的折内最佳基线）——比"全局单一基线"更严，防挑软柿子；
  * 配对检验 = Newey-West HAC（带宽 h-1）对**平方误差差**做均值 t 检验；
  * 多重检验 = 对全部 (数据集 × h × 候选模型) 单元做 Benjamini-Hochberg FDR(5%) 与 Bonferroni；
  * 随机对照 = 因子与目标各自圆移（保自相关）后重算 ΔR²，给出零分布分位。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vic_lib import find_root  # noqa: E402
import vic_2_inc as V  # noqa: E402

ROOT = find_root(HERE)
INC = HERE / "vic_inc_results.json"
NULL = HERE / "vic_null_results.json"
OUT = HERE / "vic_verdict.json"
LOG = HERE / "vic_verdict_log.txt"

L: list[str] = []


def say(s: str = "") -> None:
    try:
        print(s, flush=True)
    except UnicodeEncodeError:      # Windows 控制台 GBK：正文只进日志文件
        print(s.encode("ascii", "replace").decode("ascii"), flush=True)
    L.append(s)
    LOG.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    inc = json.loads(INC.read_text(encoding="utf-8"))
    nul = json.loads(NULL.read_text(encoding="utf-8")) if NULL.exists() else {"results": []}
    cells: list[dict] = []
    for ds, d in inc["datasets"].items():
        for c in d["cells"]:
            if "error" in c:
                continue
            for m in V.CANDIDATES:
                if m not in c["models"]:
                    continue
                r = c["models"][m]
                cells.append({
                    "dataset": ds, "h": c["h"], "model": m,
                    "best_baseline": c["best_baseline_global"],
                    "n_oos": c["n_oos"],
                    "r2_log": r["r2_log"],
                    "dR2_best": r["dR2_vs_best_log"],
                    "t_best": r["t_hac"], "p_best": r["p_hac"],
                    "dR2_pinned": r["dR2_vs_pinned_log"],
                    "t_pinned": r["t_hac_pinned"], "p_pinned": r["p_hac_pinned"],
                    "rank_ic": r["rank_ic"],
                    "seg_first": r["seg_first_dR2"], "seg_second": r["seg_second_dR2"],
                    "seg_same_sign": r["seg_same_sign"],
                    "rmse_log": r["rmse_log"], "rmse_lvl": r["rmse_lvl"],
                    "mae_lvl": r["mae_lvl"],
                })
    n_cells = len(cells)
    p_pin = np.array([c["p_pinned"] for c in cells], dtype=float)
    fdr = V.bh_fdr(p_pin, 0.05)

    say("=" * 96)
    say("第 2 步汇总：候选 vs 基线（主指标 log RV 空间的 ΔR²，基线=折内最佳基线拼接）")
    say("=" * 96)
    d_b = np.array([c["dR2_best"] for c in cells])
    d_p = np.array([c["dR2_pinned"] for c in cells])
    t_p = np.array([c["t_pinned"] for c in cells])
    say(f"扫描单元数（候选模型 × h × 数据集）= {n_cells}")
    say(f"ΔR² vs 全局最佳基线：均值 {d_b.mean():+.4f} 中位 {np.median(d_b):+.4f} "
        f"正号 {int((d_b > 0).sum())}/{n_cells}")
    say(f"ΔR² vs 折内最佳基线（更严）：均值 {d_p.mean():+.4f} 中位 {np.median(d_p):+.4f} "
        f"正号 {int((d_p > 0).sum())}/{n_cells}")
    say(f"  max ΔR² = {d_p.max():+.4f}（{cells[int(d_p.argmax())]['dataset']} "
        f"h={cells[int(d_p.argmax())]['h']} {cells[int(d_p.argmax())]['model']}）")
    say(f"  min ΔR² = {d_p.min():+.4f}")
    say(f"HAC t（vs 折内最佳基线）：均值 {t_p.mean():+.2f}，"
        f"t>0 的单元 {int((t_p > 0).sum())}/{n_cells}")
    say(f"分段同号（前/后两段 ΔR² 同为正或同为负）的单元 "
        f"{sum(1 for c in cells if c['seg_same_sign'])}/{n_cells}")
    say(f"BH-FDR(5%)：m={fdr['m']} 通过={fdr['k_reject']} "
        f"p 阈值={fdr['p_cut']} 最小 p={fdr['min_p']:.4f} "
        f"Bonferroni 阈值={fdr['p_bonferroni_cut']:.6f}")
    say("")
    say("按 (数据集, h) 取最佳候选（ΔR² 最大者）：")
    say(f"  {'dataset':16s} {'h':>3s} {'最佳候选':11s} {'ΔR²_best':>9s} {'t':>7s} "
        f"{'p':>7s} {'ΔR²_pin':>9s} {'t_pin':>7s} {'p_pin':>7s} {'折内基线':11s}")
    best_rows = []
    for ds in inc["datasets"]:
        for h in (6, 24, 72):
            sub = [c for c in cells if c["dataset"] == ds and c["h"] == h]
            if not sub:
                continue
            bb = max(sub, key=lambda c: c["dR2_pinned"])
            best_rows.append(bb)
            say(f"  {ds:16s} {h:3d} {bb['model']:11s} {bb['dR2_best']:+9.4f} "
                f"{bb['t_best']:+7.2f} {bb['p_best']:7.4f} {bb['dR2_pinned']:+9.4f} "
                f"{bb['t_pinned']:+7.2f} {bb['p_pinned']:7.4f} {bb['best_baseline']:11s}")
    say("")
    say("主口径（4h_native_BTC）全部候选明细：")
    say(f"  {'h':>3s} {'模型':11s} {'R2log':>8s} {'ΔR²_pin':>9s} {'t':>7s} {'p':>7s} "
        f"{'rankIC':>7s} {'同号':>5s}")
    for h in (6, 24, 72):
        sub = [c for c in cells if c["dataset"] == "4h_native_BTC" and c["h"] == h]
        for c in sorted(sub, key=lambda x: -x["dR2_pinned"]):
            say(f"  {h:3d} {c['model']:11s} {c['r2_log']:+8.4f} {c['dR2_pinned']:+9.4f} "
                f"{c['t_pinned']:+7.2f} {c['p_pinned']:7.4f} {c['rank_ic']:+7.4f} "
                f"{str(c['seg_same_sign']):>5s}")
    say("")
    say("=" * 96)
    say("§3 随机对照（圆移保自相关）：零分布 vs 实际")
    say("=" * 96)
    null_rows = []
    for r in nul.get("results", []):
        h = r["h"]
        s_hf = r["dr2_harfx_vs_har_summary"]
        s_f = r["dr2_fx_vs_har_summary"]
        act = [c for c in cells if c["dataset"] == "4h_native_BTC" and c["h"] == h
               and c["model"] == "HAR_FXB"]
        act_v = act[0]["dR2_pinned"] if act else float("nan")
        null_rows.append({"h": h, "null_hf": s_hf, "null_f": s_f, "actual_best": act_v})
        say(f"  h={h}: 圆移零分布(HAR+4因子 vs HAR) p50={s_hf['p50']:+.4f} "
            f"p95={s_hf['p95']:+.4f} max={s_hf['max']:+.4f} 正号占比={s_hf['frac_gt_0']:.2f}")
        say(f"       圆移零分布(纯 4 因子 vs HAR)   p50={s_f['p50']:+.4f} "
            f"p95={s_f['p95']:+.4f} max={s_f['max']:+.4f} 正号占比={s_f['frac_gt_0']:.2f}")
        say(f"       同单元实际 ΔR²（HAR_FXB vs 折内最佳基线）= {act_v:+.4f} "
            f"⇒ {'高于' if act_v > s_hf['p95'] else '未超过'} 零分布 p95")
    say("")
    say("=" * 96)
    say("§4 结论性统计（用于文档 §2/§3）")
    say("=" * 96)
    frac_pos = float((d_p > 0).mean())
    verdict = {
        "n_cells": n_cells,
        "dR2_best_mean": float(d_b.mean()), "dR2_best_median": float(np.median(d_b)),
        "dR2_best_frac_pos": float((d_b > 0).mean()),
        "dR2_pinned_mean": float(d_p.mean()), "dR2_pinned_median": float(np.median(d_p)),
        "dR2_pinned_frac_pos": frac_pos,
        "dR2_pinned_max": float(d_p.max()),
        "dR2_pinned_argmax": {k: cells[int(d_p.argmax())][k]
                              for k in ("dataset", "h", "model")},
        "t_pinned_mean": float(t_p.mean()),
        "t_pinned_frac_pos": float((t_p > 0).mean()),
        "seg_same_sign_frac": float(np.mean([c["seg_same_sign"] for c in cells])),
        "fdr": fdr,
        "null": null_rows,
    }
    any_sig = fdr["k_reject"] > 0
    say(f"  • 扫描单元数 {n_cells}；ΔR²（vs 折内最佳基线）为正的占 {frac_pos * 100:.1f}%")
    say(f"  • 最大 ΔR² = {d_p.max():+.4f}（{verdict['dR2_pinned_argmax']}）")
    say(f"  • BH-FDR(5%) 通过 {fdr['k_reject']} 个单元；Bonferroni 阈值 "
        f"{fdr['p_bonferroni_cut']:.2e}")
    if not any_sig:
        say("  • ⇒ 在 FDR/Bonferroni 把关下，**没有任何** (候选模型 × h × 标的) 单元"
            "显著优于最佳基线")
    else:
        say(f"  • ⇒ FDR 下显著的单元数 = {fdr['k_reject']}（需逐个核对符号与稳健性）")
    OUT.write_text(json.dumps({"generated": inc.get("generated"), "cells": cells,
                               "verdict": verdict,
                               "config": {"fdr_alpha": 0.05,
                                          "baseline": "折内最佳基线拼接",
                                          "primary_space": "log RV",
                                          "hac_lag": "h-1"}},
                              ensure_ascii=False, indent=1, default=str),
                   encoding="utf-8")
    say(f"\n[verdict] → {OUT.name}")


if __name__ == "__main__":
    main()
