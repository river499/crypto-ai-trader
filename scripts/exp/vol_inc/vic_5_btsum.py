"""波动率增量价值 · 第 5 步：回测汇总（跨目标/cap/信号的关键对比）。

读 `.optim/vic_bt_results.json`，写 `.optim/vic_bt_summary_log.txt`。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BT = HERE / "vic_bt_results.json"
OUT = HERE / "vic_bt_summary_log.txt"
L: list[str] = []


def say(s: str = "") -> None:
    try:
        print(s, flush=True)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode("ascii"), flush=True)
    L.append(s)
    OUT.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    d = json.loads(BT.read_text(encoding="utf-8"))
    say("=" * 118)
    say("§4 汇总：波动目标化的效果 · 跨 目标×cap×信号 全部格子")
    say("=" * 118)
    say(f"  {'目标':>5s} {'cap':>4s} {'信号':9s} {'策略':15s} {'净年化':>8s} "
        f"{'Sharpe净':>9s} {'风险归一Sharpe净':>16s} {'最大回撤':>9s} {'换手/年':>8s} "
        f"{'非重叠std':>10s}")
    rows = []
    for g in d["grid"]:
        for name, m in g["perf"].items():
            nm = g["perf_risk_normalized"].get(name, {})
            f = g["vol_target_fit"].get(name, {})
            rows.append({"tg": g["target_ann_vol"], "cap": g["cap"],
                         "sig": g["signal"], "name": name,
                         "net": m["ann_ret_net_pct"], "sh_net": m["sharpe_net"],
                         "sh_norm": nm.get("sharpe_net"),
                         "dd": m["maxdd_net_pct"],
                         "turn": m["turnover_per_year"],
                         "rstd": f.get("ratio_std_nonoverlap"),
                         "rmad": f.get("ratio_mad_pct"),
                         "ratio_med": f.get("ratio_median")})
    for r in rows:
        say(f"  {r['tg'] * 100:4.0f}% {r['cap']:3.0f}x {r['sig']:9s} {r['name']:15s} "
            f"{r['net']:8.2f} {r['sh_net']:9.3f} "
            f"{(r['sh_norm'] if r['sh_norm'] is not None else float('nan')):16.3f} "
            f"{r['dd']:9.2f} {r['turn']:8.1f} "
            f"{(r['rstd'] if r['rstd'] is not None else float('nan')):10.3f}")

    say("")
    say("=" * 118)
    say("关键对比 A：我们的因子模型 VT(HAR_FXB) vs 基线 VT(EWMA97) / 固定仓位")
    say("=" * 118)
    say(f"  {'目标':>5s} {'cap':>4s} {'信号':9s} {'对比基准':15s} {'净收益年化差':>12s} "
        f"{'HAC t':>7s} {'p':>7s}  {'贴合度((|仓|·rv)/目标) 非重叠std':>34s}")
    for g in d["grid"]:
        f = g["vol_target_fit"]
        f1 = f.get("VT(HAR_FXB)", {})
        for base in ("fixed(同风险)", "VT(EWMA97)"):
            p = g["paired_net_vs_baseline"].get(f"VT(HAR_FXB)-{base}", {})
            f0 = f.get(base, {})
            say(f"  {g['target_ann_vol'] * 100:4.0f}% {g['cap']:3.0f}x "
                f"{g['signal']:9s} {base:15s} {p.get('ann_diff_pct', float('nan')):+12.3f} "
                f"{p.get('hac_t', float('nan')):+7.2f} {p.get('p', float('nan')):7.4f}  "
                f"{f1.get('ratio_std_nonoverlap', float('nan')):.3f} vs "
                f"{f0.get('ratio_std_nonoverlap', float('nan')):.3f}")

    say("")
    say("=" * 118)
    say("关键对比 B：波动目标化 vs 固定仓位（同平均风险）—— 风险归一后的 Sharpe")
    say("=" * 118)
    say(f"  {'目标':>5s} {'cap':>4s} {'信号':9s} {'fixed归一Sharpe':>16s} "
        f"{'EWMA97归一':>12s} {'HAR_FXB归一':>12s} {'oracle归一':>11s} {'Δ(HARF XB-fixed)':>17s}")
    for g in d["grid"]:
        nm = g["perf_risk_normalized"]
        a = nm.get("fixed(同风险)", {}).get("sharpe_net")
        b = nm.get("VT(EWMA97)", {}).get("sharpe_net")
        c = nm.get("VT(HAR_FXB)", {}).get("sharpe_net")
        e = nm.get("VT(oracle)", {}).get("sharpe_net")
        say(f"  {g['target_ann_vol'] * 100:4.0f}% {g['cap']:3.0f}x {g['signal']:9s} "
            f"{a:16.3f} {b:12.3f} {c:12.3f} {e:11.3f} {c - a:+17.3f}")

    say("")
    say("=" * 118)
    say("结论性读数（用于文档 §4）")
    say("=" * 118)
    dsh = []
    for g in d["grid"]:
        nm = g["perf_risk_normalized"]
        a = nm.get("fixed(同风险)", {}).get("sharpe_net")
        c = nm.get("VT(HAR_FXB)", {}).get("sharpe_net")
        if a is not None and c is not None:
            dsh.append(c - a)
    say(f"  • 风险归一 Sharpe：fixed 中位 {np.median([r['sh_norm'] for r in rows if r['name'] == 'fixed(同风险)' and r['sh_norm'] is not None]):.3f}；"
        f"VT(HAR_FXB) 中位 {np.median([r['sh_norm'] for r in rows if r['name'] == 'VT(HAR_FXB)' and r['sh_norm'] is not None]):.3f}；"
        f"Δ 中位 {np.median(dsh):+.3f}（范围 {min(dsh):+.3f}..{max(dsh):+.3f}）")
    say(f"  • 配对净收益差 VT(HAR_FXB) - VT(EWMA97)："
        f"范围 {min(g['paired_net_vs_baseline']['VT(HAR_FXB)-VT(EWMA97)']['ann_diff_pct'] for g in d['grid']):+.3f}pp .. "
        f"{max(g['paired_net_vs_baseline']['VT(HAR_FXB)-VT(EWMA97)']['ann_diff_pct'] for g in d['grid']):+.3f}pp")
    say(f"  • 配对 HAC t 全部为负的格子数："
        f"{sum(1 for g in d['grid'] if g['paired_net_vs_baseline']['VT(HAR_FXB)-VT(EWMA97)']['hac_t'] < 0)}/{len(d['grid'])}")
    say("  • 贴合度非重叠 std（越小越贴合）：")
    for nmx in ("fixed(同风险)", "VT(EWMA97)", "VT(HAR_FXB)", "VT(oracle)"):
        v = [g["vol_target_fit"][nmx]["ratio_std_nonoverlap"] for g in d["grid"]
             if nmx in g["vol_target_fit"]]
        say(f"      {nmx:15s} 中位 {np.median(v):.3f}  范围 {min(v):.3f}..{max(v):.3f}")
    say("  • 预测质量（OOS）：" + "；".join(
        f"{k} rankIC={v['rank_ic']:+.4f}" for k, v in d["pred_quality"].items()))


if __name__ == "__main__":
    main()
