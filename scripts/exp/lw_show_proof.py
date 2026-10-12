"""从 lw_recheck2_results.json 提取自证块（数据完整性/跨组一致/门判据）。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
blob = json.loads((ROOT / ".optim" / "lw_recheck2_results.json").read_text(encoding="utf-8"))
for sym, proof in blob["proof"].items():
    print(f"\n===== {sym} =====")
    print(f"数据来源：{json.dumps(proof['notes'], ensure_ascii=False, indent=2)}")
    print(f"\n{'组':11s} {'15m根':>7s} {'4h根':>6s} {'跨度天':>7s} {'OOS根':>6s} "
          f"{'ICIR窗':>7s} {'x16精确':>7s} {'等距':>5s} {'首/末桶满':>9s} "
          f"{'vs原生4h不一致桶':>16s}")
    for g in ("ctl_local", "long_local", "ctl_clean", "long_clean", "long300"):
        if g not in proof:
            continue
        p = proof[g]
        nat = p.get("vs_native_4h", {})
        print(f"{g:11s} {p['bars_15m']:>7d} {p['bars_4h']:>6d} {p['span_days']:>7.1f} "
              f"{p['oos_bars']:>6d} {p['icir_windows']:>7d} "
              f"{str(p['bars_x16_eq_15m']):>7s} {str(p['uniform_4h']):>5s} "
              f"{str(p['first_bucket_full']) + '/' + str(p['last_bucket_full']):>9s} "
              f"{str(nat.get('ohlc_mismatch_buckets')) + '/' + str(nat.get('common_bars')):>16s}")
    if "ctl_local_vs_long_clean_on_same_calendar" in proof:
        print("\n同日历窗（本地库 vs 交易所原生重建）差异："
              f"{json.dumps(proof['ctl_local_vs_long_clean_on_same_calendar'], ensure_ascii=False)}")

# 门的判据逐项（长窗组）
print("\n===== 门判据逐项（BTC long300 / cost=0.002，逐 seed）=====")
rows = [r for r in blob["rows"] if r["symbol"] == "BTC/USDT" and r["group"] == "long300"
        and r["cost_per_turn"] == 0.002]
for r in sorted(rows, key=lambda x: x["seed"]):
    o = r["oos"]
    print(f"  seed={r['seed']:<3d} rank_IC={o['rank_ic']:+.5f} |IC|>=0.03:"
          f"{'✓' if abs(o['rank_ic'] or 0) >= 0.03 else '✗'}  "
          f"ICIR={o['icir']:+.4f} (|ICIR|>=0.1:{'✓' if abs(o['icir'] or 0) >= 0.1 else '✗'})  "
          f"turnover={o['turnover']:.3f}(<=0.5:{'✓' if (o['turnover'] or 9) <= 0.5 else '✗'})  "
          f"valid={o['valid']} reason={o['reason']}")
print("\n注：factor_quality_gate 用 **|rank_ic|** 判门 ⇒ 负 IC 也可能 valid=True；")
print("    而 evolve_engine._oos_gate_passed 额外要求 rank_ic > 0（负 IC = 方向反转，拒绝发布）。")
