"""下一杠杆验证：4h 的 OOS 段长度 → ICIR 判据可达性 → 能否过质检门。

4h 的 OOS 根数 = n_4h × 0.2，而非重叠 30 根 IC 窗需 >5 个（≥180 根 OOS）才出 icir，
否则 `factor_ic` 恒返回 icir=0 ⇒ 门的 `min_abs_icir=0.1` 结构上不可达（与信号质量无关）。

本脚本扫 4h 数据窗（由 15m 加长重采样而来）：
  15m 根数 12000/16000/20000/24000 → 4h 750/1000/1250/1500 → OOS 150/200/250/300 根
每档 3 seed × cost=0.0004，报告 OOS 根数、ICIR 有效窗数、icir、valid、net、oos_ret。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from backtest import kline_store  # noqa: E402
from ab_tf_cost import cfg_template, resample, run_one  # noqa: E402
from factors.analysis import _rolling_ic, factor_quality_gate  # noqa: E402

SEEDS = (42, 7, 11)
COST = 0.0004
OUT = ROOT / ".optim" / "ab_4h_window_results.json"


def base_of(n15: int):
    raw = kline_store.load_df("binance", "BTC/USDT", "15m", n15 + 64)
    b = raw[raw.index >= raw.index[0].ceil("4h")]
    b = b.iloc[: (len(b) // 16) * 16]
    return b.iloc[-((n15 // 16) * 16):]


def main() -> None:
    rows = []
    print(f"{'15m根数':>8s} {'4h根数':>7s} {'OOS根数':>8s} {'ICIR窗':>7s} "
          f"{'icir':>8s} {'valid':>6s} {'val_net':>11s} {'oos_ret':>9s} {'rank_ic':>9s}")
    for n15 in (12000, 16000, 20000, 24000):
        b15 = base_of(n15)
        h4 = resample(b15, "4h")
        for seed in SEEDS:
            r = run_one(h4, f"4h@{len(h4)}", COST, seed)
            n = len(h4)
            n_val = min(n - 30, max(max(200, int(n * 0.6)) + 100, int(n * 0.8)))
            oos = h4.iloc[n_val:]
            n_ic = int(_rolling_ic(oos["close"], oos["close"], h=1, method="rank",
                                   window=30).notna().sum())
            rec = {"n15": n15, "n4h": n, "oos_bars": int(len(oos)), "n_ic": n_ic,
                   "seed": seed, **{k: r[k] for k in ("best_fitness", "decay")},
                   "icir": r["oos"]["icir"], "valid": r["oos"]["valid"],
                   "val_net": r["val"]["net"], "oos_ret": r["oos"]["oos_ret"],
                   "rank_ic": r["oos"]["rank_ic"], "turnover": r["oos"]["turnover"],
                   "reason": r["oos"]["reason"]}
            rows.append(rec)
            print(f"{n15:>8d} {n:>7d} {len(oos):>8d} {n_ic:>7d} {r['oos']['icir']:>8.4f} "
                  f"{str(r['oos']['valid']):>6s} {r['val']['net']:>11.3e} "
                  f"{r['oos']['oos_ret']:>9.4f} {str(r['oos']['rank_ic']):>9s}", flush=True)
    OUT.write_text(json.dumps({"cost_per_turn": COST, "seeds": SEEDS, "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    ok = [r for r in rows if r["valid"]]
    print(f"\n过门 {len(ok)}/{len(rows)}；OOS≥180 根（ICIR 窗>5）的档位："
          f"{sorted({r['oos_bars'] for r in rows if r['n_ic'] > 5})}")
    print(f"→ 结论：4h 要过质检门，OOS 段需 ≥180 根 ⇒ 4h 数据窗 ≥ 900 根 "
          f"⇒ 15m 窗 ≥ 14400 根；生产 engine_rolling_window=5000（15m）只给 312 根 4h。")
    print(f"→ JSON: {OUT}")


if __name__ == "__main__":
    main()
