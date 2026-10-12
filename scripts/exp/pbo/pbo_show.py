# -*- coding: utf-8 -*-
"""查看 pbo_results.json 的关键诊断（分段打印，避免超长截断）。"""
import json
from pathlib import Path

P = Path(__file__).resolve().parent / "pbo_results.json"
d = json.loads(P.read_text(encoding="utf-8"))


def sec(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


sec("样本分层")
print(json.dumps(d["strata"], ensure_ascii=False, indent=2))

for sym in ("BTC/USDT", "ETH/USDT"):
    p = d["panels"][sym]
    sec("面板 %s  窗口 %s→%s  bars=%d  本标因子列=%d" % (
        sym, p["window"][0], p["window"][1], p["n_bars"], p["n_factors_available"]))
    for key, e in p["runs"].items():
        srs = e["sr_all"]
        print("\n-- %s : N=%d T=%d" % (key, e["n_combos"], e["T"]))
        if srs:
            import statistics as st
            print("   全窗 Sharpe: 均值=%+.4f 中位=%+.4f min=%+.4f max=%+.4f 极差=%.4f" % (
                st.mean(srs), st.median(srs), min(srs), max(srs), max(srs) - min(srs)))
            print("   全窗 mean  : 均值=%+.3e min=%+.3e max=%+.3e" % (
                st.mean(e["mean_all"]), min(e["mean_all"]), max(e["mean_all"])))
        for S, c in sorted(e["cscv"].items(), key=lambda kv: int(kv[0])):
            print("   S=%-2s PBO=%.4f 镜像=%.4f  λ̄=%+.3f λ中位=%+.3f  ω̄=%.3f  "
                  "OOS秩百分位均值=%.3f 并列均值=%.2f 组合数=%d" % (
                      S, c["pbo"], c["pbo_mirror_p_lam_ge_0"], c["lambda_mean"],
                      c["lambda_median"], c["omega_mean"], c["oos_rank_pct_mean"],
                      c["n_tied_winners_mean"], c["n_splits_used"]))
            print("        λ 分位: %s" % {k: round(v, 2) for k, v in
                                          c["lambda_quantiles"].items()})

sec("DSR")
for k, v in d["dsr"].items():
    print("\n-- %s : 唯一配方=%s 轮次=%s 跨配方SR方差=%.6f" % (
        k, v.get("n_distinct_combos"), v.get("n_rounds"),
        v.get("sr_variance_across_combos")))
    if "best_combo_key" in v:
        print("   全窗最优配方 = %s" % (v["best_combo_key"],))
    print("   最优配方出现轮次 = %s" % (v.get("best_combo_rounds"),))
    for lab, r in v["dsr"].items():
        if "error" in r:
            print("   [%s] %s" % (lab, r))
            continue
        print("   [%-42s] SR=%+.4f SR*=%+.4f DSR=%.4f z=%+.3f N=%d Var_src=%s "
              "偏度=%+.2f 峰度=%.2f" % (
                  lab, r["sr_hat"], r["sr_star"], r["dsr"], r["z_dsr"],
                  r["n_trials"], r["sr_variance_source"], r["skew"], r["kurtosis"]))

sec("跨标污染对照")
print(json.dumps(d["cross_symbol_check"], ensure_ascii=False, indent=2)[:4000])
