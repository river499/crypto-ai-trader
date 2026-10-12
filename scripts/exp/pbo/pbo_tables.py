# -*- coding: utf-8 -*-
"""汇总 pbo_results.json 的最终报告表（供文档直接引用），并对账可重复性。"""
import json
import statistics as st
from pathlib import Path

P = Path(__file__).resolve().parent / "pbo_results.json"
d = json.loads(P.read_text(encoding="utf-8"))


def sec(t):
    print("\n" + "=" * 96)
    print(t)
    print("=" * 96)


sec("表 A：PBO / lambda 主结果（eq 等权口径，cost=0.002 生产值）")
print("%-10s %-4s %8s %9s %9s %9s %9s %9s %9s" % (
    "面板", "S", "PBO", "镜像PBO", "λ均值", "λ中位", "ω均值", "OOS秩%", "组合数"))
for sym in ("BTC/USDT", "ETH/USDT"):
    r = d["panels"][sym]["runs"]["eq|cost=0.002"]
    for S in ("8", "10", "12", "16"):
        c = r["cscv"][S]
        print("%-10s %-4s %8.4f %9.4f %9.3f %9.3f %9.3f %9.3f %9d" % (
            sym, S, c["pbo"], c["pbo_mirror_p_lam_ge_0"], c["lambda_mean"],
            c["lambda_median"], c["omega_mean"], c["oos_rank_pct_mean"],
            c["n_splits_used"]))

sec("表 B：成本敏感性 —— PBO(S=8) 随 cost 变化")
print("%-10s %10s %10s %10s %10s %12s" % (
    "面板", "cost=0", "cost=4e-4", "cost=2e-3", "SR均值", "turnover中位"))
for sym in ("BTC/USDT", "ETH/USDT"):
    bc = d["permutation"][sym]["by_cost"]
    row = [bc[c]["cscv"]["8"]["pbo"] for c in ("0.0", "0.0004", "0.002")]
    e = d["panels"][sym]["runs"]["eq|cost=0.002"]
    print("%-10s %10.4f %10.4f %10.4f %10.4f %12.4f" % (
        sym, row[0], row[1], row[2], st.mean(e["sr_all"]),
        st.median(bc["0.0"]["turnover_all"])))

sec("表 B2：成本敏感性 —— 全 S 明细")
for sym in ("BTC/USDT", "ETH/USDT"):
    bc = d["permutation"][sym]["by_cost"]
    print("-- %s" % sym)
    for c in ("0.0", "0.0004", "0.002"):
        print("   cost=%-7s  PBO(S=8/10/12/16) = %s" % (
            c, " ".join("%.4f" % bc[c]["cscv"][S]["pbo"]
                        for S in ("8", "10", "12", "16"))))

sec("表 C：随机置换 null 检验（逐列循环移位，n_perm=200）")
for sym in ("BTC/USDT", "ETH/USDT"):
    for S in ("8", "10", "12", "16"):
        c = d["permutation"][sym]["by_S"][S]
        sn = c["shuffle_null"]
        print("%-10s S=%-2s  真实PBO=%.4f  null=%.4f±%.4f  null95分位=%.4f  "
              "下尾p=%.3f  上尾p=%.3f" % (
                  sym, S, c["true_pbo"], sn["perm_mean"], sn["perm_std"],
                  sn["perm_q"]["0.95"], sn["p_one_sided_lower"],
                  sn["p_one_sided_upper"]))
print("注：下尾 p = #{null PBO <= 真实 PBO}/n_perm；p 小 ⇒ 真实 PBO 显著低于 null。")

sec("表 D：跨配方共同变动（PBO 能否按 0.5 解读的前提）")
print("%-10s %-4s %14s %10s %10s %14s" % (
    "面板", "S", "平均跨配方相关", "null均值", "null P95", "剔除共同成分PBO"))
for sym in ("BTC/USDT", "ETH/USDT"):
    for S in ("8", "10", "12", "16"):
        c = d["permutation"][sym]["by_S"][S]
        cm = c["common_movement"]
        print("%-10s %-4s %14.3f %10.3f %10.3f %14.4f" % (
            sym, S, cm["avg_corr_true"], cm["null_corr_mean"],
            cm["null_corr_p95"], cm["pbo_demeaned"]))
print("注：null 由逐列循环移位构造；真实相关 >> null ⇒ 各配方收益高度同向。")

sec("表 E：DSR（两种 N_trials 口径）")
for k, v in d["dsr"].items():
    print("\n-- %s (唯一配方=%s, 轮次=%s)" % (k, v.get("n_distinct_combos"),
                                            v.get("n_rounds")))
    for lab, r in v["dsr"].items():
        if "error" in r:
            print("   [%s] %s" % (lab, r))
            continue
        print("   %-44s SR=%+.4f  SR*=%+.4f  DSR=%.4f  N=%d" % (
            lab, r["sr_hat"], r["sr_star"], r["dsr"], r["n_trials"]))

sec("表 F：全窗夏普/收益概览（判断‘有没有真本事’的最直接读数）")
for sym in ("BTC/USDT", "ETH/USDT"):
    bc = d["permutation"][sym]["by_cost"]
    for cost in ("0.0", "0.002"):
        key = "eq|cost=%s" % cost
        e = d["panels"][sym]["runs"][key]
        row = bc[cost]
        to = bc["0.0"]["turnover_all"]
        gm = bc["0.0"]["gross_mean_all"]
        nm = row["net_mean_all"]
        print("%-10s cost=%-6s SR: 均值%+.4f 中位%+.4f min%+.4f max%+.4f" % (
            sym, cost, st.mean(e["sr_all"]), st.median(e["sr_all"]),
            min(e["sr_all"]), max(e["sr_all"])))
        print("%-10s %-13s gross均值%+.3e | 净均值%+.3e | turnover min%.4f "
              "med%.4f max%.4f" % ("", "", st.mean(gm), st.mean(nm),
                                   min(to), st.median(to), max(to)))
        print("%-10s %-13s 成本/毛收益 倍数中位 = %.1f×" % (
            "", "", st.median([abs(t * 0.002 / g) for t, g in zip(to, gm) if g])))
