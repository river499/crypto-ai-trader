# -*- coding: utf-8 -*-
"""PBO 第 4 步：两项必做的稳健性检查。

（1）**数据窗敏感性**：生产引擎在并行会话里持续追 K 线，窗口一动结论就动。
    这里对 5 个不同的窗口终点（各自向后取 5000 根已收盘 15m K）各算一遍 PBO，
    量化"同一条流水线换一天数据，数字会漂多少"。
（2）**成本机制验证**：cost=0.002 下 PBO→0 到底是"选择有信息"还是"成本结构
    本身在时间上就稳定"？做法：
      * 看 turnover 与全窗净夏普的横截面相关
      * 看 turnover 在时间上的稳定性（各子段 turnover 的排序一致性）
      * 用"先按段挑最优、再看其 OOS 段的 **gross** 表现"重算 PBO（成本不参与排序）
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

from pbo_cscv import (cscv, combo_matrix, cscv_from_segmetric,  # noqa: E402
                      seg_metrics, subperiod_indices)
import pbo_run  # noqa: E402

# 5 个窗口终点（UTC）：覆盖 10-11 08:00（早期轮次实际所见数据尾部）到 10-12 06:00
# 毫秒值一律由 ISO 现算（手算常量曾错 61 天，见 pbo_run 注释）
WINDOWS = [(iso, pbo_run.epoch_ms(iso)) for iso in (
    "2026-10-11T08:00:00",
    "2026-10-11T20:00:00",
    "2026-10-12T00:00:00",
    "2026-10-12T04:15:00",     # 主结果所用窗口
    "2026-10-12T06:00:00",
)]


def build_mat_at(symbol, end_ms):
    import logging
    logging.basicConfig(level=logging.ERROR)
    from backtest import kline_store  # noqa: E402
    from factors.engine import compute_factor_matrix  # noqa: E402
    tf, bars = "15m", 5000
    syms = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    dfs = {}
    for s in syms:
        d = kline_store.load_df("binance", s, tf, bars, end_ms=end_ms)
        if d is None or len(d) < 500:
            raise SystemExit("kline 不足 %s @ %s" % (s, end_ms))
        dfs[s] = d
    base = dfs[symbol].iloc[-bars:]
    idx = base.index
    mats = [compute_factor_matrix(dfs[s]).reindex(idx) for s in syms]
    m = __import__("pandas").concat(mats, axis=1)
    m.columns = ["%s/%s" % (s, c) for s in syms for c in mats[0].columns]
    mc = base["close"].astype(float)
    market = sum(dfs[s]["close"].astype(float).reindex(idx) for s in syms) / len(syms)
    m["rel_mom10"] = (mc.pct_change(10) - market.pct_change(10)) * 100.0
    m["rel_mom20"] = (mc.pct_change(20) - market.pct_change(20)) * 100.0
    m["rel_corr20"] = mc.pct_change().rolling(20).corr(market.pct_change())
    m["rel_vol10"] = (mc.pct_change().rolling(10).std()
                      - market.pct_change().rolling(10).std()) * 100.0
    pref = "%s/" % symbol
    keep = [c for c in m.columns if str(c).startswith(pref)]
    sub = m[keep].copy()
    sub.columns = [str(c).split(pref, 1)[1] for c in keep]
    return sub, mc


def main():
    rows = pbo_run.load_rounds()
    res = {"windows": [w[0] for w in WINDOWS], "by_window": {}}

    print("=" * 96)
    print("(1) 数据窗敏感性：同一脚本、不同窗口终点")
    print("=" * 96)
    print("%-18s %-10s %-4s %8s %8s %8s %8s   %s" % (
        "window_end", "面板", "N", "PBO8", "PBO10", "PBO12", "PBO16", "cost=0 的 PBO8"))
    for label, end_ms in WINDOWS:
        res["by_window"][label] = {}
        for symbol in ("BTC/USDT", "ETH/USDT"):
            try:
                mat, close = build_mat_at(symbol, end_ms)
                R, names, meta = pbo_run.build_panel(symbol, rows, "eq",
                                                     pbo_run.COST_PRIMARY, mat, close)
                R0, _, _ = pbo_run.build_panel(symbol, rows, "eq", 0.0, mat, close)
            except SystemExit as e:
                print("%-18s %-10s 跳过：%s" % (label, symbol, e))
                continue
            pbos = {S: cscv(R, S, "sharpe")["pbo"] for S in pbo_run.S_LIST}
            pbo0 = cscv(R0, 8, "sharpe")["pbo"]
            res["by_window"][label][symbol] = {
                "window": [str(mat.index[0]), str(mat.index[-1])],
                "n_combos": int(R.shape[1]), "pbo": {str(k): v for k, v in pbos.items()},
                "pbo_cost0_S8": pbo0,
            }
            print("%-18s %-10s %-4d %8.4f %8.4f %8.4f %8.4f   %.4f" % (
                label, symbol, R.shape[1], pbos[8], pbos[10], pbos[12], pbos[16], pbo0))

    print()
    print("=" * 96)
    print("(2) 成本机制验证：PBO→0 是不是'成本结构在时间上稳定'造成的？")
    print("=" * 96)
    res["cost_mechanism"] = {}
    for symbol in ("BTC/USDT", "ETH/USDT"):
        mat, close = pbo_run.build_mat(symbol)
        R2, names, meta = pbo_run.build_panel(symbol, rows, "eq",
                                              pbo_run.COST_PRIMARY, mat, close)
        R0, _, _ = pbo_run.build_panel(symbol, rows, "eq", 0.0, mat, close)
        to = np.array([m["turnover"] for m in meta])
        sr_net = np.array([pbo_run.sharpe(R2[:, j]) for j in range(R2.shape[1])])
        sr_gross = np.array([pbo_run.sharpe(R0[:, j]) for j in range(R0.shape[1])])

        def sp(x, y):
            rx = np.argsort(np.argsort(x)).astype(float)
            ry = np.argsort(np.argsort(y)).astype(float)
            return float(np.corrcoef(rx, ry)[0, 1])

        # turnover 的时间稳定性：各子段 turnover 的排序是否一致
        S = 8
        segs = subperiod_indices(R0.shape[0], S)
        seg_to = np.array([[pbo_run.turnover_of(R0[idx, j]) for j in range(R0.shape[1])]
                           for idx in segs])
        to_rank_stab = float(np.mean([
            sp(seg_to[i], seg_to[j]) for i in range(S) for j in range(i + 1, S)]))

        # 用 gross 表现做选择与评估（成本完全不参与）—— 与 net 版对照
        gm, L = seg_metrics(R0, S, "sharpe")
        M, _, _ = combo_matrix(S, S // 2)
        pbo_gross_sel = cscv_from_segmetric(gm, S, L, R0.shape[1], M=M,
                                            metric_name="sharpe")["pbo"]
        # 用 net 选择、但评估用 gross（"扣成本后挑出来的，毛收益上还站得住吗"）
        nm, _ = seg_metrics(R2, S, "sharpe")
        half = S // 2
        is_p = (M @ nm) / half
        oos_g = ((1 - M) @ gm) / half
        star = np.argmax(is_p, axis=1)
        rows_i = np.arange(M.shape[0])
        nb = np.zeros(M.shape[0], dtype=int)
        for lo in range(0, M.shape[0], 20000):
            hi = min(lo + 20000, M.shape[0])
            nb[lo:hi] = np.sum(oos_g[lo:hi] > oos_g[lo:hi][rows_i[lo:hi], star[lo:hi]][:, None],
                               axis=1)
        rank = 1 + nb
        om = np.clip(rank / (R0.shape[1] + 1.0), 1e-12, 1 - 1e-12)
        lam = np.log(om / (1 - om))
        pbo_net_select_gross_eval = float(np.mean(lam <= 0.0))

        res["cost_mechanism"][symbol] = {
            "spearman_turnover_vs_net_sharpe": sp(to, sr_net),
            "spearman_turnover_vs_gross_sharpe": sp(to, sr_gross),
            "turnover_rank_stability_across_subperiods": to_rank_stab,
            "pbo_S8_net": cscv(R2, 8, "sharpe")["pbo"],
            "pbo_S8_gross": pbo_gross_sel,
            "pbo_S8_net_select_gross_eval": pbo_net_select_gross_eval,
            "turnover_min": float(to.min()), "turnover_max": float(to.max()),
        }
        m = res["cost_mechanism"][symbol]
        print("\n-- %s" % symbol)
        print("   turnover vs 净夏普  Spearman = %+.3f" % m["spearman_turnover_vs_net_sharpe"])
        print("   turnover vs 毛夏普  Spearman = %+.3f" % m["spearman_turnover_vs_gross_sharpe"])
        print("   turnover 排序跨子段一致性(平均 Spearman) = %.3f" %
              m["turnover_rank_stability_across_subperiods"])
        print("   turnover 范围 = [%.4f, %.4f]" % (m["turnover_min"], m["turnover_max"]))
        print("   PBO(S=8):  全额成本=%.4f | 零成本=%.4f | 按净分选、按毛分评=%.4f" % (
            m["pbo_S8_net"], m["pbo_S8_gross"], m["pbo_S8_net_select_gross_eval"]))

    (OUT / "pbo_robust.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n已写 pbo_robust.json")


if __name__ == "__main__":
    main()
