# -*- coding: utf-8 -*-
"""PBO 第 2b 步：主运行器 —— 组装面板、跑 CSCV/PBO、DSR、全部稳健性检查。

只读 data/trader.db + data/klines.db。输出 .optim/pbo_results.json。

配方收益的**明示约定**（历史权重未落库，见文档「约定」节）：
  * 主口径 `eq`：组合因子 = 选中因子 expanding z-score 的**等权**平均
  * 对照口径 `ic`：组合因子 = 训练段 Spearman IC 加权平均（更接近系统真实口径，
    但 IC 用训练段静态值近似，系统真实是"决策时点滚动 IC"）
  * 逐期收益 gross_t = sign(combo_t) × fwd_t（fwd = close_{t+1}/close_t − 1）
  * 成本：cost = turnover × cost_per_turn，turnover = factor_turnover(combo)
    （符号翻转比例）；net_t = gross_t − cost（与 net_pnl_parts 同式：整段一次性扣）
"""
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

from pbo_cscv import (cscv, dsr, segment_correlation_test, sharpe,  # noqa: E402
                      shuffle_null_pbo)

COST_RUNS = [0.0, 0.0004, 0.002]
COST_PRIMARY = 0.002
S_LIST = [8, 10, 12, 16]
N_PERM = 200
# ---- 数据窗冻结（可重复性的关键）----
# 生产引擎在并行会话里持续往 data/klines.db 追新 K 线，不冻结窗口则同一脚本两次
# 运行会落在不同数据尾部（本任务期间实测 04:00 → 04:15 → 04:30 逐次后移），
# 结果不可复现。这里固定"只用 ts <= WINDOW_END_MS 的已收盘 K 线"，
# 并把该窗口写进结果 JSON；文档里的数字都对应这个窗口。
# 注意：毫秒值一律由 ISO 串用 datetime.timestamp() 现算 —— 本任务第一版手工推算
# 的常量差了约 61 天（落到 2026-08-12），导致过一轮返工。不许再手算。
from datetime import datetime, timezone  # noqa: E402


def epoch_ms(iso: str) -> int:
    """ISO8601(UTC) → 毫秒时间戳。"""
    return int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp() * 1000)


WINDOW_END_ISO = "2026-10-12T04:15:00"
WINDOW_END_MS = epoch_ms(WINDOW_END_ISO)      # = 1791778500000

# ---- 轮次集冻结 ----
# 同理：并行会话的引擎还在持续往 evolve_rounds 落新赢家（本任务期间 2038 → 2040
# 又多了两轮），不冻结"用哪些轮次"，重跑就会多出候选配方。这里固定
# round_no <= DB_MAX_ROUND_NO，并把该值写进结果 JSON。
DB_MAX_ROUND_NO = 2040

# 生产同款嵌套切分（n=5000 时）：A=3000 B1=500 B2=250 C=1250
N_TRAIN = 3000


# --------------------------------------------------------------- 数据装载
def load_rounds():
    con = sqlite3.connect("file:%s?mode=ro" % (ROOT / "data/trader.db").as_posix(), uri=True)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT id, round_no, ts, symbol, timeframe, data_source, fitness, oos_ret,"
        " decay, status, selected_factors FROM evolve_rounds "
        "WHERE model='factor_miner' AND round_no <= ? ORDER BY id",
        (int(DB_MAX_ROUND_NO),))]
    con.close()
    for d in rows:
        try:
            d["factors"] = [str(f) for f in json.loads(d["selected_factors"] or "[]")
                            if str(f).strip()]
        except ValueError:
            d["factors"] = []
    return rows


def build_mat(symbol):
    import logging
    logging.basicConfig(level=logging.ERROR)
    from backtest import kline_store  # noqa: E402
    from factors.engine import compute_factor_matrix  # noqa: E402
    tf, bars = "15m", 5000
    syms = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    dfs = {}
    for s in syms:
        d = kline_store.load_df("binance", s, tf, bars, end_ms=WINDOW_END_MS)
        if d is None or len(d) < 500:
            raise SystemExit("kline 不足 %s" % s)
        dfs[s] = d
    base = dfs[symbol]
    if len(base) > bars:
        base = base.iloc[-bars:]
    idx = base.index
    mats = [compute_factor_matrix(dfs[s]).reindex(idx) for s in syms]
    m = pd.concat(mats, axis=1)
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


# --------------------------------------------------------------- 打分工具
def zexp(s: pd.Series) -> np.ndarray:
    return ((s - s.expanding().mean()) / (s.expanding().std() + 1e-12)).fillna(0.0).to_numpy(float)


def turnover_of(v: np.ndarray) -> float:
    v = np.where(v == 0.0, np.nan, v)
    d = np.abs(np.diff(np.sign(v)))
    d = d[np.isfinite(d)]
    return 0.0 if d.size == 0 else float((d / 2.0).mean())


def spearman(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 8:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def combo_series(mat: pd.DataFrame, factors, mode: str, train_ic: dict,
                 fwd: np.ndarray, close: pd.Series):
    """返回 (combo_values, turnover, cost, gross_per_bar, missing_factors)。"""
    cols = [c for c in factors if c in mat.columns]
    missing = [c for c in factors if c not in mat.columns]
    if not cols:
        return None
    Z = np.vstack([zexp(mat[c]) for c in cols])
    if mode == "eq":
        s = Z.mean(axis=0)
    else:  # ic 加权（训练段静态 IC，绝对值归一，符号保留）
        w = np.array([train_ic.get(c, 0.0) for c in cols], dtype=float)
        if np.all(np.abs(w) < 1e-9):
            w = np.ones(len(cols))
        w = w / np.sum(np.abs(w))
        s = (Z * w[:, None]).sum(axis=0)
    pos = np.nan_to_num(np.sign(s), nan=0.0)
    gross = pos * fwd
    to = turnover_of(s)
    return {"s": s, "turnover": to, "gross": gross, "missing": missing, "cols": cols}


# --------------------------------------------------------------- 面板构造
def build_panel(symbol, rows, mode, cost, mat, close):
    """返回 (R, names, meta)：R=(T,N) net 矩阵，列=唯一本标配方。"""
    fwd = np.nan_to_num((close.shift(-1) / close - 1.0).to_numpy(float), nan=0.0)
    # 训练段静态 IC（仅 ic 模式用；只用训练段 ⇒ 无前视）
    tr_close = close.iloc[:N_TRAIN]
    tr_fwd = (tr_close.shift(-1) / tr_close - 1.0).to_numpy(float)
    train_ic = {c: spearman(mat[c].to_numpy(float)[:N_TRAIN], tr_fwd) for c in mat.columns}

    rs = [r for r in rows if r["symbol"] == symbol and (r["fitness"] or 0) != 0
          and r["factors"]]
    combos, order = {}, []
    for r in rs:
        k = tuple(sorted(r["factors"]))
        if k not in combos:
            combos[k] = []
            order.append(k)
        combos[k].append(r["round_no"])

    T = len(mat)
    keep, names, meta = [], [], []
    for k in order:
        res = combo_series(mat, list(k), mode, train_ic, fwd, close)
        if res is None:
            continue
        net = res["gross"] - res["turnover"] * cost
        keep.append(net)
        names.append("|".join(k))
        meta.append({"key": list(k), "rounds": combos[k], "turnover": res["turnover"],
                     "cost": res["turnover"] * cost, "missing": res["missing"],
                     "gross_mean": float(np.mean(res["gross"])),
                     "net_mean": float(np.mean(net)),
                     "sr_gross": sharpe(res["gross"]), "sr_net": sharpe(net),
                     "n_cols_used": len(res["cols"]), "n_rounds_same_combo": len(combos[k])})
    R = np.vstack(keep).T if keep else np.zeros((T, 0))
    return R, names, meta


# --------------------------------------------------------------- 主流程
def main():
    rows = load_rounds()
    res = {"config": {"cost_primary": COST_PRIMARY, "cost_runs": COST_RUNS,
                      "S_list": S_LIST, "n_perm": N_PERM, "n_train": N_TRAIN,
                      "window_end_iso": WINDOW_END_ISO,
                      "window_end_ms": WINDOW_END_MS,
                      "db_max_round_no": DB_MAX_ROUND_NO},
           "panels": {}}

    # --------- 样本分层 ---------
    usable = [r for r in rows if (r["fitness"] or 0) != 0 and r["factors"]]
    res["strata"] = {
        "total_rows": len(rows),
        "fitness_nonzero": sum(1 for r in rows if (r["fitness"] or 0) != 0),
        "usable": len(usable),
        "by_symbol": dict(Counter(r["symbol"] for r in usable)),
        "by_status": dict(Counter(r["status"] for r in usable)),
        "by_data_source": dict(Counter(r["data_source"] for r in usable)),
        "by_n_factors": dict(Counter(len(r["factors"]) for r in usable)),
        "cross_symbol_rounds": sum(1 for r in usable if any("/" in f for f in r["factors"])),
        "ts_first": usable[0]["ts"], "ts_last": usable[-1]["ts"],
        "round_range": [min(r["round_no"] for r in usable), max(r["round_no"] for r in usable)],
    }

    for symbol in ("BTC/USDT", "ETH/USDT"):
        mat, close = build_mat(symbol)
        res["panels"][symbol] = {
            "n_bars": int(len(mat)), "n_factors_available": int(mat.shape[1]),
            "window": [str(mat.index[0]), str(mat.index[-1])],
            "factors_available": list(mat.columns),
            "runs": {},
        }
        for mode in ("eq", "ic"):
            for cost in COST_RUNS:
                R, names, meta = build_panel(symbol, rows, mode, cost, mat, close)
                key = "%s|cost=%s" % (mode, cost)
                entry = {"n_combos": int(R.shape[1]), "T": int(R.shape[0]),
                         "names": names, "meta": meta,
                         "sr_all": [round(sharpe(R[:, j]), 4) for j in range(R.shape[1])]
                         if R.shape[1] else [],
                         "mean_all": [round(float(np.mean(R[:, j])), 8)
                                      for j in range(R.shape[1])] if R.shape[1] else [],
                         "cscv": {}}
                for S in S_LIST:
                    entry["cscv"][str(S)] = cscv(R, S, "sharpe")
                res["panels"][symbol]["runs"][key] = entry
                _free(entry)
        print("[面板] %s 完成" % symbol)

    # --------- DSR（用 BTC+ETH 主口径 cost=0.002、eq 的候选池）----------
    res["dsr"] = dsr_block(res)

    # --------- 随机置换对照 ---------
    res["permutation"] = perm_block(rows)

    # --------- 跨标污染对照（含跨标组）----------
    res["cross_symbol_check"] = cross_block(rows)

    out = OUT / "pbo_results.json"
    out.write_text(json.dumps(res, ensure_ascii=False, default=_jl), encoding="utf-8")
    print("已写 %s (%.1f KB)" % (out.name, out.stat().st_size / 1024))
    return res


def _free(entry):
    """去掉大数组后再序列化体积控制（lambda 分布保留分位数即可）。"""
    for S, d in entry["cscv"].items():
        d.pop("_lambda", None)


def _jl(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _load_R(rows, symbol, mode, cost):
    mat, close = build_mat(symbol)
    return build_panel(symbol, rows, mode, cost, mat, close)


def dsr_block(res):
    """DSR：两种 N_trials 口径。

    口径 A（保守下界）：N = 不同配方数（历史赢家里的唯一配方集合）。
    口径 B（真实搜索强度下界）：N = 轮次 × 每轮 episode 数(8)（PPO 每轮评估 8 次）。
    两种都算并说明差异；V[SR] 用跨候选夏普的样本方差。
    """
    rows = load_rounds()
    out = {}
    for symbol in ("BTC/USDT", "ETH/USDT"):
        R, names, meta = _load_R(rows, symbol, "eq", COST_PRIMARY)
        if R.shape[1] < 2:
            continue
        srs = np.array([sharpe(R[:, j]) for j in range(R.shape[1])])
        best = int(np.argmax(srs))
        n_distinct = int(R.shape[1])
        n_rounds = sum(1 for r in rows if r["symbol"] == symbol
                       and (r["fitness"] or 0) != 0 and r["factors"])
        eps = 8
        blk = {"n_distinct_combos": n_distinct, "n_rounds": n_rounds,
               "episodes_per_round": eps, "best_combo_rounds": meta[best]["rounds"],
               "best_combo_key": meta[best]["key"],
               "best_combo_turnover": meta[best]["turnover"],
               "sr_variance_across_combos": float(np.var(srs, ddof=1)),
               "sr_all": [float(x) for x in srs],
               "dsr": {}}
        for label, n in (("A_distinct_combos", n_distinct),
                         ("B_rounds_x_episodes", n_rounds * eps)):
            blk["dsr"][label] = dsr(R[:, best], n_trials=n, trial_srs=srs)
            # 对照：以"全候选等权组合"为被检验策略
            eq_port = R.mean(axis=1)
            blk["dsr"][label + "__equal_weight_portfolio"] = dsr(
                eq_port, n_trials=n, trial_srs=srs)
        out[symbol] = blk
    # 合并口径 C：把两个标的的候选合到一起（跨标混合，只作对照）
    Rl, sr_all, meta_all, rounds_all = [], [], [], 0
    for symbol in ("BTC/USDT", "ETH/USDT"):
        R, names, meta = _load_R(rows, symbol, "eq", COST_PRIMARY)
        if R.shape[1]:
            Rl.append(R)
            sr_all += [sharpe(R[:, j]) for j in range(R.shape[1])]
            meta_all += meta
            rounds_all += sum(1 for r in rows if r["symbol"] == symbol
                              and (r["fitness"] or 0) != 0 and r["factors"])
    if Rl:
        Rc = np.hstack(Rl)
        srs = np.array(sr_all)
        best = int(np.argmax(srs))
        out["POOLED_across_symbols"] = {
            "n_distinct_combos": int(Rc.shape[1]), "n_rounds": rounds_all,
            "best_combo_rounds": meta_all[best]["rounds"],
            "sr_variance_across_combos": float(np.var(srs, ddof=1)),
            "dsr": {}}
        for label, n in (("A_distinct_combos", int(Rc.shape[1])),
                         ("B_rounds_x_episodes", rounds_all * 8)):
            out["POOLED_across_symbols"]["dsr"][label] = dsr(
                Rc[:, best], n_trials=n, trial_srs=srs)
    return out


def perm_block(rows):
    """零假设对照：打断"配方收益序列 ↔ 时间"的对齐，重算 PBO。

    实现要点（2026-10-12 修正）：真正的对照是 `shuffle_null_pbo` 里的**逐列循环移位**
    （保留每条序列的边际分布，只打断时间对齐）。
    ⚠️ 早先版本的"对列做无放回随机置换（打乱配方标签）"在数学上是**空操作**——
    PBO 只依赖"IS 最优列 + 该列 OOS 的相对秩"，整体列改名不改变任何统计量
    （实测 std=0.0000、与真实 PBO 逐位相同）⇒ 该对照无功效，已废弃。
    判读：真实 PBO 若落在移位分布内部 ⇒ 无法拒绝"选择过程无信息"。
    """
    out = {}
    for symbol in ("BTC/USDT", "ETH/USDT"):
        R, names, meta = _load_R(rows, symbol, "eq", COST_PRIMARY)
        if R.shape[1] < 4:
            continue
        rec = {"n_combos": int(R.shape[1]), "T": int(R.shape[0]), "by_S": {},
               "by_cost": {}}
        for S in S_LIST:
            base = cscv(R, S, "sharpe")
            true_pbo = base["pbo"]
            sh = shuffle_null_pbo(R, S, n_perm=N_PERM, metric="sharpe")
            sc = segment_correlation_test(R, S, n_perm=N_PERM, metric="sharpe")
            rec["by_S"][str(S)] = {
                "true_pbo": true_pbo,
                "true_pbo_mirror": base["pbo_mirror_p_lam_ge_0"],
                "lambda_mean": base["lambda_mean"],
                "lambda_median": base["lambda_median"],
                "lambda_quantiles": base["lambda_quantiles"],
                "omega_mean": base["omega_mean"],
                "oos_rank_pct_mean": base["oos_rank_pct_mean"],
                "n_tied_winners_mean": base["n_tied_winners_mean"],
                "shuffle_null": {k: sh[k] for k in
                                 ("kind", "perm_mean", "perm_std", "perm_q",
                                  "p_one_sided_lower", "p_one_sided_upper",
                                  "two_sided_p", "n_perm", "seed", "n_splits_used")},
                "shuffle_null_vals": sh["perm_vals"],
                "common_movement": {k: sc[k] for k in
                                    ("avg_corr_true", "null_corr_mean",
                                     "null_corr_p95", "p_true_le_null",
                                     "seg_common_std", "pbo_demeaned", "pbo_raw")},
            }
            print("  [null] %s S=%-2d 真实PBO=%.4f | 循环移位null %.4f±%.4f "
                  "下尾p=%.3f | 跨配方共同相关=%.3f(null %.3f)" % (
                      symbol, S, true_pbo, sh["perm_mean"], sh["perm_std"],
                      sh["p_one_sided_lower"], sc["avg_corr_true"],
                      sc["null_corr_mean"]))
        # 成本敏感性下的 PBO（同一 S 列表）
        mat_s, close_s = build_mat(symbol)
        for cost in COST_RUNS:
            Rc, _, meta_c = build_panel(symbol, rows, "eq", cost, mat_s, close_s)
            rec["by_cost"][str(cost)] = {
                "n_combos": int(Rc.shape[1]),
                "cscv": {str(S): cscv(Rc, S, "sharpe") for S in S_LIST},
                "sr_all": [round(sharpe(Rc[:, j]), 6) for j in range(Rc.shape[1])],
                "turnover_all": [round(m["turnover"], 6) for m in meta_c],
                "net_mean_all": [round(m["net_mean"], 8) for m in meta_c],
                "gross_mean_all": [round(m["gross_mean"], 8) for m in meta_c],
            }
        out[symbol] = rec
    return out


def cross_block(rows):
    """跨标污染对照：本标 only（配方无 '/'）vs 含跨标（配方带 '{sym}/' 前缀）。

    含跨标组在主矩阵里会掉列 ⇒ 单独统计"掉列数"和"能在本标矩阵里解析的比例"。
    """
    out = {}
    for symbol in ("BTC/USDT", "ETH/USDT"):
        lc = [r for r in rows if r["symbol"] == symbol and (r["fitness"] or 0) != 0
              and r["factors"] and not any("/" in f for f in r["factors"])]
        cc = [r for r in rows if r["symbol"] == symbol and (r["fitness"] or 0) != 0
              and r["factors"] and any("/" in f for f in r["factors"])]
        out[symbol] = {"n_local_only_rounds": len(lc), "n_cross_rounds": len(cc),
                       "cross_round_nos": [r["round_no"] for r in cc]}
    # 全部跨标轮（不分标的）
    cc = [r for r in rows if (r["fitness"] or 0) != 0 and r["factors"]
          and any("/" in f for f in r["factors"])]
    out["ALL_cross_rounds"] = [
        {"round_no": r["round_no"], "symbol": r["symbol"], "fitness": r["fitness"],
         "factors": r["factors"]} for r in cc]
    # 含跨标组能否进 PBO？以 BTC/USDT 矩阵为例算"因子可解析率"
    mat, close = build_mat("BTC/USDT")
    stat = []
    for r in cc:
        pref = "%s/" % r["symbol"]
        resolvable = [f for f in r["factors"]
                      if (f in mat.columns) or f.startswith(pref)]
        stat.append({"round_no": r["round_no"], "symbol": r["symbol"],
                     "n_factors": len(r["factors"]),
                     "n_resolvable_in_own_symbol_matrix": len(resolvable)})
    out["resolvability_probe_BTC_matrix"] = stat
    return out


if __name__ == "__main__":
    main()
