"""因子池能力扫描 · 第 2 步：全量指标扫描（纯分析，不训练 RL）。

**口径单一真源**：所有 rank IC / ICIR / 换手 / 分层 一律复用 `factors/analysis.py`
的现成函数，不另写一套：
  * `_spearman`            → 全样本点 IC（与 factor_ic 的 rank_ic 同函数）
  * `_rolling_ic`          → 滚动窗 rank IC 序列（window=60, step=30，见文档 §1）
  * `_newey_west_std`      → ICIR 分母（自相关修正长程标准差，与 factor_ic 同源）
  * `factor_turnover`      → 信号方向翻转率
  * `factor_group_returns` → 5 分层单调性（分层子集）
  * `drl.factor_env.net_pnl_parts` → gross/cost/net 记账（与训练奖励同一记账源）
  * `net_pnl_parts` 的 cost 口径：cost/根 = turnover × 0.002（cost_per_turn=0.002）

每个单元的指标见 `unit_metrics()` 的返回键；每行额外落 2/3 与 1/3 分段的 IC/t。

**与训练口径的差异（必须声明）**：
  训练里 rank_ic 是"最后一根上窗口长 ic_window 的单点 spearman"，本扫描的点 IC 是
  **全样本单次 spearman**（对全序列一次排序）——后者是标准 IC 定义，统计效率最高；
  稳健性由滚动 IC 序列（ICIR / 胜率 / NW-t）与 2/3·1/3 分段共同给出。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from drl.factor_env import net_pnl_parts                        # noqa: E402
from factors.analysis import (_newey_west_std, _rolling_ic,      # noqa: E402
                              _spearman, factor_turnover)

CACHE = ROOT / ".optim" / "pool_cache.npz"
OUT = ROOT / ".optim" / "pool_scan_results.json"

IC_WINDOW = 60          # 滚动 IC 窗长（根）
IC_STEP = 30            # 滚动 IC 步长（根）→ 窗重叠 50%
NW_LAGS = 20            # ICIR 的 Newey-West 滞后（固定，跨周期可比）
COST_PER_TURN = 0.002   # 与 drl/evolve_engine.py 的 factor_cost_per_turn 同值
MIN_SAMPLES = 200       # 单元有效样本下限
HS = (1, 4, 12, 24)
TARGETS = ("ret", "absret", "vol", "vol_s", "dvol", "mae")

# 数据分层：primary 主结论（4h / 1d）、control 对照（15m / 1h）、alt 其他标的
PRIMARY = ["4h_native_BTC", "1d_native_BTC"]
PRIMARY_ALT = ["4h_15m_ETH", "1d_15m_ETH", "4h_15m_SOL", "1d_15m_SOL"]
CONTROL = ["4h_15m_BTC", "1d_15m_BTC", "1h_15m_BTC", "1h_native_ETH", "1h_native_SOL",
           "15m_BTC"]
ALT = ["4h_15m_XRP", "1d_15m_XRP", "4h_15m_DOGE", "1d_15m_DOGE",
       "1h_15m_ETH", "1h_15m_SOL", "1h_15m_XRP", "1h_15m_DOGE"]

META_KEYS = ["symbol", "tf", "source", "bars", "start", "end"]


# ---------------------------------------------------------------- 前瞻目标
def _slide(a: np.ndarray, w: int, fn) -> np.ndarray:
    """长度 n 数组的滑窗归约 → 长度 n 数组，out[t] = fn(a[t:t+w])（尾部不足 w 为 NaN）。

    实现在长度 n+w-1 的补零视图上做规约（O(n) 内存、无 Python 循环）：
    窗口 k 覆盖 padded[k : k+w] = a[max(0,k-w+1) : k+1]，故 padded[0 : n] 即位点 0..n-1。
    """
    n = a.size
    if n < w:
        return np.full(n, np.nan)
    pad = np.concatenate((np.zeros(w - 1, dtype=float), a))
    sw = np.lib.stride_tricks.sliding_window_view(pad, w)
    return fn(sw, axis=-1)


def _fwd_stats(close: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """逐根前瞻统计：未来 h 根的收益 sd / 下行波动 / 最大不利偏移。

    **索引代数（显式声明，避免此前出现过的 off-by-one）**：
      close 有 n 根，单根收益 r_j = close[j]/close[j-1]-1（r_0 = 0 占位）。
      时点 t 的前瞻窗 = 收益索引 j ∈ [t+1, t+h]，该窗完整落在样本内的充要条件是
      t + h <= n - 1 ⇔ t <= n-1-h ⇒ **合法时点 t = 0 .. n-1-h，共 n-h 个**。
      前缀和 c1[i] = Σ_{j<i} r_j ⇒ Σ_{j=t+1}^{t+h} r_j = c1[t+h+1] - c1[t+1]。
      故折叠下标 i = t（i 直接就是时点），长度 n-h。
      t > n-1-h 处窗越界 ⇒ 输出 NaN（末尾恰好 h 个 NaN，与 fwd_ret 一致）。

    **口径声明（vol 含不含"当期→下一根"那根）**：本函数的 vol 窗含 r_{t+1}
    （即 t→t+1 那根）。实测（.optim/pool_probe_voldef.py）：把该根排除后的
    严格未来口径 vol_s 给出的 IC 只低 1~3%（如 4h BTC atr_pct h=24：0.6422 → 0.6374）
    ⇒ 高 IC 不是"窗里塞了当期那根"造成的，是真实的波动率聚集。
    vol_s 也进扫描（TARGETS 里），两者并列报告。
    """
    close = np.asarray(close, dtype=float)
    n = close.size
    r = np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[1:] = close[1:] / close[:-1] - 1.0
    rn = np.nan_to_num(r, nan=0.0)
    c1 = np.concatenate(([0.0], np.cumsum(rn)))
    c2 = np.concatenate(([0.0], np.cumsum(rn * rn)))
    r2 = np.where(rn < 0.0, rn * rn, 0.0)
    c3 = np.concatenate(([0.0], np.cumsum(r2)))
    n_valid = n - h
    out_sd = np.full(n, np.nan)
    out_dsd = np.full(n, np.nan)
    out_sds = np.full(n, np.nan)
    fr = _slide(close[::-1], h + 1, lambda w, axis: np.max(w, axis=axis))
    fmax = np.full(n, np.nan)
    if n_valid >= 0:
        s = c1[h + 1: n + 1] - c1[1: n - h + 1]      # 长度 n-h；s[t] = Σ_{t+1..t+h} r
        s2 = c2[h + 1: n + 1] - c2[1: n - h + 1]
        s3 = c3[h + 1: n + 1] - c3[1: n - h + 1]
        var = np.maximum(s2 / h - (s / h) ** 2, 0.0)
        # ddof=0（总体标准差）：h=1 时退化为 |r|（ddof=1 在 h=1 无定义）；
        # h>1 时与 ddof=1 只差常数 √(h/(h-1)) ⇒ 秩 IC 逐位不变（单调变换）。
        out_sd[:n_valid] = np.sqrt(var)
        # 下行波动（下行半偏差口径）：负收益均方根除以 h（与 h 可比；无负收益记 0）
        out_dsd[:n_valid] = np.sqrt(s3 / h)
        fmax[:n_valid] = fr[::-1][:n_valid]          # max(close[t..t+h]) == fr[n-1-t]
        # vol_s：严格未来窗 r_{t+2..t+h+1}（排除 t→t+1 那根），t = 0..n-h-2
        nv2 = n - h - 1
        if nv2 > 0:
            s_s = c1[h + 2: n + 1] - c1[2: n - h + 1]
            s2_s = c2[h + 2: n + 1] - c2[2: n - h + 1]
            var_s = np.maximum(s2_s / h - (s_s / h) ** 2, 0.0)
            out_sds[:nv2] = np.sqrt(var_s[:nv2])
    with np.errstate(invalid="ignore", divide="ignore"):
        mae = close / fmax - 1.0
    return out_sd, out_dsd, mae, out_sds


def build_targets(close: np.ndarray) -> dict[tuple[str, int], np.ndarray]:
    """全部 (target, h) 目标序列。"""
    close = np.asarray(close, dtype=float)
    out: dict[tuple[str, int], np.ndarray] = {}
    for h in HS:
        fwd = np.full(close.size, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            fwd[:-h] = close[h:] / close[:-h] - 1.0
        out[("ret", h)] = fwd
        out[("absret", h)] = np.abs(fwd)
        sd, dsd, mae, sds = _fwd_stats(close, h)
        out[("vol", h)] = sd
        out[("vol_s", h)] = sds
        out[("dvol", h)] = dsd
        out[("mae", h)] = mae
    return out


# ---------------------------------------------------------------- 单单元指标
def unit_metrics(f: np.ndarray, y: np.ndarray, ts_ms: np.ndarray) -> dict | None:
    """一个 (因子, 目标, h, dataset) 单元的全部指标。样本不足返回 None。"""
    finite = np.isfinite(f) & np.isfinite(y)
    n = int(finite.sum())
    if n < MIN_SAMPLES:
        return None
    if np.nanstd(f[finite]) < 1e-12 or np.nanstd(y[finite]) < 1e-12:
        # 该切片上因子或目标为常数 ⇒ 秩相关无定义（factor_correlation 同理记 0）。
        # 不产出单元（避免"常数因子"污染 IC 分布），由调用方计数。
        return None
    fs = pd.Series(f)
    rs = pd.Series(y)
    ic = float(_spearman(f, y))
    ic_series = _rolling_ic(fs, pd.Series(np.zeros(f.size)), h=1, window=IC_WINDOW,
                            step=IC_STEP, fwd=rs)
    ics = ic_series[ic_series.notna()].to_numpy(dtype=float)
    n_win = int(ics.size)
    ic_std = float(np.std(ics, ddof=1)) if n_win > 1 else 0.0
    nw = float(_newey_west_std(ics, max_lags=NW_LAGS)) if n_win > 2 else 0.0
    ic_mean = float(ics.mean()) if n_win else 0.0
    icir = float(ic_mean / (nw + 1e-12)) if n_win > 5 else 0.0
    win = float((ics > 0).mean()) if n_win else 0.0
    # HAC t：以影响函数 a_i = 中心化标准化秩之积为序列（其均值 == spearman）
    rk_f = _rank_std(f)
    rk_y = _rank_std(y)
    a = rk_f * rk_y
    a = a[np.isfinite(a)]
    a_se = float(_newey_west_std(a, max_lags=NW_LAGS)) if a.size > 2 else 0.0
    t_hac = float(ic / (a_se / np.sqrt(a.size) + 1e-12)) if a.size else 0.0
    t_naive = float(ic * np.sqrt(max(n - 2, 1) / max(1e-12, 1.0 - ic * ic)))
    # 经济性（与训练奖励同一记账源）
    pos = np.nan_to_num(np.sign(f), nan=0.0)
    gross = float(np.mean(pos * np.nan_to_num(y, nan=0.0)))
    turn = float(factor_turnover(fs))
    parts = net_pnl_parts(f, y, turn, COST_PER_TURN)
    cost = float(parts["cost"])
    entry = {
        "n": n, "n_win": n_win, "rank_ic": round(ic, 6),
        "ic_win": round(float((pos * np.nan_to_num(y, nan=0.0) > 0).mean()), 4),
        "ic_mean": round(ic_mean, 6), "icir": round(icir, 6),
        "ic_std": round(ic_std, 6), "ic_std_nw": round(nw, 6),
        "ic_win_rate": round(win, 4),
        "t_hac": round(t_hac, 3), "t_naive": round(t_naive, 3),
        "turnover": round(turn, 4), "gross": round(gross, 8),
        "cost": round(cost, 8), "net": round(float(parts["net"]), 8),
        # 用**落盘后**的两个数判大小：gross/cost 各自四舍五入到 1e-8，若先算 bool
        # 再舍入，会有 ~500 个单元出现 "flag=True 但 gross==cost" 的显示矛盾。
        "gross_gt_cost": bool(round(gross, 8) > round(cost, 8)),
        "breakeven_cost_per_turn": (round(gross / turn, 8) if turn > 0 else None),
        "pos_share": round(float(np.mean(np.abs(pos))), 4),
    }
    return entry


def _rank_std(a: np.ndarray) -> np.ndarray:
    """标准化秩（NaN 保持）：影响函数 a = z(rank(f))·z(rank(y))，mean(a) == spearman。"""
    from factors.analysis import _numpy_rank  # noqa: E402
    r = _numpy_rank(a)
    fin = np.isfinite(r)
    out = np.full(r.size, np.nan)
    if fin.sum() < 2:
        return out
    mu = float(np.mean(r[fin]))
    sd = float(np.std(r[fin]))
    if sd < 1e-12:
        return out
    out[fin] = (r[fin] - mu) / sd
    return out


def segment_ic(f: np.ndarray, y: np.ndarray, lo: int, hi: int) -> dict:
    """子段点 IC + 有效样本（复用同一 _spearman）。"""
    fs, ys = f[lo:hi], y[lo:hi]
    fin = np.isfinite(fs) & np.isfinite(ys)
    n = int(fin.sum())
    if n < MIN_SEG:
        return {"n": n, "rank_ic": None}
    if np.nanstd(fs[fin]) < 1e-12 or np.nanstd(ys[fin]) < 1e-12:
        return {"n": n, "rank_ic": 0.0}
    return {"n": n, "rank_ic": round(float(_spearman(fs, ys)), 6)}


MIN_SEG = 100


# ---------------------------------------------------------------- 扫描
def scan_dataset(name: str, F: np.ndarray, cols: list[str], close: np.ndarray,
                 ts_ms: np.ndarray, meta: dict, do_groups: bool,
                 factors: list[str] | None = None) -> tuple[list[dict], dict]:
    t0 = time.time()
    targets = build_targets(close)
    n = close.size
    split = int(n * 2 / 3)
    rows: list[dict] = []
    rep = {"units": 0, "skip_target_samples": 0, "skip_unit_samples": 0,
           "skip_degenerate": 0}
    idx_of = {c: i for i, c in enumerate(cols)}
    keys = factors if factors is not None else list(cols)
    for tgt in TARGETS:
        for h in HS:
            y = targets[(tgt, h)]
            if int(np.isfinite(y).sum()) < MIN_SAMPLES:
                rep["skip_target_samples"] += 1
                continue
            for key in keys:
                if key not in idx_of:
                    continue
                f = F[:, idx_of[key]].astype(float)
                fin = np.isfinite(f) & np.isfinite(y)
                if int(fin.sum()) < MIN_SAMPLES:
                    rep["skip_unit_samples"] += 1
                    continue
                if np.nanstd(f[fin]) < 1e-12 or np.nanstd(y[fin]) < 1e-12:
                    rep["skip_degenerate"] += 1
                    continue
                m = unit_metrics(f, y, ts_ms)
                if m is None:
                    rep["skip_unit_samples"] += 1
                    continue
                m.update({"dataset": name, "factor": key, "target": tgt, "h": h, **meta})
                m["seg1"] = segment_ic(f, y, 0, split)
                m["seg2"] = segment_ic(f, y, split, n)
                s1, s2 = m["seg1"]["rank_ic"], m["seg2"]["rank_ic"]
                m["seg_same_sign"] = (None if s1 is None or s2 is None
                                      else bool(np.sign(s1) == np.sign(s2)))
                if do_groups:
                    m["groups"] = group_profile(f, y)
                rows.append(m)
    rep["units"] = len(rows)
    print(f"[scan] {name}: {len(rows)} units in {time.time() - t0:.1f}s "
          f"(skip: target={rep['skip_target_samples']} "
          f"unit={rep['skip_unit_samples']} const={rep['skip_degenerate']})", flush=True)
    return rows, rep


def group_profile(f: np.ndarray, y: np.ndarray, n_groups: int = 5) -> dict | None:
    """5 分层均值 + 单调性 —— **语义与 factors.analysis.factor_group_returns 逐行对齐**。

    为什么不直接调 `factor_group_returns`：它的签名是 `(mat, close, h)`，内部
    `fwd = forward_returns(close, h)`——即它**自己**从 close 重算收益率，不接受
    预计算的 fwd。本扫描的前瞻目标不是 close 的 shift（vol/dvol/mae 都不是），
    把 fwd 当 close 传进去会得到"收益率的收益率"（实测会把 spread 放大到
    错误的量级）。因此这里**镜像**同一套分组口径（同一 qcut(rank(method='first'),
    5) + groupby mean + 同一 monotonic 判据），只把 fwd 换成已算好的目标序列。
    """
    tmp = pd.DataFrame({"f": pd.Series(f), "ret": pd.Series(y)}).dropna(subset=["f", "ret"])
    if len(tmp) < n_groups * 10:
        return None
    try:
        q = pd.qcut(tmp["f"].rank(method="first"), n_groups, labels=False) + 1
        tmp = tmp.assign(g=q)
        grp = tmp.groupby("g")["ret"].mean()
        groups = {int(k): round(float(v), 8) for k, v in grp.items()}
        rets = grp.to_numpy(dtype=float)
        monotonic = bool((np.diff(rets) >= 0).all() or (np.diff(rets) <= 0).all())
        spread = float(rets[-1] - rets[0])
    except (ValueError, TypeError):
        return None
    return {"spread": spread, "monotonic": monotonic,
            "n_groups_present": int(len(groups)),
            "g1": groups.get(1), "g5": groups.get(n_groups)}


def _scan_worker(task: tuple) -> tuple[list[dict], dict]:
    """子进程入口：单 dataset 全量扫描（可并行，结果与串行逐位一致——无随机成分）。"""
    name, meta, only, facs, do_groups = task
    z = np.load(CACHE, allow_pickle=True)
    F = z[f"F__{name}"].astype(float)
    cols = [str(c) for c in z[f"cols__{name}"]]
    close = z[f"close__{name}"].astype(float)
    ts_ms = z[f"ts__{name}"]
    if only:
        keep = [i for i, c in enumerate(cols) if c in only]
        F, cols = F[:, keep], [cols[i] for i in keep]
    return scan_dataset(name, F, cols, close, ts_ms, meta, do_groups, facs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="")
    ap.add_argument("--factors", default="")
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only-fields", default="")
    args = ap.parse_args()

    t0 = time.time()
    z = np.load(CACHE, allow_pickle=True)
    proof = json.loads((ROOT / ".optim" / "pool_data_proof.json").read_text(encoding="utf-8"))
    all_ds = list(proof["datasets"].keys())
    want = [d for d in (args.datasets.split(",") if args.datasets else all_ds) if d]
    facs = [f for f in args.factors.split(",") if f] or None
    only = set(args.only_fields.split(",")) if args.only_fields else None

    tasks = []
    for name in want:
        dmeta = proof["datasets"][name]
        tasks.append((name, {k: dmeta[k] for k in META_KEYS}, only, facs, args.groups))

    results: list[tuple[list[dict], dict]] = []
    if args.jobs > 1 and len(tasks) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(args.jobs, len(tasks))) as pool:
            for r in pool.imap_unordered(_scan_worker, tasks):
                results.append(r)
    else:
        for t in tasks:
            results.append(_scan_worker(t))
    rows = [r for res, _ in results for r in res]
    skip_report = {t[0]: rep for t, (_, rep) in zip(tasks, results)}
    del z

    payload = {
        "meta": {
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ic_window": IC_WINDOW, "ic_step": IC_STEP, "nw_lags": NW_LAGS,
            "cost_per_turn": COST_PER_TURN, "min_samples": MIN_SAMPLES,
            "horizons": list(HS), "targets": list(TARGETS),
            "datasets": want, "n_units": len(rows),
            "factor_keys": proof["factor_keys"],
            "layers": {"primary": PRIMARY, "primary_alt": PRIMARY_ALT,
                       "control": CONTROL, "alt": ALT},
            "口径": "rank IC = factors.analysis._spearman 全样本；滚动 IC 序列 = "
                    "_rolling_ic(window=60, step=30)；ICIR 分母 = _newey_west_std(lags=20)；"
                    "turnover = factor_turnover；gross/cost = net_pnl_parts(cost_per_turn=0.002)",
            "wall_sec": None,
            "skip_report": skip_report,
        },
        "rows": rows,
    }
    payload["meta"]["wall_sec"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[scan] 完成：{len(rows)} units → {args.out} ({payload['meta']['wall_sec']}s)",
          flush=True)


if __name__ == "__main__":
    main()
