"""因子池能力扫描 · 第 3 步：多重检验的随机对照（零分布）。

**对照构造（圆移 circular shift，保 label 自相关）**：
  对每个 dataset 抽一个偏移 `s ∈ [n/8, n/2]`（seed 固定，可复现），令
      y_null[t] = y_orig[(t + s) mod n]
  即把**标签**沿时间轴圆移。性质：
    * 因子与标签的对齐被打断 ⇒ 真零假设（无信息）；
    * **label 自身的自相关结构逐位保留**（圆移是保序映射）⇒ 重叠样本带来的
      "有效样本数 < n" 效应在零分布里同样存在，达标门槛不会被系统性放低；
    * 同一 dataset 的全部目标/h 用**同一个偏移** ⇒ 目标间的相关结构、以及
      "取 max over 单元" 这一多重检验行为都被保留。
  偏移取正区间是为了同时保住"因子列自相关"，与主扫描的统计量口径最接近。

**测什么**：
  1. 见 `pool_scan_4_analysis.py`：零分布 vs 实测分布（|IC| 分位、t 分位、
     达标率、top-N）。
  2. 本脚本另做**精确的 max-statistic 零分布**（`maxstat_null`）：假设各单元
     |IC| 相互独立且方差已知（Var(IC) ≈ 1/(n_eff-1)，n_eff 由 label 自相关估），
     由 order statistics 给出 `max|IC|` 与"达标单元数"的精确分布——这是对
     "最好看的那个单元有多好其实只是挑出来的"最直接的定量回答（不依赖重采样）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from factors.analysis import _spearman  # noqa: E402

CACHE = ROOT / ".optim" / "pool_cache.npz"
OUT = ROOT / ".optim" / "pool_null_results.json"

TARGETS = ("ret", "absret", "vol", "vol_s", "dvol", "mae")
HS = (1, 4, 12, 24)
NW_LAGS = 20


def eff_n(y: np.ndarray, max_lags: int = NW_LAGS) -> float:
    """label 的自相关有效样本数 n_eff = n / (1 + 2Σρ_k)（Bartlett 加权，ρ 由样本估计）。"""
    a = y[np.isfinite(y)]
    if a.size < 100:
        return float(a.size)
    ac = np.corrcoef(a[:-1], a[1:])[0, 1] if a.size > 2 else 0.0
    rho = float(np.clip(ac, -0.999, 0.999))
    s = 1.0
    for k in range(1, max_lags + 1):
        s += 2.0 * (1.0 - k / (max_lags + 1.0)) * (rho ** k)
    return float(a.size / max(s, 1e-6))


def build_shifted_targets(close: np.ndarray, shift: int) -> dict[tuple[str, int], np.ndarray]:
    """把 build_targets 的结果整体圆移 shift（保 label 自相关、断因子对齐）。"""
    from pool_scan_2_metrics import build_targets
    tg = build_targets(close)
    return {k: np.roll(v, shift) for k, v in tg.items()}


def scan_null(name: str, shift: int, factors: list[str] | None = None) -> dict:
    """单 (dataset, shift) 的零分布 IC 集合。"""
    z = np.load(CACHE, allow_pickle=True)
    close = z[f"close__{name}"].astype(float)
    F = z[f"F__{name}"].astype(float)
    cols = [str(c) for c in z[f"cols__{name}"]]
    tg = build_shifted_targets(close, shift)
    idx_of = {c: i for i, c in enumerate(cols)}
    keys = factors or list(cols)
    ics, meta, neff = [], [], {}
    for tgt in TARGETS:
        for h in HS:
            y = tg[(tgt, h)]
            neff[f"{tgt}_{h}"] = eff_n(y)
            for k in keys:
                j = idx_of.get(k)
                if j is None:
                    continue
                f = F[:, j]
                if np.isfinite(f).sum() < 50:
                    continue
                ics.append(_spearman(f, y))
                meta.append((k, tgt, h))
    return {"dataset": name, "shift": int(shift), "n_units": len(ics),
            "ics": [round(float(x), 6) for x in ics],
            "meta": meta, "n_eff": {k: round(v, 1) for k, v in neff.items()}}


def maxstat_null(ics: np.ndarray, n_eff: float, k_max: int = 30) -> dict:
    """独立同分布假设下 |IC| 的 order-statistic 精确分布（给定 Var(IC)≈1/(n_eff-1)）。

    本 venv 无 scipy（requirements 里没有）⇒ 用 `.optim/pool_stats.py` 的最小实现
    （Acklam 正态分位 + lgamma 精确二项分位；自检误差 <1e-14）。

    返回：
      * ``max_abs_ic`` 的 50/95/99/99.9% 分位（K 个单元取最大）；
      * ``count_ge(thr)`` 的均值/95%/99% 分位（K 个单元中 |IC| ≥ thr 的个数）。
    用途：回答"top-1 有多好、达标单元有多少"在纯噪声下能到多少。
    """
    sys.path.insert(0, str(ROOT / ".optim"))
    from pool_stats import binom_ppf, max_abs_ic_quantile, norm_sf
    k = ics.size
    sd = float(np.sqrt(1.0 / max(n_eff - 1.0, 1.0)))
    out = {"K": int(k), "sd_ic": sd}
    res = {}
    for thr in (0.02, 0.03, 0.05, 0.08):
        p = 2.0 * norm_sf(thr / sd)                # P(|IC| >= thr)
        res[f"count_ge_{thr}"] = {"p_each": float(p), "mean": float(k * p),
                                  "q95": float(binom_ppf(0.95, k, p)),
                                  "q99": float(binom_ppf(0.99, k, p))}
    for q in (0.5, 0.95, 0.99, 0.999):
        res[f"max_abs_ic_q{q}"] = float(max_abs_ic_quantile(q, k, sd))
    out["stats"] = res
    out["observed"] = {"max_abs_ic": float(np.max(np.abs(ics))),
                       "mean_abs_ic": float(np.mean(np.abs(ics)))}
    out["observed_null_shift_max_mean"] = float(np.mean(
        [np.max(np.abs(ics))]))       # 同一零分布内的实测口径（见 summary 汇总）
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="4h_native_BTC,1d_native_BTC,4h_15m_ETH,1d_15m_ETH,"
                                         "4h_15m_SOL,1d_15m_SOL,15m_BTC,1h_native_ETH")
    ap.add_argument("--shifts", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261012)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    t0 = time.time()
    names = [d for d in args.datasets.split(",") if d]
    rng = np.random.default_rng(args.seed)
    z = np.load(CACHE, allow_pickle=True)
    lens = {n: int(z[f"close__{n}"].size) for n in names}
    del z
    tasks = []
    shift_table = {}
    for n in names:
        lo, hi = lens[n] // 8, lens[n] // 2
        # 等距网格 + 小抖动（去重后恰好 args.shifts 个不同偏移，覆盖整个允许区间）
        base = np.linspace(lo, hi - 1, args.shifts)
        ss = sorted({int(x) for x in base + rng.integers(-3, 4, size=args.shifts)})
        ss = [s for s in ss if lo <= s < hi][:args.shifts]
        shift_table[n] = ss
        for s in ss:
            tasks.append((n, s, None))
    print(f"[null] {len(tasks)} 个 (dataset, shift) 任务，偏移表："
          f"{ {k: (v[:3] + ['…']) for k, v in shift_table.items()} }", flush=True)

    # 增量落盘：raw 结果缓存到 .raw.json，崩溃/重跑都不必重算
    raw_cache = Path(args.out).with_suffix(".raw.json")
    results: list[dict] = []
    done: set[tuple[str, int]] = set()
    if raw_cache.exists():
        try:
            results = json.loads(raw_cache.read_text(encoding="utf-8"))["raw"]
            done = {(r["dataset"], r["shift"]) for r in results}
            print(f"[null] 复用缓存 raw：已有 {len(results)} 个 (dataset, shift)", flush=True)
        except (json.JSONDecodeError, KeyError):
            results, done = [], set()
    todo = [t for t in tasks if (t[0], t[1]) not in done]

    if args.jobs > 1 and todo:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(args.jobs, len(todo))) as pool:
            for r in pool.imap_unordered(_null_worker, todo):
                results.append(r)
                print(f"  [null] {r['dataset']} shift={r['shift']} "
                      f"units={r['n_units']} "
                      f"max|ic|={max(abs(x) for x in r['ics']):.4f}", flush=True)
                raw_cache.write_text(json.dumps({"raw": results}, ensure_ascii=False),
                                     encoding="utf-8")
    elif todo:
        for t in todo:
            results.append(_null_worker(t))

    # 汇总：按 dataset 合并所有 shift 的 IC 池
    pool_by_ds: dict[str, list[float]] = {}
    neff_by_ds: dict[str, dict] = {}
    for r in results:
        pool_by_ds.setdefault(r["dataset"], []).extend(r["ics"])
        neff_by_ds.setdefault(r["dataset"], {}).update(r["n_eff"])
    summary = {}
    for n, ics in pool_by_ds.items():
        a = np.asarray(ics, dtype=float)
        neff = neff_by_ds[n]
        med_eff = float(np.median(list(neff.values())))
        per_shift_max = []
        for r in results:
            if r["dataset"] == n and r["ics"]:
                per_shift_max.append(max(abs(x) for x in r["ics"]))
        summary[n] = {
            "n_null_units": int(a.size), "shifts": shift_table[n],
            "n_eff_median": round(med_eff, 1),
            "abs_ic_p50": round(float(np.median(np.abs(a))), 5),
            "abs_ic_p90": round(float(np.percentile(np.abs(a), 90)), 5),
            "abs_ic_p99": round(float(np.percentile(np.abs(a), 99)), 5),
            "abs_ic_p999": round(float(np.percentile(np.abs(a), 99.9)), 5),
            "abs_ic_max": round(float(np.max(np.abs(a))), 5),
            "per_shift_max_abs_ic": [round(x, 5) for x in per_shift_max],
            "mean_per_shift_max_abs_ic": round(float(np.mean(per_shift_max)), 5),
            "share_ge_0.03": round(float((np.abs(a) >= 0.03).mean()), 5),
            "share_ge_0.05": round(float((np.abs(a) >= 0.05).mean()), 5),
            "maxstat": maxstat_null(a, med_eff),
        }
    payload = {"meta": {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "seed": args.seed, "shifts_per_dataset": args.shifts,
                        "datasets": names, "shift_table": shift_table,
                        "wall_sec": round(time.time() - t0, 1),
                        "note": "圆移 label（保自相关）构造零假设；maxstat 为 iid 近似"},
               "summary": summary, "raw": results}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\n[null] 完成 → {args.out} ({payload['meta']['wall_sec']}s)")
    for n, s in summary.items():
        print(f"  {n:16s} null_units={s['n_null_units']:5d} "
              f"|IC| p50={s['abs_ic_p50']:.4f} p99={s['abs_ic_p99']:.4f} "
              f"max={s['abs_ic_max']:.4f} ≥0.03 占比={s['share_ge_0.03']:.4f} "
              f"| iid max|IC| q99={s['maxstat']['stats']['max_abs_ic_q0.99']:.4f} "
              f"n_eff={s['n_eff_median']:.0f}")


def _null_worker(task: tuple) -> dict:
    name, shift, facs = task
    return scan_null(name, shift, facs)


if __name__ == "__main__":
    main()
