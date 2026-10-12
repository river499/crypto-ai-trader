# -*- coding: utf-8 -*-
"""PBO 第 2 步：CSCV / PBO + DSR 主引擎（向量化版）。

**纯计算库**（不读 DB、不写文件），供 pbo_run.py 调用，保证口径单一源。

CSCV 五步（RiskLab / Bailey–Borwein–López de Prado–Zhu）:
  1) T×N 收益矩阵 R（行=期，列=配方）
  2) 时间轴切成 S 个等长子段（余数丢弃，只取前 S*floor(T/S) 期）
  3) 枚举全部 C(S, S/2) 种"半半"组合：IS = 选中 S/2 段并集，OOS = 补集
  4) 每个 IS 半段上按指标挑最优列 n*，取其 OOS 半段的**相对秩** ω
  5) λ = log(ω/(1−ω))，PBO = P(λ ≤ 0)

实现说明（向量化，与逐组合循环逐位等价，见 selftest_vectorized）：
  * 每段每列先算好指标 seg_metric (S, N)；子段等长 ⇒ 半段均值 = 子段均值
  * 组合用 (C, S) 的 0/1 指示矩阵 M：IS 均值 = M @ seg_metric / (S/2)
  * N 只有几十，逐组合的 OOS 秩用分块广播计数（避免 (C, N, N) 爆内存）

DSR（Bailey & López de Prado）:
  SR* = sqrt(V[SR_n]) · ((1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)))，γ=Euler–Mascheroni
  DSR = Φ( (SR_hat − SR*)·sqrt(T−1) / sqrt(1 − γ3·SR_hat + (γ4−1)/4·SR_hat²) )
"""
import itertools
import math
from typing import Optional

import numpy as np


# ------------------------------------------------------------------ 统计工具
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """标准正态分位（Acklam 有理逼近，|ε|<1.2e-9）。"""
    if p <= 0.0 or p >= 1.0:
        raise ValueError("p 必须在 (0,1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def sharpe(x: np.ndarray) -> float:
    """逐期夏普（非年化）：mean/std(ddof=1)。样本 <3 或常数返回 0。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return 0.0
    sd = float(np.std(x, ddof=1))
    return 0.0 if sd < 1e-15 else float(np.mean(x)) / sd


def mean_ret(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return 0.0 if x.size == 0 else float(np.mean(x))


METRICS = {"sharpe": sharpe, "mean": mean_ret}


# ------------------------------------------------------------------ CSCV
def subperiod_indices(T: int, S: int) -> list:
    L = T // S
    if L < 2:
        raise ValueError("子段过短：T=%d S=%d" % (T, S))
    return [np.arange(i * L, (i + 1) * L) for i in range(S)]


def seg_metrics(R: np.ndarray, S: int, metric: str) -> tuple:
    """返回 (seg_metric (S,N), L)。"""
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    f = METRICS[metric]
    segs = subperiod_indices(T, S)
    L = len(segs[0])
    m = np.zeros((S, N), dtype=float)
    for i, idx in enumerate(segs):
        blk = R[idx, :]
        for j in range(N):
            m[i, j] = f(blk[:, j])
    return m, L


def combo_matrix(S: int, half: int, max_combos: int = 400000, seed: int = 20261012):
    """返回 (M (C,S) float 0/1 指示, total, sampled)。M[c,i]=1 表示第 i 段在 IS 半段。"""
    all_c = list(itertools.combinations(range(S), half))
    total = len(all_c)
    sampled = False
    if total > max_combos:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(total, size=max_combos, replace=False))
        all_c = [all_c[i] for i in pick]
        sampled = True
    M = np.zeros((len(all_c), S), dtype=float)
    for k, c in enumerate(all_c):
        M[k, list(c)] = 1.0
    return M, total, sampled


def cscv_from_segmetric(seg_metric: np.ndarray, S: int, L: int, N: int, *,
                        M=None, metric_name: str = "sharpe",
                        max_combos: int = 400000, seed: int = 20261012,
                        want_lambda: bool = True, chunk: int = 20000) -> dict:
    """由 seg_metric (S,N) 直接算 PBO（向量化）。"""
    half = S // 2
    if M is None:
        M, total, sampled = combo_matrix(S, half, max_combos, seed)
    else:
        total, sampled = M.shape[0], False
    C = M.shape[0]
    is_perf = (M @ seg_metric) / float(half)          # (C,N)
    oos_perf = ((1.0 - M) @ seg_metric) / float(half)  # (C,N)
    # ---- 并列的平均秩（RANK 语义）----
    # rank_avg[n] = "按升序排在第几位"（最差=1，最好=N），并列取平均秩。
    # 用 argsort+argmax 的经典技巧：把序列升序排位，每个值占位区间 [start,end]，
    # 其中间位置就是平均秩。与 np.argsort 的列顺序无关 ⇒ 结果与列排序无关。
    order = np.argsort(oos_perf, axis=1, kind="stable")
    rank_avg = np.empty_like(oos_perf)
    rank_avg[np.arange(C)[:, None], order] = np.arange(1, N + 1, dtype=float)[None, :]
    # 并列组的平均秩修正（严格比较；无并列时下面两段都是空操作）
    for lo in range(0, C, chunk):
        hi = min(lo + chunk, C)
        blk = oos_perf[lo:hi]
        eq = blk[:, :, None] == blk[:, None, :]       # (c,N,N) 仅分块内构造
        cnt_eq = eq.sum(axis=2)                        # 并列个数（含自身）
        sum_rk = np.einsum("ijk,ik->ij", eq, rank_avg[lo:hi])
        rank_avg[lo:hi] = sum_rk / cnt_eq
    # ---- IS 半段最优（并列时把全部并列最优列的 ω 取平均）----
    star = np.argmax(is_perf, axis=1)
    tie_tol = 1e-12
    is_max = np.abs(is_perf - is_perf[np.arange(C), star][:, None]) <= tie_tol
    n_star = is_max.sum(axis=1)
    # 不变式：并列平均秩后每行秩和恒为 N(N+1)/2（无并列时即 1+..+N）
    _rsum = float(np.mean(rank_avg.sum(axis=1)))
    assert abs(_rsum - N * (N + 1) / 2.0) < 1e-6 * max(1.0, N * N), _rsum
    assert np.all(rank_avg >= 1.0 - 1e-9) and np.all(rank_avg <= N + 1e-9)
    # 升序秩（最差=1）/(N+1)：ω 越大越"高于中位数"。
    # 定义自洽性：ω→1−ω 只让 λ 变号，故 P(λ≤0) 与秩方向约定无关；
    # 但符号语义要求本方向（ω>0.5 ⇔ OOS 高于中位数 ⇔ 选择有信息）。
    rank = np.einsum("ij,ij->i", is_max, rank_avg) / np.maximum(n_star, 1)
    omega = rank / (N + 1.0)
    omega = np.clip(omega, 1e-12, 1.0 - 1e-12)
    lam = np.log(omega / (1.0 - omega))
    pbo = float(np.mean(lam <= 0.0))
    # ---- 方向约定的显式披露 ----
    # 这个 rank 是**升序平均秩**（最差=1 / 最好=N），omega 随 OOS 表现单调递增，
    # 因此 PBO = P(omega <= 0.5) = "IS 最优列在 OOS 落到中位数以下的概率"。
    # 若改成降序秩，则 omega -> 1-omega、lambda 变号，得到 P(lam>=0) 的镜像数值。
    # 两值不互补（因为取反后 IS 最优列会换列，见 pbo_prop6.py 的实测），
    # 故镜像值一并输出，避免"换一个约定数字就变"的隐患。
    pbo_mirror = float(np.mean(lam >= 0.0))
    # OOS 秩百分位（0=OOS 最差，1=OOS 最好）：与 ω 单调同向，供解读
    pct = (rank - 1.0) / np.maximum(N - 1.0, 1.0)
    out = {
        "S": S, "metric": metric_name, "N": N, "subperiod_len": int(L),
        "n_splits_total": int(total), "n_splits_used": int(C),
        "sampled": bool(sampled), "seed": int(seed) if sampled else None,
        "pbo": pbo, "pbo_mirror_p_lam_ge_0": pbo_mirror,
        "omega_definition": "ascending_avg_rank/(N+1); omega>0.5 <=> OOS 高于中位数",
        "lambda_mean": float(np.mean(lam)),
        "lambda_median": float(np.median(lam)),
        "lambda_std": float(np.std(lam, ddof=1)) if C > 1 else 0.0,
        "omega_mean": float(np.mean(omega)),
        "lambda_quantiles": {str(q): float(np.quantile(lam, q))
                             for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "oos_rank_pct_mean": float(np.mean(pct)),
        "oos_rank_pct_median": float(np.median(pct)),
        "n_tied_winners_mean": float(np.mean(n_star)),
        "n_star_hist": {int(k): int(v) for k, v in
                        zip(*np.unique(star, return_counts=True))},
    }
    if want_lambda:
        out["_lambda"] = lam
    return out


def cscv(R: np.ndarray, S: int, metric: str = "sharpe", max_combos: int = 400000,
         seed: int = 20261012, want_lambda: bool = True) -> dict:
    """便捷入口：R (T,N) → PBO。"""
    R = np.asarray(R, dtype=float)
    m, L = seg_metrics(R, S, metric)
    return cscv_from_segmetric(m, S, L, R.shape[1], metric_name=metric,
                               max_combos=max_combos, seed=seed,
                               want_lambda=want_lambda)


def permutation_pbo(R: np.ndarray, S: int, n_perm: int = 500, *,
                    metric: str = "sharpe", seed: int = 20261012,
                    max_combos: int = 400000) -> dict:
    """**列标签置换**对照（数学上是"空操作"，用作诊断，不要当 null 检验）。

    为什么是空操作：PBO 只依赖 (a) 每个组合 IS 半段最优列、(b) 该列 OOS 半段的
    相对秩。对列做**整体**置换只是给策略换名字 —— 最优列跟着换名、其 OOS 秩不变，
    故 PBO 逐位不变。实测 std=0 正是这个恒等式，不是"数据太强"的证据。
    要构造真正的 null 必须打断策略与时间段的对应关系 ⇒ 用
    `shuffle_null_pbo`（逐列循环移位）。
    """
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    m, L = seg_metrics(R, S, metric)
    M, total, sampled = combo_matrix(S, S // 2, max_combos, seed)
    true = cscv_from_segmetric(m, S, L, N, M=M, metric_name=metric,
                               want_lambda=False)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        perm = rng.permutation(N)
        vals[i] = cscv_from_segmetric(m[:, perm], S, L, N, M=M, metric_name=metric,
                                      want_lambda=False)["pbo"]
    vals.sort()
    p_lower = float(np.mean(vals <= true["pbo"]))
    return {
        "kind": "column_label_permutation(no-op by construction)",
        "S": S, "true_pbo": true["pbo"], "n_perm": n_perm, "seed": seed,
        "perm_mean": float(np.mean(vals)), "perm_std": float(np.std(vals, ddof=1)),
        "perm_q": {str(q): float(np.quantile(vals, q))
                   for q in (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)},
        "p_one_sided_lower": p_lower,
        "p_two_sided": float(2 * min(p_lower, 1 - p_lower)),
        "perm_vals": vals.tolist(),
        "n_splits_used": true["n_splits_used"],
        "note": "std=0 是恒等式的结果：PBO 对列标签置换不变，此检验无功效。",
    }


def shuffle_null_pbo(R: np.ndarray, S: int, n_perm: int = 200, *,
                     metric: str = "sharpe", seed: int = 20261012,
                     max_combos: int = 400000, exact: bool = False) -> dict:
    """**逐列循环移位** null 检验（真正打断"策略↔时间段"对应关系）。

    对每一列独立做随机循环移位（np.roll）：该列的边际分布与自相关完全保持，
    但"这一列在第 k 个子段的表现"被随机重排 ⇒ IS 半段挑出的最优列，其 OOS
    表现不再与选择过程有真实对应关系。重复 n_perm 次得到 PBO 的 null 分布。

    实现口径：子段指标在循环移位下**正好等于**指标序列自身的循环移位
    （段均值只用段内元素，移位后每段元素集合不变），故直接对 seg_metric 的行做
    roll，无需重算收益切片。唯一的近似：跨段边界的元素归属（每段最多 2 个元素）
    被忽略；`exact=True` 走逐元素重算路径做对照（selftest 锁定两者一致）。
    """
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    f = METRICS[metric]
    M, total, sampled = combo_matrix(S, S // 2, max_combos, seed)
    segs = subperiod_indices(T, S)
    L = len(segs[0])
    m_true, _ = seg_metrics(R, S, metric)
    true = cscv_from_segmetric(m_true, S, L, N, M=M, metric_name=metric,
                               want_lambda=False)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_perm, dtype=float)
    if exact:
        for i in range(n_perm):
            Rs = np.empty_like(R)
            for j in range(N):
                Rs[:, j] = np.roll(R[:, j], int(rng.integers(1, T)))
            ms = np.empty((S, N), dtype=float)
            for si, idx in enumerate(segs):
                blk = Rs[idx, :]
                for j in range(N):
                    ms[si, j] = f(blk[:, j])
            vals[i] = cscv_from_segmetric(ms, S, L, N, M=M, metric_name=metric,
                                          want_lambda=False)["pbo"]
    else:
        for i in range(n_perm):
            shifts = rng.integers(1, T, size=N)
            ms = np.empty((S, N), dtype=float)
            for j in range(N):
                ms[:, j] = np.roll(m_true[:, j], int(shifts[j] // L))
            vals[i] = cscv_from_segmetric(ms, S, L, N, M=M, metric_name=metric,
                                          want_lambda=False)["pbo"]
    vals.sort()
    p_lower = float(np.mean(vals <= true["pbo"]))
    return {
        "kind": "per_column_circular_shift" + ("(exact)" if exact else "(seg-roll)"),
        "S": S, "true_pbo": true["pbo"], "n_perm": n_perm, "seed": seed,
        "perm_mean": float(np.mean(vals)), "perm_std": float(np.std(vals, ddof=1)),
        "perm_q": {str(q): float(np.quantile(vals, q))
                   for q in (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)},
        # 单侧下尾：真实 PBO 越小 = 选择越"有效"；p 小 ⇒ 可拒绝"选择无信息"
        "p_one_sided_lower": p_lower,
        # 单侧上尾：真实 PBO 越大 = 选择越有害
        "p_one_sided_upper": float(np.mean(vals >= true["pbo"])),
        "two_sided_p": float(2 * min(p_lower, float(np.mean(vals >= true["pbo"])), 0.5)),
        "perm_vals": vals.tolist(),
        "n_splits_used": true["n_splits_used"],
    }


# ------------------------------------------------------------------ DSR
EULER_GAMMA = 0.5772156649015329


def segment_correlation_test(R: np.ndarray, S: int, n_perm: int = 200, *,
                             metric: str = "sharpe", seed: int = 20261012) -> dict:
    """**同一子段内跨配方收益是否共同变动**（PBO 偏离 0.5 的必要条件）。

    为什么必须做这一步：PBO 的分布中心在"配方收益互相独立"时才等于 0.5。
    若同一时段里各配方收益高度同向（共同市场因子 / 共同成本结构），那么任何
    配方的段画像都会被同一个"哪一段行情好"驱动 ⇒ IS 最优列的 OOS 秩会系统性
    偏高 ⇒ **PBO 会天然低于 0.5，即使选择过程毫无信息**。

    检验：把每个子段内所有配方的平均收益当成"这段行情的共同成分"，
    算 (a) 段间共同成分的离散度；(b) 各配方收益与该共同成分的平均相关。
    对照：对每列独立循环移位（打断时间对齐、保留边际）后重算同一统计量。

    返回 avg_corr_true / avg_corr_null_p95、以及按"段均值是否剔除共同成分"
    重算的 PBO（demean_pbo），后者是剔除了共同行情之后的干净读数。
    """
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    segs = subperiod_indices(T, S)
    L = len(segs[0])

    def stats(X):
        seg_means = np.array([X[idx, :].mean(axis=0) for idx in segs])  # (S,N)
        common = seg_means.mean(axis=1)                                # (S,) 共同成分
        # 每列与共同成分的 Pearson 相关（跨 S 段）
        cs, cc = seg_means - seg_means.mean(axis=0), common - common.mean()
        denom = (np.sqrt((cs ** 2).sum(axis=0)) * np.sqrt((cc ** 2).sum()))
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(denom > 0, (cs * cc[:, None]).sum(axis=0) / denom, 0.0)
        return seg_means, common, corr

    seg_means, common, corr = stats(R)
    rng = np.random.default_rng(seed)
    null_corr = np.empty(n_perm)
    for i in range(n_perm):
        Rs = np.empty_like(R)
        for j in range(N):
            Rs[:, j] = np.roll(R[:, j], int(rng.integers(1, T)))
        null_corr[i] = float(np.mean(stats(Rs)[2]))
    null_corr.sort()

    # 剔除共同成分后的 PBO（"若各配方只差在自身特有波动"）
    # 注意：CSCV 只用前 S*L 期（余数丢弃），故共同成分也只铺到那里，其余补 0
    R_dm = R.copy()
    cut = S * L
    R_dm[:cut, :] = (R[:cut, :]
                     - np.repeat(common, L)[:cut, None])
    out = {
        "S": S, "n_perm": n_perm, "seed": seed,
        "avg_corr_true": float(np.mean(corr)),
        "corr_true_by_combo": [float(x) for x in corr],
        "null_corr_mean": float(np.mean(null_corr)),
        "null_corr_p95": float(np.quantile(null_corr, 0.95)),
        "p_true_le_null": float(np.mean(null_corr >= float(np.mean(corr)))),
        "seg_common_std": float(np.std(common, ddof=1)),
        "pbo_demeaned": cscv(R_dm, S, metric)["pbo"],
        "pbo_raw": cscv(R, S, metric)["pbo"],
    }
    return out


def dsr(returns: np.ndarray, n_trials: int, sr_variance: Optional[float] = None,
        trial_srs: Optional[np.ndarray] = None) -> dict:
    """Deflated Sharpe Ratio（Bailey & López de Prado 2014）。

    returns    ：**被检验策略**的逐期收益序列（此处为全窗 net per-bar）。
    n_trials   ：有效试验数 N（必须外部给定且可辩护 —— 历史没有试验台账）。
    sr_variance：V[{SR_n}]，跨试验夏普方差；None 时优先从 trial_srs 估计，
                 再退化为渐近近似 (1+0.5·SR²)/T。
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    T = r.size
    sd = float(np.std(r, ddof=1)) if T > 1 else 0.0
    if T < 8 or sd < 1e-15:
        return {"error": "样本不足或收益恒定", "T": int(T)}
    sr = float(np.mean(r)) / sd
    g3 = float(((r - r.mean()) ** 3).mean() / sd ** 3)
    g4 = float(((r - r.mean()) ** 4).mean() / sd ** 4)

    src = "asymptotic"
    if sr_variance is None and trial_srs is not None:
        ts = np.asarray([x for x in np.asarray(trial_srs, dtype=float)
                         if np.isfinite(x)], dtype=float)
        if ts.size > 1:
            sr_variance = float(np.var(ts, ddof=1))
            src = "trial_srs"
    if sr_variance is None:
        sr_variance = (1.0 + 0.5 * sr ** 2) / T
    elif src != "trial_srs":
        src = "given"

    N = max(int(n_trials), 2)
    z1 = norm_ppf(1.0 - 1.0 / N)
    z2 = norm_ppf(1.0 - 1.0 / (N * math.e))
    sr_star = math.sqrt(max(sr_variance, 0.0)) * ((1.0 - EULER_GAMMA) * z1
                                                  + EULER_GAMMA * z2)
    denom = math.sqrt(max(1e-15, 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2))
    z_dsr = (sr - sr_star) * math.sqrt(T - 1.0) / denom
    return {
        "T": int(T), "sr_hat": float(sr), "skew": float(g3), "kurtosis": float(g4),
        "n_trials": N, "sr_variance": float(sr_variance),
        "sr_variance_source": src, "sr_star": float(sr_star),
        "z_dsr": float(z_dsr), "dsr": float(norm_cdf(z_dsr)),
        "denom": float(denom),
        "psr_vs_zero": float(norm_cdf(sr * math.sqrt(T - 1.0) / denom)),
        "sr_annualized_15m": float(sr * math.sqrt(365 * 24 * 4)),
    }
