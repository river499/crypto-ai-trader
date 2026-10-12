"""无 scipy 的统计小工具（本 venv 未安装 scipy，见 requirements）。

只用 math/numpy 实现：正态尾概率、正态分位（Acklam 有理逼近，|误差|<1e-15）、
二项分布分位（正态 + 连续性修正 + 精确边界搜索）。供零分布/max-statistic 使用。
"""
from __future__ import annotations

import math


_SQRT2 = math.sqrt(2.0)


def norm_sf(x: float) -> float:
    """P(Z > x)，Z~N(0,1)。"""
    return 0.5 * math.erfc(x / _SQRT2)


def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def two_sided_p(t: float) -> float:
    """双侧正态 p 值。"""
    return math.erfc(abs(t) / _SQRT2)


def norm_ppf(p: float) -> float:
    """正态分位（Acklam 逼近 + 一步 Halley 精修）。"""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    e = norm_cdf(x) - p
    u = e * _SQRT2 * math.sqrt(math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


def binom_ppf(q: float, n: int, p: float) -> int:
    """二项分布分位：最小 k 使 P(X<=k) >= q（X~Bin(n,p)）。"""
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    mu, sd = n * p, math.sqrt(max(n * p * (1 - p), 1e-300))
    k = int(min(max(round(mu + norm_ppf(q) * sd), 0), n))
    # 精确边界搜索（用 lgamma 累加）
    def cdf(kk: int) -> float:
        if kk < 0:
            return 0.0
        if kk >= n:
            return 1.0
        lg = math.lgamma
        s = 0.0
        for i in range(0, kk + 1):
            s += math.exp(lg(n + 1) - lg(i + 1) - lg(n - i + 1)
                          + i * math.log(p) + (n - i) * math.log1p(-p))
        return min(s, 1.0)
    while k > 0 and cdf(k - 1) >= q:
        k -= 1
    while k < n and cdf(k) < q:
        k += 1
    return k


def max_abs_ic_quantile(q: float, k: int, sd: float) -> float:
    """K 个独立 N(0, sd²) 的 max|X| 的 q 分位。"""
    if k <= 0 or sd <= 0:
        return float("nan")
    tgt_p = 1.0 - q ** (1.0 / k)
    return sd * norm_ppf(1.0 - tgt_p / 2.0)


def n_eff_from_var(var_ic: float) -> float:
    """由 IC 方差反解有效样本数：Var(IC) ≈ 1/(n_eff-1)。"""
    if var_ic <= 0:
        return float("inf")
    return 1.0 / var_ic + 1.0


def _selftest() -> None:
    """与 scipy 已知值对照（scipy 不在环境里 ⇒ 用已知常数表校验）。"""
    cases = [(0.0, 0.5), (1.0, 0.15865525393145707), (1.959963984540054, 0.025),
             (2.5758293035489004, 0.005), (3.0, 0.0013498980316300933)]
    worst = 0.0
    for x, want in cases:
        got = norm_sf(x)
        worst = max(worst, abs(got - want))
    qs = [(0.975, 1.959963984540054), (0.995, 2.5758293035489004),
          (0.999, 3.090232306167813), (0.5, 0.0), (0.025, -1.959963984540054)]
    for p, want in qs:
        worst = max(worst, abs(norm_ppf(p) - want))
    print(f"[pool_stats] 自检最大误差 = {worst:.3e} "
          f"({'PASS' if worst < 1e-9 else 'FAIL'})")
    print(f"  binom_ppf(0.95, 1000, 0.01) = {binom_ppf(0.95, 1000, 0.01)}（期望 ≈ 15）")
    print(f"  binom_ppf(0.99, 1000, 0.01) = {binom_ppf(0.99, 1000, 0.01)}（期望 ≈ 17）")


if __name__ == "__main__":
    _selftest()
