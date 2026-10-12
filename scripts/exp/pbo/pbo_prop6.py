# -*- coding: utf-8 -*-
"""性质 6（最终版）：库在矩阵取反后的 lambda 应逐组合精确变号。

易错点（我先后错过两次，记下来）：取反后 IS 最优列变成**原来的 IS 最差列**，
不是同一列；所以"同一列的 lambda 变号"是错的命题。正确命题是
    lambda_n*(-m) = -lambda_n*(m)，其中 n*(m)=argmax(IS, m)，n*(-m)=argmin(IS, m)。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pbo_cscv import combo_matrix, cscv_from_segmetric, seg_metrics  # noqa: E402


def lam_per_combo(m, S, N, M):
    """返回每个组合的 (lambda, 被选列)。"""
    half = S // 2
    C = M.shape[0]
    oos = ((1.0 - M) @ m) / half
    order = np.argsort(oos, axis=1, kind="stable")
    ra = np.empty_like(oos)
    ra[np.arange(C)[:, None], order] = np.arange(1, N + 1, dtype=float)[None, :]
    eq = oos[:, :, None] == oos[:, None, :]
    ra = np.einsum("ijk,ik->ij", eq, ra) / eq.sum(axis=2)
    is_p = (M @ m) / half
    star = np.argmax(is_p, axis=1)
    mx = is_p[np.arange(C), star]
    tie = np.abs(is_p - mx[:, None]) <= 1e-12
    rank = np.einsum("ij,ij->i", tie, ra) / tie.sum(axis=1)
    om = np.clip(rank / (N + 1.0), 1e-12, 1 - 1e-12)
    return np.log(om / (1 - om)), star


T, N, S = 1500, 9, 8
rng = np.random.default_rng(2026)
R = rng.normal(0.0, 0.01, size=(T, N))
m, L = seg_metrics(R, S, "sharpe")
M, total, _ = combo_matrix(S, S // 2)

lp, star_p = lam_per_combo(m, S, N, M)
ln, star_n = lam_per_combo(-m, S, N, M)
d = float(np.max(np.abs(lp + ln)))
ok = d < 1e-9

# 与库输出对账
lib = cscv_from_segmetric(m, S, L, N, M=M, want_lambda=True)
dl = float(np.max(np.abs(lib["_lambda"] - lp)))
ok &= dl < 1e-9

print("组合数 = %d" % total)
print("[%s] max|lambda(+m) + lambda(-m)| = %.3e (期望 0)" % (
    "OK " if d < 1e-9 else "BAD", d))
print("[%s] 手写实现 vs 库输出 max|Δλ| = %.3e" % ("OK " if dl < 1e-9 else "BAD", dl))
print("取反后 star 确实换列的比例 = %.3f（应接近 1）" % float(np.mean(star_p != star_n)))
print("性质 6：", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
