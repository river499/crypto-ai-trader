# -*- coding: utf-8 -*-
"""PBO 第 2a 步：CSCV 实现的**自检**（不过就不许用它的结果）。

锁定的性质：
  1) 与逐组合朴素实现逐位一致（含 λ 逐元素）
  2) 列置换等价性（置换 R 的列 == 置换 seg_metric 的列）
  3) 退化：指标全同（全零矩阵）⇒ 全并列 ⇒ ω=0.5 ⇒ λ=0 ⇒ PBO=1.0（无区分度）
  4) 植入真信号 ⇒ PBO≈0 且 λ̄>0
  5) 纯噪声（iid 正态，多重复）⇒ PBO 分布中心 ≈ 0.5
  6) ω→1−ω 只让 λ 变号（PBO 数值不依赖秩方向约定）
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pbo_cscv import (METRICS, cscv, cscv_from_segmetric, combo_matrix,  # noqa: E402
                      seg_metrics, subperiod_indices)


def naive_lambda(R, S, metric="sharpe"):
    """逐组合朴素版（直接照 RiskLab 五步写，无向量化、无并列平均）。"""
    R = np.asarray(R, float)
    T, N = R.shape
    f = METRICS[metric]
    segs = subperiod_indices(T, S)
    m = np.array([[f(R[idx, j]) for j in range(N)] for idx in segs])
    lam = []
    for combo in itertools.combinations(range(S), S // 2):
        oos = [i for i in range(S) if i not in combo]
        is_p = m[list(combo)].mean(axis=0)
        oos_p = m[oos].mean(axis=0)
        star = int(np.argmax(is_p))
        rank = 1 + int(np.sum(oos_p < oos_p[star]))     # 升序秩：1=最差
        w = rank / (N + 1.0)
        lam.append(math.log(w / (1 - w)))
    return np.asarray(lam)


def naive_pbo(R, S, metric="sharpe"):
    lam = naive_lambda(R, S, metric)
    return float(np.mean(lam <= 0.0)), lam


def main():
    rng = np.random.default_rng(7)
    ok = True
    print("--- 性质 1：向量化 vs 朴素，逐位一致 ---")
    for T, N, S in [(1000, 12, 8), (997, 7, 4), (512, 20, 16), (600, 5, 10), (240, 9, 12)]:
        R = rng.normal(0.0, 0.01, size=(T, N))
        a = cscv(R, S, "sharpe", want_lambda=True)
        b_pbo, b_lam = naive_pbo(R, S, "sharpe")
        d_pbo = abs(a["pbo"] - b_pbo)
        d_lam = float(np.max(np.abs(np.sort(a["_lambda"]) - np.sort(b_lam))))
        good = d_pbo < 1e-12 and d_lam < 1e-12
        ok &= good
        print("  [%s] T=%-5d N=%-3d S=%-3d PBO=%.6f/%.6f max|Δλ|=%.1e 组合数=%d" % (
            "OK " if good else "BAD", T, N, S, a["pbo"], b_pbo, d_lam, a["n_splits_used"]))

    print("--- 性质 2：列置换等价性 ---")
    T, N, S = 800, 10, 8
    R = rng.normal(0, 0.01, size=(T, N))
    m, L = seg_metrics(R, S, "sharpe")
    rng2 = np.random.default_rng(1)
    worst = 0.0
    for _ in range(20):
        perm = rng2.permutation(N)
        mp, _ = seg_metrics(R[:, perm], S, "sharpe")
        worst = max(worst, float(np.max(np.abs(mp - m[:, perm]))))
    ok &= worst < 1e-12
    print("  [%s] max|Δ seg_metric| = %.1e" % ("OK " if worst < 1e-12 else "BAD", worst))

    print("--- 性质 3：退化（全零矩阵 ⇒ 全部并列）---")
    R0 = np.zeros((640, 6))
    r0 = cscv(R0, 8, "sharpe")
    good3 = abs(r0["pbo"] - 1.0) < 1e-12 and abs(r0["n_tied_winners_mean"] - 6.0) < 1e-12
    ok &= good3
    print("  [%s] PBO=%.4f (期望 1.0：λ=0 计入 ≤0)，平均并列数=%.2f" % (
        "OK " if good3 else "BAD", r0["pbo"], r0["n_tied_winners_mean"]))

    print("--- 性质 4：植入真信号 ⇒ PBO≈0 ---")
    Rs = rng.normal(0, 0.01, size=(2000, 8))
    Rs[:, 0] += 0.004
    r4 = cscv(Rs, 8, "sharpe")
    good4 = r4["pbo"] < 0.02 and r4["lambda_mean"] > 0
    ok &= good4
    print("  [%s] PBO=%.4f λ̄=%+.3f (期望 PBO 0、λ>0)" % (
        "OK " if good4 else "BAD", r4["pbo"], r4["lambda_mean"]))

    print("--- 性质 5：纯噪声 ⇒ PBO 分布中心 ≈ 0.5（20 次重复）---")
    vals = []
    for t in range(20):
        Rt = np.random.default_rng(5000 + t).normal(0, 0.01, size=(2000, 20))
        vals.append(cscv(Rt, 8, "sharpe")["pbo"])
    vals = np.asarray(vals)
    good5 = abs(float(vals.mean()) - 0.5) < 0.06
    ok &= good5
    print("  [%s] 均值=%.4f 中位=%.4f std=%.4f min=%.3f max=%.3f（理论中心 0.5）" % (
        "OK " if good5 else "BAD", vals.mean(), np.median(vals), vals.std(ddof=1),
        vals.min(), vals.max()))
    print("  注：单次 PBO 抽样波动极大（与组合强相关、有效独立单元少）——解读时必须带这个带宽。")

    print("--- 性质 6：方向约定（取反不保证互补，必须显式披露）---")
    Ra = np.random.default_rng(99).normal(0, 0.01, size=(1200, 6))
    ma, La = seg_metrics(Ra, 8, "sharpe")
    Ma, _, _ = combo_matrix(8, 4)
    a1 = cscv_from_segmetric(ma, 8, La, 6, M=Ma, want_lambda=True)
    a2 = cscv_from_segmetric(-ma, 8, La, 6, M=Ma, want_lambda=True)
    dl = float(np.max(np.abs(a1["_lambda"] + a2["_lambda"])))
    print("  [info] max|λ(+m) + λ(−m)| = %.3f（>0 说明取反后 IS 最优列换列，"
          "λ 不变号）" % dl)
    print("  [info] PBO(+m)=%.4f  PBO(−m)=%.4f  和=%.4f（不保证为 1）" % (
        a1["pbo"], a2["pbo"], a1["pbo"] + a2["pbo"]))
    print("  [info] 库输出的镜像值 pbo_mirror_p_lam_ge_0 = %.4f" %
          a1["pbo_mirror_p_lam_ge_0"])
    ok &= "pbo_mirror_p_lam_ge_0" in a1 and "omega_definition" in a1
    print("  [%s] 镜像值与 omega 定义已随结果一并输出" % ("OK " if ok else "BAD"))

    print("\n自检结果：", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
