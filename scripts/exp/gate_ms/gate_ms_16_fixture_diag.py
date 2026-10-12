"""诊断：test_factor_miner_distribution 的合成夹具在新门下为何 publish_ok=True。"""
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import factors.analysis as fa                                       # noqa: E402
from factors.analysis import factor_ic, factor_scale_ic             # noqa: E402
from tests.test_drl_optimizations import _directional_fixture       # noqa: E402

df, mat, ics = _directional_fixture(n=600)
print(f"夹具形状 {mat.shape}, cols={list(mat.columns)[:6]}... df={df.shape}")
close = df["close"]
y = close.shift(-1) / close - 1.0
h = 1
# 复现 train_factor_miner 的 OOS 段：n_val = 0.8n（见 factor_miner prep）
n = len(df)
for name, s in (("corr_1", mat[list(mat.columns)[0]]),):
    pass
best = None
for c in mat.columns:
    s = mat[c].iloc[int(n * 0.8):]
    cclose = close.iloc[int(n * 0.8):]
    icr = factor_ic(s, cclose, h=h)
    ms = factor_scale_ic(s, cclose, h=h)
    fa.MULTISCALE_IC_GATE = False
    g_old = fa.factor_quality_gate(s, cclose, h=h)
    fa.MULTISCALE_IC_GATE = True
    g_new = fa.factor_quality_gate(s, cclose, h=h)
    if g_old["valid"] != g_new["valid"] or g_new["valid"]:
        print(f"{c:12s} n={len(s)} IC={icr['rank_ic']:+.4f} icir={icr['icir']:+.4f} "
              f"t={ms['t_hac']:+.2f} usable={ms['usable']} cons={ms['scale_consistency']} "
              f"seg={ms['segment_agreement']} wins={list(ms['ic_scales'])} | "
              f"旧={g_old['valid']}({g_old['reason'][:30]}) 新={g_new['valid']}({g_new['reason'][:40]})")
fa.MULTISCALE_IC_GATE = True
