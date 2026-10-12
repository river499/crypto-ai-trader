"""Self-test: HAR lag/window non-overlap, target start point, EWMA causality, HAC.

Run: .\\.venv\\Scripts\\python.exe .optim\\vic_0_selftest.py
(ASCII-only output: the Windows console here is GBK.)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vic_2_inc as V  # noqa: E402

FAIL: list[str] = []


def chk(name: str, cond: bool, extra: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        FAIL.append(name)


x = np.arange(1.0, 201.0)

print("== 1. roll_mean_lag(lag=0) == roll_mean_nan ==")
for w in (1, 6, 42):
    a = V.roll_mean_lag(x, w, 0)
    b = V.roll_mean_nan(x, w)
    chk(f"w={w} elementwise equal",
        np.allclose(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1)))

print("== 2. window right edge = t-lag ==")
w, lag, t = 6, 6, 100
a = V.roll_mean_lag(x, w, lag)
want = x[t - lag - w + 1: t - lag + 1].mean()      # x[89:95]
chk("t=100,w=6,lag=6 -> mean(x[89..94])", abs(a[t] - want) < 1e-12,
    f"got={a[t]} want={want}")
chk("window left edge == t-lag-w+1", abs(a[t] - x[t - lag - w + 1: t - lag + 1].mean()) < 1e-12)
chk("window right edge == t-lag (not t-lag-1)",
    abs(V.roll_mean_lag(x, w, lag)[t] - V.roll_mean_lag(x, w, lag + 1)[t]) > 1e-12)

print("== 3. roll_mean_prev(end_off=1) excludes bar t ==")
w, t = 6, 100
p = V.roll_mean_prev(x, w, 1)
want = x[t - w: t].mean()                           # x[94:100]
chk("t=100,w=6,end_off=1 -> mean(x[94..99])", abs(p[t] - want) < 1e-12,
    f"got={p[t]} want={want}")
chk("bar t not included", abs(p[t] - x[t]) > 1e-12)

print("== 4. HAR feature window vs h-bar target window: no overlap ==")
for h in (6, 24, 72):
    t = 500
    tgt = set(range(t + 1, t + h + 1))
    for nm, (ww, lag) in (("d", (6, 0)), ("w", (42, 0)), ("m", (180, 0))):
        lo, hi = t - lag - ww + 1, t - lag
        feat = set(range(lo, hi + 1))
        chk(f"h={h} {nm}: feat[{lo},{hi}] vs tgt[{t+1},{t+h}] disjoint",
            not (feat & tgt))

print("== 5. target rv(h) starts at t+1 (varying returns) ==")
rng0 = np.random.default_rng(7)
rets = rng0.normal(0.0, 0.01, 200)
close = 1.0 * np.exp(np.cumsum(np.concatenate(([0.0], rets))))
r = np.full(close.size, np.nan)
r[1:] = 100 * np.log(close[1:] / close[:-1])
r2 = r * r
h, t = 3, 10
rs = V.roll_mean_nan(r2, h) * h
fwd = np.full(close.size, np.nan)
fwd[: close.size - h] = rs[h:]
want = float(np.nansum(r2[t + 1: t + 1 + h]))
alt = float(np.nansum(r2[t: t + h]))
chk(f"rv({h})[t=10] == sum r2[11..13]", abs(fwd[t] - want) < 1e-12,
    f"got={fwd[t]} want={want}")
chk("bar t itself excluded (want != alt)", abs(want - alt) > 1e-12,
    f"want={want} alt(starting at t)={alt}")

print("== 6. EWMA causality ==")
r2b = r2.copy()
e0 = V.ewma_var(r2b, 0.94)
r2c = r2.copy()
r2c[50] *= 4.0
e1 = V.ewma_var(r2c, 0.94)
chk("change r2_50 -> ewma_50 changes", abs(e1[50] - e0[50]) > 1e-9)
chk("change r2_50 -> ewma_49 unchanged", abs(e1[49] - e0[49]) < 1e-12)
r2d = r2.copy()
r2d[51] *= 4.0
e2 = V.ewma_var(r2d, 0.94)
chk("change r2_51 -> ewma_50 unchanged (no look-ahead)", abs(e2[50] - e0[50]) < 1e-12)

print("== 7. shift_fill ==")
v = np.arange(5.0)
s = V.shift_fill(v, 2)
chk("shift_fill(k=2)", np.allclose(np.nan_to_num(s, nan=-9), [-9, -9, 0, 1, 2]))

print("== 8. HAC t-stat calibration ==")
rng = np.random.default_rng(0)
d = rng.normal(0.5, 1.0, 4000)
t, _p, _n = V.hac_tstat(d, 23)
chk("iid mean .5 sd 1 n=4000 -> t ~ 31.6", abs(t - 31.6) < 1.5, f"t={t:.2f}")
d0 = rng.normal(0.0, 1.0, 4000)
t0, _p0, _ = V.hac_tstat(d0, 23)
chk("zero mean -> |t| small", abs(t0) < 3.0, f"t={t0:.2f}")

print("== 9. BH-FDR ==")
r = V.bh_fdr(np.array([0.001, 0.01, 0.02, 0.2, 0.5, 0.9]), 0.05)
chk("m=6 and >=1 reject", r["m"] == 6 and r["k_reject"] >= 1, str(r))
r2r = V.bh_fdr(np.array([0.4, 0.6, 0.9]), 0.05)
chk("all-large p -> 0 reject", r2r["k_reject"] == 0, str(r2r))

print()
if FAIL:
    print(f"SELFTEST FAILED ({len(FAIL)}): {FAIL}")
    sys.exit(1)
print("SELFTEST ALL PASS")
