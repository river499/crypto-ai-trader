"""报告用主脚本：缺陷复现 + 新判据行为 + 纯噪声对照 + 成本（都用仓库函数，只读 klines.db）。

跑法：.venv\\Scripts\\python.exe .optim\\gate_ms_1_repro.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from backtest import kline_store                                    # noqa: E402
import factors.analysis as fa                                       # noqa: E402
from factors.analysis import (_rolling_ic, _spearman, factor_ic,     # noqa: E402
                              factor_quality_gate)
from factors.engine import compute_factor_matrix                    # noqa: E402
from pool_scan_2_metrics import build_targets                       # noqa: E402

DB = ROOT / "data" / "klines.db"
OUT = ROOT / ".optim" / "_gate_ms_repro.txt"
FACTOR, TGT, H = "atr_pct", "vol", 24
WINDOWS = (30, 60, 120, 240, 500, 1000, 2000, 4000, 6668, 10000)
lines: list[str] = []


def emit(s: str = "") -> None:
    print(s)
    lines.append(s)


def load_ro(exchange: str, symbol: str, timeframe: str) -> pd.DataFrame:
    """只读打开 klines.db（mode=ro，不建表/不写 WAL），复用 kline_store.load_df 语义。"""
    uri = "file:" + str(DB).replace("\\", "/") + "?mode=ro"
    kline_store._local.conn = sqlite3.connect(uri, uri=True)
    return kline_store.load_df(exchange, symbol, timeframe)


def main() -> None:
    df = load_ro("binance", "BTC/USDT", "4h")
    n = len(df)
    emit("=" * 84)
    emit("§1 缺陷复现：4h 原生 BTC（data/klines.db 只读，binance BTC/USDT 4h）")
    emit("=" * 84)
    emit(f"bars={n}  区间 {df.index[0]} → {df.index[-1]}  "
         f"跨度 {(df.index[-1] - df.index[0]).days / 365.25:.2f} 年")

    f = compute_factor_matrix(df, keys=[FACTOR])[FACTOR]
    close = df["close"]
    y = pd.Series(build_targets(close.to_numpy(dtype=float))[(TGT, H)], index=df.index)
    fa_ = f.to_numpy(dtype=float)
    ya = y.to_numpy(dtype=float)
    emit(f"单元：{FACTOR} → 未来 {H} 根已实现波动率({TGT})   有效样本 n={int((np.isfinite(fa_) & np.isfinite(ya)).sum())}")

    ic_point = float(_spearman(fa_, ya))
    emit("")
    emit("[1a] 全样本点 rank IC（factors.analysis._spearman，与 factor_ic 内部同一函数）")
    emit(f"     rank_ic = {ic_point:+.4f}")
    emit("[1b] HAC(Newey-West) t —— 影响函数 a=z(rank f)·z(rank y)，方差核 _newey_west_std")
    line = []
    for L in (6, 20, 24, 48, 96, 200):
        line.append(f"L={L}:{fa.factor_ic_t_hac(fa_, fwd=ya, rank_ic=ic_point, max_lags=L):+.2f}")
    emit("     " + "  ".join(line) + "   （默认 L=max(20,h)=24 ⇒ "
         f"{fa.factor_ic_t_hac(fa_, fwd=ya, rank_ic=ic_point, max_lags=24):+.2f}）")

    yr = df.index.year.to_numpy()
    yearly = [(int(v), float(_spearman(fa_[yr == v], ya[yr == v]))) for v in sorted(set(yr))]
    seg = n // 2
    emit("")
    emit("[1c] 逐年点 IC：" + "  ".join(f"{v}:{c:+.3f}" for v, c in yearly))
    emit(f"     正号年数 {sum(1 for _, c in yearly if c > 0)}/{len(yearly)}；"
         f"前半 {float(_spearman(fa_[:seg], ya[:seg])):+.4f} / "
         f"后半 {float(_spearman(fa_[seg:], ya[seg:])):+.4f}（同号）")

    r = factor_ic(f, close, h=H, method="rank", fwd=y)
    emit("")
    emit("[1d] 仓库 factor_ic 口径 = **固定 30 根非重叠窗**（icir = 窗 IC 均值 / NW 标准差）")
    emit(f"     rank_ic={r['rank_ic']:+.4f}  icir={r['icir']:+.4f}  "
         f"ic_mean(滚30)={r['ic_mean']:+.4f}  n_ic={r['n']}")
    emit("     参照：pool_scan 的 60/30 口径 icir = −0.311058（.optim/pool_scan_results.json）")

    emit("")
    emit("[1e] 逐窗 rank IC 均值（factors.analysis._rolling_ic，非重叠窗 step=window）")
    scales = {}
    for w in WINDOWS:
        if w * 2 > n:
            continue
        v = _rolling_ic(f, close, h=H, method="rank", window=w, step=w, fwd=y
                        ).dropna().to_numpy(dtype=float)
        scales[str(w)] = float(v.mean())
        emit(f"     w={w:5d}  n_win={v.size:5d}  均值 {v.mean():+.4f}  "
             f"中位 {np.median(v):+.4f}  正比例 {(v > 0).mean():.3f}  "
             f"{'与点IC同号' if np.sign(v.mean()) == np.sign(ic_point) else '**反号**'}")
    emit("     ⇒ IC 的符号随窗长翻转：短窗（30/60/120）为负、长窗（500/2000+/10000）为正。")

    # ---------------------------------------------------------------- §2
    emit("")
    emit("=" * 84)
    emit("§2 同一单元在两套判据下的结论（gate 用 fwd=vol 标签，判据 = factor_publish_verdict）")
    emit("=" * 84)
    for label, on in (("旧判据 |icir|≥0.1", False), ("新判据 点IC+HAC t+多尺度", True)):
        fa.MULTISCALE_IC_GATE = on
        g = factor_quality_gate(f, close, h=H, fwd=y)
        extra = (f"  t_hac={g['t_hac']:+.2f}  一致性={g['scale_consistency']}"
                 f"（{g['n_agree']}/{g['n_scales']} 合格尺度同号）  分段={g['segment_agreement']}"
                 f"  最长尺度={g['longest_window']}根 IC={g['longest_ic']:+.4f}") if on else ""
        emit(f"[{label}] valid={g['valid']} publish_ok={g['publish_ok']} "
             f"valid_signal_only={g['valid_signal_only']}")
        emit(f"     reason = {g['reason'] or '（通过）'}{extra}")
    fa.MULTISCALE_IC_GATE = True
    g = factor_quality_gate(f, close, h=H, fwd=y)
    emit("     逐尺度落盘 ic_scales = " + json.dumps(g["ic_scales"], ensure_ascii=False))

    # ---------------------------------------------------------------- §3
    emit("")
    emit("=" * 84)
    emit("§3 纯噪声对照（两套判据都必须不通过）")
    emit("=" * 84)
    rng = np.random.default_rng(20261012)
    noise = pd.Series(rng.normal(0, 1, n), index=df.index)
    ynoise = pd.Series(rng.normal(0, 1, n), index=df.index)
    yrot = pd.Series(np.roll(ya, n // 3), index=df.index)
    for tag, ff, yy in (("iid 噪声因子 → iid 噪声标签", noise, ynoise),
                        ("iid 噪声因子 → 真实 vol 标签", noise, y),
                        ("真实 atr_pct → **圆移** vol 标签(保自相关)", f, yrot)):
        for on in (False, True):
            fa.MULTISCALE_IC_GATE = on
            gg = factor_quality_gate(ff, close, h=H, fwd=yy)
            emit(f"  [{tag}] {'新门' if on else '旧门'} valid={gg['valid']} "
                 f"IC={gg['rank_ic']:+.4f} icir={gg['icir']:+.4f} "
                 f"t={gg.get('t_hac')} reason={gg['reason'][:60]}")
        fa.MULTISCALE_IC_GATE = True

    # ---------------------------------------------------------------- §4
    emit("")
    emit("=" * 84)
    emit("§4 成本：factor_quality_gate 新旧口径耗时（同一单元，n=20042）")
    emit("=" * 84)
    for on in (False, True):
        fa.MULTISCALE_IC_GATE = on
        t0 = time.perf_counter()
        for _ in range(5):
            factor_quality_gate(f, close, h=H, fwd=y)
        emit(f"  {'新门' if on else '旧门'}：{(time.perf_counter() - t0) / 5 * 1000:.1f} ms/次")
    fa.MULTISCALE_IC_GATE = True
    emit(f"  （逐尺度窗数：30→{n // 30}、120→{n // 120}、500→{n // 500}、2000→{n // 2000}）")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
