"""假阳性证据采集 + 判据变体评估（一遍采证据，离线评所有规则变体）。

每个"圆移标签"单元（真实因子 × 位移）用**仓库真函数**算全部证据：
  factor_ic（rank_ic/icir）× factor_scale_ic（t_hac/逐尺度 IC/一致性/分段）×
  factor_turnover × samples —— 与 factor_quality_gate 内部完全同源。
然后对一组判据变体（旧门 / 新门不同 t 阈值与兜底）统计通过率，
并在随机子样上**校验离线评估与真门 factor_quality_gate 逐位一致**。

输出：.optim/_gate_ms_evidence.json.gz（证据）+ .optim/_gate_ms_null2.json（变体表）。
"""
from __future__ import annotations

import gzip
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
from factors.analysis import (factor_ic, factor_scale_ic,           # noqa: E402
                              factor_turnover, forward_returns)
from factors.engine import compute_factor_matrix                    # noqa: E402
from pool_scan_2_metrics import build_targets                       # noqa: E402

H = int(sys.argv[1]) if len(sys.argv) > 1 else 24
NS = [163, 300, 600, 1000, 2000, 4000, 8000, 20042]
N_SHIFT = 24
EVID = ROOT / ".optim" / f"_gate_ms_evidence_h{H}.json.gz"
OUT = ROOT / ".optim" / f"_gate_ms_null2_h{H}.json"


def load_ro():
    uri = "file:" + str(ROOT / "data" / "klines.db").replace("\\", "/") + "?mode=ro"
    kline_store._local.conn = sqlite3.connect(uri, uri=True)
    return kline_store.load_df("binance", "BTC/USDT", "4h")


def evidence(f: pd.Series, close: pd.Series, y: pd.Series) -> dict:
    icr = factor_ic(f, close, h=H, fwd=y)
    ms = factor_scale_ic(f, close, h=H, fwd=y)
    return {
        "rank_ic": icr["rank_ic"], "icir": icr["icir"], "n_ic": icr["n"],
        "samples": int(f.notna().sum()),
        "turnover": round(factor_turnover(f), 4),
        "t_hac": ms["t_hac"], "usable": ms["usable"], "n_scales": ms["n_scales"],
        "consistency": ms["scale_consistency"], "longest_agree": ms["longest_agree"],
        "seg": ms["segment_agreement"], "wins": sorted(int(k) for k in ms["ic_scales"]),
    }


def collect(df: pd.DataFrame, labels: dict[str, np.ndarray]) -> dict:
    mat_all = compute_factor_matrix(df)
    cols = list(mat_all.columns)
    store: dict = {"h": H, "factors": cols, "labels": {}, "n_shift": N_SHIFT}
    for lname, y_all in labels.items():
        store["labels"][lname] = {}
        for n in NS:
            if n > len(df):
                continue
            sl = slice(len(df) - n, len(df))
            close = df["close"].iloc[sl]
            mat = mat_all[cols].iloc[sl]
            yv = y_all[sl]
            shifts = sorted({int(round(k * n / (N_SHIFT + 4))) for k in range(3, N_SHIFT + 3)})
            units = []
            t0 = time.time()
            for s in shifts:
                yrot = pd.Series(np.roll(yv, s), index=close.index)
                for c in cols:
                    e = evidence(mat[c], close, yrot)
                    e["shift"] = s
                    e["factor"] = c
                    units.append(e)
            pos = []
            ypos = pd.Series(yv, index=close.index)
            for c in cols:
                e = evidence(mat[c], close, ypos)
                e["factor"] = c
                pos.append(e)
            store["labels"][lname][str(n)] = {"null": units, "positive": pos,
                                              "shifts": shifts}
            print(f"[{lname}] n={n:6d} null_units={len(units)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            with gzip.open(EVID, "wt", encoding="utf-8") as fh:
                json.dump(store, fh, ensure_ascii=False)
    return store


# ---------------------------------------------------------------- 规则变体
def rule_old(e: dict) -> bool:
    if e["samples"] < 20 or e["rank_ic"] <= 0:
        return False
    return (abs(e["rank_ic"]) >= 0.03 and abs(e["icir"]) >= 0.1 and e["turnover"] <= 0.5)


def rule_new(e: dict, t_min=4.0, fallback_icir=True) -> bool:
    if e["samples"] < 20 or e["rank_ic"] <= 0:
        return False
    if abs(e["rank_ic"]) < 0.03 or e["turnover"] > 0.5:
        return False
    if abs(e["t_hac"]) < t_min:
        return False
    if e["usable"]:
        if e["consistency"] is None or e["consistency"] < 0.5:
            return False
        if e["longest_agree"] is False:
            return False
        if e["seg"] is None or e["seg"] < 0.75:
            return False
    elif fallback_icir:
        if abs(e["icir"]) < 0.1:
            return False
    return True


VARIANTS = {
    "old": rule_old,
    "new_t4_fb": lambda e: rule_new(e, 4.0, True),
    "new_t4_nofb": lambda e: rule_new(e, 4.0, False),
    "new_t5_nofb": lambda e: rule_new(e, 5.0, False),
    "new_t6_nofb": lambda e: rule_new(e, 6.0, False),
    "new_t8_nofb": lambda e: rule_new(e, 8.0, False),
    "new_t4_nofb_nocons": lambda e: (rule_new(e, 4.0, False) if not e["usable"] else
                                     (abs(e["t_hac"]) >= 4.0 and e["samples"] >= 20
                                      and e["rank_ic"] > 0 and abs(e["rank_ic"]) >= 0.03
                                      and e["turnover"] <= 0.5)),
}


def evaluate(store: dict) -> dict:
    out = {"variants": list(VARIANTS), "by_label": {}}
    for lname, per_n in store["labels"].items():
        out["by_label"][lname] = {}
        for n, blk in per_n.items():
            nu, po = blk["null"], blk["positive"]
            row = {"n_units": len(nu), "n_pos": len(po), "null_pass": {}, "pos_pass": {}}
            for vname, fn in VARIANTS.items():
                row["null_pass"][vname] = sum(1 for e in nu if fn(e))
                row["pos_pass"][vname] = sum(1 for e in po if fn(e))
            out["by_label"][lname][n] = row
    return out


def verify_against_real_gate(df: pd.DataFrame, store: dict, k: int = 40) -> list[str]:
    """随机抽 k 个单元：离线证据 → 规则必须与真门 factor_quality_gate 逐位一致。"""
    rng = np.random.default_rng(7)
    mat_all = compute_factor_matrix(df)
    labels = {ln: (pd.Series(build_targets(df["close"].to_numpy(dtype=float))[("vol", H)],
                             index=df.index) if ln == "vol24"
                   else forward_returns(df["close"], H))
              for ln in store["labels"]}
    bad = []
    for lname, per_n in store["labels"].items():
        for n, blk in per_n.items():
            n = int(n)
            sl = slice(len(df) - n, len(df))
            close = df["close"].iloc[sl]
            y_all = np.asarray(labels[lname])[sl]
            for e in rng.choice(blk["null"], size=min(k // len(per_n) + 1, len(blk["null"])),
                                replace=False):
                f = mat_all[e["factor"]].iloc[sl]
                y = pd.Series(np.roll(y_all, e["shift"]), index=close.index)
                fa.MULTISCALE_IC_GATE = False
                g_old = fa.factor_quality_gate(f, close, h=H, fwd=y)
                fa.MULTISCALE_IC_GATE = True
                fa.MULTISCALE_FALLBACK_ICIR = False
                g_new = fa.factor_quality_gate(f, close, h=H, fwd=y)
                fa.MULTISCALE_IC_GATE = False
                if bool(g_old["valid"]) != rule_old(e):
                    bad.append(f"OLD mismatch n={n} {e['factor']} s={e['shift']}")
                if bool(g_new["valid"]) != rule_new(e, 4.0, False):
                    bad.append(f"NEW mismatch n={n} {e['factor']} s={e['shift']}")
    fa.MULTISCALE_IC_GATE = True
    return bad


def main() -> None:
    df = load_ro()
    print(f"bars={len(df)} h={H}", flush=True)
    labels = {f"ret{H}": np.asarray(forward_returns(df["close"], H)),
              f"vol{H}": build_targets(df["close"].to_numpy(dtype=float))[("vol", H)]}
    store = collect(df, labels)
    res = evaluate(store)
    bad = verify_against_real_gate(df, store)
    res["verify_mismatch"] = bad
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n离线规则 vs 真门不一致：{len(bad)} 处", flush=True)
    for lname, per_n in res["by_label"].items():
        print(f"\n=== label={lname} ===", flush=True)
        hdr = "  ".join(f"{v:>16s}" for v in VARIANTS)
        print(f"{'n':>7s} {'units':>6s} | {hdr}")
        for n, row in sorted(per_n.items(), key=lambda kv: int(kv[0])):
            cells = "  ".join(f"{row['null_pass'][v]:8d}/{row['n_units']:<7d}" for v in VARIANTS)
            print(f"{n:>7s} {row['n_units']:6d} | {cells}", flush=True)
        print("  正对照(真实标签)通过数：" + "  ".join(
            f"{v}={row['pos_pass'][v]}/{row['n_pos']}"
            for n, row in sorted(per_n.items(), key=lambda kv: int(kv[0])) for v in ["new_t4_nofb"]))
        print()
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
