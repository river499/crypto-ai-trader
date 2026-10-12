"""4h 长窗复检：把 OOS 从 163 根（27 天）拉到 ≥300 根（≥50 天），判定 +7.4% 是真信号还是窗口 regime。

数据路线（按优先级）：
  A) 项目既有取数路径（`_fetch_binance_public`，币安公开数据域，免代理直连）回填更早的 15m
     → 与本地 klines.db 15m 拼接 → 与上一轮**同一套重采样**成 4h（可比性最好）。
     **不落库**（不写 klines.db，保持生产库只读）。
  B) 原生 4h 仅用于**交叉验证**：与重采样 4h 在重叠区逐根比对 O/H/L/C/V（最大偏差必须为 0）。
  C) 若 A 不通：只用本地 klines.db 全量 15m（276 天）→ 4h 1658 根 → OOS 332 根（已达标）。
     再不通则退回 40/15/45 混淆实验并显式降级结论。

对照组（必须复现上一轮）：同一 cfg / 同一 seed / 上一轮那 812 根 4h 窗口 → 与
`.optim/ab_tf_cost_results*.json` 的行逐字段核对（复现不出即管线已变，先报告）。

用法：
  python .optim/lw_4h_recheck.py            # 全量：BTC+ETH，3 组 × 3 成本 × 9 seed
  python .optim/lw_4h_recheck.py --no-net   # 不联网（仅本地数据组）
"""
import argparse
import asyncio
import json
import statistics as st
import sys
from pathlib import Path

import pandas as pd

# 仓库根定位：位置无关（.optim/ 与 scripts/exp/ 都能直接跑，归档无需改路径）
def _find_root(start: Path) -> Path:
    for p in (start, *start.parents):
        if (p / "pyproject.toml").is_file() and (p / "drl").is_dir():
            return p
    raise SystemExit("找不到仓库根（需要 pyproject.toml + drl/）")


ROOT = _find_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(ROOT))
for _cand in (ROOT / "scripts" / "exp", ROOT / ".optim"):
    if (_cand / "ab_tf_cost.py").is_file():
        sys.path.insert(0, str(_cand))          # 上一轮同口径的 run_one/resample
        break

from backtest import kline_store                                    # noqa: E402
from backtest.data_loader import _fetch_binance_public              # noqa: E402
from ab_tf_cost import resample, run_one, verify_frames             # noqa: E402

OUT = ROOT / ".optim" / "lw_4h_recheck_results.json"
PREV = {"BTC/USDT": ROOT / ".optim" / "ab_tf_cost_results.json",
        "ETH/USDT": ROOT / ".optim" / "ab_tf_cost_results_ETH_USDT.json"}
SEEDS = (42, 7, 11, 3, 99, 1, 2, 5, 13)
COSTS = (0.002, 0.0004, 0.0)
EXCHANGE, TF15 = "binance", "15m"
HOURS_4H = 4.0


def load_local(symbol: str) -> pd.DataFrame:
    return kline_store.load_df(EXCHANGE, symbol, TF15, 0)   # 0 = 全量


def align_15m(raw: pd.DataFrame) -> pd.DataFrame:
    """头对齐 4h 边界 + 尾取 16 的整数倍 ⇒ 所有 4h/1h 桶完整（与上一轮同一手法）。"""
    out = raw[raw.index >= raw.index[0].ceil("4h")]
    return out.iloc[: (len(out) // 16) * 16].copy()


async def backfill_15m(symbol: str, want_bars: int, end_ms: int) -> list:
    """向前回填更早的 15m（项目既有取数路径；不落库）。"""
    rows: list = []
    cur_end = end_ms
    while len(rows) < want_bars and cur_end:
        need = min(1000, want_bars - len(rows))
        batch = await _fetch_binance_public(symbol, TF15, None, need, end_ms=cur_end)
        if not batch:
            break
        rows = list(batch) + rows            # batch 升序 ⇒ 前插
        cur_end = int(batch[0][0]) - 1
    return rows


def rows_to_df(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp").astype(float)


def concat_no_gap(local: pd.DataFrame, older: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """拼接更早的历史；出现缺口/重叠即放弃回填部分（返回原因）。"""
    if older is None or older.empty:
        return local, "回填为空"
    merged = pd.concat([older, local])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    d = merged.index.to_series().diff().dropna()
    if not (d == pd.Timedelta("15min")).all():
        bad = d[d != pd.Timedelta("15min")]
        return local, f"拼接后有缺口/重叠 {len(bad)} 处（如 {bad.index[0]}），放弃回填"
    return merged, ""


def group_proof(name: str, base15: pd.DataFrame, f4: pd.DataFrame, extra: dict) -> dict:
    per = 16
    step = pd.Timedelta("4h")
    d = f4.index.to_series().diff().dropna()
    n = len(f4)
    n_train = max(200, int(n * 0.6))
    n_val = min(n - 30, max(n_train + 100, int(n * 0.8)))
    oos_bars = n - n_val
    return {
        "group": name, "bars_15m": int(len(base15)), "bars_4h": int(n),
        "span_days": round((base15.index[-1] - base15.index[0]).total_seconds() / 86400, 1),
        "start": str(base15.index[0]), "end": str(base15.index[-1]),
        "bars_x16_eq_15m": bool(n * per == len(base15)),
        "uniform": bool((d == step).all()), "increasing": bool(f4.index.is_monotonic_increasing),
        "first_bucket_full": bool(((base15.index >= f4.index[0])
                                   & (base15.index < f4.index[0] + step)).sum() == per),
        "last_bucket_full": bool(((base15.index >= f4.index[-1])
                                  & (base15.index < f4.index[-1] + step)).sum() == per),
        "n_train": int(n_train), "n_val": int(n_val), "oos_bars": int(oos_bars),
        "oos_days": round(oos_bars * HOURS_4H / 24, 1),
        "icir_windows_30bar": int(oos_bars // 30),
        "icir_reachable": bool(oos_bars // 30 > 5),
        **extra,
    }


def overlap_check(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """两组帧在重叠时间戳上逐根比对（应完全一致——长窗只是把窗口向前扩）。"""
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return {"common_bars": 0, "max_abs_diff": None}
    diffs = (a.loc[common, ["open", "high", "low", "close", "volume"]]
             - b.loc[common, ["open", "high", "low", "close", "volume"]]).abs()
    return {"common_bars": int(len(common)),
            "max_abs_diff": {c: float(diffs[c].max()) for c in diffs.columns}}


async def native_crosscheck(symbol: str, resampled: pd.DataFrame, limit: int = 1000) -> dict:
    """路线 B 交叉验证：原生 4h vs 重采样 4h（重叠区逐根）。"""
    try:
        rows = await _fetch_binance_public(symbol, "4h", None, limit)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    nat = rows_to_df(rows)
    common = nat.index.intersection(resampled.index)
    if len(common) == 0:
        return {"ok": True, "native_bars": len(nat), "common_bars": 0,
                "note": "无重叠（原生窗口与重采样窗口不相交）"}
    diffs = (nat.loc[common, ["open", "high", "low", "close", "volume"]]
             - resampled.loc[common, ["open", "high", "low", "close", "volume"]]).abs()
    return {"ok": True, "native_bars": int(len(nat)), "common_bars": int(len(common)),
            "native_start": str(nat.index[0]), "native_end": str(nat.index[-1]),
            "max_abs_diff": {c: float(diffs[c].max()) for c in diffs.columns},
            "all_within_1e-9": bool((diffs.to_numpy() <= 1e-9).all())}


def control_reproduce(new_rows: list, symbol: str) -> dict:
    """对照组 vs 上一轮落盘结果：逐 (成本, seed) 核对关键字段。"""
    prev_path = PREV[symbol]
    if not prev_path.is_file():
        return {"checked": 0, "note": f"上一轮结果缺失: {prev_path}"}
    prev = json.loads(prev_path.read_text(encoding="utf-8"))
    old = {(r["cost_per_turn"], r["seed"]): r for r in prev["rows"] if r["tf"] == "4h"}
    fields = (("best_fitness",), ("val", "net"), ("oos", "oos_ret"),
              ("oos", "rank_ic"), ("oos", "turnover"), ("decay",))
    mismatch, checked = [], 0
    for r in new_rows:
        if r["group"] != "ctl":
            continue
        o = old.get((r["cost_per_turn"], r["seed"]))
        if o is None:
            continue
        checked += 1
        for path in fields:
            a, b = r, o
            for k in path:
                a, b = a.get(k), b.get(k)
            if a != b:
                mismatch.append({"cost": r["cost_per_turn"], "seed": r["seed"],
                                 "field": ".".join(path), "new": a, "old": b})
    return {"checked": checked, "mismatch": mismatch[:10], "n_mismatch": len(mismatch)}


async def build_groups(symbol: str, use_net: bool) -> tuple[dict, dict]:
    """返回 {组名: (15m基准, 4h帧)} 与自证 dict。"""
    raw = load_local(symbol)
    prev = json.loads(PREV[symbol].read_text(encoding="utf-8"))
    p = prev["proof"]
    ctl15 = raw.loc[(raw.index >= pd.Timestamp(p["aligned_start"]))
                    & (raw.index <= pd.Timestamp(p["aligned_end"]))]
    long15 = align_15m(raw)
    groups = {"ctl": ctl15, "long": long15}
    notes = {"ctl_source": f"上一轮窗口（{p['aligned_start']} → {p['aligned_end']}）",
             "long_source": "本地 klines.db 全量 15m"}

    if use_net:
        want = max(0, 28800 - len(raw)) + 500          # 目标 ≈300 天
        try:
            older_rows = await backfill_15m(symbol, want, int(raw.index[0].timestamp() * 1000) - 1)
            older = rows_to_df(older_rows) if older_rows else None
            merged, why = concat_no_gap(raw, older)
            if not why:
                groups["longplus"] = align_15m(merged)
                notes["longplus_source"] = (f"本地全量 + 公开数据域回填 {len(older_rows)} 根"
                                            f"（{older_rows[0][0]} 起，未落库）")
            else:
                notes["longplus_source"] = f"回填放弃：{why}"
        except Exception as e:  # noqa: BLE001
            notes["longplus_source"] = f"回填失败（{type(e).__name__}: {e}）"
    else:
        notes["longplus_source"] = "--no-net：跳过"

    frames, proof = {}, {}
    for name, b15 in groups.items():
        f4 = resample(b15, "4h")
        frames[name] = (b15, f4)
    # 自证：帧级 + 与上一轮的重采样自证同款
    for name, (b15, f4) in frames.items():
        proof[name] = group_proof(name, b15, f4, {"source": notes.get(f"{name}_source", "")})
    # 1h 桶也一并自证（同一基准的另一档，确认对齐手法没变）
    for name, (b15, _f4) in frames.items():
        h1 = resample(b15, "1h")
        proof[name]["h1_bars"] = int(len(h1))
        proof[name]["h1_x4_eq_15m"] = bool(len(h1) * 4 == len(b15))
        proof[name]["resample_selfcheck"] = verify_frames(b15, {"1h": h1, "4h": frames[name][1]})
    return frames, {"groups": proof, "notes": notes}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--symbols", default="BTC/USDT,ETH/USDT")
    args = ap.parse_args()
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]

    blob: dict = {"seeds": list(SEEDS), "costs": list(COSTS), "rows": [], "proof": {}}
    for symbol in symbols:
        frames, proof = await build_groups(symbol, not args.no_net)
        pg = proof["groups"]
        # 交叉自证：ctl 与 long 重叠区必须逐根一致；原生 4h 与重采样 4h 逐根一致
        proof["overlap_ctl_vs_long"] = overlap_check(frames["ctl"][1], frames["long"][1])
        if "longplus" in frames:
            proof["overlap_long_vs_longplus"] = overlap_check(frames["long"][1],
                                                              frames["longplus"][1])
        proof["native_4h_crosscheck"] = (await native_crosscheck(symbol, frames["long"][1])
                                         if not args.no_net else {"ok": None, "note": "--no-net"})
        blob["proof"][symbol] = proof

        for gname, (b15, f4) in frames.items():
            for cost in COSTS:
                for seed in SEEDS:
                    r = run_one(f4, gname, cost, seed)
                    r.update({"symbol": symbol, "group": gname,
                              "span_days": pg[gname]["span_days"],
                              "oos_bars": pg[gname]["oos_bars"],
                              "icir_reachable": pg[gname]["icir_reachable"]})
                    blob["rows"].append(r)
                    print(f"  {symbol:9s} {gname:8s} cost={cost:<7} seed={seed:<3d} "
                          f"val_net={r['val']['net']:+.3e} oos_ret={r['oos']['oos_ret']:+.4f} "
                          f"rank_ic={r['oos']['rank_ic']} icir={r['oos']['icir']} "
                          f"valid={r['oos']['valid']}", flush=True)
        blob["control_reproduce"] = blob.get("control_reproduce", {})
        blob["control_reproduce"][symbol] = control_reproduce(blob["rows"], symbol)
        OUT.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 汇总 ----
    print("\n=== 自证 ===")
    print(json.dumps({s: {k: v for k, v in blob["proof"][s].items()
                          if k != "groups"} for s in blob["proof"]},
                     ensure_ascii=False, indent=2)[:2000])
    for s in symbols:
        print(f"\n=== {s} 分组（{len(SEEDS)} seed 中位） ===")
        print(f"{'组':9s} {'cost':>7s} {'val_net':>11s} {'oos_ret':>9s} {'rank_IC':>8s} "
              f"{'ICIR':>8s} {'valid':>6s} {'net>0':>6s} {'ret>0':>6s} {'gap':>7s} "
              f"{'OOS根':>6s}")
        for gname in ("ctl", "long", "longplus"):
            sub_g = [r for r in blob["rows"] if r["symbol"] == s and r["group"] == gname]
            if not sub_g:
                continue
            for cost in COSTS:
                sub = [r for r in sub_g if r["cost_per_turn"] == cost]
                if not sub:
                    continue
                def med(path: tuple) -> float:
                    vals = [x for x in (dig(r, path) for r in sub)
                            if isinstance(x, (int, float))]
                    return st.median(vals) if vals else float("nan")

                n_net = sum(1 for r in sub if (r["val"]["net"] or 0) > 0)
                n_ret = sum(1 for r in sub if (r["oos"]["oos_ret"] or -9) > 0)
                n_val = sum(1 for r in sub if r["oos"]["valid"])
                print(f"{gname:9s} {cost:>7} {med(('val','net')):>11.3e} "
                      f"{med(('oos','oos_ret')):>9.4f} {med(('oos','rank_ic')):>8.4f} "
                      f"{med(('oos','icir')):>8.4f} {f'{n_val}/{len(sub)}':>6s} "
                      f"{f'{n_net}/{len(sub)}':>6s} {f'{n_ret}/{len(sub)}':>6s} "
                      f"{med(('oos_gap','gap')):>7.3f} {sub[0]['oos_bars']:>6d}")
    print(f"\n对照组复现核对：{json.dumps(blob['control_reproduce'], ensure_ascii=False)}")
    OUT.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON → {OUT}")


def dig(row: dict, path: tuple):
    cur = row
    for k in path:
        cur = cur.get(k) if isinstance(cur, dict) else None
        if cur is None:
            return None
    return cur


if __name__ == "__main__":
    asyncio.run(main())
