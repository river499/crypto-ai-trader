"""4h 长窗复检 v2：在**修复过的**数据上判定上一轮 +7.4% 是不是 27 天窗口 regime。

数据组（全部 4h = 由 15m 同一套重采样 O=first/H=max/L=min/C=last/V=sum）：
  ctl_local  上一轮那 812 根 4h（本地库）→ 必须复现上一轮（管线未变的证据）
  long_local 本地库全量 15m（276 天）→ OOS 332 根
  ctl_clean  与 ctl_local **同一日历窗**，但用交易所原生 15m 重建（量化"脏尾"影响）
  long_clean 修复过尾部后的全量 15m（276 天）→ OOS 332 根
  long300    再向前回填到 300 天 → OOS ≈360 根

数据完整性：本地 15m 与币安原生 4h 逐桶比对的审计结论（见 lw_audit_integrity.py）：
  2026-01→09 全部 1592 桶 OHLC 一致；**只有最近一周 15 桶不一致**（close/volume 偏小，
  疑似未收盘/增量写入的残值）⇒ 这里用交易所原生 15m 覆盖最近 1600 根来修复，并自证
  "修复后重采样 4h 与原生 4h 逐桶完全相等"。

另外做**同一配方 / 不同 OOS 窗长**的敏感性分析（把训练窗与验证窗完全固定，只换评估窗），
用于把"窗口长"效应与"训练窗移动"效应分开。

用法：python .optim/lw_recheck2.py [--symbols BTC/USDT,ETH/USDT] [--no-net]
"""
import argparse
import asyncio
import json
import statistics as st
import sys
from pathlib import Path

import pandas as pd


def _find_root(start: Path) -> Path:
    for p in (start, *start.parents):
        if (p / "pyproject.toml").is_file() and (p / "drl").is_dir():
            return p
    raise SystemExit("找不到仓库根（需要 pyproject.toml + drl/）")


ROOT = _find_root(Path(__file__).resolve().parent)
sys.path.insert(0, str(ROOT))
for _c in (ROOT / "scripts" / "exp", ROOT / ".optim"):
    if (_c / "ab_tf_cost.py").is_file():
        sys.path.insert(0, str(_c))
        break

from backtest import kline_store                                        # noqa: E402
from backtest.data_loader import _fetch_binance_public                  # noqa: E402
from ab_tf_cost import resample, run_one, cfg_template                  # noqa: E402
from drl.factor_miner import _oos_net_return, train_factor_miner        # noqa: E402
from factors.engine import compute_factor_matrix                        # noqa: E402

OUT = ROOT / ".optim" / "lw_recheck2_results.json"
PREV = {"BTC/USDT": ROOT / ".optim" / "ab_tf_cost_results.json",
        "ETH/USDT": ROOT / ".optim" / "ab_tf_cost_results_ETH_USDT.json"}
SEEDS = (42, 7, 11, 3, 99, 1, 2, 5, 13)
COSTS = (0.002, 0.0004, 0.0)
FIX_TAIL_BARS = 1600          # 用交易所原生 15m 覆盖最近多少根（修复脏尾）
TARGET_300D_BARS = 28800      # 300 天 × 96 根/天


def rows_to_df(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp").astype(float)


async def fetch_15m(symbol: str, want: int, end_ms: int | None = None) -> pd.DataFrame:
    """向前分页拉原生 15m（项目既有取数路径；**不落库**）。"""
    rows: list = []
    cur_end = end_ms
    while len(rows) < want and cur_end:
        batch = await _fetch_binance_public(symbol, "15m", None, min(1000, want - len(rows)),
                                            end_ms=cur_end)
        if not batch:
            break
        rows = list(batch) + rows
        cur_end = int(batch[0][0]) - 1
    return rows_to_df(rows)


def align_15m(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw[raw.index >= raw.index[0].ceil("4h")]
    return out.iloc[: (len(out) // 16) * 16].copy()


def splice(local: pd.DataFrame, fresh: pd.DataFrame, keep_older: bool = True) -> pd.DataFrame:
    """用原生数据覆盖 [fresh 起点, 末尾]；keep_older=True 时保留更早的本地历史。"""
    head = local[local.index < fresh.index[0]] if keep_older else local.iloc[:0]
    merged = pd.concat([head, fresh])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged


def bucket_crosscheck(mine: pd.DataFrame, nat: pd.DataFrame) -> dict:
    common = nat.index.intersection(mine.index)
    if len(common) == 0:
        return {"common_bars": 0}
    d = (nat.loc[common, ["open", "high", "low", "close", "volume"]]
         - mine.loc[common, ["open", "high", "low", "close", "volume"]]).abs()
    bad = d[(d[["open", "high", "low", "close"]] > 1e-9).any(axis=1)]
    return {"common_bars": int(len(common)),
            "ohlc_mismatch_buckets": int(len(bad)),
            "max_abs_diff": {c: float(d[c].max()) for c in d.columns},
            "first_mismatch": (str(bad.index[0]) if len(bad) else None),
            "last_mismatch": (str(bad.index[-1]) if len(bad) else None)}


async def native_4h(symbol: str, want: int, end_ms: int | None = None) -> pd.DataFrame:
    rows: list = []
    cur_end = end_ms
    while len(rows) < want and cur_end:
        batch = await _fetch_binance_public(symbol, "4h", None, min(1000, want - len(rows)),
                                            end_ms=cur_end)
        if not batch:
            break
        rows = list(batch) + rows
        cur_end = int(batch[0][0]) - 1
    return rows_to_df(rows)


async def build(symbol: str, use_net: bool) -> tuple[dict, dict]:
    local15 = kline_store.load_df("binance", symbol, "15m", 0)
    prev = json.loads(PREV[symbol].read_text(encoding="utf-8"))["proof"]
    ctl_win = (pd.Timestamp(prev["aligned_start"]), pd.Timestamp(prev["aligned_end"]))
    ctl_local = local15.loc[(local15.index >= ctl_win[0]) & (local15.index <= ctl_win[1])]
    long_local = align_15m(local15)

    nat4 = (await native_4h(symbol, 2200, end_ms=int(local15.index[-1].timestamp() * 1000))
            if use_net else pd.DataFrame())
    frames, notes = {"ctl_local": ctl_local, "long_local": long_local}, {}
    notes["ctl_local"] = f"本地库，上一轮窗口 {ctl_win[0]} → {ctl_win[1]}"
    notes["long_local"] = "本地库全量 15m（含最近一周脏尾）"

    if use_net:
        fresh = await fetch_15m(symbol, FIX_TAIL_BARS,
                                end_ms=int(local15.index[-1].timestamp() * 1000))
        repaired = splice(local15, fresh)
        notes["ctl_clean"] = (f"交易所原生 15m 重建同窗（覆盖最近 {len(fresh)} 根）")
        notes["long_clean"] = f"修复脏尾后的全量 15m（{len(repaired)} 根）"
        frames["ctl_clean"] = repaired.loc[(repaired.index >= ctl_win[0])
                                           & (repaired.index <= ctl_win[1])]
        long_clean = align_15m(repaired)
        frames["long_clean"] = long_clean
        want_older = max(0, TARGET_300D_BARS - len(repaired)) + 200
        older = await fetch_15m(symbol, want_older,
                                end_ms=int(repaired.index[0].timestamp() * 1000) - 1)
        # 注意：splice() 的语义是"保留比 fresh 更早的本地数据"，这里是反向（older 更早），
        # 直接按索引拼接去重（曾因误用 splice 只留下 older 段 → 4h 帧过短而报"验证段过短"）。
        merged = pd.concat([older, repaired]) if len(older) else repaired
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        d = merged.index.to_series().diff().dropna()
        if len(older) and (d == pd.Timedelta("15min")).all():
            frames["long300"] = align_15m(merged)
            notes["long300"] = (f"再向前回填 {len(older)} 根 → {len(merged)} 根"
                                f"（≈{len(merged) / 96:.0f} 天）")
        else:
            notes["long300"] = f"回填放弃（缺口 {int((d != pd.Timedelta('15min')).sum())} 处）"

    f4, proof = {}, {"notes": notes, "src_bars_15m": {}, "integrity": {}}
    for name, b15 in frames.items():
        f4[name] = resample(b15, "4h")
        proof["src_bars_15m"][name] = int(len(b15))
        n = len(f4[name])
        n_train = max(200, int(n * 0.6))
        n_val = min(n - 30, max(n_train + 100, int(n * 0.8)))
        dd = f4[name].index.to_series().diff().dropna()
        proof[name] = {
            "bars_4h": n, "bars_15m": int(len(b15)),
            "bars_x16_eq_15m": bool(n * 16 == len(b15)),
            "span_days": round((b15.index[-1] - b15.index[0]).total_seconds() / 86400, 1),
            "start": str(b15.index[0]), "end": str(b15.index[-1]),
            "uniform_4h": bool((dd == pd.Timedelta("4h")).all()),
            "first_bucket_full": bool(((b15.index >= f4[name].index[0])
                                       & (b15.index < f4[name].index[0]
                                          + pd.Timedelta("4h"))).sum() == 16),
            "last_bucket_full": bool(((b15.index >= f4[name].index[-1])
                                      & (b15.index < f4[name].index[-1]
                                         + pd.Timedelta("4h"))).sum() == 16),
            "oos_bars": int(n - n_val), "oos_days": round((n - n_val) * 4 / 24, 1),
            "icir_windows": int((n - n_val) // 30),
            "icir_reachable": bool((n - n_val) // 30 > 5),
        }
        if len(nat4):
            proof[name]["vs_native_4h"] = bucket_crosscheck(f4[name], nat4)
    # 组间重叠区逐根一致（窗口只是向前扩）
    if "long_clean" in f4:
        common = f4["ctl_local"].index.intersection(f4["long_clean"].index)
        dlt = (f4["ctl_local"].loc[common, ["open", "high", "low", "close"]]
               - f4["long_clean"].loc[common, ["open", "high", "low", "close"]]).abs()
        proof["ctl_local_vs_long_clean_on_same_calendar"] = {
            "common_bars": int(len(common)), "max_abs_diff": float(dlt.to_numpy().max()),
            "note": "同一日历窗：本地库 vs 交易所原生（差异即脏尾影响）"}
    return f4, proof


def same_recipe(f4: pd.DataFrame, symbol: str, cost: float, seeds) -> list:
    """固定训练/验证窗（ctl 窗），只换评估窗长度：同一配方的窗口敏感性。"""
    mat = compute_factor_matrix(f4)
    out = []
    for seed in seeds:
        cfg = cfg_template()
        cfg.update({"seed": int(seed), "cost_per_turn": float(cost)})
        res = train_factor_miner(f4, mat=mat, cfg=cfg)
        combo, close = res["composite"], f4["close"]
        n_val = res["meta"]["train_bars"] + res["meta"]["val_bars"]
        rec = {"symbol": symbol, "cost_per_turn": cost, "seed": int(seed),
               "best_fitness": res["history"][-1]["best_fitness"], "n_val": int(n_val)}
        for label, sl in (("prod_oos", slice(n_val, None)),
                          ("last163", slice(-163, None)),
                          ("prev163", slice(-326, -163)),
                          ("last332", slice(-332, None)),
                          ("first166_of_332", slice(-332, -166)),
                          ("last166_of_332", slice(-166, None))):
            diag = _oos_net_return(combo.iloc[sl], close.iloc[sl], 1, cost)
            rec[label] = diag["value"]
            if label == "prod_oos":
                rec["prod_oos_reason"] = diag["reason"]
        out.append(rec)
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--symbols", default="BTC/USDT,ETH/USDT")
    args = ap.parse_args()
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    blob: dict = {"seeds": list(SEEDS), "costs": list(COSTS), "rows": [],
                  "same_recipe": [], "proof": {}}
    if OUT.is_file():                       # 可重入：跳过已完成的 (symbol, group, cost, seed)
        old = json.loads(OUT.read_text(encoding="utf-8"))
        if old.get("seeds") == list(SEEDS):
            blob["rows"] = old.get("rows", [])
            blob["same_recipe"] = old.get("same_recipe", [])
            blob["proof"] = old.get("proof", {})
            print(f"[resume] 已有 {len(blob['rows'])} 行 / "
                  f"{len(blob['same_recipe'])} 条 same-recipe，跳过重复运行")
    done_runs = {(r["symbol"], r["group"], r["cost_per_turn"], r["seed"]) for r in blob["rows"]}
    done_sr = {(r["symbol"], r["train_group"], r["cost_per_turn"]) for r in blob["same_recipe"]}

    for symbol in symbols:
        f4, proof = await build(symbol, not args.no_net)
        blob["proof"][symbol] = proof
        print(json.dumps({symbol: proof}, ensure_ascii=False, indent=2)[:2600], flush=True)
        for gname, frame in f4.items():
            for cost in COSTS:
                for seed in SEEDS:
                    if (symbol, gname, cost, seed) in done_runs:
                        continue
                    r = run_one(frame, gname, cost, seed)
                    r.update({"symbol": symbol, "group": gname,
                              "oos_bars": proof[gname]["oos_bars"],
                              "span_days": proof[gname]["span_days"]})
                    blob["rows"].append(r)
                    print(f"  {symbol} {gname:10s} c={cost:<7} s={seed:<3d} "
                          f"val_net={r['val']['net']:+.3e} oos_ret={r['oos']['oos_ret']:+.4f} "
                          f"ic={r['oos']['rank_ic']} icir={r['oos']['icir']} "
                          f"valid={r['oos']['valid']}", flush=True)
                    OUT.write_text(json.dumps(blob, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        # 同一配方 / 不同评估窗（用 ctl_local 与 long_clean 两个训练窗各做一遍）
        for gname in ("ctl_local", "long_clean"):
            if gname not in f4:
                continue
            for cost in (0.002, 0.0004):
                if (symbol, gname, cost) in done_sr:
                    continue
                rows = same_recipe(f4[gname], symbol, cost, SEEDS)
                for r in rows:
                    r["train_group"] = gname
                blob["same_recipe"].extend(rows)
                OUT.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  [same-recipe] {symbol} {gname} c={cost} 完成 "
                      f"{len(rows)} seed", flush=True)

    # ---- 汇总 ----
    for symbol in symbols:
        print(f"\n=== {symbol} 分组（{len(SEEDS)} seed 中位）===")
        print(f"{'组':11s} {'cost':>7s} {'OOS根':>6s} {'val_net':>11s} {'oos_ret':>9s} "
              f"{'rank_IC':>8s} {'ICIR':>8s} {'valid':>6s} {'net>0':>6s} {'ret>0':>6s} "
              f"{'gap':>7s} {'decay':>8s}")
        for gname in ("ctl_local", "long_local", "ctl_clean", "long_clean", "long300"):
            sub_g = [r for r in blob["rows"] if r["symbol"] == symbol and r["group"] == gname]
            if not sub_g:
                continue
            for cost in COSTS:
                sub = [r for r in sub_g if r["cost_per_turn"] == cost]
                m = lambda p: _med(sub, p)                       # noqa: E731
                print(f"{gname:11s} {cost:>7} {sub[0]['oos_bars']:>6d} "
                      f"{m(('val','net')):>11.3e} {m(('oos','oos_ret')):>9.4f} "
                      f"{m(('oos','rank_ic')):>8.4f} {m(('oos','icir')):>8.4f} "
                      f"{sum(1 for r in sub if r['oos']['valid'])}/{len(sub):<4d} "
                      f"{sum(1 for r in sub if (r['val']['net'] or 0) > 0)}/{len(sub):<4d} "
                      f"{sum(1 for r in sub if (r['oos']['oos_ret'] or -9) > 0)}/{len(sub):<4d} "
                      f"{m(('oos_gap','gap')):>7.3f} {m(('decay',)):>8.4f}")
    print("\n=== 同一配方 / 不同评估窗（中位）===")
    for symbol in symbols:
        for gname in ("ctl_local", "long_clean"):
            for cost in (0.002, 0.0004):
                sub = [r for r in blob["same_recipe"]
                       if r["symbol"] == symbol and r["train_group"] == gname
                       and r["cost_per_turn"] == cost]
                if not sub:
                    continue
                keys = ("prod_oos", "last163", "prev163", "last332",
                        "first166_of_332", "last166_of_332")
                print(f"  {symbol} 训练={gname} cost={cost}: " + "  ".join(
                    f"{k}={st.median([r[k] for r in sub]):+.4f}" for k in keys))
    print(f"\nJSON → {OUT}")


def _med(sub: list, path: tuple) -> float:
    vals = []
    for r in sub:
        cur = r
        for k in path:
            cur = cur.get(k) if isinstance(cur, dict) else None
        if isinstance(cur, (int, float)):
            vals.append(cur)
    return st.median(vals) if vals else float("nan")


if __name__ == "__main__":
    asyncio.run(main())
