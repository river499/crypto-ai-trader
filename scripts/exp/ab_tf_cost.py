"""周期(15m/1h/4h) × 成本(0.002/0.0004) A/B：判定因子挖掘能否跨过成本墙。

数据：data/klines.db（**只读**）BTC/USDT 15m → 1h/4h 由 15m 重采样（O=first/H=max/
L=min/C=last/V=sum），头部对齐 4h 边界 + 尾部取 16 的整数倍 ⇒ 所有桶完整、可自证
（len(1h)*4 == len(15m) == len(4h)*16）。

调用面：cfg 与 drl/evolve_engine.py::_train_factor_miner_once 里传的键**逐字一致**
（见 CFG_TEMPLATE + assert_cfg_keys_match_engine 源码自证）；两处必要偏差：
  1) seed 固定为实验 seed（生产是 None=随机）；
  2) time_budget=0（生产 300s 上限会在不同格截断到不同 episode 数 ⇒ 不可比；
     每轮实际 wall 时间一并落盘，便于核对是否会被生产上限截断）。

用法：
  python .optim/ab_tf_cost.py --probe          # 单格计时标定
  python .optim/ab_tf_cost.py --full           # 全矩阵（增量写 JSON，可重入）
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import kline_store  # noqa: E402
from config.settings import settings  # noqa: E402
from drl.factor_miner import train_factor_miner  # noqa: E402
from factors.engine import compute_factor_matrix  # noqa: E402

OUT_JSON = ROOT / ".optim" / "ab_tf_cost_results.json"
SPAN_15M = 13000          # 载入根数（再对齐/截断到 16 的整数倍）
SYMBOL = "BTC/USDT"
TF_RULES = {"15m": None, "1h": "1h", "4h": "4h"}
TF_PER = {"15m": 1, "1h": 4, "4h": 16}


# ---------------------------------------------------------------- 数据与自证

def load_base(symbol: str = SYMBOL) -> tuple[pd.DataFrame, dict]:
    """15m 基准窗（头对齐 4h 边界、尾取 16 整数倍）＋重采样自证报告。"""
    raw = kline_store.load_df("binance", symbol, "15m", SPAN_15M)
    start = raw.index[0].ceil("4h")
    base = raw[raw.index >= start]
    base = base.iloc[: (len(base) // 16) * 16]
    proof = {"symbol": symbol, "raw_bars": int(len(raw)),
             "aligned_start": str(base.index[0]),
             "aligned_end": str(base.index[-1]), "base_bars": int(len(base)),
             "start_offset_from_4h_floor": str(
                 base.index[0] - base.index[0].floor("4h")),
             "span_days": round((base.index[-1] - base.index[0]).total_seconds() / 86400, 2)}
    d15 = base.index.to_series().diff().dropna()
    proof["tf_check"] = {"15m": {
        "bars": int(len(base)), "uniform": bool((d15 == pd.Timedelta("15min")).all()),
        "increasing": bool(base.index.is_monotonic_increasing)}}
    return base, proof


def resample(base: pd.DataFrame, tf: str) -> pd.DataFrame:
    if TF_RULES[tf] is None:
        return base.copy()
    return base.resample(TF_RULES[tf], label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last",
         "volume": "sum"}).dropna()


def verify_frames(base: pd.DataFrame, frames: dict) -> dict:
    """重采样自证：精确行数关系 + 间隔一致 + 抽样逐根核对。"""
    out = {}
    for tf, f in frames.items():
        if tf == "15m":
            continue
        per = TF_PER[tf]
        step = pd.Timedelta(TF_RULES[tf])
        d = f.index.to_series().diff().dropna()
        checks = {
            "bars": int(len(f)),
            "bars_x_per_eq_base": bool(len(f) * per == len(base)),
            "uniform": bool((d == step).all()),
            "increasing": bool(f.index.is_monotonic_increasing),
            "first_bucket_full": bool(
                ((base.index >= f.index[0]) & (base.index < f.index[0] + step)).sum() == per),
            "last_bucket_full": bool(
                ((base.index >= f.index[-1]) & (base.index < f.index[-1] + step)).sum() == per),
        }
        # 抽样 5 桶逐根（O/H/L/C/V + 桶内根数）
        ok, checked = True, []
        for ts in f.index[len(f) // 3: len(f) // 3 + 5]:
            blk = base[(base.index >= ts) & (base.index < ts + step)]
            same = (abs(blk["open"].iloc[0] - f.loc[ts, "open"]) < 1e-12
                    and abs(blk["high"].max() - f.loc[ts, "high"]) < 1e-12
                    and abs(blk["low"].min() - f.loc[ts, "low"]) < 1e-12
                    and abs(blk["close"].iloc[-1] - f.loc[ts, "close"]) < 1e-12
                    and abs(blk["volume"].sum() - f.loc[ts, "volume"]) < 1e-9
                    and len(blk) == per)
            ok = ok and same
            checked.append(str(ts))
        checks["sampled_buckets_ohlcv_exact"] = bool(ok)
        checks["sampled_buckets"] = checked
        out[tf] = checks
    return out


# ---------------------------------------------------------------- cfg（与引擎逐字一致）

def cfg_template() -> dict:
    """drl/evolve_engine.py::_train_factor_miner_once 的 cfg 逐字副本（L2843-2883）。"""
    return {
        "episodes": getattr(settings, "factor_episodes", 8),
        "n_episodes": 8,
        "ppo_epochs": 4,
        "mini_batch_size": 64,
        "hidden": [64, 64],
        "seed": None,
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "h": 1,
        "ic_window": 240,
        "max_steps": 8,
        "corr_threshold": 0.85,
        "action_masking": True,
        "fitness_mode": str(getattr(settings, "factor_fitness_mode", "net") or "ic"),
        "cost_per_turn": float(getattr(settings, "factor_cost_per_turn", 0.002) or 0.0),
        "net_fitness_scale": float(getattr(settings, "factor_net_fitness_scale", 500.0) or 1.0),
        "net_clip": False,
        "base_agent": None,
        "time_budget": 0.0,
        "symbol": SYMBOL,
    }


def assert_cfg_keys_match_engine(cfg: dict) -> list:
    """自证：本脚本的 cfg 键必须都出现在引擎的真实调用块里（防实验与生产漂移）。"""
    src = (ROOT / "drl" / "evolve_engine.py").read_text(encoding="utf-8")
    start = src.index("return train_factor_miner(")
    block = src[start: src.index("\n            )", start)]
    missing = [k for k in cfg if f'"{k}"' not in block]
    deviating = {"seed", "time_budget"}          # 必要偏差（见模块 docstring）
    hard = [k for k in missing if k not in deviating]
    assert not hard, f"cfg 键不在引擎调用块中（疑似实验口径漂移）: {hard}"
    return missing


# ---------------------------------------------------------------- 单格实验

def run_one(frame: pd.DataFrame, tf_label: str, cost: float, seed: int) -> dict:
    cfg = cfg_template()
    cfg["cost_per_turn"] = float(cost)
    cfg["seed"] = int(seed)
    t0 = time.time()
    mat = compute_factor_matrix(frame)
    res = train_factor_miner(frame, mat=mat, cfg=cfg)
    wall = time.time() - t0
    m, rep = res["meta"], res["report"]
    oos_turn = m.get("oos_turnover")
    oos_gross = m.get("oos_gross")
    oos_cost = (oos_turn * cost) if oos_turn is not None else None
    val_gross, val_cost = m.get("val_gross"), m.get("val_cost")
    val_turn = m.get("val_turnover")
    return {
        "tf": tf_label, "bars": int(len(frame)), "cost_per_turn": float(cost),
        "seed": int(seed), "wall_sec": round(wall, 1),
        "episodes_configured": cfg["episodes"],
        "best_fitness": res["history"][-1]["best_fitness"],
        "final_fitness": res["history"][-1]["fitness"],
        "history_fitness": [h["fitness"] for h in res["history"]],
        "val": {"turnover": val_turn, "gross": val_gross,
                "cost": val_cost, "net": m.get("val_net"),
                # 打平所需 cost_per_turn（= gross/turnover）：成本侧要降到的水平
                "cost_breakeven": (None if not val_turn or val_gross is None
                                   else round(val_gross / val_turn, 6))},
        "oos": {"turnover": oos_turn, "gross": oos_gross, "cost": oos_cost,
                "oos_ret": res["oos_ret"], "rank_ic": rep.get("rank_ic"),
                "icir": rep.get("icir"), "valid": rep.get("valid"),
                "reason": rep.get("reason"), "quality_fitness": rep.get("fitness"),
                "quality_recomputed": (
                    None if rep.get("rank_ic") is None else round(
                        abs(rep["rank_ic"]) * (1.0 / max(rep.get("turnover") or 0.0, 0.125)) ** 0.5, 4)),
                "cost_breakeven": (None if not oos_turn or oos_gross is None
                                   else round(oos_gross / oos_turn, 6))},
        "decay": res["decay"], "position_ratio": res["position_ratio"],
        "selected_factors": res["selected_factors"],
        "val_gap": _gap(val_gross, val_cost),
        "oos_gap": _gap(oos_gross, oos_cost),
        "fitness_mode": m.get("fitness_mode"), "net_clip": m.get("net_clip"),
    }


def _gap(gross, cost) -> dict:
    """成本墙缺口 = cost/根 ÷ gross/根（>1 即亏；需改善的倍数 = 该缺口）。"""
    if gross is None or cost is None:
        return {"gap": None, "need_x": None, "note": "缺数据"}
    if gross <= 0:
        return {"gap": None, "need_x": None,
                "note": f"gross≤0（{gross:.3e}，方向性亏损，非成本所致）"}
    return {"gap": round(cost / gross, 3), "need_x": round(cost / gross, 3),
            "note": "跨过成本墙需 gross 提升该倍数"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--symbol", default=SYMBOL)
    ap.add_argument("--seeds", default="42,7,11,3,99,1,2,5,13")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    base, proof = load_base(args.symbol)
    frames = {tf: resample(base, tf) for tf in TF_RULES}
    proof["resample"] = verify_frames(base, frames)
    # 生产窗口锚点（15m/5000，直接对标父 agent 的基线）
    anchor = base.iloc[-5000:]
    frames["15m_5000"] = anchor
    missing = assert_cfg_keys_match_engine(cfg_template())
    proof["cfg_keys_deviating_from_engine"] = missing
    proof["cfg_engine_verbatim_copy_of"] = "drl/evolve_engine.py L2843-2883"
    proof["frames"] = {tf: int(len(f)) for tf, f in frames.items()}
    proof["settings"] = {"factor_episodes": getattr(settings, "factor_episodes", None),
                         "factor_fitness_mode": getattr(settings, "factor_fitness_mode", None),
                         "factor_cost_per_turn": getattr(settings, "factor_cost_per_turn", None),
                         "factor_net_fitness_scale": getattr(settings, "factor_net_fitness_scale", None),
                         "engine_timeframe": getattr(settings, "engine_timeframe", None)}
    print(json.dumps(proof, ensure_ascii=False, indent=2), flush=True)

    if args.probe:
        cells = [("15m_5000", 0.002), ("15m_5000", 0.0004)]
    else:
        # A/B 主矩阵（3 周期 × 2 成本）+ 生产窗口锚点 + cost=0 纯 alpha 诊断档
        cells = ([(tf, c) for tf in ("15m", "1h", "4h") for c in (0.002, 0.0004)]
                 + [("15m_5000", 0.002), ("15m_5000", 0.0004)]
                 + [(tf, 0.0) for tf in ("15m", "1h", "4h")])
    rows = []
    out_json = OUT_JSON if args.symbol == SYMBOL else OUT_JSON.with_name(
        OUT_JSON.stem + "_" + args.symbol.replace("/", "_") + ".json")
    if out_json.exists() and not args.probe:
        rows = json.loads(out_json.read_text(encoding="utf-8")).get("rows", [])
    done = {(r["tf"], r["cost_per_turn"], r["seed"]) for r in rows}
    for tf, cost in cells:
        for seed in seeds:
            if (tf, cost, seed) in done:
                continue
            r = run_one(frames[tf], tf, cost, seed)
            rows.append(r)
            done.add((tf, cost, seed))
            print(f"  {tf:9s} cost={cost:<7} seed={seed:<3d} "
                  f"best={r['best_fitness']:+.5f} val_net={r['val']['net']:+.3e} "
                  f"oos_ret={r['oos']['oos_ret']:+.4f} rank_ic={r['oos']['rank_ic']} "
                  f"valid={r['oos']['valid']} gap={r['oos_gap']['gap']} "
                  f"({r['wall_sec']}s)", flush=True)
            out_json.write_text(json.dumps(
                {"proof": proof, "seeds": seeds, "rows": rows},
                ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成：{len(rows)} 行 → {out_json}", flush=True)


if __name__ == "__main__":
    main()
