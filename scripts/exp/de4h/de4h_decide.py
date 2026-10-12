"""决定性实验：4h + nested，全部用"选择外"口径测（脚本，不改生产代码、不 commit）。

协议（父任务给定，全部内置为断言）：
  * 数据：`.optim/de4h_data.py` 的冻结窗（BTC/USDT 4h；主口径=原生 4h，截到 2026-10-11 20:00；
    对照=15m 重采样），自带重采样自证 + 原生 4h 逐桶交叉验证；
  * 四臂对照：nested ∈ {1,0} × 数据窗（ctl/long/era1..4/full）× 9 seed × cost；
  * **评估窗必须对两臂都样本外**：对每个 (frame, arm) 用生产同一个 `split_bounds` 算出
    A/B1/B2/train_eval，逐窗**断言零重叠**（last163 恒用；另在候选阶梯里挑"两臂都零重叠"
    的最大公共窗作增强口径）；
  * 主指标：`fitness_oos_select_free`（B2，选择外）> `oos_ret`（C 段，最终仲裁）>
    rank_ic/icir/门判定 > 轮内分布（meta["distribution".round]）> 跨窗翻转率；
  * 台账写 `.optim/_de4h_ledger/`（显式路径）——**不污染生产台账** data/logs/trials.jsonl。

用法：
  python .optim/de4h_decide.py --time-only --frames full
  python .optim/de4h_decide.py --tag stage1 --frames ctl,long --costs 0.002,0.0004,0.0
  python .optim/de4h_decide.py --tag stage2 --frames era1,era2,era3,era4,full --costs 0.002,0.0004
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp"))
sys.path.insert(0, str(ROOT / ".optim"))

import drl.factor_miner as fm_mod                                    # noqa: E402
from ab_tf_cost import cfg_template                                  # noqa: E402
from de4h_data import load_frames                            # noqa: E402
from drl.factor_env import split_bounds                              # noqa: E402
from factors.engine import compute_factor_matrix                     # noqa: E402
OUT = ROOT / ".optim" / "de4h_results.json"
TXT = ROOT / ".optim" / "de4h_summary.txt"
LEDGER_DIR = ROOT / ".optim" / "_de4h_ledger"
SEEDS = (42, 7, 11, 3, 99, 1, 2, 5, 13)
# 公共窗候选阶梯（从大到小找"对两臂都零重叠"的最大窗）
LADDER = (163, 332, 400, 500, 700, 1000, 1500, 2000)


def code_fingerprint() -> dict:
    """实验期间并发会话仍在改 drl/：记录所加载生产模块的 sha1，保证各阶段可比。"""
    import hashlib
    out = {}
    for rel in ("drl/factor_miner.py", "drl/factor_env.py", "drl/trials_ledger.py",
                "factors/analysis.py", "drl/agent.py"):
        p = ROOT / rel
        out[rel] = (hashlib.sha1(p.read_bytes()).hexdigest()[:16] if p.is_file()
                    else "missing")
    return out


def ensure_combo_weights_ok() -> dict:
    """实验侧**局部**补丁：绕开并行线在 `_combo_weights` 引入的 P0（不得改 drl/）。

    现象（并发线的在飞改动，已由其修复）：`_combo_weights` 把 `i` 同时当"因子名"
    （`env.cols.index(i)`）与"下标"（`env.cols[i]`），而 `factor_env.py:686` 明确把
    `info["selected"]` 定义为**名字列表** ⇒ `TypeError: list indices must be integers…`。

    本函数只在**实测确实抛 TypeError** 时安装修正版（语义 = 原本意图：权重键必须是
    **因子名**，值取决策时点已实现滚动 IC，|IC|≤1e-6 给 0.01），并返回自证 dict：
      * `keys_are_names`：安装后的权重键 == 因子名；
      * `equiv_ok`：用该权重重建的组合因子与 `env._combo_at_decision()` **逐位相同**。
    上游修好后补丁自动不生效（本函数只在真抛异常时安装）。
    """
    info = {"patched": False, "reason": "", "keys_are_names": None, "equiv_ok": None}

    def _fixed(env, selected):
        w: dict = {}
        for i in (selected or []):
            idx = int(i) if isinstance(i, (int, np.integer)) else env.cols.index(i)
            ic = env._ics.iloc[env._t, idx]
            ic = 0.0 if ic != ic else ic
            w[str(env.cols[idx])] = float(ic if abs(ic) > 1e-6 else 0.01)
        return w

    try:
        from drl.factor_env import FactorMiningEnv  # noqa: E402
        from factors.engine import compute_factor_matrix  # noqa: E402
        from tests.test_drl_optimizations import _directional_fixture
        df, _mat, _ics = _directional_fixture(n=600)          # n 必须够长（env 有下界守卫）
        mat = compute_factor_matrix(df)[["mom_5", "mom_10", "vol_10"]]
        env = FactorMiningEnv(mat, df["close"], h=1, ic_window=30, max_steps=1, seed=1,
                              use_action_mask=True, fitness_mode="net", cost_per_turn=0.0)
        env.reset()
        env.step(0)
        names = [env.cols[i] for i in env._selected]
        try:
            w0 = fm_mod._combo_weights(env, names)
            info["reason"] = "原函数正常（上游已修）"
            assert set(w0) == set(names), "键必须是因子名"
        except TypeError as e:                                 # ← 已知 P0
            info["patched"] = True
            info["reason"] = f"原函数抛 TypeError（{e}）⇒ 已安装实验侧修正版"
            fm_mod._combo_weights = _fixed
        from factors.mining import composite_factor  # noqa: E402
        w = fm_mod._combo_weights(env, names)
        info["keys_are_names"] = bool(set(w) == set(names))
        a = composite_factor(env.mat, w, method="ic", z_mode="expanding", z_map=env._z_exp)
        b = env._combo_at_decision()
        info["equiv_ok"] = bool(np.array_equal(a.to_numpy(dtype=float),
                                              b.to_numpy(dtype=float), equal_nan=True))
    except Exception as e:  # noqa: BLE001
        info["reason"] = f"探针失败：{type(e).__name__}: {e}"
    return info


def ov(a: tuple, b: tuple) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def windows_for(frame: pd.DataFrame, arms=(False, True)) -> dict:
    """返回 {label: (lo,hi)}：last163/…/prod_oos_common，全部通过零重叠断言。"""
    n = len(frame)
    segs = {arm: split_bounds(n, 0.6, 0.2, arm)["segments"] for arm in arms}
    out = {}
    detail = {}
    for size in LADDER:
        w = (n - size, n)
        bad = {}
        for arm, sg in segs.items():
            for key in ("train", "select", "report", "train_eval"):
                o = ov(w, sg[key])
                if o:
                    bad[f"nested={int(arm)}:{key}"] = o
        detail[f"last{size}"] = {"window": list(w), "violations": bad}
        if not bad:
            out[f"last{size}"] = w
    if "last163" not in out:
        raise AssertionError(f"last163 未通过零重叠断言：{detail['last163']}")
    # 最大公共窗（= 阶梯里通过的最大 size）
    biggest = max((int(k[4:]) for k in out), default=163)
    return {**out, "common_max": out[f"last{biggest}"]}, detail


def run_one(frame, mat, n, seed: int, cost: float, nested: bool, frame_name: str,
            wins: dict, tag: str) -> dict:
    cfg = cfg_template()
    ledger = LEDGER_DIR / f"{tag}_{frame_name}_n{int(nested)}_c{cost}_s{seed}.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    cfg.update({"seed": int(seed), "cost_per_turn": float(cost),
                "nested_select": bool(nested), "robust_select": False,
                "trials_ledger_path": str(ledger)})
    t0 = time.time()
    res = fm_mod.train_factor_miner(frame, mat=mat, cfg=cfg)
    m = res["meta"]
    ns, rep, dist = m["nested_select"], res["report"] or {}, m.get("distribution") or {}
    n_val = m["train_bars"] + m["val_bars"]
    combo, close = res["composite"], frame["close"]

    def ret_of(w):
        d = fm_mod._oos_net_return(combo.iloc[w[0]:w[1]], close.iloc[w[0]:w[1]], 1, cost)
        return (None if d["value"] == fm_mod.FACTOR_OOSRET_NA else float(d["value"]))

    rets = {k: ret_of(w) for k, w in wins.items() if k != "prod_oos"}
    rets["prod_oos"] = float(res["oos_ret"])          # = C 段（该臂自己的 OOS）
    rd = (dist.get("round") or {})
    return {
        "frame": frame_name, "nested": bool(nested), "seed": int(seed),
        "cost": float(cost), "bars": int(n),
        "segments": {k: {"lo": int(v["lo"]), "hi": int(v["hi"]), "bars": int(v["bars"])}
                     for k, v in ns["segments"].items()},
        "n_train": m["train_bars"], "n_sel_end": ns["segments"]["select"]["hi"],
        "n_val": n_val, "select_bars": m["select_bars"], "report_bars": m["report_bars"],
        "oos_bars": m["oos_bars"],
        # 三个口径**分开记**：曲线（选择段）/ B2（选择外）/ C（OOS）
        "curve_fitness": res["history"][-1]["best_fitness"],
        "B2": res["fitness_oos_select_free"],
        "B2_reason": (None if res["fitness_oos_select_free"] is not None
                      else ns["reason"] or "legacy（B2 段为空）"),
        "oos_ret": float(res["oos_ret"]),
        "rets": rets,
        # 门（现在 valid = 信号达标 且 方向正确）
        "gate": {"valid": rep.get("valid"), "valid_signal_only": rep.get("valid_signal_only"),
                 "direction_ok": rep.get("direction_ok"), "rank_ic": rep.get("rank_ic"),
                 "icir": rep.get("icir"), "turnover": rep.get("turnover"),
                 "samples": rep.get("samples"), "reason": rep.get("reason"),
                 "reason_signal": rep.get("reason_signal")},
        "decay": res["decay"], "position_ratio": res["position_ratio"],
        # 轮内分布（台账，轮内候选：min/中位/max/σ/胜出边际）
        "disc": {k: rd.get(k) for k in ("n", "min", "median", "max", "range", "std",
                                        "winner", "winner_margin", "winner_z",
                                        "deployed", "deployed_margin")},
        # nested 明细（乐观偏差等）
        "nested_meta": {k: ns.get(k) for k in
                        ("winner_episode", "winner_select_fitness", "winner_report_fitness",
                         "winner_select_optimism", "legacy_val_winner_episode",
                         "legacy_val_winner_report_fitness", "legacy_val_winner_select_optimism",
                         "nested_vs_legacy_val_same_episode", "optimism_median",
                         "max_select_minus_max_report", "reward_segment", "fitness_basis")},
        "selected": list(res["selected_factors"]),
        "elapsed": round(time.time() - t0, 2),
    }


def sign_test_p(better: int, worse: int) -> float:
    n = better + worse
    return 1.0 if n == 0 else float(sum(math.comb(n, k) for k in range(better, n + 1)) / 2 ** n)


def med(v):
    v = [x for x in v if isinstance(x, (int, float)) and math.isfinite(x)]
    return None if not v else round(st.median(v), 4)


def dist_of(v):
    v = sorted(x for x in v if isinstance(x, (int, float)) and math.isfinite(x))
    return (None if not v else {"n": len(v), "min": round(v[0], 4),
                                "median": round(st.median(v), 4), "max": round(v[-1], 4)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="ctl,long")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--costs", default="0.002,0.0004")
    ap.add_argument("--arms", default="nested,legacy")
    ap.add_argument("--source", default="native", choices=("native", "resampled"))
    ap.add_argument("--tag", default="stage")
    ap.add_argument("--time-only", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    costs = [float(c) for c in args.costs.split(",") if c.strip()]
    arms = [a.strip() == "nested" for a in args.arms.split(",") if a.strip()]
    frames_wanted = [f.strip() for f in args.frames.split(",") if f.strip()]

    all_frames, proof = load_frames(args.source)
    patch_info = ensure_combo_weights_ok()
    proof["experiment_side_patch"] = patch_info
    proof["code_fingerprint"] = code_fingerprint()
    print(f"[patch] {patch_info}", flush=True)
    print(f"[code] {proof['code_fingerprint']}", flush=True)
    blob = {"tag": args.tag, "source": args.source, "seeds": seeds, "costs": costs,
            "arms": arms, "frames": {}, "windows": {}, "runs": [], "proof": proof}
    if OUT.exists():
        old = json.loads(OUT.read_text(encoding="utf-8"))
        if old.get("source") == args.source:
            blob["runs"] = old.get("runs", [])
            blob["windows"] = old.get("windows", {})
            blob["frames"] = old.get("frames", {})
    done = {(r["frame"], r["nested"], r["cost"], r["seed"]) for r in blob["runs"]}

    t_all = time.time()
    for name in frames_wanted:
        if name not in all_frames:
            print(f"[skip] 未知窗 {name}")
            continue
        frame = all_frames[name]
        if len(frame) < 400:
            print(f"[skip] {name}: 只有 {len(frame)} 根")
            continue
        wins, detail = windows_for(frame)
        blob["windows"][name] = {"windows": {k: list(v) for k, v in wins.items()},
                                 "detail": detail}
        blob["frames"][name] = proof["frames_native_4h" if args.source == "native"
                                     else "frames_resampled_15m"][name]
        print(f"[frame] {name}: {len(frame)} 根 {frame.index[0]} → {frame.index[-1]}；"
              f"公共窗={ {k: v for k, v in wins.items()} }", flush=True)
        t0 = time.time()
        mat = compute_factor_matrix(frame)
        print(f"[frame] {name}: 因子矩阵 {mat.shape} 用时 {time.time() - t0:.1f}s", flush=True)
        if args.time_only:
            r = run_one(frame, mat, len(frame), seeds[0], costs[0], True, name, wins,
                        args.tag)
            print(f"[time] {name} 单跑 {r['elapsed']}s → oos_ret={r['oos_ret']:+.4f} "
                  f"B2={r['B2']} curve={r['curve_fitness']}", flush=True)
            continue
        for nested in arms:
            for cost in costs:
                for seed in seeds:
                    key = (name, nested, cost, seed)
                    if key in done:
                        continue
                    r = run_one(frame, mat, len(frame), seed, cost, nested, name, wins,
                                args.tag)
                    blob["runs"].append(r)
                    print(f"  {name:5s} nested={int(nested)} c={cost:<7} s={seed:<3d} "
                          f"curve={r['curve_fitness']:+.4f} B2={r['B2']} "
                          f"C={r['oos_ret']:+.4f} last163={r['rets'].get('last163')} "
                          f"gate={r['gate']['valid']} ({r['elapsed']}s)", flush=True)
                    OUT.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    blob["elapsed_all"] = round(time.time() - t_all, 1)
    OUT.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    if not args.time_only:
        write_summary(blob)


# ============================== 汇总 ==============================
def _cell(blob, frame, nested, cost):
    return [r for r in blob["runs"] if r["frame"] == frame and r["nested"] is nested
            and r["cost"] == cost]


def write_summary(blob) -> None:
    L = []
    L.append(f"# 4h + nested 决定性实验（选择外口径）｜source={blob['source']}｜"
             f"tag={blob['tag']}｜seeds={blob['seeds']}｜costs={blob['costs']}")
    L.append("")
    L.append("## 0) 数据与协议自证")
    L.append("")
    sc = blob["proof"].get("resample_selfcheck", {})
    nc = blob["proof"].get("native_crosscheck", {})
    bb = sc.get("bucket_bar_counts", {})
    L.append(f"- 15m 源：{blob['proof']['sources']['resampled_15m'].get('src_15m_bars')} 根；"
             f"4h 桶 {bb.get('n_buckets')}（满 16 根 {bb.get('full_16')}，不满 {bb.get('partial')}，"
             f"缺口合计 {bb.get('missing_bars_total')} 根）⇒ **行数精确倍数/等距在 15m 源上不成立**"
             f"（源缺口，非管线问题）")
    L.append(f"- 抽样桶 OHLCV 逐位：{sc.get('sampled_buckets_ohlcv_exact')}")
    L.append(f"- 原生 4h 交叉验证：共同 {nc.get('common_bars')} 桶，"
             f"OHLC 不一致 {nc.get('ohlc_mismatch_buckets')} 桶"
             f"（匹配率 {nc.get('ohlc_match_ratio')}；不一致={nc.get('mismatch_ts')}）")
    for name, f in blob["frames"].items():
        L.append(f"- 冻结窗 {name}: {f['bars']} 根 {f['start']} → {f['end']}"
                 f"（{f['span_days']} 天；native 缺口 {f.get('gaps')} 处；"
                 f"close 指纹 {f['close_sha1']}）")
        w = blob["windows"].get(name, {}).get("windows", {})
        L.append(f"    - 通过零重叠断言的公共评估窗："
                 f"{ {k: v for k, v in w.items()} }")
    L.append("")
    L.append("## A) 主表：曲线口径 vs B2（选择外） vs C（OOS，最终仲裁）")
    L.append("")
    L.append("| 窗 | 臂 | cost | 曲线 fitness 中位 | **B2 中位（为正）** | B2 min/中位/max | "
             "**C oos_ret 中位（为正）** | C min/中位/max | last163 中位（为正） | 门 valid | "
             "rank_ic 中位 | icir 中位 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for frame in blob["frames"]:
        for nested in (True, False):
            for cost in blob["costs"]:
                rows = _cell(blob, frame, nested, cost)
                if not rows:
                    continue
                b2 = [r["B2"] for r in rows]
                C = [r["oos_ret"] for r in rows]
                l163 = [r["rets"].get("last163") for r in rows]
                b2d, cd = dist_of(b2), dist_of(C)
                L.append(
                    f"| {frame} | {'nested' if nested else 'legacy'} | {cost} | "
                    f"{med([r['curve_fitness'] for r in rows])} | "
                    f"**{med(b2)} ({sum(1 for x in b2 if x is not None and x > 0)}/"
                    f"{sum(1 for x in b2 if x is not None)})** | "
                    f"{b2d['min'] if b2d else None}/{b2d['median'] if b2d else None}/"
                    f"{b2d['max'] if b2d else None} | "
                    f"**{med(C)} ({sum(1 for x in C if x and x > 0)}/{len(C)})** | "
                    f"{cd['min'] if cd else None}/{cd['median'] if cd else None}/"
                    f"{cd['max'] if cd else None} | "
                    f"{med(l163)} ({sum(1 for x in l163 if x and x > 0)}/{len(l163)}) | "
                    f"{sum(1 for r in rows if r['gate']['valid'])}/{len(rows)} | "
                    f"{med([r['gate']['rank_ic'] for r in rows])} | "
                    f"{med([r['gate']['icir'] for r in rows])} |")
    L.append("")
    L.append("## B) 配对（同窗同 seed 同 cost，只切 nested 开关）")
    L.append("")
    for frame in blob["frames"]:
        for cost in blob["costs"]:
            a = _cell(blob, frame, True, cost)
            b = _cell(blob, frame, False, cost)
            if not a or not b or len(a) != len(b):
                continue
            for key, label in (("oos_ret", "C(OOS)"), ("last163", "last163")):
                d = [(x["rets"].get(key, x.get(key)) - y["rets"].get(key, y.get(key)))
                     for x, y in zip(a, b)
                     if (x.get(key) if key == "oos_ret" else x["rets"].get(key)) is not None
                     and (y.get(key) if key == "oos_ret" else y["rets"].get(key)) is not None]
                better = sum(1 for x in d if x > 1e-12)
                worse = sum(1 for x in d if x < -1e-12)
                L.append(f"- {frame} c={cost} {label}: nested − legacy 中位 {med(d):+.4f}"
                         f"｜更好 {better} / 更差 {worse} / 平 {len(d) - better - worse}"
                         f"｜单侧符号检验 p={sign_test_p(better, worse):.4f}"
                         f"｜原始 {[round(x, 4) for x in d]}")
    L.append("")
    L.append("## C) 跨窗符号一致性 / 翻转率")
    L.append("")
    for nested in (True, False):
        for cost in blob["costs"]:
            flips = pairs = 0
            for seed in blob["seeds"]:
                cs = [r for r in _cell(blob, "ctl", nested, cost) if r["seed"] == seed]
                ls = [r for r in _cell(blob, "long", nested, cost) if r["seed"] == seed]
                if not cs or not ls:
                    continue
                pairs += 1
                if (cs[0]["oos_ret"] > 0) != (ls[0]["oos_ret"] > 0):
                    flips += 1
            if pairs:
                L.append(f"- nested={int(nested)} c={cost}: C 段符号翻转 {flips}/{pairs}"
                         f"（{flips / pairs:.2f}）")
    eraf = [f for f in ("era1", "era2", "era3", "era4") if f in blob["frames"]]
    if eraf:
        L.append("")
        L.append(f"## D) regime 稳定性（era 窗，cost={blob['costs'][0]}）：逐窗 B2/C 符号")
        L.append("")
        L.append("| 臂 | " + " | ".join(eraf) + " | 全正窗数 |")
        L.append("|---|" + "---|" * (len(eraf) + 1))
        for nested in (True, False):
            cells = []
            for f in eraf:
                rows = _cell(blob, f, nested, blob["costs"][0])
                if not rows:
                    cells.append("n/a")
                    continue
                b2 = med([r["B2"] for r in rows])
                C = med([r["oos_ret"] for r in rows])
                cells.append(f"B2={b2} C={C}")
            L.append(f"| {'nested' if nested else 'legacy'} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## E) 轮内分布（台账 meta[distribution.round]：min/中位/max/σ/胜出边际）")
    L.append("")
    for frame in blob["frames"]:
        for nested in (True, False):
            rows = _cell(blob, frame, nested, blob["costs"][0])
            if not rows:
                continue
            L.append(f"- {frame} {'nested' if nested else 'legacy'}: "
                     f"min={med([r['disc'].get('min') for r in rows])} "
                     f"中位={med([r['disc'].get('median') for r in rows])} "
                     f"max={med([r['disc'].get('max') for r in rows])} "
                     f"σ={med([r['disc'].get('std') for r in rows])} "
                     f"胜出边际={med([r['disc'].get('winner_margin') for r in rows])} "
                     f"n={med([r['disc'].get('n') for r in rows])}")
    L.append("")
    L.append("## F) 三口径对照（同一批运行：曲线=选择段 / B2=选择外 / C=OOS）")
    L.append("")
    for frame in blob["frames"]:
        for cost in blob["costs"]:
            rows = _cell(blob, frame, True, cost)
            if not rows:
                continue
            L.append(f"- {frame} c={cost} nested: 曲线中位 {med([r['curve_fitness'] for r in rows])}"
                     f"｜B2 中位 {med([r['B2'] for r in rows])}"
                     f"｜C 中位 {med([r['oos_ret'] for r in rows])}"
                     f"｜乐观偏差（赢家 B1−B2）中位 "
                     f"{med([r['nested_meta'].get('winner_select_optimism') for r in rows])}")
    L.append("")
    L.append(f"总耗时 {blob.get('elapsed_all')}s；原始数据 → {OUT}；脚本 → .optim/de4h_decide.py")
    TXT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
