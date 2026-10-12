"""续航链（生产同构）：4h + nested vs legacy，8 轮续训、每轮换随机种子、base_agent 链。

对每个 (数据窗, cost, 臂) 跑 3 条链 × 8 轮：
  * 每轮 `seed = base*1000 + r`（生产 cfg 是 seed=None：每轮不同随机序；同一条链内两臂
    用**同一串**种子 ⇒ 逐轮可比；若各轮共用固定 seed，"保留锚点"会让下一轮逐位复现同一批
    候选 = 伪冻结，上一轮已踩过）；
  * 记录每轮：曲线 fitness（选择段口径）/ B2（选择外）/ 门判定，以及决策与选中因子；
  * 末轮：按**零重叠公共窗**（de4h_decide.windows_for）算收益 + 该臂自己的 OOS(C) oos_ret。

用法：python .optim/de4h_chain.py [--rounds 8] [--seeds 42,7,11] [--frames long,full]
                                 [--costs 0.002,0.0004] [--arms nested,legacy]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp"))
sys.path.insert(0, str(ROOT / ".optim"))

import drl.factor_miner as fm_mod                                    # noqa: E402
from ab_tf_cost import cfg_template                                  # noqa: E402
from de4h_data import load_frames                                    # noqa: E402
from de4h_decide import code_fingerprint, ensure_combo_weights_ok, windows_for  # noqa: E402
from factors.engine import compute_factor_matrix                     # noqa: E402

OUT = ROOT / ".optim" / "de4h_chain_results.json"
TXT = ROOT / ".optim" / "de4h_chain_summary.txt"
LEDGER_DIR = ROOT / ".optim" / "_de4h_ledger"


def sign_test_p(better: int, worse: int) -> float:
    n = better + worse
    return 1.0 if n == 0 else float(sum(math.comb(n, k) for k in range(better, n + 1)) / 2 ** n)


def med(v):
    v = [x for x in v if isinstance(x, (int, float)) and math.isfinite(x)]
    return None if not v else round(st.median(v), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--seeds", default="42,7,11")
    ap.add_argument("--frames", default="long,full")
    ap.add_argument("--costs", default="0.002")
    ap.add_argument("--arms", default="nested,legacy")
    ap.add_argument("--source", default="native")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    costs = [float(c) for c in args.costs.split(",") if c.strip()]
    arms = [a.strip() == "nested" for a in args.arms.split(",") if a.strip()]
    frames_wanted = [f.strip() for f in args.frames.split(",") if f.strip()]

    patch = ensure_combo_weights_ok()
    blob: dict = {"rounds": args.rounds, "seeds": seeds, "costs": costs,
                  "source": args.source, "chains": [],
                  "experiment_side_patch": patch, "code_fingerprint": code_fingerprint()}
    all_frames, _proof = load_frames(args.source)
    t_all = time.time()
    for name in frames_wanted:
        frame = all_frames[name]
        wins, _detail = windows_for(frame)
        mat = compute_factor_matrix(frame)
        print(f"[chain] {name}: {len(frame)} 根；公共窗 {wins}", flush=True)
        for cost in costs:
            for nested in arms:
                for seed in seeds:
                    base, prev_sel, rounds = None, None, []
                    final = None
                    for r in range(1, args.rounds + 1):
                        cfg = cfg_template()
                        cfg.update({"seed": int(seed) * 1000 + r, "cost_per_turn": cost,
                                    "nested_select": nested, "robust_select": False,
                                    "base_agent": base,
                                    "trials_ledger_path": str(
                                        LEDGER_DIR / f"chain_{name}_n{int(nested)}"
                                                     f"_c{cost}_s{seed}_r{r}.jsonl")})
                        res = fm_mod.train_factor_miner(frame, mat=mat, cfg=cfg)
                        ns = res["meta"]["nested_select"]
                        sel = list(res["selected_factors"])
                        rounds.append({
                            "round": r, "selected": sel,
                            "changed": (prev_sel is not None and sel != prev_sel),
                            "curve_fitness": res["history"][-1]["best_fitness"],
                            "B2": res["fitness_oos_select_free"],
                            "oos_ret": float(res["oos_ret"]),
                            "gate_valid": (res["report"] or {}).get("valid"),
                            "rank_ic": (res["report"] or {}).get("rank_ic"),
                            "optimism": ns.get("winner_select_optimism"),
                        })
                        prev_sel = sel
                        base = res["agent"]
                        if r == args.rounds:
                            combo, close = res["composite"], frame["close"]
                            rets = {}
                            for k, w in wins.items():
                                d = fm_mod._oos_net_return(combo.iloc[w[0]:w[1]],
                                                           close.iloc[w[0]:w[1]], 1, cost)
                                rets[k] = (None if d["value"] == fm_mod.FACTOR_OOSRET_NA
                                           else float(d["value"]))
                            final = {"rets": rets, "oos_ret": float(res["oos_ret"]),
                                     "B2": res["fitness_oos_select_free"],
                                     "curve_fitness": res["history"][-1]["best_fitness"],
                                     "gate_valid": (res["report"] or {}).get("valid"),
                                     "selected": sel}
                    blob["chains"].append({"frame": name, "cost": cost, "nested": nested,
                                           "seed": seed, "rounds": rounds, "final": final})
                    print(f"  {name} c={cost} nested={int(nested)} s={seed}: "
                          f"变更 {sum(1 for x in rounds if x['changed'])}/{len(rounds) - 1} "
                          f"末轮 C={final['oos_ret']:+.4f} B2={final['B2']} "
                          f"last163={final['rets'].get('last163')}", flush=True)
                    OUT.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")

    # ---------------- 汇总 ----------------
    L = [f"# 4h+nested 续航链（{args.rounds} 轮续训，生产同构；source={args.source}；"
         f"seeds={seeds}；costs={costs}）", ""]
    L.append(f"- 实验侧补丁：{blob['experiment_side_patch']}")
    L.append(f"- 代码指纹：{blob['code_fingerprint']}")
    L.append("")
    for name in frames_wanted:
        for cost in costs:
            L.append(f"## {name}（cost={cost}）")
            L.append("")
            L.append("| 臂 | 链数 | 配方变更 | 末轮 C(OOS) 中位 | 末轮 B2 中位 | "
                     "末轮 last163 中位 | 逐轮 B2 中位（首→末） |")
            L.append("|---|---|---|---|---|---|---|")
            for nested in arms:
                ch = [c for c in blob["chains"] if c["frame"] == name
                      and c["cost"] == cost and c["nested"] is nested]
                if not ch:
                    continue
                chg = sum(sum(1 for x in c["rounds"] if x["changed"]) for c in ch)
                tot = sum(len(c["rounds"]) - 1 for c in ch)
                b2r = [x["B2"] for c in ch for x in c["rounds"] if x["B2"] is not None]
                first = [c["rounds"][0]["B2"] for c in ch if c["rounds"][0]["B2"] is not None]
                last = [c["rounds"][-1]["B2"] for c in ch if c["rounds"][-1]["B2"] is not None]
                L.append(f"| {'nested' if nested else 'legacy'} | {len(ch)} | {chg}/{tot} | "
                         f"{med([c['final']['oos_ret'] for c in ch])} | "
                         f"{med([c['final']['B2'] for c in ch])} | "
                         f"{med([c['final']['rets'].get('last163') for c in ch])} | "
                         f"{med(first)} → {med(last)}（全轮中位 {med(b2r)}） |")
            L.append("")
            if len(arms) == 2:
                a = {c["seed"]: c for c in blob["chains"]
                     if c["frame"] == name and c["cost"] == cost and c["nested"]}
                b = {c["seed"]: c for c in blob["chains"]
                     if c["frame"] == name and c["cost"] == cost and not c["nested"]}
                for key, get in (("C(OOS)", lambda c: c["final"]["oos_ret"]),
                                 ("last163", lambda c: c["final"]["rets"].get("last163"))):
                    d = [get(a[s]) - get(b[s]) for s in sorted(set(a) & set(b))
                         if get(a[s]) is not None and get(b[s]) is not None]
                    if d:
                        better = sum(1 for x in d if x > 1e-12)
                        worse = sum(1 for x in d if x < -1e-12)
                        L.append(f"- 配对（nested − legacy，{key}）：中位 {med(d):+.4f}"
                                 f"｜更好 {better} / 更差 {worse} / 平 "
                                 f"{len(d) - better - worse}｜p={sign_test_p(better, worse):.4f}"
                                 f"｜原始 {[round(x, 4) for x in d]}")
            L.append("")
    L.append(f"总耗时 {round(time.time() - t_all, 1)}s；原始数据 → {OUT}")
    TXT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
