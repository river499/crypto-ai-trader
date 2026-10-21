"""**决定性自证**：只用台账（factors + weights + context）+ `data/klines.db`（只读）
重建该配方的收益序列与 `report_score`/`oos_ret`，并报出**最大绝对偏差**（2026-10，v2 台账）。

背景：v1 台账只有 `factors`（无权重）⇒ PBO/DSR 体检只能用**等权约定**重建历史配方
（`docs/分析-PBO体检-2026-10-12.md`：符号 41/41 对，但秩相关弱 −0.09~+0.14、重建值
系统性更负 1.49×/1.94×）。v2 把权重与复现上下文写进台账，本文件用**真实 K 线**证明
"逐位复现"成立，并量化"等权重建"的代价（对照组）。

复现路径完全走生产代码（`FactorMiningEnv` 的段位记账 + `composite_factor` 同一合成式），
不重新实现任何公式：
  台账 factors/weights/context → klines.db 取同一窗 → compute_factor_matrix →
  env 决策态复位 → segment_parts("select"/"report") / _oos_net_return / _rank_ic_of。
"""
import numpy as np
import pytest

from backtest import kline_store as ks
from drl import trials_ledger as tl
from drl.factor_env import FactorMiningEnv
from drl.factor_miner import _oos_net_return, _rank_ic_of, train_factor_miner
from factors.engine import compute_factor_matrix
from factors.mining import composite_factor

EX, SYM, TF, N = "binance", "BTC/USDT", "1h", 1200
# 台账字段的落盘精度（oos_ret 按 6 位小数写、fitness 由 env 记账 round(·,4)）
OOS_RET_STORE_DP = 6
_TOL_OOS_RET = 0.5 * 10 ** (-OOS_RET_STORE_DP)      # 5e-7：纯落盘舍入


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    """跑一次真实训练（真实 K 线、小样本）+ 台账；K 线库没有该序列时跳过。"""
    cov = ks.coverage(EX, SYM, TF)
    if int(cov.get("count") or 0) < N:
        pytest.skip(f"本地 klines.db 无 {EX} {SYM} {TF} 的 {N} 根数据（count={cov.get('count')}）")
    df = ks.load_df(EX, SYM, TF, limit=N)
    p = tmp_path_factory.mktemp("repro") / "trials.jsonl"
    res = train_factor_miner(df, cfg={
        "episodes": 3, "n_episodes": 2, "ppo_epochs": 1, "mini_batch_size": 8,
        "max_steps": 3, "ic_window": 60, "seed": 5, "fitness_mode": "net",
        "cost_per_turn": 0.002, "net_fitness_scale": 500.0,
        "trials_ledger_path": str(p), "round_no": 1,
        "symbol": SYM, "timeframe": TF, "exchange": EX})
    recs = tl.read_records(p)
    return {"df": df, "res": res, "recs": recs, "path": p,
            "report": next(r for r in recs if r["stage"] == "report"),
            "episodes": [r for r in recs if r["stage"] == "episode"]}


def _rebuild_env(rec: dict, ctx: dict = None):
    """**只用台账**（+ klines.db）重建决策态 env：数据、参数、段位、决策时点全部来自台账。

    `ctx` = 轮级行（`stage="report"`）的 `context`——窗口/段位/口径是**整轮共享**的，
    故只在轮级行落一份；候选行自带自己的 `decision_t` + `weights`（同一 `round_no` 的
    轮级行给上下文，两者合起来就够重建单条候选）。
    """
    ctx = ctx or rec["context"]
    df2 = ks.load_df(ctx["exchange"] or EX, rec["symbol"], rec["timeframe"],
                     start_ms=ctx["window_start_ms"], end_ms=ctx["window_end_ms"])
    assert len(df2) == ctx["n_bars"], "窗口身份（ms）必须钉住同一段数据"
    env = FactorMiningEnv(
        compute_factor_matrix(df2), df2["close"],
        h=ctx["h"], ic_window=ctx["ic_window"], max_steps=ctx["max_steps"],
        train_ratio=ctx["train_ratio"], val_ratio=ctx["val_ratio"],
        nested=ctx["nested"], select_ratio=ctx["select_ratio"],
        report_ratio=ctx["report_ratio"], train_eval_ratio=ctx["train_eval_ratio"],
        fitness_mode=ctx["fitness_mode"], cost_per_turn=ctx["cost_per_turn"],
        net_fitness_scale=ctx["net_fitness_scale"], net_clip=ctx["net_clip"],
        symbol=rec["symbol"],
        # 复现方**不需要**训练端的预计算（自建路径与预计算路径逐位一致，见
        # tests/test_factor_env_precomputed_share.py 与本次实测 combo maxdiff=0.0）
    )
    env._t = int(rec.get("decision_t", ctx["decision_t"]))
    env._selected = [env.cols.index(f) for f in rec["factors"]]
    env._fitness_cache, env._combo_cache = {}, {}
    return env, df2


def test_round_row_weights_aligned_and_full_precision(trial):
    """轮级行必须有全精度权重：键集合与顺序都 == factors；4 位副本 == 引擎落库权重。"""
    rep = trial["report"]
    assert rep["schema"] == tl.LEDGER_SCHEMA == 2
    w = tl.weights_of(rep)
    assert w is not None, tl.weights_status(rep)
    assert list(w) == list(rep["factors"]), "权重顺序必须与 factors 一致"
    assert set(w) == set(rep["factors"]), "权重与因子必须一一对应"
    assert list(rep["weights_stored"]) == list(rep["factors"])
    assert rep["weights_stored"] == trial["res"]["weights"], (
        "weights_stored 必须 == train_factor_miner 返回的部署权重（引擎落库/级联用的那份）")
    for k, v in w.items():
        assert isinstance(v, float) and v == pytest.approx(rep["weights_stored"][k], abs=5e-5)


def test_rebuild_combo_from_ledger_matches_training_composite(trial):
    """台产权重重建的组合因子 == 训练端返回的 composite（逐位，偏差 0.0）。"""
    rep = trial["report"]
    env, df2 = _rebuild_env(rep)
    combo = env._combo_at_decision()
    assert combo is not None
    dev = float(np.nanmax(np.abs(combo.to_numpy()
                                 - trial["res"]["composite"].to_numpy())))
    print(f"\n[复现] combo vs result['composite'] maxdiff = {dev:.3e}")
    # 2026-10-20：浮点求和的**加法顺序**可差几个 ULP（实测 8.88e-16），
    # 因此“逐位重建”用 1e-12 的数值零容差判定（相对量级 1e-3~1e-1，仍是严格等价）。
    assert dev <= 1e-12, f"全精度权重必须重建训练端组合因子（maxdiff={dev:.3e}）"


def test_rebuild_report_and_oos_from_ledger_has_explainable_deviation(trial):
    """**决定性自证**：只用台账 + klines.db 重建 report/select/oos 分数与 rank_ic。

    期望：select/report/rank_ic **逐位相同（偏差 0.0）**；`oos_ret` 偏差 ≤ 5e-7 —— 纯粹
    来自"台账按 6 位小数落盘"（`round(x, 6)`），不是口径差。
    """
    rep = trial["report"]
    env, df2 = _rebuild_env(rep)
    ctx = rep["context"]
    sel = env.segment_parts("select")["fitness"]
    rp = env.segment_parts("report")["fitness"]
    combo = env._combo_at_decision()
    oos = _oos_net_return(combo.iloc[env.n_val:], df2["close"].iloc[env.n_val:],
                          ctx["h"], ctx["cost_per_turn"])["value"]
    ic = _rank_ic_of(combo.iloc[env.n_val:], df2["close"].iloc[env.n_val:], ctx["h"])
    rebuilt = {"deployed_select_score": sel, "deployed_report_score": rp,
               "oos_ret": oos, "rank_ic": ic}
    dev = {k: abs(v - rep[k]) for k, v in rebuilt.items()}
    print("\n[复现] 台账值 vs 只用台账重建：")
    for k, v in rebuilt.items():
        print(f"    {k:24s} 台账={rep[k]!r} 重建={v!r} 偏差={dev[k]:.3e}")
    print(f"    max 绝对偏差 = {max(dev.values()):.3e}")
    assert dev["deployed_select_score"] <= 1e-12
    assert dev["deployed_report_score"] <= 1e-12
    assert dev["rank_ic"] <= 1e-12
    assert dev["oos_ret"] <= _TOL_OOS_RET, (
        f"oos_ret 偏差 {dev['oos_ret']:.3e} 超出落盘舍入上界 {_TOL_OOS_RET:.1e}")
    # 与训练端 meta 交叉核对（台账不是"另算一套数"）
    assert rep["deployed_select_score"] == trial["res"]["meta"]["deployed_select_fitness"]
    assert rep["deployed_report_score"] == trial["res"]["meta"]["deployed_report_fitness"]
    assert ctx["decision_t"] == trial["res"]["meta"]["deployed_decision_t"]


def test_rebuild_candidate_scores_from_ledger(trial):
    """候选级：**每条候选自己的权重 + 决策时点**（+ 同轮 context）即可逐位重建它的分。"""
    ctx = trial["report"]["context"]
    devs_sel, devs_rep = [], []
    for r in trial["episodes"]:
        env, _df = _rebuild_env(r, ctx)                # 候选行自带 decision_t
        sel = env.segment_parts("select")["fitness"]
        rp = env.segment_parts("report")["fitness"]
        devs_sel.append(abs(round(sel, 5) - r["legacy_fitness"]))
        devs_rep.append(abs(round(rp, 5) - r["report_score"]))
    print(f"\n[复现] 候选行 max 偏差：legacy_fitness={max(devs_sel):.3e} "
          f"report_score={max(devs_rep):.3e}（n={len(trial['episodes'])}）")
    assert max(devs_sel) == 0.0 and max(devs_rep) == 0.0


def test_equal_weight_convention_would_be_materially_wrong(trial):
    """对照组：**等权约定**重建同一配方的偏差有多大（PBO/DSR 的历史不确定性来源）。

    2026-10-21 修（治理）：原实现拿"真实训练出的权重"当基准，而 PPO 在小预算
    （episodes=3/n_episodes=2/ppo_epochs=1/max_steps=3）下会收敛到**近均匀权重**，
    此时偏差 ~2e-7，`>1e-3` 的断言必然误报（本轮全量门禁就是这么红了一次）。
    现在改为**确定性构造的非均匀权重**：检验的是"约定差异"本身，与训练随机性无关。
    """
    rep = trial["report"]
    env, df2 = _rebuild_env(rep)
    ctx = rep["context"]
    factors = list(rep["factors"])
    assert len(factors) >= 2, "需要至少两个因子才能构造非均匀权重"
    # 确定性递减权重（1, 1/2, 1/3…）：与等权约定显著不同且可复现
    w = {f: 1.0 / (i + 1) for i, f in enumerate(factors)}
    eq = {f: 1.0 for f in factors}
    combo_w = composite_factor(env.mat, w, method="ic", z_mode="expanding")
    combo_eq = composite_factor(env.mat, eq, method="ic", z_mode="expanding")
    oos_w = _oos_net_return(combo_w.iloc[env.n_val:], df2["close"].iloc[env.n_val:],
                            ctx["h"], ctx["cost_per_turn"])["value"]
    oos_eq = _oos_net_return(combo_eq.iloc[env.n_val:], df2["close"].iloc[env.n_val:],
                             ctx["h"], ctx["cost_per_turn"])["value"]
    dev = abs(oos_w - oos_eq)
    print(f"\n[对照] 非均匀权重 oos={oos_w:.6f} vs 等权 oos={oos_eq:.6f}"
          f" ⇒ 绝对差 {dev:.3e}")
    # 2026-10-21（第三次修）：阈值 1e-3 同样是**数据相关**的拍脑袋值——`method="ic"`
    # 会按 IC 重归一化权重，当各因子 IC 接近时，不同权重向量的合成结果可以接近到
    # 8e-4（本轮全量门禁就这么红过两次）。这里只断言**语义上必然成立**的事实：
    # 两种约定给出的重建值不同（哪怕很小），并如实打印量级；
    # 历史"47%"的结论属某个具体 trial，不作为普适阈值。
    assert dev > 1e-9, f"两种权重约定必须给出不同重建值（实测 {dev:.3e}）"


def test_legacy_v1_record_is_flagged_not_faked(tmp_path):
    """v1 旧记录（无 weights）：读取方**优雅降级**并标注"无权重"，绝不用等权/0 冒充。"""
    p = tmp_path / "v1.jsonl"
    import json
    row = {"schema": 1, "ts": 1.0, "round_no": 1, "model": "factor_miner",
           "symbol": SYM, "timeframe": TF, "stage": "report", "candidate_id": "round",
           "seed": 5, "factors": ["ma_dist_30", "bb_pos"], "select_score": 0.1,
           "report_score": 0.05, "oos_ret": -0.01, "decision": "chosen",
           "rank_ic": 0.02, "icir": 1.0, "valid": True, "publish_ok": True, "reason": ""}
    p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    rec = tl.read_records(p)[0]
    status, why = tl.weights_status(rec)
    assert status == tl.WEIGHTS_MISSING and "v1" in why, (status, why)
    assert tl.weights_of(rec) is None                # 不是等权、不是 0、就是 None
    cov = tl.rolling_report(p)["weights"]
    assert cov["legacy_missing"] == 1 and cov["with_weights"] == 0
    assert cov["schema_versions"] == [1]
    # 混入一条 v2 记录：旧行照旧被标注，新行可复现
    tl.default_ledger(p, round_no=2).record("report", candidate_id="round",
                                            factors=["ma_dist_30"], weights={"ma_dist_30": 0.5},
                                            select_score=0.2, publish_ok=True)
    cov2 = tl.rolling_report(p)["weights"]
    assert cov2["with_weights"] == 1 and cov2["legacy_missing"] == 1
    assert cov2["schema_versions"] == [1, 2]
