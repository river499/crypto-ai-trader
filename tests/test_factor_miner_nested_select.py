"""TDD：RL 因子挖掘的**段位分离（nested）**——train(A)/select(B1)/report(B2)/oos(C)。

背景（父任务裁定，2026-10-12）：上一轮"稳健评分 + 边际门"未确证能修好"配方跨窗翻转"；
病根是**结构与口径**——候选配方的分、挑赢家、以及落库/曲线用的分全都取自**同一段**
验证数据（旧 val），且这段数据同时又是 PPO 的奖励评估段。本轮做结构性的那一层：
把时间轴切成四段，"决定选哪个配方的那段"（B1）与"用来报告/比较配方好坏的那段"（B2）
不再是同一段；B1 不参与训练、B2 既不参与训练也不参与选择；OOS 仍只做安检报告。

本文件锁定五件事：
1. **段位覆盖性**：四段互不重叠、并集 = 全窗口；B1∩B2=∅ 且 B1∪B2 = [n_train, n_val)；
   legacy 开关下 n_sel == n_val（B2 为空）⇒ 旧行为逐位不变；
2. **无泄漏（关键）**：改写 B2 ⇒ **选择逐位不变**（赢家/配方/权重/选择段分/组合序列）；
   改写 C(OOS) ⇒ 选择与 B2 报告分都逐位不变；改写 B1 ⇒ **奖励评估段与状态逐位不变**
   （"B1 不参与训练"）。对照组：旧口径（legacy）下 B2 属于奖励/选择段 ⇒ 改写会变；
3. **合成可判定用例**：B2 单窗为王但真实（C 段）更差的候选 vs B1 中等/真实更好的候选 ⇒
   legacy 选前者、nested 选后者（走实盘评分链 + 端到端开关 A/B）；
4. **选择乐观偏差可量化**：meta["nested_select"] 给出 B1 分 − B2 分的分布、
   winner 的偏差、以及"旧 val 口径会挑谁、它在 B2 上得多少"；
5. **契约**：history/best_fitness 仍是"选择段"口径（锚点可比）、新增键只加不改、
   数据不足时整体回退 legacy 并在 meta 记原因；nested 与 robust_select **正交**。
"""
import numpy as np
import pandas as pd
import pytest

from drl.factor_env import FactorMiningEnv, split_bounds

# ===================== 合成行情（可判定用例） =====================


def market_b2_wonder(n: int = 800, block: int = 7, amp_a: float = 0.0002,
                     amp_b1: float = 0.0002, amp_b2: float = 0.04,
                     amp_c: float = 0.01):
    """`wonder`：B2 单窗为王、B1 差、真实段 C 差；`solid`：B1 好、B2 差、C 好。

    两列在训练段 A 都与收益正相关（决策时点滚动 IC > 0 ⇒ 权重为正，方向不被翻）；
    注意**不能**把两列做成互为相反数——组合权重取自 IC，反向因子会被翻回来而完全退化。
    各段幅度：A/B1 = 0.0002（小），B2 = 0.04（巨大，足以让旧 val 口径被它支配），
    C = 0.01（中等，作为"真实好坏"的判据段）。
    """
    b = split_bounds(n, 0.6, 0.2, True)
    n_tr, n_sel, n_val = b["n_train"], b["n_sel"], b["n_val"]
    i = np.arange(n)
    d = np.where(((i // block) % 2) == 0, 1.0, -1.0)
    amp = np.full(n, amp_a)
    amp[n_tr:n_sel] = amp_b1
    amp[n_sel:n_val] = amp_b2
    amp[n_val:] = amp_c
    fwd = amp * d
    close = np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + fwd)])[:n]
    in_b1 = (i >= n_tr) & (i < n_sel)
    in_b2 = (i >= n_sel) & (i < n_val)
    in_c = i >= n_val
    wonder = np.where(in_b1 | in_c, -d, d)     # A:+d B1:−d B2:+d C:−d
    solid = np.where(in_b2, -d, d)             # A:+d B1:+d B2:−d C:+d
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    df = pd.DataFrame({"open": close, "high": close, "low": close,
                       "close": close, "volume": 1000.0}, index=idx)
    mat = pd.DataFrame({"wonder": wonder, "solid": solid}, index=idx)
    return df, mat, b


def _mk_env(df, mat, nested: bool, max_steps: int = 1, seed: int = 1, t: int = 300):
    """按 train_factor_miner 的同一路径建 env（预计算 IC/ICIR/z 同源）。"""
    from drl.factor_miner import _fm_prepare_data
    prep = _fm_prepare_data(df, mat, 1, 30, 0.6, 0.2, nested)
    env = FactorMiningEnv(prep["mat"], prep["close"], h=1, ic_window=30,
                          max_steps=max_steps, train_ratio=0.6, val_ratio=0.2,
                          seed=seed, precomputed_ics=prep["ics_raw"],
                          precomputed_icir=prep["icir"], precomputed_z=prep["z_exp"],
                          use_action_mask=True, nested=nested, fitness_mode="net",
                          cost_per_turn=0.0, net_fitness_scale=500.0)
    return env, t


def _rewrite(df, mat, lo, hi, price_mul=2.5, factor_mul=-3.0):
    """改写 [lo, hi) 段的价格与因子（用于无泄漏对照：该段数据被彻底换掉）。"""
    df2, mat2 = df.copy(), mat.copy()
    idx = df.index[lo:hi]
    for col in ("open", "high", "low", "close"):
        df2.loc[idx, col] = df2.loc[idx, col] * price_mul if col != "low" \
            else df2.loc[idx, col] / price_mul
    mat2.loc[idx, :] = mat2.loc[idx, :] * factor_mul
    return df2, mat2


def _score(env, factor: str, t: int) -> dict:
    """把单因子候选放进 env 的决策状态，读四段分数（实盘评分链）。"""
    env._t, env._selected = int(t), [env.cols.index(factor)]
    env._fitness_cache, env._combo_cache = {}, {}
    out = {name: env.segment_parts(name)
           for name in ("train", "select", "report", "val", "oos", "train_eval")}
    return {k: (None if v is None else float(v["fitness"])) for k, v in out.items()}


# ===================== 1) 段位覆盖性 / 契约 =====================

def test_split_bounds_partitions_window_and_covers_val():
    """四段互不重叠、并集 = 全窗口；B1∩B2=∅ 且 B1∪B2 == [n_train, n_val)。"""
    for n in (400, 600, 811, 1658, 5000):
        b = split_bounds(n, 0.6, 0.2, True)
        assert b["nested"] is True, (n, b)
        sg = b["segments"]
        assert sg["train"] == (0, b["n_train"])
        assert sg["select"][0] == sg["val"][0] == b["n_train"]
        assert sg["select"][1] == sg["report"][0] == b["n_sel"]
        assert sg["report"][1] == sg["oos"][0] == b["n_val"]
        assert sg["oos"][1] == n
        # 覆盖性：B1∪B2 恰好是旧口径的 val 块（无缝隙、无重叠）
        assert sg["select"][1] == sg["report"][0]
        assert sg["val"] == (b["n_train"], b["n_val"])
        # 非空 + 最小根数
        for k in ("train", "select", "report", "oos"):
            assert sg[k][1] - sg[k][0] >= 30, (n, k, sg[k])
        # 奖励评估段落在训练段内部（B1/B2 一格不碰）
        assert b["eval_lo"] >= 0 and b["eval_hi"] == b["n_train"]
        assert sg["train_eval"][1] <= b["n_train"]
        # B1∪B2 的根数 = select + report（穷尽）
        assert (sg["val"][1] - sg["val"][0]) == ((sg["select"][1] - sg["select"][0])
                                                 + (sg["report"][1] - sg["report"][0]))


def test_legacy_split_is_bit_identical_formula():
    """一行回退：nested=False 的切分必须与历史公式逐字一致（旧行为逐位不变）。"""
    for n in (400, 811, 1658):
        b = split_bounds(n, 0.6, 0.2, False)
        n_train = max(200, int(n * 0.6))
        n_val = min(n - 30, max(n_train + 100, int(n * 0.8)))
        assert b["n_train"] == n_train and b["n_val"] == n_val
        assert b["n_sel"] == b["n_val"], "legacy 下选择段 == 旧 val"
        assert b["eval_lo"] == n_train and b["eval_hi"] == n_val
        assert b["segments"]["report"] == (n_val, n_val), "legacy 下 B2 为空"
        assert b["nested"] is False


def test_env_segments_agree_with_helper_and_recompute():
    """env 的段位属性与 split_bounds 同源；段分等于独立复算（同一条评分链）。"""
    from factors.analysis import factor_turnover, forward_returns
    from factors.mining import composite_factor
    df, mat, b = market_b2_wonder()
    env, t = _mk_env(df, mat, nested=True, t=300)
    assert (env.n_train, env.n_sel, env.n_val) == (b["n_train"], b["n_sel"], b["n_val"])
    assert env.nested is True and env.reward_segment == "train_eval"
    assert env.segment_bounds("val") == (env.n_train, env.n_val)
    # 独立复算 select 段（同权重/同合成/同记账，标签只在本段内）
    env._t, env._selected = t, [env.cols.index("solid")]
    env._fitness_cache, env._combo_cache = {}, {}
    parts = env.segment_parts("select")
    ic = float(env._ics_arr[t, env.cols.index("solid")])
    combo = composite_factor(env.mat, {"solid": ic}, method="ic", z_mode="expanding",
                             z_map=env._z_exp)
    lo, hi = env.segment_bounds("select")
    sl = combo.iloc[lo:hi]
    s = sl.to_numpy(dtype=float)
    fwd = forward_returns(env.close.iloc[lo:hi], 1).to_numpy(dtype=float)
    pos = np.nan_to_num(np.sign(s), nan=0.0)
    f = np.nan_to_num(fwd, nan=0.0)
    turn = factor_turnover(sl)
    expect = round(float(np.mean(pos * f) - turn * 0.0) * 500.0, 4)
    assert parts["fitness"] == pytest.approx(expect, abs=1e-9)
    assert parts["lo"] == lo and parts["hi"] == hi and parts["segment"] == "select"
    # 段边界标签口径：本段末 h 根没有段内标签（不借下一段的 close）
    assert np.isnan(fwd[-1]), "段内前向收益的末 h 根必须是 NaN（防跨段借用标签）"


def test_legacy_mode_has_no_report_segment_end_to_end():
    """legacy 开关：B2 为空 ⇒ 新增报告字段为 None，history 语义与旧版一致。"""
    from tests.test_factor_miner_robust_select import _run_scripted
    df, mat, _b = market_b2_wonder()
    res = _run_scripted(df, mat, ("wonder", "solid"), nested_select=False)
    ns = res["meta"]["nested_select"]
    assert ns["requested"] is False and ns["applied"] is False
    assert ns["segments"]["report"]["bars"] == 0
    assert res["fitness_oos_select_free"] is None
    assert res["meta"]["report_gross"] is None and res["meta"]["report_net"] is None
    assert all(h["fitness_report"] is None for h in res["history"])
    # history 的逐轮 best_fitness 仍是"逐轮 fitness 的真实最优"（选择段口径）
    assert res["history"][-1]["best_fitness"] == max(h["fitness"] for h in res["history"])


# ===================== 2) 无泄漏（关键自证） =====================

def test_rewrite_b2_does_not_change_selection_or_reward():
    """**改写 B2 ⇒ 选择逐位不变**（赢家/配方/权重/选择段分），且 B2 报告分确实变了。

    同时证明"B2 不参与训练"：nested 下奖励评估段（训练段末段）的分与状态逐位不变；
    对照组：legacy 下 B2 属于奖励段（val）⇒ 同一改写会改变奖励分。
    """
    from tests.test_factor_miner_robust_select import _run_scripted
    df, mat, b = market_b2_wonder()
    lo, hi = b["n_sel"], b["n_val"]                      # B2
    df2, mat2 = _rewrite(df, mat, lo, hi)

    a = _run_scripted(df, mat, ("wonder", "solid"), nested_select=True)
    c = _run_scripted(df2, mat2, ("wonder", "solid"), nested_select=True)
    # 选择逐位不变
    assert a["selected_factors"] == c["selected_factors"]
    assert a["weights"] == c["weights"]
    assert (a["meta"]["nested_select"]["winner_episode"]
            == c["meta"]["nested_select"]["winner_episode"])
    assert ([x["select_fitness"] for x in a["meta"]["nested_select"]["candidates"]]
            == [x["select_fitness"] for x in c["meta"]["nested_select"]["candidates"]])
    n_sel = b["n_sel"]
    assert np.array_equal(a["composite"].to_numpy()[:n_sel],
                          c["composite"].to_numpy()[:n_sel]), "组合序列（选择段之前）必须逐位一致"
    # B2 报告分确实变了（证明改写生效、测试非空洞）
    assert a["fitness_oos_select_free"] != c["fitness_oos_select_free"]

    # env 级：nested 的奖励段（训练段末段）与状态逐位不变；legacy 的奖励段（含 B2）会变
    for nested, same in ((True, True), (False, False)):
        e1, t = _mk_env(df, mat, nested=nested, t=300)
        e2, _ = _mk_env(df2, mat2, nested=nested, t=300)
        for e in (e1, e2):
            e._t, e._selected = t, [e.cols.index("solid")]
            e._fitness_cache, e._combo_cache = {}, {}
        r1, r2 = e1._composite_fitness(), e2._composite_fitness()
        s1, s2 = e1._build_state(), e2._build_state()
        if same:
            assert r1 == r2, "nested：B2 不得影响奖励评估段"
            assert np.array_equal(s1, s2), "nested：B2 不得影响状态"
        else:
            assert r1 != r2, "legacy：B2 属于旧 val（奖励/选择段）⇒ 必须受影响（对照组）"


def test_rewrite_oos_does_not_change_selection_nor_report():
    """**改写 C(OOS) ⇒ 选择与 B2 报告分都逐位不变**；只有 OOS 报告变。"""
    from tests.test_factor_miner_robust_select import _run_scripted
    df, mat, b = market_b2_wonder()
    df2, mat2 = _rewrite(df, mat, b["n_val"], len(df))       # C
    a = _run_scripted(df, mat, ("wonder", "solid"), nested_select=True)
    c = _run_scripted(df2, mat2, ("wonder", "solid"), nested_select=True)
    assert a["selected_factors"] == c["selected_factors"]
    assert a["weights"] == c["weights"]
    assert a["fitness_oos_select_free"] == c["fitness_oos_select_free"], "OOS 不得影响 B2"
    assert ([x["report_fitness"] for x in a["meta"]["nested_select"]["candidates"]]
            == [x["report_fitness"] for x in c["meta"]["nested_select"]["candidates"]])
    assert np.array_equal(a["composite"].to_numpy()[:b["n_val"]],
                          c["composite"].to_numpy()[:b["n_val"]])
    # OOS 报告确实变了（非空洞）
    assert a["report"].get("rank_ic") != c["report"].get("rank_ic") or \
        a["oos_ret"] != c["oos_ret"]


def test_rewrite_b1_does_not_change_reward_segment_or_state():
    """**改写 B1 ⇒ 奖励评估段与状态逐位不变**（B1 不参与训练），但选择段分必变。"""
    df, mat, b = market_b2_wonder()
    lo, hi = b["n_train"], b["n_sel"]                    # B1
    df2, mat2 = _rewrite(df, mat, lo, hi)
    e1, t = _mk_env(df, mat, nested=True, t=300)
    e2, _ = _mk_env(df2, mat2, nested=True, t=300)
    for e in (e1, e2):
        e._t, e._selected = t, [e.cols.index("solid")]
        e._fitness_cache, e._combo_cache = {}, {}
    assert e1._composite_fitness() == e2._composite_fitness(), "奖励段（训练段末段）必须不变"
    assert np.array_equal(e1._build_state(), e2._build_state()), "状态必须不变"
    assert (e1.segment_parts("select")["fitness"]
            != e2.segment_parts("select")["fitness"]), "选择段分必须随 B1 改写而变"


def test_legacy_mode_b2_rewrite_changes_reward_contrast():
    """对照组（锁住"病根"）：legacy 下奖励/选择段都含 B2 ⇒ 改写 B2 会改变奖励分。"""
    df, mat, b = market_b2_wonder()
    df2, mat2 = _rewrite(df, mat, b["n_sel"], b["n_val"])
    e1, t = _mk_env(df, mat, nested=False, t=300)
    e2, _ = _mk_env(df2, mat2, nested=False, t=300)
    for e in (e1, e2):
        e._t, e._selected = t, [e.cols.index("solid")]
        e._fitness_cache, e._combo_cache = {}, {}
    assert e1._composite_fitness() != e2._composite_fitness()


# ===================== 3) 合成可判定用例 =====================

def test_env_four_segment_scores_show_the_trap():
    """实盘评分链的四段分数：wonder 在 B2 极好但在 B1/C 都差；solid 相反。"""
    df, mat, _b = market_b2_wonder()
    env, t = _mk_env(df, mat, nested=True, t=300)
    w = _score(env, "wonder", t)
    s = _score(env, "solid", t)
    assert w["report"] > 0 > s["report"], (w, s)          # B2：wonder 为王
    assert s["select"] > 0 > w["select"], (w, s)          # B1：solid 更好
    assert w["val"] > 0 > s["val"], (w, s)                # 旧 val（B1∪B2）：被 B2 支配 ⇒ wonder 赢
    assert s["oos"] > 0 > w["oos"], (w, s)                # C（真实判据）：solid 更好
    # 训练段/奖励段两列相同（策略无法从 A 区分两者 ⇒ 只有选择段能区分）
    assert w["train"] == s["train"] and w["train_eval"] == s["train_eval"]


def test_nested_picks_truly_better_candidate_legacy_picks_b2_wonder():
    """端到端 A/B（同一开关、同一数据、同一种子）：

      nested_select=False（旧口径：在旧 val=B1∪B2 上取最大）⇒ 选 wonder（C 段更差）
      nested_select=True （在 B1 上取最大，B2/C 不参与选择）⇒ 选 solid（C 段更好）
    """
    from tests.test_factor_miner_robust_select import _run_scripted
    df, mat, _b = market_b2_wonder()
    old = _run_scripted(df, mat, ("wonder", "solid"), nested_select=False)
    new = _run_scripted(df, mat, ("wonder", "solid"), nested_select=True)
    assert old["selected_factors"] == ["wonder"], old["selected_factors"]
    assert new["selected_factors"] == ["solid"], new["selected_factors"]
    # 部署配方的"真实"表现（C 段同一记账）：nested 选出来的更好
    from drl.factor_miner import _oos_net_return
    b = split_bounds(len(df), 0.6, 0.2, True)
    close = df["close"]
    r_old = _oos_net_return(old["composite"].iloc[b["n_val"]:], close.iloc[b["n_val"]:], 1, 0.0)
    r_new = _oos_net_return(new["composite"].iloc[b["n_val"]:], close.iloc[b["n_val"]:], 1, 0.0)
    assert r_new["value"] > 0 > r_old["value"], (r_old, r_new)


# ===================== 4) 选择乐观偏差量化 / 契约 =====================

def test_select_optimism_is_recorded_and_consistent():
    """meta 必须给出"选择段分 − 报告段分"的偏差明细，且与 history/顶层字段自洽。"""
    from tests.test_factor_miner_robust_select import _run_scripted
    df, mat, b = market_b2_wonder()
    res = _run_scripted(df, mat, ("wonder", "solid"), nested_select=True)
    ns = res["meta"]["nested_select"]
    assert ns["applied"] is True and ns["segments"]["report"]["bars"] == b["n_val"] - b["n_sel"]
    # 逐轮候选：乐观偏差 = 选择段分 − 报告段分（算术自洽）
    for c in ns["candidates"]:
        assert c["select_optimism"] == pytest.approx(
            c["select_fitness"] - c["report_fitness"], abs=5e-6)
    # 赢家口径
    win = next(c for c in ns["candidates"] if c["episode"] == ns["winner_episode"])
    assert ns["winner_select_fitness"] == win["select_fitness"]
    assert ns["winner_report_fitness"] == win["report_fitness"]
    assert ns["winner_select_optimism"] == win["select_optimism"]
    # 旧 val 口径会挑谁：wonder（B2 单窗为王）—— 与 nested 的选择不同
    assert ns["legacy_val_winner_episode"] != ns["winner_episode"]
    assert ns["nested_vs_legacy_val_same_episode"] is False
    # 顶层/ history 与 meta 自洽
    assert res["fitness_oos_select_free"] == ns["deployed_report_fitness"]
    assert res["history"][-1]["fitness_report"] == pytest.approx(
        res["fitness_oos_select_free"], abs=5e-6)
    assert res["meta"]["report_gross"] is not None
    # max(B1) 与 max(B2) 之差（经典最大值口径的乐观偏差）也在
    assert ns["max_select_minus_max_report"] is not None


def test_history_fitness_basis_is_selection_segment():
    """history/best_fitness 仍是**选择段**口径（锚点可比），报告段分另设字段。"""
    from tests.test_factor_miner_robust_select import _run_scripted
    df, mat, _b = market_b2_wonder()
    res = _run_scripted(df, mat, ("wonder", "solid"), nested_select=True)
    ns = res["meta"]["nested_select"]
    cand = {c["episode"]: c for c in ns["candidates"]}
    for row in res["history"]:
        assert row["fitness"] == cand[row["episode"]]["select_fitness"]
        assert row["fitness_report"] == cand[row["episode"]]["report_fitness"]
        assert row["select_optimism"] == cand[row["episode"]]["select_optimism"]
    assert res["history"][-1]["best_fitness"] == max(h["fitness"] for h in res["history"])
    assert ns["history_basis"] == "selection_segment"
    assert res["meta"]["select_bars"] == ns["segments"]["select"]["bars"]
    assert res["meta"]["report_bars"] == ns["segments"]["report"]["bars"]
    assert res["meta"]["val_bars"] == res["meta"]["select_bars"] + res["meta"]["report_bars"]


# ===================== 5) 回退 / 正交 / 契约兼容 =====================

def test_nested_fallback_when_data_too_short():
    """数据不足 ⇒ 整体回退 legacy 并在 meta 记原因（绝不硬切出退化段）。"""
    # n=300 恰好放得下四段最小根数（C=30）⇒ 不回退；n=280 放不下 ⇒ 回退 + 原因
    assert split_bounds(300, 0.6, 0.2, True)["nested"] is True
    b = split_bounds(280, 0.6, 0.2, True)
    assert b["nested"] is False and b["reason"], b
    assert b["n_sel"] == b["n_val"]
    # 调用方显式给一个放不下的比例（B1=50%）：env 与 miner 必须同源回退 + meta 记原因
    from tests.test_drl_optimizations import _directional_fixture
    from drl.factor_miner import train_factor_miner
    df, mat, ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg={
        "episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
        "max_steps": 1, "ic_window": 30, "seed": 42, "nested_select": True,
        "nested_select_ratio": 0.5, "fitness_mode": "net", "cost_per_turn": 0.0})
    ns = res["meta"]["nested_select"]
    assert ns["requested"] is True and ns["applied"] is False and ns["reason"], ns
    assert ns["segments"]["report"]["bars"] == 0
    assert res["fitness_oos_select_free"] is None


def test_nested_and_robust_are_orthogonal():
    """两者正交：nested 只管切分/口径，robust 只管选择统计量；子窗切的是选择段。"""
    from tests.test_factor_miner_robust_select import _run_scripted
    df, mat, b = market_b2_wonder()
    out = {}
    for nested in (False, True):
        for robust in (False, True):
            out[(nested, robust)] = _run_scripted(
                df, mat, ("wonder", "solid"), nested_select=nested,
                robust_select=robust)
    for (nested, robust), res in out.items():
        ns, rs = res["meta"]["nested_select"], res["meta"]["robust_select"]
        assert ns["requested"] is nested and ns["applied"] is nested
        assert rs["enabled"] is robust
        assert (rs["k_used"] > 0) is robust
        # 子窗切的是**选择段**：子窗根数之和 == select 段根数（nested）/ 旧 val（legacy）
        if robust:
            assert sum(rs["bars_per_subwindow"]) == ns["segments"]["select"]["bars"]
    # 环境层：nested 下的子窗段名与根数
    env, _t = _mk_env(df, mat, nested=True)
    env._t, env._selected = 300, [env.cols.index("solid")]
    env._fitness_cache, env._combo_cache = {}, {}
    sw = env.subwindow_parts()
    assert sw["segment"] == "select"
    assert sum(sw["bars_per"]) == env.n_sel - env.n_train
    assert sw["full"]["fitness"] == env.segment_parts("select")["fitness"]


def test_nested_return_contract_keeps_old_keys():
    """返回契约：既有键一个不少，新增键（fitness_oos_select_free / nested_select）只加不改。"""
    from tests.test_factor_miner_robust_select import _run_scripted
    df, mat, _b = market_b2_wonder()
    res = _run_scripted(df, mat, ("wonder", "solid"), nested_select=True)
    for k in ("agent", "history", "selected_factors", "weights", "composite",
              "report", "meta", "position_ratio", "decay", "oos_ret",
              "fitness_oos_select_free"):
        assert k in res, k
    for k in ("nested_select", "select_bars", "report_bars", "val_bars",
              "report_turnover", "report_gross", "report_cost", "report_net",
              "report_rank_ic", "val_turnover", "val_gross", "val_cost", "val_net"):
        assert k in res["meta"], k
    for k in ("episode", "fitness", "best_fitness", "fitness_reward",
              "fitness_report", "fitness_val_legacy", "select_optimism",
              "policy_loss", "value_loss", "steps"):
        assert k in res["history"][-1], k
    # 旧锚点可比性：history.fitness 与 fitness 量纲一致（同一个净分×scale 口径）
    assert abs(res["history"][-1]["fitness"]) == pytest.approx(
        abs(res["meta"]["nested_select"]["winner_select_fitness"]), abs=1e-6)
