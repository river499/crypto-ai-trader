"""TDD：RL 因子挖掘的**配方选择机制**过拟合修复（2026-10）。

背景（实测证据 `docs/drl因子挖掘-4h长窗复检-2026-10-11.md`
+ `.optim/lw_recheck2_results.json`）：**同一批配方、同一个评估窗**，只因训练/验证窗
不同就符号翻转（ctl 窗训练：prev163 中位 +23.1%、last332 +31.2%，16/18 为正；长窗训练：
−17.8% / −21.7%，1/18 为正）⇒ 根因是"用**单个验证段**的 fitness 做 best-of-N 选模与
部署配方选择"，选出来的配方只在该验证段的偶然性上最优。

本文件锁定四件事：
1. 多子窗稳健评分（K=4，统计量 = min = 最差子窗的分）**必须**把"只在单个子窗为王、
   其余子窗差"的候选 A 排到"各子窗中等但一致"的候选 B 之后；而旧口径（整段单窗
   fitness）**必须**仍然选 A —— 同一份合成数据、同一个开关（cfg["robust_select"]
   False/True）做 A/B，这是"修好了"的直接证据；
2. 不得退化：各子窗一致且都好的候选仍被选中（新旧口径一致）；
3. 选型证据：mean−λ·std 会**违反一阶占优**（逐窗都更好的候选被排到后面），min/median
   不会 —— 这是默认统计量取 min 的实测理由（.optim/rs_lambda_sweep.py）；
4. 契约：`train_factor_miner` 入参/返回键向后兼容、history 语义不变、边际门与"保留
   在训锚点"路径、一行回退开关、meta 可观测性、以及"子窗只用验证段内部数据（OOS
   段不参与选择）"的无泄漏证明。
"""
import copy

import numpy as np
import pandas as pd
import pytest

# ===================== 合成数据（spike / steady / perfect） =====================


def build_market(n: int = 800, block: int = 7, period: int = 8, p_correct: int = 5,
                 spike_amp: float = 0.04, flat_amp: float = 0.0002):
    """构造"单窗为王"与"各窗一致"两类候选因子的合成行情（解析可复现）。

    真实下一根收益 fwd[t] = m(t)·d(t)（d 每 block 根翻向）：
      * m(t) = spike_amp 落在验证段第 1 个子窗（4 窗等分的第一窗），其余处 = flat_amp；
      * 因子 spike[t]  = +d(t)（训练段与第 1 子窗）/ −d(t)（其余子窗）
        ⇒ 只在第 1 子窗为王、其余三窗反向亏（旧口径下整段均值仍很高）；
      * 因子 steady[t] = +d(t) 每 period 根里的 p_correct 根，其余取 −d(t)
        ⇒ 各子窗一致、幅度中等（每窗 62.5% 方向正确）；
      * 因子 perfect[t] = +d(t) 全段 ⇒ 各子窗都"完美方向"（逐窗都 ≥ steady）。

    训练段两列都与收益正相关 ⇒ 真实滚动 IC > 0 ⇒ 组合权重为正（不会被"负 IC 反向
    暴露"翻向）；这一点由用例显式断言（见 test_decision_time_ic_is_positive）。
    """
    d = np.where(((np.arange(n) // block) % 2) == 0, 1.0, -1.0)
    n_train = max(200, int(n * 0.6))
    n_val = min(n - 30, max(n_train + 100, int(n * 0.8)))
    val = np.zeros(n, dtype=bool)
    val[n_train:n_val] = True
    sw0_bars = (n_val - n_train) // 4
    sw0 = np.zeros(n, dtype=bool)
    sw0[n_train:n_train + sw0_bars] = True
    m = np.where(sw0, spike_amp, flat_amp)
    fwd = m * d
    close = np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + fwd)])[:n]
    spike = np.where(sw0 | ~val, d, -d)
    steady = np.where((np.arange(n) % period) < p_correct, d, -d)
    perfect = d.copy()
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    df = pd.DataFrame({"open": close, "high": close, "low": close,
                       "close": close, "volume": 1000.0}, index=idx)
    mat = pd.DataFrame({"spike": spike, "steady": steady, "perfect": perfect},
                       index=idx)
    return df, mat, n_train, n_val


def _env_for(df, mat, max_steps: int = 1, t: int = 300, k: int = 4):
    """按 train_factor_miner 的同一路径建 env（同一预计算 IC/ICIR/z）。"""
    from drl.factor_env import FactorMiningEnv
    from drl.factor_miner import _fm_prepare_data
    prep = _fm_prepare_data(df, mat, 1, 30, 0.6, 0.2)
    env = FactorMiningEnv(prep["mat"], prep["close"], h=1, ic_window=30,
                         max_steps=max_steps, train_ratio=0.6, val_ratio=0.2, seed=1,
                         precomputed_ics=prep["ics_raw"], precomputed_icir=prep["icir"],
                         precomputed_z=prep["z_exp"], use_action_mask=True,
                         fitness_mode="net", cost_per_turn=0.0,
                         net_fitness_scale=500.0)
    return env, t


def _score_candidate(env, factor: str, t: int = 300, k: int = 4, min_bars: int = 20):
    """把候选配方（单因子）放进 env 的决策状态，返回两种口径的评分（实盘链路）。"""
    env._t = int(t)
    env._selected = [env.cols.index(factor)]
    env._fitness_cache, env._combo_cache = {}, {}
    sw = env.subwindow_parts(k=k, min_bars=min_bars)
    return {
        "legacy": float(env._composite_fitness()),
        "subs": [float(p["fitness"]) for p in sw["sub"]],
        "k_used": int(sw["k_used"]),
        "bars_per": list(sw["bars_per"]),
        "starts": [int(p["start"]) for p in sw["sub"]],
        "full": float(sw["full"]["fitness"]),
        "ic_at_t": float(env._ics.iloc[int(t), env.cols.index(factor)]),
    }


# ===================== 1) 核心 A/B：新逻辑选 B、旧逻辑选 A =====================

def test_subwindow_scores_flip_single_window_winner():
    """核心 A/B（env 实盘链路，非解析构造）：

    spike：某**一个**子窗极好（fitness +20），其余子窗差（−0.1）
    steady：各子窗都中等但一致（+0.025 一档）
    断言：旧口径（整段单窗 fitness）spike > steady（旧逻辑选 A）；
          稳健统计量（min/median/mean−λstd）steady > spike（新逻辑选 B）。
    """
    from drl.factor_miner import _robust_score
    df, mat, n_train, n_val = build_market()
    env, t = _env_for(df, mat)
    a = _score_candidate(env, "spike", t)
    b = _score_candidate(env, "steady", t)

    # 合成数据自证：K=4 且四窗等长；候选 A 只在第 1 窗为正
    assert a["k_used"] == b["k_used"] == 4
    assert a["bars_per"] == b["bars_per"] == [40, 40, 40, 40]
    assert a["subs"][0] > 0 > a["subs"][1], a["subs"]
    assert all(s > 0 for s in b["subs"]), b["subs"]
    assert a["ic_at_t"] > 0 and b["ic_at_t"] > 0, "权重方向必须为正（否则方向被翻）"

    # 旧口径：单窗王者在整段验证窗上胜出（这就是要修的机制）
    assert a["legacy"] > b["legacy"], (a["legacy"], b["legacy"])
    # 新口径：三个稳健统计量都把一致者排在前面
    for stat in ("min", "median", "mean_minus_lambda_std"):
        assert _robust_score(b["subs"], stat) > _robust_score(a["subs"], stat), stat
    assert _robust_score(a["subs"], "min") < 0 < _robust_score(b["subs"], "min")


def test_mean_minus_lambda_std_violates_dominance_but_min_does_not():
    """选型证据：C 在每个子窗都不差于 D，min/median 保持占优，mean−λ·std 违反。

    违反占优 = 系统性把更好的配方毙掉（用户点明的退化风险）。
    子窗分取自实盘链路：C=perfect、D=steady（见 build_market）。
    """
    from drl.factor_miner import _robust_score
    df, mat, _nt, _nv = build_market()
    env, t = _env_for(df, mat)
    c = _score_candidate(env, "perfect", t)["subs"]
    d = _score_candidate(env, "steady", t)["subs"]
    assert all(ci >= di for ci, di in zip(c, d)), (c, d)      # C 逐窗占优
    assert _robust_score(c, "min") > _robust_score(d, "min")
    assert _robust_score(c, "median") > _robust_score(d, "median")
    assert _robust_score(c, "mean_minus_lambda_std", 1.0) < \
        _robust_score(d, "mean_minus_lambda_std", 1.0), (
            "mean−1σ 在构造上会把逐窗更好的 C 排到 D 之后（λ·std 惩罚上行分散）"
            "——这正是默认统计量不用它的原因")


def test_decision_time_ic_is_positive_on_synthetic_market():
    """合成数据前提自证：训练段两列与收益正相关 ⇒ 决策时点滚动 IC > 0。

    若 IC 为负，env 的权重会把组合方向翻过来，"spike 在单窗为王"的构造就失效。
    """
    df, mat, n_train, _n_val = build_market()
    env, _t = _env_for(df, mat)
    for i, c in enumerate(env.cols):
        ics = env._ics.iloc[60:n_train, i].dropna()
        assert len(ics) > 0 and float(ics.min()) > 0.0, (c, float(ics.min()))


def test_no_degradation_when_all_subwindows_consistent_and_good():
    """不得退化：各子窗一致且都好的候选仍是最优（新旧口径一致）。

    注：这里只对**默认统计量 min** 与 median 断言（两者都满足一阶占优）；
    mean−λ·std 在"某一窗幅度特别大"的行情上会把更好的候选排到后面
    （见 test_mean_minus_lambda_std_violates_dominance_but_min_does_not），
    因此它不是默认口径——本用例把它单列出来作为**已知局限**的锁定。
    """
    from drl.factor_miner import _robust_score
    df, mat, _nt, _nv = build_market()
    env, t = _env_for(df, mat)
    good = _score_candidate(env, "perfect", t)
    ok = _score_candidate(env, "steady", t)
    assert min(good["subs"]) > 0, "一致且都为正是本用例的前提"
    assert good["legacy"] > ok["legacy"], "旧口径也不得把更好的候选排后面"
    for stat in ("min", "median"):
        assert _robust_score(good["subs"], stat) > _robust_score(ok["subs"], stat), stat
    assert _robust_score(good["subs"], "mean_minus_lambda_std", 1.0) < \
        _robust_score(ok["subs"], "mean_minus_lambda_std", 1.0), (
            "已知局限锁定：mean−1σ 会把逐窗更好的候选毙掉（默认口径因此是 min）")


# ===================== 2) 子窗机制（切分/无泄漏/退化保护） =====================

def test_subwindow_parts_partitions_val_without_touching_oos():
    """子窗必须**等分覆盖验证段**、互不重叠、且完全不含 OOS 段。"""
    df, mat, n_train, n_val = build_market()
    env, t = _env_for(df, mat)
    env._t, env._selected = t, [env.cols.index("steady")]
    sw = env.subwindow_parts(k=4, min_bars=20)
    assert sw["k_used"] == 4 and sw["reason"] == ""
    assert sum(sw["bars_per"]) == n_val - n_train
    assert max(sw["bars_per"]) - min(sw["bars_per"]) <= 1, sw["bars_per"]
    # 互不重叠 + 全部落在 [n_train, n_val)（OOS 段起点 n_val 之后一格都不碰）
    assert sw["sub"][0]["start"] == n_train
    for p, q in zip(sw["sub"], sw["sub"][1:]):
        assert p["start"] + p["bars"] == q["start"]
    assert sw["sub"][-1]["start"] + sw["sub"][-1]["bars"] == n_val
    # full 与整段口径逐位一致（同一组合、同一切片、同一评分链）
    assert sw["full"]["fitness"] == env._composite_fitness()


def test_subwindow_scores_ignore_oos_tail():
    """无泄漏证明：把 OOS 段（n_val 之后）的数据整体改写，子窗分与整段分**不变**。

    "OOS 只报告、不参与选择"是既有纪律；稳健评分只允许读 [n_train, n_val)。
    """
    df, mat, _n_train, n_val = build_market()
    env_a, t = _env_for(df, mat)
    a = _score_candidate(env_a, "steady", t)

    df_b, mat_b = df.copy(), mat.copy()
    tail = slice(n_val, None)
    df_b.loc[df_b.index[tail], "close"] = df_b["close"].iloc[tail] * 2.5
    df_b.loc[df_b.index[tail], "high"] = df_b["high"].iloc[tail] * 2.5
    df_b.loc[df_b.index[tail], "low"] = df_b["low"].iloc[tail] * 0.5
    mat_b.loc[mat_b.index[tail], :] = mat_b.iloc[tail, :] * -3.0
    env_b, _t = _env_for(df_b, mat_b)
    b = _score_candidate(env_b, "steady", t)

    assert a["subs"] == b["subs"], (a["subs"], b["subs"])
    assert a["legacy"] == b["legacy"], (a["legacy"], b["legacy"])


def test_subwindow_fallback_when_val_too_short():
    """验证段太短（切不出 ≥3 个子窗）⇒ 退回旧口径并在 reason 里说明（不硬撑）。"""
    from drl.factor_env import FactorMiningEnv
    from drl.factor_miner import train_factor_miner
    from tests.test_drl_optimizations import _directional_fixture
    df, mat, ics = _directional_fixture(n=600)      # val=120 根
    env = FactorMiningEnv(mat, df["close"], h=1, ic_window=30, max_steps=1,
                          train_ratio=0.6, val_ratio=0.2, seed=1, precomputed_ics=ics,
                          fitness_mode="net", cost_per_turn=0.002, use_action_mask=True)
    env._selected = [0]
    # 强行要求 4 窗 × 每窗 ≥60 根（val 只有 120 根）⇒ 只能切 2 个
    sw = env.subwindow_parts(k=4, min_bars=60)
    assert sw["k_used"] == 2 < 4 and "只能切 2 个" in sw["reason"], sw
    assert sum(sw["bars_per"]) == env.n_val - env.n_train
    # 端到端：meta 必须如实记录"未应用稳健口径 + 原因"，且分数退回旧口径
    from factors.engine import compute_factor_matrix
    m = compute_factor_matrix(df)
    res = train_factor_miner(df, mat=m[list(m.columns[:3])], cfg={
        "episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
        "max_steps": 2, "ic_window": 30, "seed": 3, "robust_min_bars": 60,
        "robust_select": True,          # 机制默认关闭（2026-10-12 裁定），测机制须显式开启
        "fitness_mode": "net", "cost_per_turn": 0.002})
    rs = res["meta"]["robust_select"]
    assert rs["enabled"] is True and rs["applied"] is False
    cand = rs["candidates"][0]
    assert cand["applied"] is False and cand["reason"], cand
    assert cand["robust_score"] == cand["legacy_fitness"], (
        "未应用稳健口径时必须逐位退回旧口径（score == fitness）", cand)


# ===================== 3) 端到端：开关 A/B（脚本化智能体） =====================

_COPY_N = [0]
_PLAN: list = []          # train_factor_miner 内部构造 stub 时读的脚本（按 greedy 调用序）


class _ScriptedAgent:
    """脚本化智能体：greedy 决策由脚本给出（绕过 PPO 探索的不确定性）。

    只实现 train_factor_miner 会调用的接口。greedy 第 i 次调用返回 plan[i]
    （用尽则重复最后一个）；`copy.deepcopy`（best_agent 快照）按"第几次快照"
    换成对应那一轮的因子 ⇒ **最终部署配方 = 胜出那一轮的因子**，可直接断言。
    脚本经模块级 `_PLAN` 注入（train_factor_miner 只按位置传 state_dim/n_actions）。
    """

    def __init__(self, state_dim=1, n_actions=1, plan=None, **kw):
        self.state_dim, self.n_actions = int(state_dim), int(n_actions)
        self.plan = list(plan if plan is not None else (_PLAN or ["spike", "steady"]))
        self.plan_idx = 0
        self.factor = None                      # 副本（快照）绑定的因子
        self._actor, self._critic = _Lr(), _Lr()
        self.epsilon = 0.0

    # --- 训练循环用到的接口 ---
    @property
    def actor(self):
        return self._actor

    @property
    def critic(self):
        return self._critic

    def collect_episode(self, env, rng=None, use_epsilon=False):
        t = int(getattr(env, "max_steps", 1))
        return {"states": np.zeros((t, self.state_dim)), "actions": np.zeros(t, int),
                "rewards": np.zeros(t), "old_log_probs": np.zeros(t),
                "steps": t, "total_ret": 0.0}

    def train_batch(self, states, actions, rewards, old_log_probs, **kw):
        return {"policy_loss": 0.25, "value_loss": 0.5}

    def greedy_action(self, state, mask=None):
        if self.factor is not None:             # 副本：返回本快照对应的因子
            return self._idx(self.factor)
        i = min(self.plan_idx, len(self.plan) - 1)
        self.plan_idx += 1
        return self._idx(self.plan[i])

    def _idx(self, factor):
        return int(_FACTOR_INDEX[factor])

    def __deepcopy__(self, memo):
        _COPY_N[0] += 1
        new = _ScriptedAgent(self.state_dim, self.n_actions, self.plan)
        new.plan_idx = self.plan_idx
        new.factor = self.plan[min(_COPY_N[0], len(self.plan)) - 1]
        return new


class _Lr:
    def __init__(self, lr=3e-3):
        self.lr = float(lr)


_FACTOR_INDEX: dict = {}


def _run_scripted(df, mat, plan, episodes=2, **cfg_over):
    """用脚本化智能体跑一次 train_factor_miner（列顺序即因子索引）。"""
    import drl.factor_miner as fm_mod
    _FACTOR_INDEX.clear()
    _FACTOR_INDEX.update({c: i for i, c in enumerate(mat.columns)})
    _COPY_N[0] = 0
    _PLAN[:] = list(plan)
    cfg = {"episodes": episodes, "n_episodes": 1, "ppo_epochs": 1,
           "mini_batch_size": 8, "max_steps": 1, "ic_window": 30, "seed": 42,
           "fitness_mode": "net", "cost_per_turn": 0.0,
           "net_fitness_scale": 500.0}
    cfg.update(cfg_over)
    real = fm_mod.ACAgent
    fm_mod.ACAgent = _ScriptedAgent
    try:
        return fm_mod.train_factor_miner(df, mat=mat, cfg=cfg)
    finally:
        fm_mod.ACAgent = real
        _PLAN.clear()


def test_train_factor_miner_switch_new_picks_consistent_old_picks_single_window():
    """端到端 A/B（同一个开关、同一份数据、同一种子）：

      robust_select=False（旧口径）⇒ 部署配方 = spike（单窗为王）
      robust_select=True （新口径）⇒ 部署配方 = steady（各窗一致）
    """
    df, mat, _nt, _nv = build_market()
    mat2 = mat[["spike", "steady"]]
    old = _run_scripted(df, mat2, ("spike", "steady"), robust_select=False)
    new = _run_scripted(df, mat2, ("spike", "steady"), robust_select=True)

    assert old["selected_factors"] == ["spike"], old["selected_factors"]
    assert new["selected_factors"] == ["steady"], new["selected_factors"]
    # 旧口径下选择口径 == 旧口径（开关回退必须逐位退回旧行为）
    assert old["meta"]["robust_select"]["decision"] == "legacy"
    assert all(c["robust_score"] == c["legacy_fitness"]
               for c in old["meta"]["robust_select"]["candidates"])
    # 新口径：默认统计量（min）下，胜出者的稳健分 == 其子窗分的最小值（明细可核对）
    rs = new["meta"]["robust_select"]
    assert rs["stat"] == "min" and rs["applied"] is True
    assert min(rs["winner_sub_scores"]) == rs["winner_robust_score"]
    assert all(s > 0 for s in rs["winner_sub_scores"]), rs["winner_sub_scores"]


def test_train_factor_miner_no_degradation_end_to_end():
    """不得退化（端到端）：各子窗一致且更好的 perfect 在两口径下都被选中。"""
    df, mat, _nt, _nv = build_market()
    for robust in (False, True):
        res = _run_scripted(df, mat, ("perfect", "steady"), robust_select=robust)
        assert res["selected_factors"] == ["perfect"], (robust, res["selected_factors"])


def test_train_factor_miner_reports_legacy_vs_robust_disagreement():
    """meta 可观测性：新口径必须能看出"与旧口径的分歧"（便于报告核对）。"""
    df, mat, _nt, _nv = build_market()
    mat2 = mat[["spike", "steady"]]
    res = _run_scripted(df, mat2, ("spike", "steady"), robust_select=True)
    rs = res["meta"]["robust_select"]
    assert rs["legacy_vs_robust_same_episode"] is False, rs
    assert rs["legacy_pick"]["episode"] == 1, rs["legacy_pick"]    # spike（旧口径）
    assert rs["winner_episode"] == 2, rs                            # steady（新口径）
    assert rs["legacy_pick"]["robust_score"] < rs["winner_robust_score"]
    assert len(rs["candidates"]) == 2
    for c in rs["candidates"]:
        assert len(c["sub_scores"]) == c["k_used"] == 4
        assert c["selected"] and c["bars_per"]
    # history 语义不变：fitness/best_fitness 仍是旧口径逐轮值
    assert [h["episode"] for h in res["history"]] == [1, 2]
    assert res["history"][-1]["best_fitness"] == max(h["fitness"] for h in res["history"])
    assert all("robust_score" in h and "sub_min" in h for h in res["history"])


# ===================== 4) 边际门 / 锚点保留 / 契约 =====================

def test_margin_gate_unit():
    """边际门：胜出者需比本轮候选中位高出 ≥ σ 倍标准差（空输入不写 0.0）。"""
    from drl.factor_miner import _margin_gate
    field = [-1.0, -1.0, 1.0, 1.0]          # 中位 0、总体 σ = 1.0
    # 明显胜出：胜出者 2.0 ⇒ 实得 2.0 ≥ 需 1.0 → 通过
    g = _margin_gate(2.0, field)
    assert g["passed"] is True and g["median"] == 0.0
    assert g["std"] == pytest.approx(1.0) and g["required"] == pytest.approx(1.0)
    assert g["actual"] == pytest.approx(2.0) and g["n"] == 4
    # 恰好等于门限（1σ）也必须通过（判定用 >=，不留浮点抖动）
    assert _margin_gate(1.0, field)["passed"] is True
    # 只是"这一批里的最大值"：0.5σ ⇒ 不通过
    assert _margin_gate(0.5, field)["passed"] is False
    # 全场同分（σ=0）⇒ 没有任何可区分的胜出者
    assert _margin_gate(0.5, [0.5, 0.5, 0.5])["passed"] is False
    # 胜出者低于中位（负边际）⇒ 不通过
    assert _margin_gate(-2.0, field)["passed"] is False
    # 空输入 ⇒ 全 nan + 不通过（绝不写 0.0 冒充"刚好达标"）
    empty = _margin_gate(1.0, [])
    assert empty["passed"] is False and empty["n"] == 0
    assert all(np.isnan(empty[k]) for k in ("median", "std", "required", "actual"))
    # 2 个候选时 σ == |best−median|（数学恒等，浮点容差保证不抖动）
    for a, b in ((3.0, -1.0), (-0.5, -2.5), (1e-3, 0.0)):
        g2 = _margin_gate(max(a, b), [a, b])
        assert g2["passed"] is True, (a, b, g2)


def test_margin_gate_keeps_incumbent_and_reports():
    """边际门未通过 + 有在训锚点 ⇒ **本轮不换配方**（返回锚点模型/配方）。

    构造：episodes=1（只有一个候选 ⇒ σ=0 ⇒ 无显著胜出者），第二段把第一段训练出的
    模型当 base_agent 传入 ⇒ 必须走 incumbent 分支。
    """
    from drl.factor_miner import train_factor_miner
    df, mat, _nt, _nv = build_market()
    mat2 = mat[["spike", "steady"]]
    cfg = {"episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
           "max_steps": 1, "ic_window": 30, "seed": 42,
           "robust_select": True,       # 机制默认关闭（2026-10-12 裁定），测机制须显式开启
           "fitness_mode": "net", "cost_per_turn": 0.0, "net_fitness_scale": 500.0}
    first = train_factor_miner(df, mat=mat2, cfg=cfg)
    res = train_factor_miner(df, mat=mat2, cfg={**cfg, "base_agent": first["agent"]})
    rs = res["meta"]["robust_select"]
    assert rs["margin_passed"] is False and rs["rejected_by_margin"] is True, rs
    assert rs["decision"] == "incumbent_no_margin", rs
    assert res["agent"] is first["agent"], "未通过边际门时必须返回锚点模型本体"
    assert rs["incumbent"] is not None and rs["incumbent"]["selected"], rs["incumbent"]
    assert rs["round_fitness_source"] == "incumbent"
    assert res["history"][-1]["best_fitness"] == rs["round_fitness"]
    assert res["history"][-1].get("robust_rejected") is True
    # 无锚点时同一输入仍然给出可用配方（否则 from-scratch 轮无法启动）
    assert first["meta"]["robust_select"]["decision"] == "winner_no_anchor"


def test_robust_select_return_contract_backward_compatible():
    """返回契约向后兼容：既有键一个不少，新增键只加不改。"""
    df, mat, _nt, _nv = build_market()
    res = _run_scripted(df, mat[["spike", "steady"]], ("spike", "steady"))
    for k in ("agent", "history", "selected_factors", "weights", "composite",
              "report", "meta", "position_ratio", "decay", "oos_ret"):
        assert k in res, k
    for k in ("algo", "h", "ic_window", "max_steps", "n_factors", "episodes",
              "n_episodes", "ppo_epochs", "mini_batch_size", "corr_threshold",
              "action_masking", "greedy_evals", "lr_anneal", "train_bars",
              "val_bars", "oos_bars", "elapsed_sec", "fitness_mode", "net_clip",
              "cost_per_turn", "net_fitness_scale", "val_turnover", "val_gross",
              "val_cost", "val_net", "val_rank_ic", "oos_rank_ic", "decay",
              "decay_basis", "decay_reason", "oos_ret", "oos_ret_basis",
              "oos_ret_reason", "oos_gross", "oos_turnover", "position_ratio",
              "robust_select"):
        assert k in res["meta"], k
    assert res["meta"]["position_ratio"] == res["position_ratio"]
    # history 既有键不变（调用方 evolve_engine 读 fitness/best_fitness）
    for k in ("episode", "fitness", "best_fitness", "policy_loss", "value_loss", "steps"):
        assert k in res["history"][-1], k


def test_greedy_fitness_unchanged_legacy_path():
    """`_greedy_fitness` 仍是旧口径（整段验证段 fitness），且与 env 记账逐位一致。"""
    from drl.agent import ACAgent
    from drl.factor_miner import _greedy_eval, _greedy_fitness
    df, mat, _nt, _nv = build_market()
    env, _t = _env_for(df, mat)
    agent = ACAgent(env.state_dim, env.n_actions, hidden=(8, 8), seed=7)
    val = _greedy_fitness(agent, env, True)
    assert val == pytest.approx(env._composite_fitness()), "必须与 env 记账同源"
    ev = _greedy_eval(agent, env, True, robust=False)
    assert ev["applied"] is False and ev["score"] == ev["fitness"]
    assert ev["reason"] and ev["sub_scores"] == []


def test_robust_score_stat_switch_and_bad_input():
    """_robust_score：三种统计量语义 + 非法统计量报错 + 空输入 nan（不写 0.0）。"""
    from drl.factor_miner import _robust_score
    subs = [1.0, 3.0, 2.0, -1.0]
    assert _robust_score(subs, "min") == -1.0
    assert _robust_score(subs, "median") == pytest.approx(1.5)
    assert _robust_score(subs, "mean_minus_lambda_std", 1.0) == pytest.approx(
        float(np.mean(subs) - np.std(subs)))
    assert np.isnan(_robust_score([], "min"))
    assert np.isnan(_robust_score([np.nan, np.inf], "min"))
    with pytest.raises(ValueError):
        _robust_score(subs, "no_such_stat")


def test_deepcopy_snapshot_isolation_still_works():
    """最佳模型快照仍用 deepcopy（不因新增缓存字段而变胖/共享）。"""
    df, mat, _nt, _nv = build_market()
    env, _t = _env_for(df, mat)
    env._selected = [0]
    env._t = 300
    env._composite_parts()
    assert env._combo_cache, "组合缓存应被填充"
    env.reset()
    assert env._combo_cache == {} and env._fitness_cache == {}, "reset 必须清空两个缓存"
    assert copy.deepcopy(env._combo_cache) == {}


def test_robust_select_default_is_off_and_legacy_path_is_bit_identical():
    """锁定 2026-10-12 裁定：机制**默认关闭**（收益未确证，而收敛代价确定）。

    这条防的是"将来有人无意把默认改回 True"——那时生产会在无声中变慢。
    同时锁住"关闭 = 逐位旧行为"：不传 cfg 时 meta 里 enabled=False、且候选分
    等于旧口径单窗 fitness（score == legacy_fitness）。
    """
    from drl import factor_miner
    from drl.factor_miner import train_factor_miner

    assert factor_miner.ROBUST_SELECT is False, (
        "机制默认必须是关闭：收益未确证（单轮配对 2 好/7 差 p≈0.09），"
        "而边际门不过会丢弃该轮 PPO 权重（ctl 通过率仅 2~5/8）⇒ 确定变慢")

    df, mat, _nt, _nv = build_market()
    # 不传 robust_select ⇒ 走默认（关闭）
    res = train_factor_miner(df, mat=mat[["spike", "steady"]], cfg={
        "episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
        "max_steps": 1, "ic_window": 30, "seed": 7,
        "fitness_mode": "net", "cost_per_turn": 0.0, "net_fitness_scale": 500.0})
    rs = res["meta"]["robust_select"]
    assert rs["enabled"] is False and rs["applied"] is False, rs
    for cand in rs["candidates"]:
        assert cand["robust_score"] == cand["legacy_fitness"], (
            "关闭时必须逐位退回旧口径", cand)
