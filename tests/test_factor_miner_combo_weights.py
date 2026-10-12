"""P0 回归：`_combo_weights` 的入参契约（因子**名**）+ 端到端冒烟（2026-10）。

事故（飞改动，未进 HEAD）：`_combo_weights` 里两行对 `i` 的假设互相矛盾 ——
`env.cols.index(i)` 把 `i` 当**因子名**，而 `weights[env.cols[i]]` 把 `i` 当**下标**
⇒ `TypeError: list indices must be integers or slices, not str`，而该函数在训练主循环里
**每轮每个候选都会调**（`_greedy_eval`）⇒ 只要跑到第一次候选评估就崩。

本文件锁定三件事（缺一不可，单测 helper 兜不住"主循环里每轮必调"的错）：
1. **名字入参**：`info["selected"]`（因子名列表）⇒ 不抛、返回键 == 这些名字、顺序一致；
2. **一致性**：用返回的权重重建的组合因子必须与 `env._combo_at_decision()`（决策时点组合）
   逐位相同；且与 `_fm_finalize` 的内部算式同源（同一份权重产生同一份 combo）；
3. **端到端冒烟**：最小 `train_factor_miner`（1 episode）真的跑通（不抛、有配方、有台账）。
另外钉住"传下标必须**立刻报错**"（名字是唯一契约，别让下标静默算错）。
"""
import numpy as np
import pytest

from drl import trials_ledger as tl
from drl.factor_env import FactorMiningEnv
from drl.factor_miner import _combo_weights, train_factor_miner
from factors.mining import composite_factor
from tests.test_drl_optimizations import _directional_fixture


def _env(df, mat, max_steps: int = 2, t: int = 300) -> FactorMiningEnv:
    from drl.factor_miner import _fm_prepare_data
    prep = _fm_prepare_data(df, mat, 1, 30, 0.6, 0.2)
    env = FactorMiningEnv(prep["mat"], prep["close"], h=1, ic_window=30,
                          max_steps=max_steps, train_ratio=0.6, val_ratio=0.2, seed=1,
                          precomputed_ics=prep["ics_raw"], precomputed_icir=prep["icir"],
                          precomputed_z=prep["z_exp"], use_action_mask=True,
                          fitness_mode="net", cost_per_turn=0.002,
                          net_fitness_scale=500.0)
    env._t = int(t)
    return env


def test_combo_weights_accepts_factor_names_and_returns_them():
    """P0 核心：入参是**因子名**列表 ⇒ 不抛，键 == 名字且顺序一致。"""
    df, mat, _ics = _directional_fixture(n=600)
    env = _env(df, mat)
    names = [env.cols[0], env.cols[1]]              # 与 info["selected"] 同形（名字）
    w = _combo_weights(env, names)                  # 事故点：这里曾 TypeError
    assert isinstance(w, dict) and list(w) == names, w
    assert all(isinstance(k, str) and isinstance(v, float) for k, v in w.items())
    # 名字与下标一一对应：env.cols.index(name) 就是该因子的列位置
    for nm in names:
        assert env.cols.index(nm) >= 0
    # 空选择 ⇒ 空权重（不抛）
    assert _combo_weights(env, []) == {} and _combo_weights(env, None) == {}


def test_combo_weights_rejects_indices_loudly():
    """下标不是契约：传整数必须**立刻报错**（而不是静默算错权重）。"""
    df, mat, _ics = _directional_fixture(n=600)
    env = _env(df, mat)
    with pytest.raises(ValueError):
        _combo_weights(env, [0, 1])


def test_weights_rebuild_env_combo_bit_identical():
    """一致性：用 `_combo_weights` 的权重重建的 combo == env 决策时点 combo（逐位）。"""
    df, mat, _ics = _directional_fixture(n=600)
    env = _env(df, mat)
    env._selected = [0, 1]
    names = [env.cols[i] for i in env._selected]
    w = _combo_weights(env, names)
    combo_env = env._combo_at_decision()            # env 内部记账（带 z_map 预计算）
    combo_re = composite_factor(env.mat, w, method="ic", z_mode="expanding")
    assert len(combo_env) == len(combo_re)
    assert float(np.nanmax(np.abs(combo_env.to_numpy() - combo_re.to_numpy()))) == 0.0


def test_weights_match_factor_env_internal_formula():
    """权重算式与 factor_env 的权重逐位同式（同一 IC 源、同一 1e-6 阈值、同一兜底）。"""
    df, mat, _ics = _directional_fixture(n=600)
    env = _env(df, mat)
    env._selected = [0, 1]
    names = [env.cols[i] for i in env._selected]
    w = _combo_weights(env, names)
    for i in env._selected:
        ic = env._ics_arr[env._t, i]
        ic = 0.0 if ic != ic else ic
        assert w[env.cols[i]] == float(ic if abs(ic) > 1e-6 else 0.01)


def test_minimal_train_smoke_end_to_end(tmp_path):
    """端到端冒烟：最小训练（1 episode）必须真的跑通（主循环每轮都调 `_combo_weights`）。

    这类"训练主循环里每轮必调"的函数出错，只有端到端冒烟能兜住。
    """
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg={
        "episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
        "max_steps": 2, "ic_window": 30, "seed": 5, "fitness_mode": "net",
        "cost_per_turn": 0.002, "net_fitness_scale": 500.0,
        "trials_ledger_path": str(p), "round_no": 1,
        "symbol": "BTC/USDT", "timeframe": "4h"})
    assert res["selected_factors"], "最小训练必须选出配方"
    assert list(res["weights"]) == list(res["selected_factors"])
    rows = tl.read_records(p)
    assert {r["stage"] for r in rows} == {"episode", "select", "report", "oos"}
    for r in rows:
        if r["stage"] in ("episode", "select", "report", "oos"):
            assert tl.weights_status(r)[0] == tl.WEIGHTS_OK, (r["stage"], r)


def test_incumbent_path_also_produces_weights(tmp_path):
    """保留锚点分支（边际门未过）也要有权重、且与最终返回的配方一致。"""
    from drl.factor_miner import train_factor_miner as t2
    df, mat, _ics = _directional_fixture(n=600)
    mat2 = mat[["fwd_pos", "fwd_neg"]]
    cfg = {"episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
           "max_steps": 1, "ic_window": 30, "seed": 42, "robust_select": True,
           "fitness_mode": "net", "cost_per_turn": 0.0, "net_fitness_scale": 500.0,
           "round_no": 7, "symbol": "BTC/USDT", "timeframe": "4h"}
    p = tmp_path / "t.jsonl"
    first = t2(df, mat=mat2, cfg={**cfg, "trials_ledger_path": str(p)})
    res = t2(df, mat=mat2, cfg={**cfg, "round_no": 8, "base_agent": first["agent"],
                                "trials_ledger_path": str(p)})
    assert res["meta"]["robust_select"]["rejected_by_margin"] is True, "本用例要覆盖保留锚点分支"
    rows = tl.read_records(p)
    sel = [r for r in rows if r["stage"] == "select" and r["round_no"] == 8]
    assert sel and sel[0]["candidate_id"] == "incumbent"
    assert sel[0]["decision"] == "chosen"
    assert sel[0]["factors"] == list(res["selected_factors"])
    assert list(sel[0]["weights"]) == list(res["selected_factors"])
    assert tl.weights_status(sel[0])[0] == tl.WEIGHTS_OK
    # v2 补全：本分支的曲线数字来自**锚点复评**（另一个决策时点）⇒ 锚点侧的
    # factors/weights/decision_t 也必须落盘，否则这一轮只有 deployed_* 可复现
    assert sel[0]["incumbent_factors"] and sel[0]["incumbent_weights"]
    assert list(sel[0]["incumbent_weights"]) == list(sel[0]["incumbent_factors"])
    assert isinstance(sel[0]["incumbent_decision_t"], int)
    assert tl.weights_status({**sel[0], "factors": sel[0]["incumbent_factors"],
                              "weights": sel[0]["incumbent_weights"]})[0] == tl.WEIGHTS_OK
    # 锚点复评与最终部署是**两次不同决策**：时点/权重允许不同，但都必须是合法配方
    assert set(sel[0]["incumbent_factors"]) == set(sel[0]["factors"]), (
        "同一份锚点模型在两次 greedy 上应选出同一批因子（时点不同、IC 权重可不同）")
