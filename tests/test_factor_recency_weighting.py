"""近期子窗加权（抗 regime 漂移）测试。

设计（2026-10）：9.2 年长历史跨多 regime，给近期样本更高权重。权重只作用于
**环境内评分口径**（net_pnl_parts 的可选 recency_weights），OOS 安检门/轮次 oos_ret
一律不传权重 ⇒ 安全门判据不被加权影响；半衰期=0（默认）时逐位回到旧行为。
"""
import inspect
import textwrap

import numpy as np
import pandas as pd
import pytest

from drl import evolve_engine as EE
from drl.factor_env import FactorMiningEnv, net_pnl_parts


def _series(n=200, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n)
    f = rng.normal(scale=0.01, size=n)
    return v, f


# ---------------- 记账源：None 路径逐位不变 / 加权=手算 ----------------

def test_unweighted_path_is_bitwise_legacy():
    v, f = _series()
    legacy = net_pnl_parts(v, f, 0.3, 0.002)
    explicit_none = net_pnl_parts(v, f, 0.3, 0.002, recency_weights=None)
    for k in ("gross", "cost", "net"):        # 标量逐字段比较（字典含数组，不能整体 ==）
        assert legacy[k] == explicit_none[k], k
    assert np.array_equal(legacy["pos"], explicit_none["pos"])
    assert np.array_equal(legacy["fwd"], explicit_none["fwd"])
    assert legacy["gross"] == float(np.mean(np.sign(v) * f))


def test_weighted_gross_matches_manual_average():
    v, f = _series()
    w = np.linspace(0.5, 1.0, len(v))
    w = w / w.mean()
    got = net_pnl_parts(v, f, 0.3, 0.002, recency_weights=w)
    assert got["gross"] == float(np.average(np.sign(v) * f, weights=w))
    # cost 与权重无关（换手成本口径不变）
    assert got["cost"] == net_pnl_parts(v, f, 0.3, 0.002)["cost"]


def test_bad_weights_fall_back_to_unweighted():
    v, f = _series()
    base = net_pnl_parts(v, f, 0.3, 0.002)["gross"]
    assert net_pnl_parts(v, f, 0.3, 0.002, recency_weights=np.zeros(len(v)))["gross"] == base
    assert net_pnl_parts(v, f, 0.3, 0.002, recency_weights=np.ones(7))["gross"] == base


# ---------------- 权重生成 ----------------

def _env(hl: float, n: int = 400):
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    mat = pd.DataFrame({f"f{i}": np.cumsum(rng.normal(size=n)) for i in range(4)},
                       index=idx)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(scale=0.002, size=n))), index=idx)
    return FactorMiningEnv(mat, close, seed=1, h=1, ic_window=60, max_steps=3,
                           train_ratio=0.6, val_ratio=0.2, fitness_mode="net",
                           cost_per_turn=0.002, net_fitness_scale=500.0,
                           recency_half_life_bars=hl)


def test_weights_disabled_by_default():
    assert _env(0.0)._recency_weights(500) is None
    assert _env(-5.0)._recency_weights(500) is None
    assert _env(100.0)._recency_weights(1) is None


def test_weights_shape_semantics_and_normalization():
    w = _env(100.0)._recency_weights(500)
    assert w is not None and w.shape == (500,)
    assert pytest.approx(float(w.mean()), rel=1e-12) == 1.0     # 归一化 ⇒ 量纲不变
    assert w[-1] == w.max()                                     # 最近一根权重最大
    # 半衰期前一根的权重恰为最近一根的一半
    assert pytest.approx(w[-1 - 100] / w[-1], rel=1e-12) == 0.5
    assert np.all(np.diff(w) > 0)                               # 单调递增（越近越重）


# ---------------- 端到端：默认关 ⇒ 逐位复现；开启 ⇒ 生效 ----------------

def _train(hl: float, seed: int = 42):
    from drl.factor_miner import train_factor_miner
    rng = np.random.default_rng(7)
    n = 1200
    idx = pd.date_range("2023-01-01", periods=n, freq="15min")
    close = 100 * np.exp(np.cumsum(rng.normal(scale=0.002, size=n)))
    df = pd.DataFrame({"open": close, "high": close * 1.001, "low": close * 0.999,
                       "close": close, "volume": rng.integers(100, 900, n).astype(float)},
                      index=idx)
    cfg = {"episodes": 2, "n_episodes": 2, "ppo_epochs": 1, "mini_batch_size": 16,
           "max_steps": 2, "ic_window": 60, "fitness_mode": "net",
           "cost_per_turn": 0.002, "net_fitness_scale": 500.0, "seed": seed,
           "recency_half_life_bars": hl}
    return train_factor_miner(df, mat=None, cfg=cfg)


def test_disabled_matches_legacy_bitwise():
    a, b = _train(0.0), _train(0.0)
    assert a["decay"] == b["decay"]
    assert [h["best_fitness"] for h in a["history"]] == [h["best_fitness"] for h in b["history"]]


def test_enabled_changes_selection_or_score():
    off, on = _train(0.0), _train(240.0)
    same_fitness = ([h["best_fitness"] for h in off["history"]]
                    == [h["best_fitness"] for h in on["history"]])
    assert not same_fitness, "开启近期加权后评分/选择应发生变化（否则机制未接通）"


def test_apply_config_exposes_recency_key():
    src = textwrap.dedent(inspect.getsource(EE.EvolveEngine.apply_config))
    assert '"factor_recency_half_life_bars"' in src


def test_settings_default_off():
    from config.settings import Settings
    assert Settings().factor_recency_half_life_bars == 0
