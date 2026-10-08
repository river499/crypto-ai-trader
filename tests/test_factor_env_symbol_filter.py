"""限本标挖掘回归：FactorMiningEnv 按 symbol 过滤动作空间，配方 100% 单标可部署。

背景（2026-10 架构决策）：多标挖因子的配方混入他标列（实测 BTC 配方 66%
权重是他标），单标部署剥前缀丢弃 → 组合因子只剩 1/3 权重 → combo 大亏。
修复：挖掘端限本标列（symbol 参数过滤动作空间），配方从源头保证可部署。
"""
import numpy as np
import pandas as pd


def _mat(n: int = 400, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    cols = ["BTC/USDT/adx_14", "BTC/USDT/mom_7", "ETH/USDT/adx_14",
            "ETH/USDT/mom_7", "rel_mom10"]
    return pd.DataFrame(rng.normal(0, 1, (n, len(cols))), index=idx, columns=cols)


def _close(n: int = 400, seed: int = 2) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    return pd.Series(100 + np.cumsum(rng.normal(0, 0.5, n)), index=idx)


def test_symbol_filters_action_space():
    from drl.factor_env import FactorMiningEnv, _FEAT_PER_FACTOR
    env = FactorMiningEnv(_mat(), _close(), symbol="BTC/USDT")
    # 只保留本标列（剥前缀），rel/他标列排除
    assert env.cols == ["adx_14", "mom_7"]
    assert env.n_factors == 2
    # 动作空间/状态维度与过滤后一致
    assert env.state_dim == 2 * _FEAT_PER_FACTOR + 2


def test_no_symbol_keeps_full_matrix():
    from drl.factor_env import FactorMiningEnv
    env = FactorMiningEnv(_mat(), _close())
    assert len(env.cols) == 5  # 全列（旧行为）


def test_precomputed_ics_sliced_with_mat():
    from drl.factor_env import FactorMiningEnv
    rng = np.random.default_rng(3)
    mat = _mat()
    ics = pd.DataFrame(rng.normal(0, 1, mat.shape), index=mat.index, columns=mat.columns)
    env = FactorMiningEnv(mat, _close(), symbol="ETH/USDT", precomputed_ics=ics)
    assert env.cols == ["adx_14", "mom_7"]
    assert list(env._ics.columns) == ["adx_14", "mom_7"], "IC 列须随 mat 同步过滤"
    assert env._ics.shape[1] == 2


def test_symbol_prefixed_recipe_deploys_own_only():
    """模拟训练端产物：限本标后配方键无前缀 → 部署端裸键透传可用。"""
    from factors.engine import compute_factor_matrix
    from factors.mining import composite_factor
    rng = np.random.default_rng(4)
    n = 500
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    c = pd.Series(100 + np.cumsum(rng.normal(0, 0.5, n)), index=idx)
    df = pd.DataFrame({"open": c * 0.998, "high": c * 1.005, "low": c * 0.995,
                       "close": c, "volume": rng.integers(1000, 5000, n)})
    w = {"adx_14": 0.5, "mom_7": 0.3}  # 限本标后的裸配方
    mat = compute_factor_matrix(df, keys=list(w))
    combo = composite_factor(mat, w, method="ic", z_mode="expanding")
    assert combo.notna().sum() > 100, "裸配方应能单标合成"
