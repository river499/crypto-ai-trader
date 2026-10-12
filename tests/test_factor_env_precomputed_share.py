"""长历史挖掘效率：env 预计算共享（训练段相关矩阵 + 换手率）的等价性与守卫。

背景（2026-10）：FactorMiningEnv 每个实例都会算 mat.iloc[:n_train].corr()（10 年 15m
≈350k 行时 0.53s）与 31 列 factor_turnover（约 0.2s）。两者只依赖 mat 列与切分点，
8 轮 × 8 worker = 64 个 env 完全重复 ⇒ 调用方预计算一次共享。
本测试确保：共享路径与原自算路径**逐位一致**，且守卫能识别口径不符并回退自算。
"""
import numpy as np
import pandas as pd
import pytest

from drl.factor_env import FactorMiningEnv, split_bounds


def _mat(n: int = 400, cols=("f1", "f2", "f3", "f4"), seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    px = 100 * np.exp(np.cumsum(rng.normal(scale=0.002, size=n)))
    data = {"close": px}
    for c in cols:
        data[c] = np.cumsum(rng.normal(size=n))
    return pd.DataFrame(data, index=idx)


def _env(mat, close, **kw):
    base = dict(seed=1, use_action_mask=True, h=1, ic_window=60, max_steps=3,
                train_ratio=0.6, val_ratio=0.2, fitness_mode="ic")
    base.update(kw)
    return FactorMiningEnv(mat, close, **base)


def _precompute(mat):
    b = split_bounds(len(mat), 0.6, 0.2, False)
    return (mat.iloc[:int(b["n_train"])].corr().to_numpy(),
            int(b["n_train"]),
            np.asarray([__import__("factors.analysis", fromlist=["x"]).factor_turnover(mat[c])
                        for c in mat.columns]))


def test_shared_corr_and_turnover_bitwise_identical():
    mat = _mat()
    close = mat["close"]
    corr, n_train, turnover = _precompute(mat)
    plain = _env(mat, close)
    shared = _env(mat, close, precomputed_corr=corr, precomputed_corr_n_train=n_train,
                  precomputed_turnover=turnover)
    assert np.array_equal(plain._corr, shared._corr, equal_nan=True)
    assert np.array_equal(plain._turnover, shared._turnover, equal_nan=True)


def test_shared_subset_matches_when_symbol_filtered():
    """symbol 过滤后 only 本标列保留：共享的整表 corr/turnover 必须按 kept_pos 同步切片。"""
    bare = _mat()
    mat = bare.copy()
    mat.columns = [f"BTC/USDT/{c}" if c != "close" else "close" for c in mat.columns]
    extra = bare[["f1", "f2"]].rename(columns={"f1": "ETH/USDT/f1", "f2": "ETH/USDT/f2"})
    mat = pd.concat([mat, extra], axis=1)
    close = mat["close"]
    corr, n_train, turnover = _precompute(mat)
    symbol = "BTC/USDT"
    plain = _env(mat, close, symbol=symbol)
    shared = _env(mat, close, symbol=symbol, precomputed_corr=corr,
                  precomputed_corr_n_train=n_train, precomputed_turnover=turnover)
    assert plain.n_factors == shared.n_factors == 4          # 只有本标 4 列
    assert np.array_equal(plain._corr, shared._corr, equal_nan=True)
    assert np.array_equal(plain._turnover, shared._turnover, equal_nan=True)


def test_mismatched_n_train_falls_back_to_self_compute():
    """切分点不一致（口径漂移）⇒ 忽略共享值，回退自算，结果与纯自算一致。"""
    mat = _mat()
    close = mat["close"]
    corr, n_train, turnover = _precompute(mat)
    plain = _env(mat, close)
    wrong = _env(mat, close, precomputed_corr=corr, precomputed_corr_n_train=n_train + 50,
                 precomputed_turnover=turnover)
    assert np.array_equal(plain._corr, wrong._corr, equal_nan=True)
    # 维度不符的 turnover 同样回退
    bad_to = _env(mat, close, precomputed_turnover=np.zeros(2))
    assert np.array_equal(plain._turnover, bad_to._turnover, equal_nan=True)


def test_nested_ignores_shared_corr():
    """nested 四段分割下训练段口径不同，共享 corr 必须被忽略（安全守卫）。"""
    mat = _mat(n=1200)
    close = mat["close"]
    corr, n_train, turnover = _precompute(mat)
    kw = dict(nested=True, select_ratio=0.1, report_ratio=0.05, train_eval_ratio=0.15)
    plain = _env(mat, close, **kw)
    shared = _env(mat, close, precomputed_corr=corr, precomputed_corr_n_train=n_train,
                  precomputed_turnover=turnover, **kw)
    assert np.array_equal(plain._corr, shared._corr, equal_nan=True)


def test_prepare_data_exposes_shareable_artifacts():
    """_fm_prepare_data 产出 corr_train/turnover，形状与列数一致（供全部 env 共享）。"""
    from drl.factor_miner import _fm_prepare_data
    mat = _mat(n=600)
    df = mat.rename(columns={"close": "close"})
    prep = _fm_prepare_data(df, mat.drop(columns=["close"]), h=1, ic_window=60,
                            train_ratio=0.6, val_ratio=0.2)
    k = prep["mat"].shape[1]
    assert prep["corr_train"].shape == (k, k)
    assert prep["turnover"].shape == (k,)


@pytest.mark.parametrize("n", [400])
def test_env_construction_still_rejects_short_data(n):
    with pytest.raises(ValueError):
        _env(_mat(n=40), _mat(n=40)["close"])
