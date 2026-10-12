"""资金费历史序列（funding_series）回测支持测试。

背景（2026-10）：此前回测只能用**常数** `funding_rate`；真实资金费在 -0.1%~+0.3%/8h 间波动
且会翻符号（正=多头付/空头收）。新增 `BacktestConfig.funding_series`（pd.Series，index=结算
时间）替代常数近似，结算仍严格按 8h 边界、有符号。
"""
import numpy as np
import pandas as pd
import pytest

from backtest.engine import BacktestConfig, run_backtest


def _df(n: int = 300, freq: str = "4h") -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-01-01", periods=n, freq=freq)
    close = 100 * np.exp(np.cumsum(rng.normal(scale=0.004, size=n) + 0.0008))  # 轻微上行
    return pd.DataFrame({"open": close, "high": close * 1.003, "low": close * 0.997,
                         "close": close, "volume": rng.integers(100, 900, n).astype(float)},
                        index=idx)


def _run(df, **kw):
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="4h", strategy_name="dual_ma",
                         strategy_params={"fast_period": 2, "slow_period": 6,
                                          "size_pct": 1.0, "stop_loss_pct": 0.30},
                         start_cash=10000.0, fee_rate=0.0, slippage=0.0,
                         intrabar_stops=True, **kw)
    return run_backtest(df, cfg, bootstrap=False)


def _series(df, value) -> pd.Series:
    idx = pd.date_range(df.index[0], df.index[-1], freq="8h")
    return pd.Series(value, index=idx)


def test_constant_series_matches_scalar_funding():
    df = _df()
    scalar = _run(df, funding_rate=0.0001)["metrics"]["total_return"]
    series = _run(df, funding_series=_series(df, 0.0001))["metrics"]["total_return"]
    assert series == pytest.approx(scalar, rel=1e-9, abs=1e-12)


def test_zero_series_equals_no_funding():
    df = _df()
    none = _run(df, funding_rate=0.0)["metrics"]["total_return"]
    zeros = _run(df, funding_series=_series(df, 0.0))["metrics"]["total_return"]
    assert zeros == pytest.approx(none, rel=1e-12, abs=1e-12)


def test_positive_and_negative_series_bracket_no_funding():
    """只做多：正费率=持续付费（更差），负费率=收钱（更好）。"""
    df = _df()
    base = _run(df, funding_rate=0.0)["metrics"]["total_return"]
    pos = _run(df, funding_series=_series(df, 0.0005))["metrics"]["total_return"]
    neg = _run(df, funding_series=_series(df, -0.0005))["metrics"]["total_return"]
    assert neg > base > pos


def test_series_sign_flip_differs_from_constant():
    df = _df()
    idx = pd.date_range(df.index[0], df.index[-1], freq="8h")
    flip = pd.Series([0.0005 if i % 2 == 0 else -0.0005 for i in range(len(idx))], index=idx)
    a = _run(df, funding_rate=0.0005)["metrics"]["total_return"]
    b = _run(df, funding_series=flip)["metrics"]["total_return"]
    assert b != pytest.approx(a, rel=1e-9)


def test_short_series_is_ffilled_then_zeroed():
    """序列短于行情：前半有值、后半 ffill/补 0，不得抛异常。"""
    df = _df()
    short = pd.Series([0.0003], index=[df.index[0]])
    r = _run(df, funding_series=short)
    base = _run(df, funding_rate=0.0)
    assert len(r["trades"]) > 0
    # 单点序列 ffill 到全段 ⇒ 收费贯穿全程，收益必须低于无资金费基线
    assert r["metrics"]["total_return"] < base["metrics"]["total_return"]


def test_config_exposes_funding_series_field():
    cfg = BacktestConfig()
    assert hasattr(cfg, "funding_series") and cfg.funding_series is None


def test_naive_series_with_tz_aware_klines():
    """回归：行情索引 tz-aware(UTC)、资金费序列 tz-naive 时必须能对齐（曾 TypeError）。"""
    df = _df()
    df.index = df.index.tz_localize("UTC")
    idx = pd.date_range(df.index[0].tz_localize(None), df.index[-1].tz_localize(None), freq="8h")
    naive = pd.Series(0.0001, index=idx)
    assert naive.index.tz is None and df.index.tz is not None
    r = _run(df, funding_series=naive)
    assert len(r["trades"]) > 0
    base = _run(df, funding_rate=0.0)
    assert r["metrics"]["total_return"] < base["metrics"]["total_return"]


def test_tz_aware_series_with_naive_klines():
    """反向：序列 tz-aware、行情 tz-naive 也要能对齐。"""
    df = _df()
    idx = pd.date_range(df.index[0], df.index[-1], freq="8h", tz="UTC")
    aware = pd.Series(0.0001, index=idx)
    r = _run(df, funding_series=aware)
    assert len(r["trades"]) > 0
