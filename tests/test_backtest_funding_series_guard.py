"""回归：向量回测引擎必须能接**真实资金费序列**（pandas Series）。

2026-10-22 发现的内核 bug：`backtest/fast_engine.py` 用
`not getattr(cfg, "funding_series", None)` 判空 ⇒ pandas Series 真值不明确 ⇒
`ValueError: The truth value of a Series is ambiguous` ⇒ **向量引擎根本无法使用
真实资金费**（事件引擎 engine.py 用 `is None` 躲过了）。
这正是 docs/LIVE_READINESS.md GAP-04「真实成本口径」一直接不上的真实根因。
"""
import pandas as pd
import pytest

from backtest.engine import BacktestConfig
from backtest.fast_engine import _has_funding_series, run_backtest_fast


def _df(n=200):
    import numpy as np
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.normal(0, 0.2, n))
    return pd.DataFrame({
        "open": close, "high": close + 0.3, "low": close - 0.3,
        "close": close, "volume": 1000.0}, index=idx)


def _fund_series(n=200):
    idx = pd.date_range("2026-01-01", periods=n, freq="8h", tz="UTC")
    return pd.Series([0.0001] * len(idx), index=idx)


def test_has_funding_series_handles_series_list_none():
    cfg_none = BacktestConfig(symbol="BTC/USDT", timeframe="1h")
    assert _has_funding_series(cfg_none) is False
    cfg_list = BacktestConfig(symbol="BTC/USDT", timeframe="1h", funding_series=[0.1])
    assert _has_funding_series(cfg_list) is True
    cfg_series = BacktestConfig(symbol="BTC/USDT", timeframe="1h", funding_series=_fund_series())
    assert _has_funding_series(cfg_series) is True
    cfg_empty = BacktestConfig(symbol="BTC/USDT", timeframe="1h", funding_series=pd.Series(dtype=float))
    assert _has_funding_series(cfg_empty) is False


def test_fast_engine_accepts_real_funding_series():
    """修复前：ValueError（Series 真值不明确）⇒ 整个回测崩掉。"""
    df = _df()
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="1h", strategy_name="dual_ma",
                         funding_series=_fund_series(), leverage=3.0, contract_short=True)
    out = run_backtest_fast(df, cfg)
    assert "metrics" in out
    m = out["metrics"]
    assert "funding_paid" in m, "合约口径必须报出资金费累计"
    assert m["total_trades"] >= 0


def test_event_engine_accepts_real_funding_series():
    """事件引擎此前用 `is None` 是安全的，顺带锁住不回归。"""
    df = _df()
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="1h", strategy_name="dual_ma",
                         funding_series=_fund_series(), leverage=3.0, contract_short=True)
    from backtest.engine import run_backtest
    out = run_backtest(df, cfg)
    assert "metrics" in out


@pytest.mark.parametrize("series_len", [0, 5, 200])
def test_no_crash_regardless_of_series_length(series_len):
    df = _df(120)
    s = pd.Series([0.0001] * series_len,
                  index=pd.date_range("2026-01-01", periods=max(series_len, 1),
                                      freq="8h", tz="UTC")[:series_len])
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="1h", strategy_name="dual_ma",
                         funding_series=s)
    out = run_backtest_fast(df, cfg)
    assert "metrics" in out
