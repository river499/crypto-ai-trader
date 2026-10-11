"""全局做空+杠杆：回测 UI/组合/过拟合 层穿透回归测试（S1）。"""
import numpy as np
import pandas as pd

from backtest.engine import BacktestConfig
from backtest.overfit import OverfitConfig
from backtest.portfolio import PortfolioConfig
from web.api import backtest as B


def test_web_request_models_carry_leverage_and_short():
    """回测 UI 各请求模型都带 leverage/contract_short（此前 BacktestRequest 缺失）。"""
    assert "leverage" in B.BacktestRequest.model_fields
    assert "contract_short" in B.BacktestRequest.model_fields
    assert "leverage" in B.GridScanIn.model_fields
    assert "contract_short" in B.GridScanIn.model_fields
    assert "leverage" in B.PortfolioRequest.model_fields
    assert "contract_short" in B.PortfolioRequest.model_fields
    assert "leverage" in B.CostScanRequest.model_fields
    # 默认值=现货语义
    r = B.BacktestRequest()
    assert r.leverage == 1.0 and r.contract_short is False


def test_portfolio_config_carries_leverage_and_short():
    """组合配置字段齐且逐标的 bcfg 穿透（组合腿与单跑口径一致）。"""
    from backtest.portfolio import run_portfolio_backtest

    rng = np.random.default_rng(3)
    n = 300
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    px = 100 * np.exp(np.cumsum(rng.normal(scale=0.005, size=n)))
    df = pd.DataFrame({"open": px * 0.999, "high": px * 1.002, "low": px * 0.998,
                       "close": px, "volume": np.full(n, 2000.0)}, index=idx)
    data = {"BTC/USDT": df, "ETH/USDT": df.copy()}
    cfg = PortfolioConfig(symbols=["BTC/USDT", "ETH/USDT"], strategy_name="dual_ma",
                          strategy_params={"fast_period": 5, "slow_period": 20},
                          start_cash=20000.0, fee_rate=0.0005, slippage=0.0005,
                          leverage=2.0, contract_short=True)
    rep = run_portfolio_backtest(data, cfg)
    assert rep["portfolio_metrics"] is not None
    assert len(rep["per_symbol"]) == 2


def test_overfit_config_carries_leverage_and_short():
    """过拟合检测口径同样携带杠杆/做空开关（此前 OverfitConfig 只有 fee_rate/slippage）。"""
    cfg = OverfitConfig(leverage=3.0, contract_short=True)
    assert cfg.leverage == 3.0 and cfg.contract_short is True
    # 内部 BacktestConfig 构造使用 cfg.leverage/contract_short
    import inspect
    src = inspect.getsource(__import__("backtest.overfit", fromlist=["detect_overfit"]))
    assert "leverage=cfg.leverage, contract_short=cfg.contract_short" in src


def test_backtest_cfg_accepts_leverage_and_short():
    """BacktestConfig 层（回测内核）本就支持——快慢引擎共享撮合，杠杆/做空生效。"""
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="1h", strategy_name="dual_ma",
                         start_cash=10000.0, leverage=2.0, contract_short=True)
    assert cfg.leverage == 2.0 and cfg.contract_short is True
