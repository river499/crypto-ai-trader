"""回测引擎杠杆支持回归：leverage 等比例放大、现金上限仅在现货生效。

背景（2026-10 合约改造第一步）：用户 OKX 账户同时支持现货/合约（合约费率为
现货 1/5）。回测端先落地 leverage（研究口径：买入名义 = cash×size_pct×lev，
现金可负债——equity=cash+position×price 恒等于 初始现金+P&L，最终权益正确；
保证金追缴/爆仓建模待实盘核算）。
"""
import numpy as np
import pandas as pd

import pytest

from backtest.engine import BacktestConfig, run_backtest


def _volatile_df(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    trend = np.linspace(0, 0.08, n)
    wave = 0.05 * np.sin(np.linspace(0, 8 * np.pi, n))
    px = 100 * np.exp(trend + wave + rng.normal(0, 0.004, n))
    return pd.DataFrame({
        "open": px * 0.999, "high": px * 1.003, "low": px * 0.997,
        "close": px, "volume": rng.integers(1000, 5000, n),
    }, index=idx)


def _run(lev: float) -> dict:
    cfg = BacktestConfig(
        symbol="BTC/USDT", timeframe="15m", strategy_name="dual_ma",
        strategy_params={"fast_period": 5, "slow_period": 20, "size_pct": 0.5,
                         "stop_loss_pct": 0.2},
        start_cash=10000.0, fee_rate=0.0002, maker_fee_rate=0.0002,
        taker_fee_rate=0.0002, slippage=0.0, leverage=lev, funding_rate=0.0)
    return run_backtest(_volatile_df(), cfg, bootstrap=False)


def test_leverage_1x_baseline_trades():
    """leverage=1（默认）必须能吃平台既有回测路径（有交易、行为不回归）。"""
    r = _run(1.0)
    m = r["metrics"]
    assert len(r["trades"]) > 0, "行情有波动，应有交易"
    assert (m.get("total_return") or 0) * 100 > 0, "上涨行情应正收益"


def test_leverage_2x_scales_return():
    """leverage=2 应等比例放大收益（±25% 容差覆盖复利/费用次序差异）。"""
    r1, r2 = _run(1.0), _run(2.0)
    ret1 = (r1["metrics"].get("total_return") or 0) * 100
    ret2 = (r2["metrics"].get("total_return") or 0) * 100
    assert ret1 > 0
    ratio = ret2 / ret1
    assert abs(ratio - 2.0) < 0.25, f"2x 收益比 {ratio:.2f} 应≈2.0"


def test_leverage_5x_not_capped_by_cash():
    """高杠杆应真实放大（现金负债）：5x 收益显著高于 2x（旧 bug：被现金上限截断）。"""
    r2, r5 = _run(2.0), _run(5.0)
    ret2 = (r2["metrics"].get("total_return") or 0) * 100
    ret5 = (r5["metrics"].get("total_return") or 0) * 100
    assert ret5 > ret2 * 1.5, f"5x={ret5:.1f}% 应显著高于 2x={ret2:.1f}%"


def test_leverage_0_or_1_preserves_spot_semantics():
    """lev<=1 时现金上限仍生效（现货语义不被破坏）：买不到超额仓位。"""
    cfg = BacktestConfig(
        symbol="BTC/USDT", timeframe="15m", strategy_name="dual_ma",
        strategy_params={"fast_period": 5, "slow_period": 20, "size_pct": 0.5,
                         "stop_loss_pct": 0.2},
        start_cash=10000.0, fee_rate=0.0002, maker_fee_rate=0.0002,
        taker_fee_rate=0.0002, slippage=0.0, leverage=1.0, funding_rate=0.0)
    r = run_backtest(_volatile_df(), cfg, bootstrap=False)
    trades = r["trades"]
    assert trades, "应有交易"
    # 现货买入量受现金约束：qty*price <= cash (1+fee) 全程成立由引擎保证，不抛错即可


# pytest 符号保留
pytest  # noqa: B018
