"""资金费结算口径回归测试（R8）。

旧口径：每根 K 线按 8h 档费率收取（15m 即约 32× 超收），且只对多头计费。
R8 修复：每 8h 结算周期只收一次；空头对称——OKX 正资金费=多头付、空头收。
"""
import numpy as np
import pandas as pd

from backtest._matching import run_matching_loop
from backtest.engine import BacktestConfig
from indicators.vectorized import precompute_indicator_series
from strategies.base import Signal, Strategy


class _HoldLong(Strategy):
    name = "hold_long"
    default_params = {}

    def __init__(self):
        super().__init__()
        self._n = 0

    def reset(self):
        super().reset()
        self._n = 0

    def on_candle(self, ctx):
        self._n += 1
        if self._n == 2 and ctx.get("position", 0) == 0:
            return Signal(ctx["symbol"], "buy", size_pct=1.0, strategy=self.name,
                          reason="open")
        return None

    def compute_metrics(self, trades):
        return {}


class _HoldShort(Strategy):
    """contract_short：第 2 根开空并一直持有（正资金费 → 空头应收）。"""
    name = "hold_short"
    default_params = {}

    def __init__(self):
        super().__init__()
        self._n = 0

    def reset(self):
        super().reset()
        self._n = 0

    def on_candle(self, ctx):
        self._n += 1
        if self._n == 2 and ctx.get("position", 0) == 0:
            return Signal(ctx["symbol"], "sell", size_pct=1.0, strategy=self.name,
                          reason="open_short")
        return None

    def compute_metrics(self, trades):
        return {}


def _df() -> pd.DataFrame:
    n = 20
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    px = 100.0
    return pd.DataFrame({
        "open": np.full(n, px), "high": np.full(n, px),
        "low": np.full(n, px), "close": np.full(n, px),
        "volume": np.full(n, 1000.0),
    }, index=idx)


def _run(st: Strategy, contract_short: bool = False) -> dict:
    df = _df()
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="1h", strategy_name=st.name,
                         strategy_params={}, start_cash=10000.0, fee_rate=0.0,
                         slippage=0.0, funding_rate=0.0001,
                         contract_short=contract_short)
    closes = df["close"].to_numpy(float)
    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    vols = df["volume"].to_numpy(float)
    series = precompute_indicator_series(closes, opens, highs, lows, vols,
                                         ma_fast_period=2, ma_slow_period=5)
    st.reset()
    return run_matching_loop(
        data=df, cfg=cfg, strategy=st, closes=closes, opens=opens,
        highs=highs, lows=lows, series=series, need_sr=False,
        sr_series=None, pa_series=None, volumes=vols, record_buy_trades=True)


def test_long_funding_settled_per_8h_not_per_bar():
    """多头持仓 20×1h：资金费只按 8h 边界结算（2 次），而非每根 K 线（20 次）。

    size_pct=1.0 → qty=10000×1.0/100=100；每次结算=|100|×100×0.0001=1.0。
    """
    r = _run(_HoldLong())
    # 旧口径=20×1.0=20.0；新口径=2×1.0=2.0
    assert abs(r["total_fees"] - 2.0) < 1e-6, f"资金费应按 8h 结算(≈2.0)，实际 {r['total_fees']}"
    assert r["total_fees"] < 5.0, "绝不应退化为每根K线计费"


def test_short_receives_positive_funding():
    """做空持仓：正资金费=多头付、空头收 → 现金应增加（旧口径空头完全豁免）。"""
    r = _run(_HoldShort(), contract_short=True)
    # 开空收 proceeds=100×100=10000（cash 20000）+ 资金费收入 2×1.0 = 20002
    assert r["cash"] > 10000.0, f"空头应收正资金费，现金应>初始: {r['cash']}"
    assert abs(r["cash"] - (20000.0 + 2.0)) < 1e-6, f"应收 2 次×1.0（开空收 10000+资金费2）: {r['cash']}"
