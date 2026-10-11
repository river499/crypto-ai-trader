"""全局做空 S4：dual_ma 主动开空支持回归测试。"""
import numpy as np
import pandas as pd

from backtest.engine import BacktestConfig, run_backtest
from strategies.dual_ma import DualMAStrategy


def _ctx(price=100.0, position=0.0, fast=11.0, slow=10.0, candles=60):
    return {"symbol": "BTC/USDT", "price": price, "position": position,
            "indicators": {"ma_fast": fast, "ma_slow": slow, "candles_count": candles}}


def _make(short_enabled=False):
    st = DualMAStrategy()
    st.update_params({"fast_period": 10, "slow_period": 30, "size_pct": 0.5,
                      "stop_loss_pct": 0.03, "take_profit_pct": 0.06,
                      "short_enabled": short_enabled})
    st.reset()
    return st


def test_short_disabled_preserves_legacy():
    """short_enabled=False（默认）：空仓 cross_down 不开空（旧行为）。"""
    st = _make(False)
    st.on_candle(_ctx(fast=12.0, slow=11.0))          # 建立 prev
    sig = st.on_candle(_ctx(fast=8.0, slow=11.0))     # cross_down
    assert sig is None
    # 平多路径不受影响
    st2 = _make(False)
    st2.on_candle(_ctx(fast=11.0, slow=10.0))
    sig2 = st2.on_candle(_ctx(position=0.5, fast=8.0, slow=10.0))
    assert sig2 is not None and sig2.side == "sell"


def test_short_open_on_cross_down():
    """short_enabled=True：空仓 cross_down → sell 开空信号。"""
    st = _make(True)
    st.on_candle(_ctx(fast=12.0, slow=11.0))          # prev: fast>=slow
    sig = st.on_candle(_ctx(fast=8.0, slow=11.0))     # cross_down
    assert sig is not None and sig.side == "sell" and "开空" in sig.reason


def test_short_cover_on_cross_up():
    """空头持仓 cross_up → buy 回补（既有 position<=0 分支天然覆盖）。"""
    st = _make(True)
    st._entry_price = 100.0
    st.on_candle(_ctx(fast=9.0, slow=11.0))
    sig = st.on_candle(_ctx(position=-0.5, fast=12.0, slow=11.0))
    assert sig is not None and sig.side == "buy"


def test_short_stop_and_tp_mirrored():
    """空头止损/止盈方向镜像：涨超≥止损 → buy 止损；跌过≤止盈 → buy 止盈。"""
    st = _make(True)
    st._entry_price = 100.0
    st.on_candle(_ctx(fast=12.0, slow=11.0))
    stop = st.on_candle(_ctx(position=-0.5, price=104.0, fast=9.0, slow=11.0))  # +4% ≥ 3%
    assert stop is not None and stop.side == "buy" and "空头止损" in stop.reason
    st2 = _make(True)
    st2._entry_price = 100.0
    st2.on_candle(_ctx(fast=12.0, slow=11.0))
    tp = st2.on_candle(_ctx(position=-0.5, price=93.0, fast=9.0, slow=11.0))    # -7% ≤ -6%
    assert tp is not None and tp.side == "buy" and "空头止盈" in tp.reason


def test_protective_levels_short_direction():
    """空头 protective_levels：止损在上方、止盈在下方。"""
    st = _make(True)
    st._entry_price = 100.0
    lv = st.protective_levels(_ctx(position=-0.5, price=100.0))
    assert lv is not None and lv["stop"] > 100.0 > lv["take_profit"]


def test_backtest_short_e2e():
    """E2E：dual_ma + contract_short + short_enabled → 产生开空成交（sell 入场）。"""
    rng = np.random.default_rng(11)
    n = 400
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    px = 100 * np.exp(np.cumsum(rng.normal(scale=0.008, size=n)))
    df = pd.DataFrame({"open": px * 0.999, "high": px * 1.003, "low": px * 0.997,
                       "close": px, "volume": np.full(n, 2000.0)}, index=idx)
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="15m", strategy_name="dual_ma",
                         strategy_params={"fast_period": 8, "slow_period": 21,
                                          "short_enabled": True},
                         start_cash=10000.0, fee_rate=0.0005, slippage=0.0005,
                         contract_short=True)
    r = run_backtest(df, cfg, bootstrap=False)
    shorts = [t for t in r["trades"] if t["side"] == "sell" and t.get("pnl", 0) == 0]
    assert len(shorts) > 0, "应产生至少一笔开空成交"
    assert r["metrics"] is not None
