"""Round 3 回归：ATR 风控在实盘必须真的生效且与回测同口径（R3-11）。

背景：实盘策略的 `ctx["indicators"]` 来自 `IncrIndicators.snapshot()`，它不含 `atr_pct`
（`update()` 只吃 close/volume，没有 high/low）。于是 `dual_ma` 的 `atr_stop_mult > 0` 时
止损距离**永远**退回 `stop_loss_pct`（实测 0.030000），而回测用真实 ATR（0.021104）——
同一份参数在两侧得到不同止损距离与仓位，属 A4「实盘/回测同一口径」红线。
"""
from __future__ import annotations

import numpy as np
import pytest

from backtest.data_loader import generate_demo
from core.bus import EventBus
from exchange.ws_market import MarketDataHub, _compute_atr_pct
from indicators.technical import _nan, atr, compute_latest
from indicators.vectorized import precompute_indicator_series, snapshot_at
from strategies.dual_ma import DualMAStrategy

KEY = ("BTC/USDT", "1h")
N = 400


def _candles(n: int = N, seed: int = 42) -> list:
    df = generate_demo(n=n, start_price=100.0, timeframe="1h", seed=seed)
    return [[int(ts.timestamp() * 1000), float(o), float(h), float(lo), float(c), float(v)]
            for ts, (o, h, lo, c, v) in zip(
                df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())]


def _arrays(candles: list):
    return (np.array([c[4] for c in candles], dtype=float),
            np.array([c[1] for c in candles], dtype=float),
            np.array([c[2] for c in candles], dtype=float),
            np.array([c[3] for c in candles], dtype=float),
            np.array([c[5] for c in candles], dtype=float))


def _backtest_atr_pct(candles: list) -> float:
    """回测口径：precompute_indicator_series + snapshot_at。"""
    closes, opens, highs, lows, vols = _arrays(candles)
    series = precompute_indicator_series(closes, opens, highs, lows, vols,
                                         ma_fast_period=10, ma_slow_period=30)
    return snapshot_at(series, len(closes) - 1)["atr_pct"]


def _live_snapshot(candles: list) -> tuple[dict, MarketDataHub]:
    hub = MarketDataHub("binance", ["BTC/USDT"], ["1h"], EventBus(), max_candles=len(candles))
    hub.apply_ohlcv("BTC/USDT", "1h", candles)
    return hub.snapshot("BTC/USDT", "1h")["indicators"], hub


def _strategy() -> DualMAStrategy:
    st = DualMAStrategy()
    st.update_params({"atr_stop_mult": 2.0, "stop_loss_pct": 0.03,
                      "risk_per_trade_pct": 0.01, "size_pct": 0.5})
    return st


def test_compute_atr_pct_matches_backtest_caliber_bitwise():
    candles = _candles()
    closes, _o, highs, lows, _v = _arrays(candles)
    ref = float(_nan(atr(highs, lows, closes, 14)[len(closes) - 1])) / float(closes[-1]) * 100
    assert _compute_atr_pct(candles) == ref
    # compute_latest 的 3 位舍入只是面向 AI 的展示口径，应与精确值相差 <=5e-4
    assert abs(_compute_atr_pct(candles) - compute_latest(candles)["atr_pct"]) <= 5e-4


def test_hub_snapshot_exposes_atr_pct():
    ind, _hub = _live_snapshot(_candles())
    assert "atr_pct" in ind and ind["atr_pct"] > 0


def test_live_and_backtest_stop_distance_are_identical():
    """核心不变量：同一份 atr_stop_mult 参数，实盘与回测得到**逐位相同**的止损距离与仓位。"""
    candles = _candles()
    live_ind, _hub = _live_snapshot(candles)
    bt_ind = {"atr_pct": _backtest_atr_pct(candles)}
    st = _strategy()
    assert st._stop_dist_pct({"indicators": live_ind}) == st._stop_dist_pct({"indicators": bt_ind})
    assert st._entry_size({"indicators": live_ind}) == st._entry_size({"indicators": bt_ind})
    assert live_ind["atr_pct"] == bt_ind["atr_pct"]


def test_raw_incremental_snapshot_would_silently_fall_back():
    """缺陷基线：没有 atr_pct 的那份字典（修复前的实盘口径）会静默退回 stop_loss_pct。"""
    candles = _candles()
    _ind, hub = _live_snapshot(candles)
    raw = hub._indicators[KEY].snapshot()
    assert "atr_pct" not in raw
    st = _strategy()
    assert st._stop_dist_pct({"indicators": raw}) == 0.03


def test_atr_pct_cached_per_bar_ts_and_refreshed_on_new_bar():
    candles = _candles()
    ind, hub = _live_snapshot(candles)
    ts_mark = hub._atr_ts[KEY]
    assert hub.snapshot("BTC/USDT", "1h")["indicators"]["atr_pct"] == ind["atr_pct"]
    assert hub._atr_ts[KEY] == ts_mark, "同一根K线不得重复计算"
    volatile = [candles[-1][0] + 3_600_000, 100.0, 130.0, 70.0, 100.0, 9999.0]
    hub.apply_ohlcv("BTC/USDT", "1h", [*candles, volatile])
    after = hub.snapshot("BTC/USDT", "1h")["indicators"]["atr_pct"]
    assert hub._atr_ts[KEY] != ts_mark
    assert after > ind["atr_pct"], "波动放大后 ATR% 必须上升"


@pytest.mark.parametrize("bad", [
    [],                                       # 空
    [[0, 1, 1, 1, 1, 1]] * 5,                 # 不足 period+1
    [[0, None, None, None, None, None]] * 40,  # 脏数据
])
def test_compute_atr_pct_degrades_without_raising(bad):
    assert _compute_atr_pct(bad) == 0.0
