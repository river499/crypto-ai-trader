"""实时指标方言补齐（BACKLOG B-11，P1）。

修复前：实时 `compute_latest` 产出的 indicators **没有** open/high/low，
而 `factor_signal` / `meta` / `rl_adaptive` 用 `ind.get("open", price)` 兜底
⇒ 全部取 price，等价于"全平价K线"（open=high=low=close=price）：
突破/区间/ATR 类因子拿到的是常数而不是真实波动，信号被系统性稀释且**无任何报错**。
"""
import pytest

from engine.trading_engine import _merge_candle_ohlc

CANDLE = [1_700_000_000_000, 100.0, 110.0, 95.0, 105.0, 1234.5]


def test_fills_missing_ohlcv_from_last_candle():
    ind = {"rsi": 55.0, "atr": 2.0}
    out = _merge_candle_ohlc(ind, [CANDLE])
    assert out["open"] == pytest.approx(100.0)
    assert out["high"] == pytest.approx(110.0)
    assert out["low"] == pytest.approx(95.0)
    assert out["close"] == pytest.approx(105.0)
    assert out["volume"] == pytest.approx(1234.5)
    assert out["rsi"] == pytest.approx(55.0), "其它指标不得被动"


def test_does_not_overwrite_existing_values():
    """回测方言已提供这些键时，必须保持原值（不能悄悄改口径）。"""
    ind = {"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 9.0}
    out = _merge_candle_ohlc(ind, [CANDLE])
    assert (out["open"], out["high"], out["low"], out["close"], out["volume"]) == \
        (1.0, 2.0, 0.5, 1.5, 9.0)


def test_empty_or_broken_input_is_safe():
    assert _merge_candle_ohlc({"rsi": 1.0}, []) == {"rsi": 1.0}
    assert _merge_candle_ohlc({"rsi": 1.0}, None) == {"rsi": 1.0}
    # 短K线（缺 low/high 等）只补能补的，不抛异常
    out = _merge_candle_ohlc({}, [[0, 10.0, 12.0]])
    assert out["open"] == pytest.approx(10.0) and out["high"] == pytest.approx(12.0)
    assert "low" not in out and "close" not in out


def test_flat_candle_degradation_is_detectable():
    """反证用例：不补齐时 open/high/low 全等于 price —— 这就是被稀释的信号源。"""
    price = 105.0
    ind = {}
    naive = {
        "open": float(ind.get("open", price) or price),
        "high": float(ind.get("high", price) or price),
        "low": float(ind.get("low", price) or price),
    }
    assert naive == {"open": 105.0, "high": 105.0, "low": 105.0}
    fixed = _merge_candle_ohlc(dict(ind), [CANDLE])
    assert fixed["high"] > fixed["close"] > fixed["low"], "补齐后才有真实波幅"
