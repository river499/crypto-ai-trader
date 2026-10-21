"""Round 3 回归：跨字段顺序约束必须把**等值**也视为违反。

`param_constraints` 的语义是"严格小于"。修复前实现是 `if float(a) <= float(b): continue`
⇒ 等值被当成合法，而 `dual_ma` 在 `fast == slow` 时两条均线恒相同、永不交叉
⇒ 策略**永不出信号**（实测密度门 0 笔，对照 20/21 = 54 笔）。
"""
from __future__ import annotations

import pytest

from ai.strategy_designer import _measure_signal_density
from backtest.data_loader import generate_demo
from strategies.base import Strategy
from strategies.dual_ma import DualMAStrategy


class _Synth(Strategy):
    """用于覆盖边界分支的合成策略（把两个参数都顶到 schema 边界）。"""

    name = "synth_order_probe"
    default_params = {"lo": 3, "hi": 3, "fr": 0.5, "gr": 0.5,
                      "cap_lo": 5, "cap_hi": 5, "pin_lo": 5, "pin_hi": 5}
    param_schema = {
        "lo": {"type": "int", "min": 1, "max": 5},
        "hi": {"type": "int", "min": 1, "max": 5},
        "fr": {"type": "float", "min": 0.0, "max": 1.0},
        "gr": {"type": "float", "min": 0.0, "max": 1.0},
        "cap_lo": {"type": "int", "min": 1, "max": 5},
        "cap_hi": {"type": "int", "min": 1, "max": 5},
        "pin_lo": {"type": "int", "min": 5, "max": 5},
        "pin_hi": {"type": "int", "min": 5, "max": 5},
    }
    param_constraints = (
        ("lo", "hi", "lo 必须小于 hi"),
        ("fr", "gr", "fr 必须小于 gr"),
        ("cap_lo", "cap_hi", "cap_lo 必须小于 cap_hi"),
        ("pin_lo", "pin_hi", "pin_lo 必须小于 pin_hi"),
    )

    def on_candle(self, ctx):
        return None


@pytest.mark.parametrize("params,want,warn", [
    ({"fast_period": 20, "slow_period": 20}, (20, 21), True),     # 等值 → 抬慢线一格
    ({"fast_period": 20, "slow_period": 21}, (20, 21), False),    # 正常不动
    ({"fast_period": 20, "slow_period": 19}, (19, 20), True),     # 反转 → 交换
    ({"fast_period": 120, "slow_period": 120}, (120, 121), True),  # 快线顶到自身 max
])
def test_dual_ma_order_constraint_including_equality(params, want, warn):
    st = DualMAStrategy()
    applied = st.update_params(dict(params))
    assert (applied["fast_period"], applied["slow_period"]) == want
    assert bool(st.param_warnings) is warn


def test_equal_integers_raise_the_bigger_one():
    applied = _Synth().update_params({"lo": 3, "hi": 3})
    assert (applied["lo"], applied["hi"]) == (3, 4)


def test_equal_integers_lower_the_smaller_one_when_bigger_is_capped():
    applied = _Synth().update_params({"cap_lo": 5, "cap_hi": 5})
    assert (applied["cap_lo"], applied["cap_hi"]) == (4, 5)


def test_equal_pair_with_no_room_warns_without_inventing_a_value():
    st = _Synth()
    applied = st.update_params({"pin_lo": 5, "pin_hi": 5})
    assert (applied["pin_lo"], applied["pin_hi"]) == (5, 5)
    assert any("两者相等" in w for w in st.param_warnings)


def test_equal_floats_warn_without_inventing_epsilon():
    st = _Synth()
    applied = st.update_params({"fr": 0.5, "gr": 0.5})
    assert (applied["fr"], applied["gr"]) == (0.5, 0.5)
    assert any("两者相等" in w for w in st.param_warnings)


def test_corrected_params_actually_produce_signals():
    """端到端：同一份『两条都填 20』的输入，纠正后可出信号（修复前 0 笔）。"""
    df = generate_demo(n=2000, start_price=100.0, timeframe="1h", seed=42)
    candles = [[int(ts.timestamp() * 1000), float(o), float(h), float(lo), float(c), float(v)]
               for ts, (o, h, lo, c, v) in zip(
                   df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())]
    st = DualMAStrategy()
    applied = st.update_params({"fast_period": 20, "slow_period": 20, "stop_loss_pct": 0.03,
                                "take_profit_pct": 0.06, "size_pct": 0.5})
    assert applied["slow_period"] > applied["fast_period"]
    d = _measure_signal_density("dual_ma", applied, candles, "BTC/USDT", "1h")
    assert (d.get("trades") or 0) > 0, f"纠正后仍无信号：{d}"
    assert st.param_warnings, "纠正必须留下告警（B5：不许静默改写）"
