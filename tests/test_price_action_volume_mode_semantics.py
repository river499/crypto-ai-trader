"""Round 3 回归：`price_action.volume_confirm` 的**模式相关语义反转**必须被如实告知。

实测（自建 K 线上下文，非依赖被测代码的断言）：
  breakout: vol_ratio=1.5，volume_confirm 0.5/1.0/2.0 → 入场 [1, 1, 0]（下限：越高越难）
  pullback: 同一取值                          → 入场 [0, 0, 1]（**上限**：越高越**易**）

此前提示词只说"量能倍数…确认"、参数标签叫"放量确认倍数" ⇒ AI/用户必然按"越大越严格"
的直觉调参，在回调模式下恰好调反（与第 1 批 factor_signal 阈值同族）。
"""
from __future__ import annotations

import pytest

from ai.strategy_designer import _EXECUTOR_HINT
from strategies.price_action import PriceActionStrategy


def _ctx(price: float, vol_ratio: float):
    return {"symbol": "T", "price": price, "position": 0.0,
            "indicators": {"candles_count": 100, "rsi": 50.0,
                           "pa": {"volume_ratio": vol_ratio},
                           "sr": {"support": 100.0, "resistance": 110.0,
                                  "broken_resistance": 100.0}}}


def _entries(mode: str, vc: float, vol_ratio: float = 1.5) -> int:
    st = PriceActionStrategy()
    st.params.update({"mode": mode, "volume_confirm": vc, "breakout_pct": 0.001,
                      "rsi_ob": 70.0, "use_sr_stop": False})
    st.on_candle(_ctx(99.5, vol_ratio))        # 前收盘基线（突破需"刚上穿"）
    return 1 if st.on_candle(_ctx(100.5, vol_ratio)) else 0


@pytest.mark.parametrize("vc_list", [[0.5, 1.0, 2.0], [0.5, 1.2, 2.5]])
def test_breakout_is_a_volume_floor(vc_list):
    counts = [_entries("breakout", vc) for vc in vc_list]
    assert counts == sorted(counts, reverse=True), counts


@pytest.mark.parametrize("vc_list", [[0.5, 1.0, 2.0], [0.5, 1.2, 2.5]])
def test_pullback_is_a_volume_ceiling(vc_list):
    """与 breakout **方向相反**：这就是必须写进提示词的原因。"""
    counts = [_entries("pullback", vc) for vc in vc_list]
    assert counts == sorted(counts), counts


def test_the_two_modes_really_disagree_at_the_extremes():
    assert _entries("breakout", 2.0) < _entries("breakout", 0.5)
    assert _entries("pullback", 2.0) > _entries("pullback", 0.5)


def test_hint_discloses_the_mode_dependent_semantics():
    hint = _EXECUTOR_HINT["price_action"]
    assert "缩量" in hint and "上限" in hint and "pullback" in hint
    assert "volume_confirm" in hint


def test_param_label_discloses_both_directions():
    label = PriceActionStrategy.param_schema["volume_confirm"]["label"]
    assert "下限" in label and "上限" in label


def test_breakout_only_params_have_no_effect_in_pullback():
    """实测：回调模式下 breakout_pct / rsi_ob 完全不读（改多少都不会改变行为）。

    注意量能取 0.5 让回调**真的能入场**（基准=1），否则是 [0,0] vs 0 的真空断言。
    """
    def entries(**over) -> int:
        st = PriceActionStrategy()
        st.params.update({"mode": "pullback", "volume_confirm": 1.0,
                          "breakout_pct": 0.001, "rsi_ob": 70.0, "use_sr_stop": False})
        st.params.update(over)
        st.on_candle(_ctx(99.5, 0.5))
        return 1 if st.on_candle(_ctx(100.5, 0.5)) else 0

    assert entries() == 1, "基准必须为 1，否则本测试是真空断言"
    assert entries(breakout_pct=0.0001) == entries(breakout_pct=0.02) == 1
    assert entries(rsi_ob=60.0) == entries(rsi_ob=90.0) == 1


def test_hint_discloses_breakout_only_params():
    hint = _EXECUTOR_HINT["price_action"]
    assert "仅 breakout 模式生效" in hint and "rsi_ob" in hint
