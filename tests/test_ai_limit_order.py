"""AI 限价挂单能力的行为测试（2026-10-22）。

背景：真实成本实验里 `limit_order_model=partial` 对 AI 策略完全无效——因为
`strategies/ai_trading.py` 里所有 `Signal(...)` 都是市价单。本次在
`ai_trader.on_candle`（所有 AI 模式的唯一出口）加了**可选**的"开仓限价化"。

安全契约（必须锁死）：
1. 默认 `limit_offset_pct=0` ⇒ 行为与改动前**完全一致**（市价）；
2. **只**对开仓限价化；有仓时的平仓/加仓 ⇒ 一律保持市价；
3. 买单挂 `price*(1-offset)`，卖单挂 `price*(1+offset)`（让价不追价）。
"""
import pytest

from strategies import get_strategy


def _ctx(price=100.0, position=0.0):
    return {
        "symbol": "BTC/USDT", "price": price, "position": position,
        "cash": 10000.0,
        "indicators": {"ma_fast": 101.0, "ma_slow": 100.0, "ma_slope": 3.0,
                       "rsi": 55.0, "atr": 2.0, "bb_width": 0.03,
                       "atr_pct": 0.02, "sr": [], "pa": []},
        "timeframe": "1h",
    }


def _sig(symbol="BTC/USDT", side="buy", price=100.0):
    from strategies.base import Signal
    return Signal(symbol, side, size_pct=0.5, strategy="x", reason="测试开仓")


def test_default_is_market_order_unchanged():
    """默认参数下绝不能改信号（零回归）。"""
    st = get_strategy("ai_trader")
    assert st.params.get("limit_offset_pct", 0.0) == 0.0
    sig = _sig()
    st._apply_limit_order(sig, _ctx(), 0.0)
    assert sig.order_type == "market"
    assert sig.limit_price is None


def test_opening_becomes_limit_order():
    st = get_strategy("ai_trader")
    st.params["limit_offset_pct"] = 0.001
    try:
        sig = _sig(side="buy", price=100.0)
        st._apply_limit_order(sig, _ctx(price=100.0), 0.0)
        assert sig.order_type == "limit"
        assert sig.limit_price == pytest.approx(99.9, rel=1e-6)

        sig_s = _sig(side="sell", price=100.0)
        st._apply_limit_order(sig_s, _ctx(price=100.0), 0.0)
        assert sig_s.order_type == "limit"
        assert sig_s.limit_price == pytest.approx(100.1, rel=1e-6)
    finally:
        st.params["limit_offset_pct"] = 0.0


def test_exit_and_add_keep_market_order():
    """有仓时：平仓（sell）与加仓（buy）都必须保持市价。"""
    st = get_strategy("ai_trader")
    st.params["limit_offset_pct"] = 0.001
    try:
        # 持多仓 + sell 信号 = 平仓 ⇒ 必须市价
        sig_exit = _sig(side="sell")
        st._apply_limit_order(sig_exit, _ctx(position=0.5), 0.5)
        assert sig_exit.order_type == "market", "平仓不得挂限价（撤单不及时=尾部风险）"

        # 持多仓 + buy 信号 = 加仓 ⇒ 必须市价
        sig_add = _sig(side="buy")
        st._apply_limit_order(sig_add, _ctx(position=0.5), 0.5)
        assert sig_add.order_type == "market", "加仓不得挂限价（均价记账会错位）"

        # 持空仓 + buy 信号 = 平空 ⇒ 必须市价
        sig_short_exit = _sig(side="buy")
        st._apply_limit_order(sig_short_exit, _ctx(position=-0.5), -0.5)
        assert sig_short_exit.order_type == "market"
    finally:
        st.params["limit_offset_pct"] = 0.0


def test_already_limit_order_not_touched():
    st = get_strategy("ai_trader")
    st.params["limit_offset_pct"] = 0.001
    try:
        sig = _sig()
        sig.order_type = "limit"
        sig.limit_price = 99.0
        st._apply_limit_order(sig, _ctx(), 0.0)
        assert sig.limit_price == 99.0
    finally:
        st.params["limit_offset_pct"] = 0.0


def test_zero_or_invalid_price_keeps_market():
    st = get_strategy("ai_trader")
    st.params["limit_offset_pct"] = 0.001
    try:
        sig = _sig()
        st._apply_limit_order(sig, _ctx(price=0.0), 0.0)
        assert sig.order_type == "market"
    finally:
        st.params["limit_offset_pct"] = 0.0


def test_param_exposed_in_schema():
    st = get_strategy("ai_trader")
    sch = st.param_schema or {}
    assert "limit_offset_pct" in sch, "限价参数必须出现在参数表（前端可调）"
    assert sch["limit_offset_pct"]["min"] == 0.0
