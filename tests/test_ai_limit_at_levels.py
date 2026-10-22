"""限价单「挂支撑/阻力位」的行为测试（2026-10-22 item 2）。

背景：「现价 ± 让价」的限价已被实验证明是**净损失**（趋势策略 BTC1h：
市价 +6.69% → 让价0.05% +1.31%）⇒ 真正的价值在**挂关键位**被动成交。

安全契约（必须锁死）：
1. 默认 `limit_at_levels=0` ⇒ **行为与改动前完全一致**（市价）；
2. 只对**开仓**限价；平仓/加仓一律市价；
3. **无有效 S/R ⇒ 保持市价**（绝不乱挂价）；
4. 关键位距现价超过 `limit_max_distance_pct` ⇒ 放弃挂单（保持市价）；
5. 买入挂在**支撑下方**、卖出挂在**阻力上方**（外侧一个 tick，避免退化成市价单）。
"""

from strategies import get_strategy
from strategies.base import Signal


def _ctx(price=100.0, position=0.0, sr=None):
    return {
        "symbol": "BTC/USDT", "price": price, "position": position,
        "cash": 10000.0,
        "indicators": {"ma_fast": 101.0, "ma_slow": 100.0, "ma_slope": 3.0,
                       "rsi": 55.0, "atr": 2.0, "bb_width": 0.03,
                       "atr_pct": 0.02, "sr": sr if sr is not None else {}, "pa": []},
        "timeframe": "1h",
    }


def _sr():
    return {"support": 98.0, "resistance": 102.0,
            "support_levels": [97.5, 98.0], "resistance_levels": [102.0, 104.0],
            "distance_to_support": 0.02, "distance_to_resistance": 0.02}


def _st(**params):
    st = get_strategy("ai_trader")
    st.params.update(params)
    return st


def _sig(side="buy"):
    return Signal("BTC/USDT", side, size_pct=0.5, strategy="x", reason="测试开仓")


def test_default_is_market_unchanged():
    st = _st()
    assert st.params.get("limit_at_levels") == 0
    sig = _sig()
    st._apply_limit_order(sig, _ctx(), 0.0)
    assert sig.order_type == "market"
    assert sig.limit_price is None


def test_buy_hangs_below_nearest_support():
    st = _st(limit_at_levels=1)
    sig = _sig("buy")
    st._apply_limit_order(sig, _ctx(price=100.0, sr=_sr()), 0.0)
    assert sig.order_type == "limit"
    # 支撑位 97.5 / 98.0 ⇒ 取最近的（价格下方最高的那档 = 98.0），再往下一个 tick
    assert sig.limit_price is not None
    assert sig.limit_price < 98.0
    assert sig.limit_price < 100.0


def test_sell_hangs_above_nearest_resistance():
    st = _st(limit_at_levels=1)
    sig = _sig("sell")
    st._apply_limit_order(sig, _ctx(price=100.0, sr=_sr()), 0.0)
    assert sig.order_type == "limit"
    assert sig.limit_price is not None
    assert sig.limit_price > 102.0, "卖单要挂在最近阻力上方"
    assert sig.limit_price > 100.0


def test_no_sr_keeps_market():
    st = _st(limit_at_levels=1)
    sig = _sig("buy")
    st._apply_limit_order(sig, _ctx(price=100.0, sr={}), 0.0)
    assert sig.order_type == "market", "无 S/R 时绝不乱挂价"


def test_level_too_far_keeps_market():
    st = _st(limit_at_levels=1, limit_max_distance_pct=0.02)
    far = {"support_levels": [50.0], "resistance_levels": [150.0]}
    sig = _sig("buy")
    st._apply_limit_order(sig, _ctx(price=100.0, sr=far), 0.0)
    assert sig.order_type == "market", "关键位够不着时保持市价"


def test_exit_and_add_keep_market():
    st = _st(limit_at_levels=1)
    sig_exit = _sig("sell")
    st._apply_limit_order(sig_exit, _ctx(price=100.0, position=0.5, sr=_sr()), 0.5)
    assert sig_exit.order_type == "market", "平仓不得挂限价"

    sig_add = _sig("buy")
    st._apply_limit_order(sig_add, _ctx(price=100.0, position=0.5, sr=_sr()), 0.5)
    assert sig_add.order_type == "market", "加仓不得挂限价"


def test_needs_sr_data_declares_dependency():
    """限价默认关闭 ⇒ 不需要 S/R（不增加回测开销）；开启后才需要。"""
    st = _st()
    assert st.needs_sr_data() is False
    st2 = _st(limit_at_levels=1)
    assert st2.needs_sr_data() is True


def test_engine_needs_sr_honours_strategy_hook():
    """回测引擎的 needs_sr 必须认策略自报（否则 ctx 永远没有 sr ⇒ 关键位限价失效）。"""
    from backtest._matching import needs_sr
    st = _st(limit_at_levels=1)
    assert needs_sr("ai_trader", st) is True
    st_off = _st(limit_at_levels=0)
    assert needs_sr("ai_trader", st_off) is False


def test_params_exposed_in_schema():
    st = get_strategy("ai_trader")
    sch = st.param_schema or {}
    assert "limit_at_levels" in sch
    assert "limit_max_distance_pct" in sch
