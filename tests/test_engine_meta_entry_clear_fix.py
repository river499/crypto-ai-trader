"""元策略止损信号不得因"未成交"而丢失（2026-10 bug 搜查 R2）。

缺陷：strategies/meta.py::on_candle 在返回止损/止盈信号前就 `self._entry = None`。
信号发出 ≠ 成交（实盘粉尘仓/网络异常/轮询失败、纸面余额不足都会让 place() 返回
None），此时持仓仍在但成本基已丢 → 止损判据 `position > 0 and self._entry` 恒不成立
→ 之后每根 K 线都不再发止损，持仓裸奔（price_action/dual_ma/factor_signal 都只在
on_fill 里清 _entry）。

复现脚本：.optim/bughunt/r2_engine_meta_entry_clear.py
（修复前：第 2/3 根 K 线 -15%/-20% 均返回 None）
"""
from strategies.meta import MetaController


def _ctx(price: float, position: float = 1.0) -> dict:
    return {"symbol": "BTC/USDT", "price": price, "position": position, "cash": 0.0,
            "indicators": {"candles_count": 100, "rsi": 50.0, "volume": 10.0,
                           "open": price, "high": price, "low": price,
                           "close": price, "sr": {}, "pa": {}}}


def _make_meta() -> MetaController:
    mc = MetaController()
    mc.update_params({"sub_strategies": "dual_ma,price_action,factor_signal"})
    mc._entry = 100.0
    return mc


def test_stop_loss_reissued_until_filled():
    """卖单未成交时，每根 K 线都要继续给止损信号，且成本基保留。"""
    mc = _make_meta()
    s1 = mc.on_candle(_ctx(90.0))
    assert s1 is not None and "止损" in s1.reason, s1
    s2 = mc.on_candle(_ctx(85.0))
    assert s2 is not None and "止损" in s2.reason, f"未成交应继续发止损，实际 {s2}"
    assert mc._entry == 100.0, "信号未成交不得清空入场价"


def test_take_profit_reissued_until_filled():
    """止盈同理：未成交不得清空入场价。"""
    mc = _make_meta()
    s1 = mc.on_candle(_ctx(110.0))
    assert s1 is not None and "止盈" in s1.reason, s1
    s2 = mc.on_candle(_ctx(115.0))
    assert s2 is not None and "止盈" in s2.reason, f"未成交应继续发止盈，实际 {s2}"
    assert mc._entry == 100.0


def test_entry_cleared_on_sell_fill():
    """卖出成交（on_fill）后清空入场价，空仓不再发止损。"""
    mc = _make_meta()
    assert mc.on_candle(_ctx(90.0)) is not None
    mc.on_fill("BTC/USDT", "sell", 90.0)
    assert mc._entry is None
    assert mc.on_candle(_ctx(85.0, position=0.0)) is None


def test_no_stop_without_entry():
    """无入场价（未跟踪成本）时不产生止损信号（旧行为不变）。"""
    mc = MetaController()
    mc.update_params({"sub_strategies": "dual_ma,price_action,factor_signal"})
    assert mc._entry is None
    assert mc.on_candle(_ctx(50.0)) is None
