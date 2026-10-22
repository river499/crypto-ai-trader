"""回归：限价单**队列惩罚**（queue_penalty，2026-10-22 item 2）。

动机：回测的 partial 模型假设"价格碰到限价就成交"，**没有队列** ⇒ 高估限价单价值。
`queue_penalty` 让回测能显式模拟"你排在队列里、前面还有单"。

约定：
- 0 = 关闭（**默认**，保持既有行为不变 ⇒ 既有回测结果逐位一致）；
- >0 时成交比例单调下降，且不改变成交价。
"""
import pytest

from backtest._matching import _limit_fill_ratio
from backtest.engine import BacktestConfig
from strategies.base import Signal


class _Cfg:
    def __init__(self, qp=0.0):
        self.queue_penalty = qp
        self.limit_order_model = "partial"


def _sig(side="buy", price=100.0):
    return Signal(symbol="BTC/USDT", side=side, size_pct=0.1,
                 order_type="limit", limit_price=price)


def test_queue_penalty_zero_keeps_legacy_behaviour():
    """默认 0 ⇒ 与旧行为逐位一致（不改变既有回测结果）。"""
    sig = _sig("buy", 100.0)
    price, ratio = _limit_fill_ratio(_Cfg(0.0), sig, 99.0, 101.0)
    assert price == 100.0
    assert ratio == pytest.approx((100.0 - 99.0) / (101.0 - 99.0))


def test_queue_penalty_reduces_fill_ratio_monotonically():
    sig = _sig("buy", 100.0)
    ratios = []
    for qp in (0.0, 0.3, 0.6, 1.0):
        _, r = _limit_fill_ratio(_Cfg(qp), sig, 99.0, 101.0)
        ratios.append(r)
    assert ratios == sorted(ratios, reverse=True), f"应单调下降: {ratios}"
    assert ratios[0] > ratios[-1]


def test_queue_penalty_does_not_change_fill_price():
    """惩罚只影响成交比例，不影响成交价。"""
    sig = _sig("buy", 100.0)
    prices = {qp: _limit_fill_ratio(_Cfg(qp), sig, 99.0, 101.0)[0]
              for qp in (0.0, 0.5, 1.0)}
    assert len(set(prices.values())) == 1, f"成交价不应变: {prices}"


def test_queue_penalty_never_negative_or_above_one():
    sig = _sig("buy", 100.0)
    for qp in (0.0, 0.5, 1.0):
        _, r = _limit_fill_ratio(_Cfg(qp), sig, 99.0, 101.0)
        assert 0.0 <= r <= 1.0


def test_queue_penalty_not_applied_when_price_not_touched():
    """未触价 ⇒ 成交比例 0，与惩罚无关。"""
    sig = _sig("buy", 50.0)     # 远低于 bar 区间
    for qp in (0.0, 0.5, 1.0):
        _, r = _limit_fill_ratio(_Cfg(qp), sig, 99.0, 101.0)
        assert r == 0.0


def test_backtest_config_has_queue_penalty_default_zero():
    """默认必须是 0（不改变既有行为）。"""
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="1h", strategy_name="dual_ma")
    assert getattr(cfg, "queue_penalty", 0.0) == 0.0


def test_sell_side_also_subject_to_queue_penalty():
    sig = _sig("sell", 100.0)
    r0 = _limit_fill_ratio(_Cfg(0.0), sig, 99.0, 101.0)[1]
    r1 = _limit_fill_ratio(_Cfg(1.0), sig, 99.0, 101.0)[1]
    assert r1 < r0, "卖出方向同样应有队列损耗"
