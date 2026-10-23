"""maker 探针的 **tick size 对齐**回归测试（2026-10-23）。

=== 背景（实盘对照实验，非推测）===
`engine/maker_probe.py::MakerFillProber.probe` 此前用 `round(price, 8)`
生成限价。OKX 要求价格符合**最小价格变动单位（tick size）**，
ETH/USDT 的 tick = 0.01 ⇒ `2400.589917` 不合规 ⇒
订单虽返回 id、状态 `open`（在"未成交单"列表里），但**永不被撮合**
⇒ 探针报"成交率 0%"，把**探针 bug** 误当成了市场事实。

对照实验（同一时刻、同一对、同一数量、同一 offset，只改小数位）：

| 价格 | tick 对齐 | 实测结果 |
|---|---|---|
| 2400.589917（round 8） | ❌ | **未成交** |
| 2400.72（round 2）   | ✅ | **成交 0.0001** |

本测试锁定修复后的行为，避免再次回归。
"""
from __future__ import annotations

import pytest

from engine.maker_probe import _round_to_tick


def test_round_to_tick_aligns_to_exchange_tick():
    """价格必须落在 tick 的整数倍上。"""
    assert _round_to_tick(2400.589917, 0.01) == pytest.approx(2400.58)
    assert _round_to_tick(2400.72, 0.01) == pytest.approx(2400.72)
    assert _round_to_tick(100.005, 0.1) == pytest.approx(100.0)


def test_round_to_tick_never_rounds_up():
    """对齐必须**向下取整**（挂单价不高于预期 ⇒ 不会因跨档而偏离意图）。"""
    for px in (2400.589917, 2400.999, 0.999999, 12345.6789):
        out = _round_to_tick(px, 0.01)
        assert out <= px + 1e-9, f"{px} → {out} 向上跨档了"
        # 且必须是 tick 的整数倍
        n = out / 0.01
        assert abs(n - round(n)) < 1e-6, f"{out} 不是 tick 的整数倍"


def test_round_to_tick_default_is_two_decimals():
    """tick 未知 ⇒ 保守退化到 2 位小数（**不是** 8 位 —— 那正是 bug 根因）。"""
    out = _round_to_tick(2400.589917, None)
    assert out == pytest.approx(2400.58)
    assert len(str(out).split(".")[-1]) <= 2


def test_round_to_tick_zero_tick_falls_back():
    assert _round_to_tick(2400.589917, 0) == pytest.approx(2400.58)
    assert _round_to_tick(2400.589917, -1) == pytest.approx(2400.58)


def test_round_to_tick_handles_large_precision():
    """tick=0.001（部分币对）也要正确。"""
    assert _round_to_tick(1.23456789, 0.001) == pytest.approx(1.234)
    assert _round_to_tick(1.2345, 0.001) == pytest.approx(1.234)
