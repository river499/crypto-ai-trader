"""回归：2026-10 快修包四条逻辑修复（#5 空头止损 / #6 24h窗口 / #3 重启回放）。

来源：审计子代理报告 + 父代理抽查复核。每条都是"旧行为被实锤写死"的修复，
本测试锁住修复后的行为，防止回退。
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from engine.order_manager import replay_live_ledger
from engine.risk import RiskManager
from strategies.factor_signal import FactorSignalStrategy


# ---------- #5 factor_signal 空头止损（开空成交不再清空入场价） ----------

def _mk():
    st = FactorSignalStrategy()
    st.reset()
    return st


def test_factor_signal_short_entry_tracked_on_sell_fill():
    """开空(sell)成交必须记下空头入场价（修复前 _entry=None ⇒ 止损恒死）。"""
    st = _mk()
    st.on_fill("ETH/USDT", "sell", 100.0)     # 开空
    assert st._short_entry == 100.0
    assert st._entry is None                   # 多头入场价不污染


def test_factor_signal_short_stop_fires_after_fix():
    """空头持仓下价格上涨超过 stop_loss_pct ⇒ 必须产出平空信号。"""
    st = _mk()
    st.params["mode"] = "zhold"
    st.params["stop_loss_pct"] = 0.03
    st.on_fill("ETH/USDT", "sell", 100.0)      # 开空 @100
    ctx = {"symbol": "ETH/USDT", "price": 104.0, "position": -1.0,
           "indicators": {"candles_count": 60}}
    sig = st.on_candle(ctx)
    assert sig is not None and sig.side == "buy" and "止损" in sig.reason, sig


def test_factor_signal_cover_clears_short_entry_and_keeps_long():
    """平空回补(buy)清空头入场价，且只冲抵、不得产生幻影多头入场价。"""
    st = _mk()
    st.on_fill("ETH/USDT", "sell", 100.0)
    st.on_fill("ETH/USDT", "buy", 98.0)        # 平空回补
    assert st._short_entry is None
    assert st._entry is None


# ---------- #6 24h 跌幅窗口跨度（断流后短窗不得误触发） ----------

def _risk_with_prices(history: list):
    rm = object.__new__(RiskManager)
    rm._price_history = history
    rm._armed_streak = 0
    rm._manual_recovery = False

    async def _notify(*a, **k):
        return None
    rm._notify_safe = _notify
    rm._arm_flash_cooldown = lambda rules: float(rules.get("cooldown_minutes", 15)) * 60
    return rm


async def _drop_guard(rm, closing=False):
    rules = {"flash_crash_24h_drop_pct": 0.25, "cooldown_minutes": 15,
             "max_consecutive_losses": 3}
    return await rm._check_24h_drop_guard(closing, rules)


def test_24h_drop_guard_uses_window_span_not_full_history():
    """断流 23h 后恢复：24h 窗口内只有 1h 数据 ⇒ 跨度不足 2h ⇒ 不得误触发。

    注意：本函数内部用真实 time.time() 定位窗口，测试数据必须相对当前时间构造
    （曾用固定未来时间戳 ⇒ cutoff 落在全部数据之前 ⇒ idx24=0 ⇒ 48h 全算进窗口，
    测试永远触发——是我测试的错，不是修复的错）。
    """
    now = time.time()
    # 全历史首尾跨度 48h（旧代码据此 span_ok=True），但 24h 窗口内只有最近 1h
    history = [(now - 48 * 3600, 100.0)] + [(now - 3600 + i * 20, 70.0) for i in range(30)]
    rm = _risk_with_prices(history)
    res = asyncio.run(_drop_guard(rm))
    assert res is None, f"断流 23h 后的短窗暴跌不得当 24h 跌幅触发冷却，实际: {res}"


def test_24h_drop_guard_still_fires_on_true_24h_drop():
    """正例：数据连续覆盖 ≥2h 且跌幅达标 ⇒ 仍然触发（修复不得误伤真触发）。"""
    now = time.time()
    n = 24 * 12 + 2                      # 24h+ 的 5 分钟样本
    history = [(now - (n - 1 - i) * 300, 100.0 * (1 - 0.30 * (i / (n - 1))))
               for i in range(n)]
    rm = _risk_with_prices(history)
    res = asyncio.run(_drop_guard(rm))
    assert res is not None and "24小时" in str(res), res


# ---------- #3 重启回放（带符号账本 + 平/开识别） ----------

def _row(side, qty, price):
    return SimpleNamespace(side=side, qty=qty, price=price)


def test_replay_plain_long():
    """多单回放：buy 记 lot、sell 按 FIFO 摊销。"""
    lots, signed, last = replay_live_ledger([
        _row("buy", 1.0, 100.0), _row("buy", 1.0, 102.0), _row("sell", 1.0, 105.0)])
    assert signed == 1.0 and last == 102.0
    assert lots == [(1.0, 102.0)]


def test_replay_short_and_cover_no_phantom_long():
    """空头回放：sell 记负仓；平空 buy 只冲抵、不得追加幻影多头 lot。"""
    lots, signed, last = replay_live_ledger([
        _row("sell", 0.5, 100.0), _row("buy", 0.2, 98.0)])
    assert signed == pytest.approx(-0.3)
    assert lots == [] and last == 0.0, "平空回补不得产生开多 lot（修复前会追加 0.2 lot）"


def test_replay_short_then_long_open():
    """空翻多：平空后剩余 buy 才记开多 lot。"""
    lots, signed, last = replay_live_ledger([
        _row("sell", 0.5, 100.0), _row("buy", 0.8, 98.0)])
    assert signed == pytest.approx(0.3)
    assert len(lots) == 1
    assert lots[0][0] == pytest.approx(0.3) and lots[0][1] == 98.0
    assert last == 98.0
