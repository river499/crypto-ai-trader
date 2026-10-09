"""连亏冷却"到期自动恢复"回归（2026-10 bug 搜查 R2）。

缺陷：engine/risk.py::_check 在冷却到期后仍用同一份 _recent_pnls 判定
losses>=max_consecutive_losses，于是每根 K 线的 check 都把冷却**重新武装**：
- 规则注释声明 risk_manual_recovery=0 = 自动恢复，实际永不恢复；
- cooldown_status() 报 active=False（不冷却）而 check() 仍拦截，状态自相矛盾；
- 空仓时产生不了新的平仓记录去打破连亏 → 冷却被无限续期，再也开不了新仓。

修复：新增 _armed_streak（已触发过冷却的连亏笔数），同一段连亏只触发一次；
连亏被打破（盈利平仓/人工解除）后清标记，下次连亏达标仍能正常触发。

复现脚本：.optim/bughunt/r2_engine_cooldown_rearm.py
"""
import time

import pytest

from engine.risk import RiskManager
from strategies.base import Signal

from tests.test_reconcile import FakeDB


def _make_rm() -> RiskManager:
    return RiskManager(FakeDB())


async def _arm_cooldown(rm: RiskManager, losses: int = 3, minutes: float = 15.0) -> str:
    await rm.update_rules({"max_consecutive_losses": 3, "cooldown_minutes": minutes,
                           "risk_manual_recovery": 0})
    for _ in range(losses):
        await rm.record_trade(-10.0, "止损")
    _, why = await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                            100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None)
    return why


@pytest.mark.asyncio
async def test_cooldown_auto_recovers_after_expiry():
    """修复前：冷却到期后 check 仍拦截并重新武装（allowed=False，_cooldown_until 再 +900s）。"""
    rm = _make_rm()
    why = await _arm_cooldown(rm)
    assert "触发冷却" in why

    rm._cooldown_until = time.time() - 1  # 等价于等待 15 分钟
    status = rm.cooldown_status()
    assert status["active"] is False and status["awaiting_clear"] is False, status

    ok, why2 = await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                              100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None)
    assert ok, f"冷却到期（risk_manual_recovery=0）后应自动恢复新开仓，实际: {why2}"
    assert rm._cooldown_until <= time.time(), "不得把同一段连亏的冷却重新武装"

    # 状态与判定必须一致：不再拦截 → cooldown_status().active 亦为 False
    assert rm.cooldown_status()["active"] is False


@pytest.mark.asyncio
async def test_zero_cooldown_still_allows_open():
    """cooldown_minutes=0（规则上下界允许）修复前等于"永久拦截新开仓"。"""
    rm = _make_rm()
    why = await _arm_cooldown(rm, minutes=0.0)
    assert "触发冷却" in why
    ok, why2 = await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                              100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None)
    assert ok, f"冷却时长 0 分钟应立即可开仓，实际: {why2}"


@pytest.mark.asyncio
async def test_new_loss_streak_rearms_cooldown():
    """同一段连亏只触发一次；再新增一笔亏损（连亏 4>3）应重新触发冷却。"""
    rm = _make_rm()
    await _arm_cooldown(rm)
    rm._cooldown_until = time.time() - 1
    ok, _ = await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                           100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None)
    assert ok
    await rm.record_trade(-10.0, "止损")  # 连亏 4 笔
    ok2, why2 = await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                               100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None)
    assert not ok2 and "触发冷却" in why2, f"连亏加剧应重新触发冷却，实际: {ok2} {why2}"


@pytest.mark.asyncio
async def test_winning_trade_clears_streak_then_rearms():
    """盈利平仓打破连亏后，新一段连亏（3 笔）仍应触发冷却。"""
    rm = _make_rm()
    await _arm_cooldown(rm)
    rm._cooldown_until = time.time() - 1
    assert (await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                           100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None))[0]
    await rm.record_trade(20.0, "止盈")  # 打破连亏
    for _ in range(3):
        await rm.record_trade(-10.0, "止损")
    ok, why = await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                             100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None)
    assert not ok and "触发冷却" in why, f"新连亏应重新触发冷却，实际: {ok} {why}"


@pytest.mark.asyncio
async def test_armed_streak_survives_restart():
    """跨重启：冷却已到期且同一段连亏已触发过 → 重启后不得再套一轮冷却。"""
    db = FakeDB()
    rm1 = RiskManager(db)
    await _arm_cooldown(rm1)
    await rm1.persist_state()

    rm2 = RiskManager(db)
    await rm2.restore_state()
    rm2._cooldown_until = time.time() - 1  # 重启后冷却到期
    ok, why = await rm2.check(Signal("BTC/USDT", "buy", qty=0.1),
                              100.0, 10000.0, 0.0, await rm2.get_daily_pnl(), [], None)
    assert ok, f"重启后同一段连亏不得重新触发冷却，实际: {why}"


@pytest.mark.asyncio
async def test_manual_recovery_still_blocks_after_expiry():
    """人工确认模式（risk_manual_recovery=1）行为不变：到期仍拦截，直到清除。"""
    rm = _make_rm()
    await rm.update_rules({"max_consecutive_losses": 3, "cooldown_minutes": 15,
                           "risk_manual_recovery": 1})
    for _ in range(3):
        await rm.record_trade(-10.0, "止损")
    await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                   100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None)
    rm._cooldown_until = time.time() - 1
    ok, why = await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                             100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None)
    assert not ok and "人工确认" in why, f"人工确认模式应继续拦截，实际: {ok} {why}"
    rm.clear_cooldown()
    ok2, _ = await rm.check(Signal("BTC/USDT", "buy", qty=0.1),
                            100.0, 10000.0, 0.0, await rm.get_daily_pnl(), [], None)
    assert ok2
