"""B-06 回归：空头（负持仓）也必须纳入"无保护持仓"告警检查。

缺陷：engine/monitor.py::_check_position 原用 `if pos <= 0: return` 早退，
空头（2026-10-20 起常态，带符号持仓为负）被当成"无持仓"跳过 ⇒ 裸奔不告警。

覆盖：
  ① 空头有兜底止损（触发价在现价上方）→ 不告警
  ② 空头**无**止损 → 必须告警（修复前会漏，本次核心）
  ③ 空头止损挂在错误方向（触发价在现价下方）→ 视为无保护，告警
  ④ 多头行为逐位不变（有保护不告警 / 无保护告警 / 空仓不告警 / 纸面不告警）
  ⑤ 无 monitor 配置（无 order_manager / protective / hub）→ 不抛异常、不告警
"""
import pytest

from engine.monitor import CRITICAL, AlertMonitor


def _monitor(tmp_path, dedup=60.0):
    return AlertMonitor(None, log_dir=str(tmp_path), dedup_sec=dedup)


class _Hub:
    """现价来源；price=None 表示拿不到价（模拟行情未就绪）。"""

    def __init__(self, price=60000.0):
        self._price = price

    def last_price(self, symbol):
        if self._price is None:
            raise RuntimeError("no kline yet")
        return self._price


class _PS:
    def __init__(self, stops):
        self._stops = stops

    def status(self):
        return {"enabled": True, "stops": self._stops}


class _OM:
    def __init__(self, stops):
        self.protective = _PS(stops)


class _Engine:
    """最小引擎替身：只暴露 _check_position 需要的属性（持仓为带符号数量）。"""

    def __init__(self, pos, stops=None, mode="live", price=60000.0,
                 symbol="BTC/USDT", with_om=True, with_hub=True):
        self._pos = float(pos)
        self.order_manager = _OM(stops or {}) if with_om else None
        self.hub = _Hub(price) if with_hub else None
        self.trading_mode = mode
        self.symbol = symbol

    def _current_position_qty(self, symbol=""):
        return self._pos


def _counts(m) -> dict:
    return m.summary()["counts"]


# ---------------- ① 空头有保护 ----------------
@pytest.mark.asyncio
async def test_short_with_protective_stop_no_alert(tmp_path):
    """空头 + 止损触发价在现价上方（buy 止损）= 有保护 → 不告警。"""
    m = _monitor(tmp_path)
    eng = _Engine(pos=-0.5, price=60000.0,
                  stops={"BTC/USDT": {"id": "s1", "trigger": 66000.0,
                                      "qty": 0.5, "side": "buy"}})
    await m.health_check(eng)
    assert "position_unprotected" not in _counts(m)


# ---------------- ② 空头无保护（修复核心）----------------
@pytest.mark.asyncio
async def test_short_without_stop_alerts(tmp_path):
    """空头 + 无兜底止损 → 必须 CRITICAL（修复前 pos<=0 早退，本条会漏）。"""
    m = _monitor(tmp_path)
    await m.health_check(_Engine(pos=-0.5, stops={}, mode="live"))
    assert _counts(m).get("position_unprotected") == 1, "空头裸奔必须告警"
    rec = m.summary()["recent"][-1]
    assert rec["level"] == CRITICAL
    assert rec["key"] == "BTC/USDT"


@pytest.mark.asyncio
async def test_short_without_stop_alerts_detail_side(tmp_path):
    """告警明细带上方向与带符号数量（运维一眼看出是空头）。"""
    m = _monitor(tmp_path)
    await m.health_check(_Engine(pos=-0.25, stops={}, mode="live"))
    rec = m._recent[-1]
    assert rec.detail["side"] == "short"
    assert rec.detail["qty"] == pytest.approx(-0.25)


# ---------------- ③ 空头止损挂错方向 ----------------
@pytest.mark.asyncio
async def test_short_stop_on_wrong_side_alerts(tmp_path):
    """空头止损触发价在现价下方（方向反了，挂出即成交）→ 视为无保护。"""
    m = _monitor(tmp_path)
    eng = _Engine(pos=-0.5, price=60000.0,
                  stops={"BTC/USDT": {"id": "s1", "trigger": 54000.0,
                                      "qty": 0.5, "side": "buy"}})
    await m.health_check(eng)
    assert _counts(m).get("position_unprotected") == 1, "方向反的止损不算保护"


@pytest.mark.asyncio
async def test_short_unknown_stop_not_alarmed(tmp_path):
    """收养失败留下的 unknown 记录（触发价 0）→ 无法判方向，不误报。"""
    m = _monitor(tmp_path)
    eng = _Engine(pos=-0.5, stops={"BTC/USDT": {"id": "", "trigger": 0.0, "unknown": True}})
    await m.health_check(eng)
    assert "position_unprotected" not in _counts(m)


@pytest.mark.asyncio
async def test_short_alert_without_price(tmp_path):
    """拿不到现价时退回"存在即保护"（不因行情缺失误报）。"""
    m = _monitor(tmp_path)
    eng = _Engine(pos=-0.5, price=None,
                  stops={"BTC/USDT": {"id": "s1", "trigger": 66000.0}})
    await m.health_check(eng)
    assert "position_unprotected" not in _counts(m)


# ---------------- ④ 多头行为逐位不变 ----------------
@pytest.mark.asyncio
async def test_long_long_behaviour_unchanged(tmp_path):
    """多头：有保护不告警、无保护告警、空仓不告警、纸面不告警（与修复前一致）。"""
    # 有保护（触发价在现价下方）
    m1 = _monitor(tmp_path / "a")
    await m1.health_check(_Engine(pos=0.5, price=60000.0,
                                  stops={"BTC/USDT": {"id": "s1", "trigger": 54000.0,
                                                      "qty": 0.5, "side": "sell"}}))
    assert "position_unprotected" not in _counts(m1)

    # 无保护
    m2 = _monitor(tmp_path / "b")
    await m2.health_check(_Engine(pos=0.5, stops={}, mode="live"))
    assert _counts(m2).get("position_unprotected") == 1
    assert m2._recent[-1].detail["side"] == "long"

    # 空仓（0）不告警
    m3 = _monitor(tmp_path / "c")
    await m3.health_check(_Engine(pos=0.0, stops={}, mode="live"))
    assert "position_unprotected" not in _counts(m3)

    # 纸面模式不告警
    m4 = _monitor(tmp_path / "d")
    await m4.health_check(_Engine(pos=0.5, stops={}, mode="paper"))
    assert "position_unprotected" not in _counts(m4)


@pytest.mark.asyncio
async def test_long_stop_without_trigger_still_protected(tmp_path):
    """旧格式止损记录（只有 id、无 trigger）仍判为有保护——老告警测试的既有语义。"""
    m = _monitor(tmp_path)
    await m.health_check(_Engine(pos=0.5, stops={"BTC/USDT": {"id": "s1"}}, mode="live"))
    assert "position_unprotected" not in _counts(m)


# ---------------- ⑤ 无 monitor 配置 ----------------
@pytest.mark.asyncio
async def test_short_without_monitor_config_never_raises(tmp_path):
    """无 order_manager / protective / hub：跳过而不抛异常（巡检不得拖垮引擎）。"""
    m = _monitor(tmp_path / "a")
    await m.health_check(_Engine(pos=-0.5, stops={}, with_om=False))
    assert "position_unprotected" not in _counts(m)

    m2 = _monitor(tmp_path / "b")
    await m2.health_check(_Engine(pos=-0.5, stops={}, with_hub=False))
    assert _counts(m2).get("position_unprotected") == 1, "无 hub 也应能判无保护空头"
