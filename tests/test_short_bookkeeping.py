"""空头记账（FIFO/持仓口径）回归测试（2026-10-20 审计 B#14）。

修复前：
- `_live_lots` 只记多头，平空回补的 buy 被**无条件 append 成多头 lot** ⇒ 幻影多头，
  `_resync_protective` 会给不存在的持仓挂服务端止损（触发即真反向开仓）；
- `_position_book` 空头恒返回 0 ⇒ 兜底止损被 release 掉，空头裸奔。
"""
import pytest

from core.bus import EventBus
from engine.order_manager import OrderManager


class _FakeDB:
    def __init__(self):
        self.kv = {}

    async def kv_json_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_json_set(self, key, value, is_secret=False):
        self.kv[key] = value


@pytest.fixture()
def om():
    return OrderManager(_FakeDB(), EventBus(), False, None)   # paper=False = 实盘记账路径


def test_closing_buy_does_not_create_phantom_long(om):
    # 开空 1.0 @100
    assert om._apply_fifo("BTC/USDT", "sell", 1.0, 100.0) is None
    assert om._signed_position("BTC/USDT") == 0.0  # 带符号账本由 _apply_signed 维护，此处未调
    assert om._position_book("BTC/USDT")[0] == pytest.approx(-1.0)
    # 平空回补 1.0 @90 → 成本应是 100，且不留下任何多头 lot
    cost = om._apply_fifo("BTC/USDT", "buy", 1.0, 90.0)
    assert cost == pytest.approx(100.0)
    assert om._live_lots.get("BTC/USDT") in (None, [])
    assert sum(q for q, _ in om._live_short_lots.get("BTC/USDT") or []) == pytest.approx(0.0)
    assert om._position_book("BTC/USDT") == (0.0, 0.0)


def test_partial_cover_keeps_remaining_short(om):
    om._apply_fifo("BTC/USDT", "sell", 2.0, 100.0)
    cost = om._apply_fifo("BTC/USDT", "buy", 1.0, 95.0)
    assert cost == pytest.approx(100.0)
    qty, entry = om._position_book("BTC/USDT")
    assert qty == pytest.approx(-1.0) and entry == pytest.approx(100.0)


def test_sell_beyond_long_opens_short(om):
    om._apply_fifo("BTC/USDT", "buy", 1.0, 100.0)
    cost = om._apply_fifo("BTC/USDT", "sell", 1.5, 110.0)
    assert cost == pytest.approx(100.0), "平多部分的成本要返回"
    assert om._live_lots.get("BTC/USDT") in (None, [])
    qty, entry = om._position_book("BTC/USDT")
    assert qty == pytest.approx(-0.5) and entry == pytest.approx(110.0)


def test_long_flow_unchanged(om):
    om._apply_fifo("BTC/USDT", "buy", 1.0, 100.0)
    om._apply_fifo("BTC/USDT", "buy", 1.0, 110.0)
    assert om._position_book("BTC/USDT") == pytest.approx((2.0, 105.0))
    assert om._apply_fifo("BTC/USDT", "sell", 1.0, 120.0) == pytest.approx(100.0)
    assert om._position_book("BTC/USDT") == pytest.approx((1.0, 110.0))


@pytest.mark.asyncio
async def test_resync_protective_skips_short(om):
    """空头不得因\"可保护量 0\"去撤单（本来就没有 sell 方向止损）。"""
    om._apply_fifo("BTC/USDT", "sell", 1.0, 100.0)
    released = []

    class _P:
        async def sync(self, *a, **k):
            raised = AssertionError("空头不应进入 protective.sync")
            raise raised

        async def release(self, symbol):
            released.append(symbol)
            return True

    om.protective = _P()
    om.paper = False
    await om._resync_protective("BTC/USDT", 100.0)
    assert released == []
