"""回归：限价 maker 成交实测探针（engine/maker_probe.py）。

安全要点（必须被测试锁住）：
- 挂单失败/异常时**必撤单**（不能留单在交易所）；
- 未成交的单要撤，已成交的**不撤**（撤已成交单会报错）；
- 数量极小（默认 0.0001）且价格挂在盘口**外侧**（buy 挂 bid 下方、sell 挂 ask 上方）
  ⇒ 不会立刻成交成 taker，正是"排队"的模拟；
- 批量探测要给出各档成交率汇总。
"""
import asyncio

import pytest

from engine.maker_probe import MakerFillProber, MakerProbeResult, probe_maker_fill_rate


class _FakeMgr:
    """假交易所：可控制是否成交、何时成交、抛错。"""

    def __init__(self, *, fill_after: int = 0, fail_create: bool = False,
                 bid: float = 100.0, ask: float = 101.0, fail_cancel: bool = False):
        self.fill_after = fill_after        # 第几次轮询后成交（0 = 从不成交）
        self.fail_create = fail_create
        self.fail_cancel = fail_cancel
        self.bid, self.ask = bid, ask
        self.created = []
        self.cancelled = []
        self.polls = 0
        self._order_id = 0

    async def fetch_ticker(self, symbol):
        return {"bid": self.bid, "ask": self.ask, "last": (self.bid + self.ask) / 2}

    async def create_order(self, symbol, otype, side, amount, price=None, params=None):
        if self.fail_create:
            raise RuntimeError("交易所拒单")
        self._order_id += 1
        oid = f"O{self._order_id}"
        self.created.append({"id": oid, "symbol": symbol, "otype": otype,
                             "side": side, "amount": amount, "price": price})
        return {"id": oid, "status": "open"}

    async def fetch_order(self, order_id, symbol):
        self.polls += 1
        filled = self.created[0]["amount"] if self.polls >= self.fill_after > 0 else 0.0
        out = {"id": order_id, "filled": filled, "amount": self.created[0]["amount"]}
        if filled:
            out.update({"average": self.created[0]["price"], "price": self.created[0]["price"],
                        "fee": {"cost": 0.000002, "currency": "USDT"}})
        return out

    async def cancel_order(self, order_id, symbol):
        if self.fail_cancel:
            raise RuntimeError("撤单失败")
        self.cancelled.append(order_id)
        return {"id": order_id, "status": "canceled"}


def test_buy_limit_is_placed_below_bid():
    """买单必须挂在 bid **下方** ⇒ 不会立刻成交成 taker。"""
    mgr = _FakeMgr()
    r = asyncio.run(MakerFillProber(mgr, poll_interval=0.5).probe(
        "BTC/USDT", side="buy", offset_pct=0.01, wait_sec=1, amount=0.001))
    assert r.placed is True
    assert r.limit_price < mgr.bid
    assert r.cancelled is True, "未成交必须撤单"


def test_sell_limit_is_placed_above_ask():
    mgr = _FakeMgr()
    r = asyncio.run(MakerFillProber(mgr, poll_interval=0.5).probe(
        "BTC/USDT", side="sell", offset_pct=0.01, wait_sec=1, amount=0.001))
    assert r.placed is True
    assert r.limit_price > mgr.ask
    assert r.cancelled is True


def test_filled_order_is_not_cancelled_and_records_fill():
    mgr = _FakeMgr(fill_after=1)
    r = asyncio.run(MakerFillProber(mgr, poll_interval=0.5).probe(
        "BTC/USDT", side="buy", offset_pct=0.01, wait_sec=3, amount=0.001))
    assert r.filled is True
    assert r.filled_amount == pytest.approx(0.001)
    assert r.cancelled is False, "已成交的单不应再撤（撤了会报错）"
    assert r.fee == pytest.approx(0.000002)
    assert r.to_dict()["fill_ratio"] == pytest.approx(1.0)


def test_order_is_cancelled_even_when_exchange_errors_midway():
    """交易所中途报错时也不能把单留在交易所。"""
    mgr = _FakeMgr(fail_cancel=False)
    mgr.fetch_order = None  # 触发 AttributeError → 走 except 分支
    r = asyncio.run(MakerFillProber(mgr, poll_interval=0.5).probe(
        "BTC/USDT", side="buy", offset_pct=0.01, wait_sec=1, amount=0.001))
    assert r.error is not None
    assert r.cancelled is True, "异常路径也必须撤单"
    assert mgr.cancelled, "撤单必须真的发出去了"


def test_create_failure_reports_error_without_order():
    mgr = _FakeMgr(fail_create=True)
    r = asyncio.run(MakerFillProber(mgr, poll_interval=0.5).probe(
        "BTC/USDT", side="buy", wait_sec=1, amount=0.001))
    assert r.placed is False
    assert r.error and "交易所拒单" in r.error
    assert r.cancelled is False


def test_empty_orderbook_is_reported_not_crashed():
    mgr = _FakeMgr(bid=0, ask=0)
    r = asyncio.run(MakerFillProber(mgr, poll_interval=0.5).probe(
        "BTC/USDT", side="buy", wait_sec=1, amount=0.001))
    assert r.placed is False
    assert r.error and "盘口" in r.error


def test_batch_probe_reports_fill_rate_per_offset():
    mgr = _FakeMgr(fill_after=1)
    out = asyncio.run(probe_maker_fill_rate(
        mgr, "BTC/USDT", offsets_pct=(0.001, 0.005), wait_sec=2, amount=0.001))
    assert out["source"] == "testnet"
    assert len(out["probes"]) == 2
    assert out["summary"]["probes"] == 2
    assert 0.0 <= out["summary"]["fill_rate"] <= 1.0
    for p in out["probes"]:
        assert "offset_pct" in p
        assert p["source"] == "testnet"


def test_result_dict_is_json_serializable():
    r = MakerProbeResult(symbol="BTC/USDT", side="buy", limit_price=1.0, amount=1.0)
    d = r.to_dict()
    import json
    json.dumps(d)  # 不得抛异常
    assert d["source"] == "testnet"
