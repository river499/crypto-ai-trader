"""合约下单量纲（contractSize）回归测试（2026-10-20）。

审计 B#11：ccxt 的 swap `amount` 单位是**张**，而本程序内部一律按**基础币数量**。
不换算时 OKX（BTC-USDT-SWAP contractSize=0.01）实际名义额只有本地的 1/100，
并污染账本/保证金/强平价。本文件锁死转换方向与回写口径。
"""
import pytest

from exchange.manager import ExchangeManager


class _FakePrivate:
    def __init__(self, contract_size):
        self.markets = {"BTC/USDT:USDT": {"contractSize": contract_size}}
        self.orders = []

    def amount_to_precision(self, symbol, amount):
        return f"{amount:.6f}"

    async def load_markets(self):
        return self.markets

    async def create_order(self, symbol, otype, side, amount, price, params):
        self.orders.append({"symbol": symbol, "type": otype, "side": side,
                            "amount": amount, "price": price, "params": dict(params or {})})
        return {"id": "oid-1", "amount": amount, "symbol": symbol}


def _mgr(contract_size):
    m = ExchangeManager("okx")
    m._private = _FakePrivate(contract_size)
    return m


@pytest.mark.asyncio
async def test_contract_size_read_from_markets():
    assert await _mgr(0.01).contract_size("BTC/USDT") == pytest.approx(0.01)
    # 缓存生效（第二次不再读 markets）
    m = _mgr(0.01)
    await m.contract_size("BTC/USDT")
    m._private.markets.clear()
    assert await m.contract_size("BTC/USDT") == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_contract_size_falls_back_to_one_without_metadata():
    assert await _mgr(None).contract_size("BTC/USDT") == 1.0
    assert await _mgr(0).contract_size("BTC/USDT") == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("cs,base,expect", [
    (0.01, 0.5, 50.0),      # OKX：0.5 BTC = 50 张
    (1.0, 0.5, 0.5),        # Binance：1 张 = 1 BTC
    (0.1, 2.0, 20.0),
])
async def test_create_contract_order_converts_base_to_contracts(cs, base, expect):
    m = _mgr(cs)
    order = await m.create_contract_order("BTC/USDT", "market", "buy", base)
    sent = m._private.orders[-1]
    assert float(sent["amount"]) == pytest.approx(expect), "发给交易所的必须是张数"
    assert sent["symbol"] == "BTC/USDT:USDT"
    # 回写为基础币数量，调用方账本口径不变
    assert order["amount"] == pytest.approx(base)
    assert order["amount_contracts"] == pytest.approx(expect)


@pytest.mark.asyncio
async def test_contract_order_injects_tdmode_and_reduce_only():
    m = _mgr(0.01)
    await m.create_contract_order("BTC/USDT", "market", "sell", 0.5,
                                  reduce_only=True, params={"tdMode": "cross"})
    sent = m._private.orders[-1]
    assert sent["params"]["tdMode"] == "cross", "显式 tdMode 优先于默认 isolated"
    assert sent["params"]["reduceOnly"] is True


@pytest.mark.asyncio
async def test_rejects_below_one_contract():
    m = _mgr(1.0)
    # 0.0000001 BTC 对齐后为 0 张 → 必须拒绝，不能发一张 0 数量单
    order = await m.create_contract_order("BTC/USDT", "market", "buy", 1e-9)
    assert order == {}
    assert m._private.orders == []
