"""实盘 swap 路由基建回归：symbol 换算 + 合约路由只读安全约束。

背景（2026-10 合约改造第四步）：OKX 合约账户支持——ExchangeManager 新增
swap symbol 换算 + set_leverage + create_contract_order（合约下单路由）；
web API 只暴露只读演练 endpoint（默认 testnet=True 防误打真单）。
不碰动钱路径：create_contract_order 未接入任何自动执行；本测试只验证
纯函数换算 + 模型默认安全值。
"""
import pytest

from exchange.manager import ExchangeManager


def test_swap_symbol_conversion():
    """现货 → swap 换算（USDT-M 永续 :USDT 后缀）+ 反向。"""
    assert ExchangeManager.to_swap_symbol("BTC/USDT") == "BTC/USDT:USDT"
    assert ExchangeManager.to_swap_symbol("ETH/USDT:USDT") == "ETH/USDT:USDT"
    assert ExchangeManager.to_swap_symbol("XAUT/USDT") == "XAUT/USDT:USDT"
    assert ExchangeManager.from_swap_symbol("BTC/USDT:USDT") == "BTC/USDT"
    assert ExchangeManager.from_swap_symbol("BTC/USDT") == "BTC/USDT"


def test_swap_symbol_rejects_bad():
    """非法 symbol 显式报错（防静默错误路由）。"""
    with pytest.raises(ValueError):
        ExchangeManager.to_swap_symbol("")
    with pytest.raises(ValueError):
        ExchangeManager.to_swap_symbol("BTCUSDT")  # 缺 /


def test_contract_query_defaults_testnet():
    """合约路由 endpoint 安全默认：testnet=True（防误打真单）。"""
    from web.api.exchanges import ContractIn
    m = ContractIn()
    assert m.testnet is True, "默认必须 testnet 演练，绝不默认打真单"
    assert m.exchange == "okx" and m.symbol == "BTC/USDT"


def test_create_contract_order_passthrough():
    """合约下单参数组装：swap symbol + tdMode + reduceOnly（用 mock 客户端验证）。"""
    import asyncio

    class _FakePrivate:
        def __init__(self):
            self.calls = []

        async def create_order(self, symbol, otype, side, amount, price, params):
            self.calls.append((symbol, otype, side, amount, price, params))
            return {"id": "1", "symbol": symbol}

    class _FakeMgr(ExchangeManager):
        def __init__(self):
            super().__init__("okx")
            self._private = _FakePrivate()

        async def start(self, *a, **kw):
            pass

        def _require_private(self):
            return self._private

    async def _run():
        mgr = _FakeMgr()
        await mgr.create_contract_order("BTC/USDT", "market", "sell", 0.1,
                                        reduce_only=True)
        sym, otype, side, amount, price, params = mgr._private.calls[0]
        assert sym == "BTC/USDT:USDT", sym
        assert params.get("tdMode") == "isolated"
        assert params.get("reduceOnly") is True
        # 普通订单不带 reduceOnly
        await mgr.create_contract_order("ETH/USDT", "limit", "buy", 1.0, 3000.0)
        _, _, _, _, _, p2 = mgr._private.calls[1]
        assert p2.get("reduceOnly") is None, "普通下单不应带 reduceOnly"

    asyncio.run(_run())
