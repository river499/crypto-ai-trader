"""回归：maker 实测的**前置条件自检**（余额/规格够不够测）。

为什么需要：实测要真的挂单，交易所有最小下单量/最小金额约束。
余额不够时探测会被拒单 ⇒ 应在探测**之前**就告诉用户"还差多少 USDT"，
而不是让探测失败后再猜原因。
"""
import pytest
from fastapi import HTTPException

from web.api.exchanges import maker_probe_precheck


class _DB:
    def __init__(self, initial=None):
        self.kv = dict(initial or {})

    async def kv_get_secret(self, key, default=None):
        return self.kv.get(key, default)


@pytest.mark.asyncio
async def test_precheck_requires_credentials():
    with pytest.raises(HTTPException) as ei:
        await maker_probe_precheck("okx", "BTC/USDT", _DB())
    assert ei.value.status_code == 400
    assert "API Key" in ei.value.detail


@pytest.mark.asyncio
async def test_precheck_reports_shortfall(monkeypatch):
    """余额不足时必须报出**还差多少**，而不是笼统失败。"""
    import exchange.manager as emod

    class _Mgr:
        def __init__(self, exchange, timeout_ms=10000):
            self._private = type("P", (), {"markets": {
                "BTC/USDT": {"limits": {"amount": {"min": 0.00001},
                                       "cost": {"min": 0.0}}}}})()

        async def start(self, *a, **k):
            return None

        async def fetch_balance(self):
            return {"free": {"USDT": 0.75}}

        async def fetch_ticker(self, symbol):
            return {"bid": 80000.0, "ask": 80001.0}

        async def close(self):
            return None

    monkeypatch.setattr(emod, "ExchangeManager", _Mgr)
    db = _DB({"exchange_okx_api_key": "K", "exchange_okx_secret": "S"})
    out = await maker_probe_precheck("okx", "BTC/USDT", db)
    assert out["sufficient"] is False
    assert out["shortfall_usdt"] == pytest.approx(0.8 - 0.75, abs=1e-6)
    assert "差" in out["hint"]
    assert out["min_amount"] == pytest.approx(0.00001)


@pytest.mark.asyncio
async def test_precheck_sufficient(monkeypatch):
    import exchange.manager as emod

    class _Mgr:
        def __init__(self, exchange, timeout_ms=10000):
            self._private = type("P", (), {"markets": {
                "BTC/USDT": {"limits": {"amount": {"min": 0.00001},
                                       "cost": {"min": 0.0}}}}})()

        async def start(self, *a, **k):
            return None

        async def fetch_balance(self):
            return {"free": {"USDT": 100.0}}

        async def fetch_ticker(self, symbol):
            return {"bid": 80000.0, "ask": 80001.0}

        async def close(self):
            return None

    monkeypatch.setattr(emod, "ExchangeManager", _Mgr)
    db = _DB({"exchange_okx_api_key": "K", "exchange_okx_secret": "S"})
    out = await maker_probe_precheck("okx", "BTC/USDT", db)
    assert out["sufficient"] is True
    assert out["shortfall_usdt"] == 0.0
    assert out["free_usdt"] == pytest.approx(100.0)
