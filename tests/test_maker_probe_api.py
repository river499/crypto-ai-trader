"""回归：maker 成交实测端点的**安全约束**（2026-10-22 item 2）。

本端点会在交易所挂真实订单（沙箱内），因此"能不能打到真单"必须被测试锁死。
"""
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from web.api.exchanges import MakerProbeIn, maker_probe


def test_request_model_has_no_testnet_field():
    """**没有 testnet 开关** ⇒ 不存在"传 testnet=False 打真单"的路径。"""
    assert "testnet" not in MakerProbeIn.model_fields
    # 显式传 testnet 字段必须被拒（extra="forbid"）
    with pytest.raises(ValidationError):
        MakerProbeIn(exchange="okx", symbol="BTC/USDT", side="buy",
                     offset_pct=0.005, wait_sec=20.0, amount=0.0001,
                     testnet=False)


def test_request_model_defaults_are_conservative():
    m = MakerProbeIn()
    assert m.exchange == "okx"
    assert m.symbol == "BTC/USDT"
    assert m.amount == 0.0001
    assert m.offset_pct == 0.005


@pytest.mark.asyncio
async def test_endpoint_rejects_illegal_side():
    class _DB:
        async def kv_get_secret(self, key, default=None):
            return "x"

    with pytest.raises(HTTPException) as ei:
        await maker_probe(MakerProbeIn(side="hold"), _DB())
    assert ei.value.status_code == 400


@pytest.mark.asyncio
async def test_endpoint_rejects_oversized_amount():
    """数量上限 0.01：防止误设大单。"""
    class _DB:
        async def kv_get_secret(self, key, default=None):
            return "x"

    with pytest.raises(HTTPException) as ei:
        await maker_probe(MakerProbeIn(amount=5.0), _DB())
    assert ei.value.status_code == 400
    assert "amount" in ei.value.detail


@pytest.mark.asyncio
async def test_endpoint_rejects_bad_offset_and_wait():
    class _DB:
        async def kv_get_secret(self, key, default=None):
            return "x"

    with pytest.raises(HTTPException):
        await maker_probe(MakerProbeIn(offset_pct=0.0), _DB())
    with pytest.raises(HTTPException):
        await maker_probe(MakerProbeIn(offset_pct=0.9), _DB())
    with pytest.raises(HTTPException):
        await maker_probe(MakerProbeIn(wait_sec=9999.0), _DB())


@pytest.mark.asyncio
async def test_endpoint_requires_credentials():
    class _DB:
        async def kv_get_secret(self, key, default=None):
            return None

    with pytest.raises(HTTPException) as ei:
        await maker_probe(MakerProbeIn(), _DB())
    assert ei.value.status_code == 400
    assert "API Key" in ei.value.detail
