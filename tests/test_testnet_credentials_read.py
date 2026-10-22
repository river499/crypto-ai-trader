"""回归：模拟盘凭据的**读接口**（前端表单用）必须只返回"有/无"，绝不返回密钥。"""
import pytest

from web.api.exchanges import get_testnet_credentials, save_testnet_credentials, TestnetCredsIn


class _DB:
    def __init__(self, initial=None):
        self.kv = dict(initial or {})

    async def kv_get_secret(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value, is_secret=False):
        self.kv[key] = value


@pytest.mark.asyncio
async def test_get_returns_presence_flags_only():
    db = _DB({
        "exchange_okx_testnet_api_key": "SUPERSECRETKEY",
        "exchange_okx_testnet_secret": "SUPERSECRETSECRET",
    })
    out = await get_testnet_credentials(db)
    assert out["okx"]["has_api_key"] is True
    assert out["okx"]["has_secret"] is True
    # 绝不能出现密钥内容
    blob = repr(out)
    assert "SUPERSECRETKEY" not in blob
    assert "SUPERSECRETSECRET" not in blob


@pytest.mark.asyncio
async def test_get_reports_missing_credentials():
    db = _DB()
    out = await get_testnet_credentials(db)
    for ex in ("binance", "okx", "bybit", "bitget"):
        assert out[ex]["has_api_key"] is False
        assert out[ex]["has_secret"] is False


@pytest.mark.asyncio
async def test_save_then_read_roundtrip():
    db = _DB()
    await save_testnet_credentials(
        TestnetCredsIn(exchange="okx", api_key="K", secret="S", password="P"), db)
    out = await get_testnet_credentials(db)
    assert out["okx"]["has_api_key"] is True
    assert out["okx"]["has_secret"] is True
    # 实盘槽不受影响
    assert "exchange_okx_api_key" not in db.kv
