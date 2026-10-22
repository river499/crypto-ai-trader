"""回归：模拟盘凭据独立槽 + 密钥环境自检（2026-10-22）。

背景（实测）：OKX 的 API Key **与所请求的环境绑定** —— 实盘 key 跑 testnet 会返回
`APIKey does not match current environment` (50101)。此前项目只有一套凭据槽，
要做模拟盘实测就必须覆盖实盘 key（危险且不便）⇒ 新增独立模拟盘槽。
"""
import pytest
from fastapi import HTTPException

from exchange.key_env import classify_error, redact, summarize_probe
from web.api.exchanges import (
    TestnetCredsIn,
    _load_creds,
    save_testnet_credentials,
)


class _DB:
    """最小 DB 替身：只实现 kv_get_secret / kv_set。"""

    def __init__(self, initial=None):
        self.kv = dict(initial or {})

    async def kv_get_secret(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value, is_secret=False):
        self.kv[key] = value


# ---------------- 凭据槽 ----------------

@pytest.mark.asyncio
async def test_testnet_slot_is_preferred_when_present():
    db = _DB({
        "exchange_okx_api_key": "LIVE_KEY",
        "exchange_okx_secret": "LIVE_SECRET",
        "exchange_okx_testnet_api_key": "TEST_KEY",
        "exchange_okx_testnet_secret": "TEST_SECRET",
    })
    k, sec, pw = await _load_creds(db, "okx", testnet=True)
    assert k == "TEST_KEY" and sec == "TEST_SECRET"


@pytest.mark.asyncio
async def test_testnet_falls_back_to_live_slot_when_absent():
    db = _DB({"exchange_okx_api_key": "LIVE_KEY", "exchange_okx_secret": "LIVE_SECRET"})
    k, sec, _ = await _load_creds(db, "okx", testnet=True)
    assert k == "LIVE_KEY", "没有模拟盘凭据时应回落到实盘槽（保持兼容）"


@pytest.mark.asyncio
async def test_live_read_never_uses_testnet_slot():
    db = _DB({
        "exchange_okx_api_key": "LIVE_KEY",
        "exchange_okx_testnet_api_key": "TEST_KEY",
    })
    k, _, _ = await _load_creds(db, "okx", testnet=False)
    assert k == "LIVE_KEY", "实盘读路径不得被模拟盘槽污染"


@pytest.mark.asyncio
async def test_saving_testnet_credentials_does_not_touch_live_slot():
    db = _DB({"exchange_okx_api_key": "LIVE_KEY", "exchange_okx_secret": "LIVE_SECRET"})
    body = TestnetCredsIn(exchange="okx", api_key="T", secret="S", password="P")
    out = await save_testnet_credentials(body, db)
    assert out["ok"] is True
    assert db.kv["exchange_okx_testnet_api_key"] == "T"
    assert db.kv["exchange_okx_testnet_secret"] == "S"
    assert db.kv["exchange_okx_testnet_password"] == "P"
    # 实盘槽必须原样保留
    assert db.kv["exchange_okx_api_key"] == "LIVE_KEY"
    assert db.kv["exchange_okx_secret"] == "LIVE_SECRET"


@pytest.mark.asyncio
async def test_saving_testnet_credentials_requires_key_and_secret():
    db = _DB()
    with pytest.raises(HTTPException) as ei:
        await save_testnet_credentials(TestnetCredsIn(api_key="", secret=""), db)
    assert ei.value.status_code == 400


# ---------------- 环境判定 ----------------

def test_classify_env_mismatch():
    assert classify_error('okx {"msg":"APIKey does not match current environment.","code":"50101"}') \
        == "env_mismatch"


def test_classify_network():
    assert classify_error("ProxyError: Host unreachable") == "network"
    assert classify_error("Read timed out") == "network"


def test_classify_invalid_key():
    assert classify_error("Invalid API key") == "invalid"


def test_summarize_live_key_explains_50101():
    out = summarize_probe(live_ok=True, testnet_ok=False,
                          live_err="", testnet_err="APIKey does not match current environment")
    assert out["environment"] == "live"
    assert "50101" in out["hint"]
    assert "模拟盘" in out["hint"]


def test_summarize_testnet_key():
    out = summarize_probe(live_ok=False, testnet_ok=True)
    assert out["environment"] == "testnet"
    assert "不碰真钱" in out["hint"]


def test_summarize_unknown_when_network_failed():
    out = summarize_probe(False, False, live_err="ProxyError: Host unreachable",
                          testnet_err="ProxyError: Host unreachable")
    assert out["environment"] == "unknown"
    assert "网络" in out["hint"]


def test_redact_masks_secrets():
    txt = 'failed api_key=ABCDEFGHIJKLMNOP secret=xyz12345678'
    out = redact(txt)
    assert "ABCDEFGHIJKLMNOP" not in out
    assert "xyz12345678" not in out
    assert "***" in out
