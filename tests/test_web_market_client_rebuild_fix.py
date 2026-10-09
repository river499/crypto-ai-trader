"""行情共享 httpx.AsyncClient 必须随代理配置变化重建（web/api/market.py）。

修复前 _get_client 只判断 `_client.is_closed`：用户在「系统设置 → 网络加速」改代理后
（proxy.py → settings.reset_proxy_cache()），行情请求仍走旧代理/直连直到进程重启——
/api/proxy 显示新代理"已生效"，实际所有 /api/market/* 都还走在旧路由上。
"""
import asyncio

import pytest

from config.settings import settings
from web.api import market as market_api

PROXY = "socks5h://127.0.0.1:17891"


def _client_proxy(c):
    """尽力从 httpx 内部读出该客户端绑定的代理（读不到返回 None）。"""
    for _mount, transport in getattr(c, "_mounts", {}).items():
        pool = getattr(transport, "_pool", None)
        url = getattr(pool, "_proxy_url", None)
        if url is not None:
            return str(url)
    return None


@pytest.fixture
async def clean_client(monkeypatch):
    monkeypatch.setattr(settings, "proxy_url", "")
    monkeypatch.setattr(settings, "_resolve_proxy_sync", lambda: "", raising=False)
    settings.reset_proxy_cache()
    await market_api.close_client()
    yield
    await market_api.close_client()
    settings.reset_proxy_cache()


async def test_client_rebuilt_when_proxy_appears(clean_client, monkeypatch):
    c1 = market_api._get_client()
    assert market_api._get_client() is c1, "代理未变时必须复用同一客户端"

    monkeypatch.setattr(settings, "_resolve_proxy_sync", lambda: PROXY, raising=False)
    settings.reset_proxy_cache()
    await asyncio.to_thread(lambda: settings.resolved_proxy)   # 代理探测（线程内）

    c2 = market_api._get_client()
    assert c2 is not c1, "代理配置变化后必须重建客户端"
    got = _client_proxy(c2)
    if got is None:
        pytest.skip("httpx 内部结构不可读，无法断言代理绑定（身份断言已通过）")
    assert "17891" in got, f"新客户端未绑定新代理: {got}"

    await asyncio.sleep(0)          # 让被替换客户端的关闭任务跑起来
    assert c1.is_closed, "被替换的客户端必须关闭（否则连接池泄漏）"


async def test_close_client_clears_cached_proxy(clean_client, monkeypatch):
    market_api._get_client()
    await market_api.close_client()
    assert market_api._client is None and market_api._client_proxy is None, \
        "close_client 必须同时清掉代理记录（否则下次同代理不会重建）"

    monkeypatch.setattr(settings, "_resolve_proxy_sync", lambda: PROXY, raising=False)
    settings.reset_proxy_cache()
    await asyncio.to_thread(lambda: settings.resolved_proxy)
    c = market_api._get_client()
    assert c is not None and not c.is_closed
    await asyncio.sleep(0)


async def test_same_proxy_is_not_rebuilt(clean_client, monkeypatch):
    monkeypatch.setattr(settings, "_resolve_proxy_sync", lambda: PROXY, raising=False)
    settings.reset_proxy_cache()
    await asyncio.to_thread(lambda: settings.resolved_proxy)
    c1 = market_api._get_client()
    settings.reset_proxy_cache()                 # 缓存失效但代理值不变
    await asyncio.to_thread(lambda: settings.resolved_proxy)
    assert market_api._get_client() is c1, "代理值未变不应重建（避免无谓握手开销）"


class _Resp:
    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {"ok": True}


class _FakeClient:
    """替掉 httpx.AsyncClient：不发真实网络请求。"""

    def __init__(self, **kw):
        self.kw = kw
        self.is_closed = False

    async def get(self, url, params=None):
        return _Resp()

    async def aclose(self):
        self.is_closed = True


async def test_fetch_json_never_probes_proxy_on_event_loop(clean_client, monkeypatch):
    """代理缓存刚失效时（用户刚改完代理）行情请求也不得冻结事件循环。

    settings.resolved_proxy 在缓存失效后是阻塞 socket 探测（实测最坏约 5s），
    _get_client 是同步接口 —— 必须由协程侧先 to_thread 预热。
    """
    import time as _t
    monkeypatch.setattr(settings, "_resolve_proxy_sync",
                        lambda: (_t.sleep(0.5), "")[1], raising=False)
    settings.reset_proxy_cache()
    monkeypatch.setattr(market_api.httpx, "AsyncClient", _FakeClient)

    out = {}

    async def _call():
        out["r"] = await market_api._fetch_json("https://example.com/x")

    stalls, stop = [], False

    async def beat():
        last = _t.perf_counter()
        while not stop:
            await asyncio.sleep(0.005)
            now = _t.perf_counter()
            stalls.append(now - last)
            last = now

    hb = asyncio.create_task(beat())
    await asyncio.sleep(0.02)
    try:
        await _call()
    finally:
        stop = True
        await hb
    assert out["r"] == {"ok": True}
    assert max(stalls) < 0.25, f"_fetch_json 阻塞事件循环 {max(stalls) * 1000:.0f}ms"
