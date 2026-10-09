"""代理配置端点不得在事件循环上同步探测代理（修复前实测冻结 1230ms）。

web/api/proxy.py 的 set_proxy / select_proxy_node 在 reset_proxy_cache() 之后直接读
settings.resolved_proxy：该读取会做阻塞 socket 探测（显式代理 0.4s 超时 + 本地端口
扫描），不通的代理实测让事件循环停摆 1.2s。get_proxy 早已用 asyncio.to_thread 规避。
"""
import asyncio
import time
from pathlib import Path

import pytest

from config.settings import settings
from web.api import proxy as proxy_api


async def _max_loop_stall(coro_factory, tick=0.005):
    """跑 coro_factory() 时统计事件循环最长停摆（心跳间隔的最大值）。"""
    stalls, stop = [], False

    async def beat():
        last = time.perf_counter()
        while not stop:
            await asyncio.sleep(tick)
            now = time.perf_counter()
            stalls.append(now - last)
            last = now

    hb = asyncio.create_task(beat())
    await asyncio.sleep(0.02)
    try:
        await coro_factory()
    finally:
        stop = True
        await hb
    return max(stalls or [0.0])


@pytest.fixture
def slow_resolver(monkeypatch, tmp_path):
    """把代理探测替换成 0.5s 阻塞（等价于"填了一个不通的代理"）。"""
    monkeypatch.setattr(proxy_api, "OVERRIDE_FILE", tmp_path / "proxy_config.json")
    monkeypatch.setattr(settings, "proxy_url", "")

    def _slow():
        time.sleep(0.5)
        return "http://127.0.0.1:17890"

    monkeypatch.setattr(settings, "_resolve_proxy_sync", _slow, raising=False)
    settings.reset_proxy_cache()
    yield
    settings.reset_proxy_cache()


async def test_set_proxy_does_not_block_loop(slow_resolver):
    box = {}

    async def _call():
        box["out"] = await proxy_api.set_proxy(
            proxy_api.ProxyConfigIn(proxy_url="http://127.0.0.1:17890"))

    stall = await _max_loop_stall(_call)
    # 500ms 的探测必须落在工作线程里；修复前这里是完整的 ~500ms 停摆
    assert stall < 0.25, f"事件循环被阻塞 {stall * 1000:.0f}ms"
    out = box["out"]
    assert out["ok"] is True and out["resolved_proxy"] == "http://127.0.0.1:17890"
    assert out["unreachable"] is False and out["auto_detected"] is False
    assert (Path(proxy_api.OVERRIDE_FILE)).exists(), "仍须持久化代理覆盖配置"


async def test_clear_proxy_still_auto_detects(slow_resolver):
    out = await proxy_api.set_proxy(proxy_api.ProxyConfigIn(proxy_url="   "))
    assert out["proxy_url"] == "" and out["auto_detected"] is True


async def test_select_proxy_node_does_not_block_loop(slow_resolver):
    stall = await _max_loop_stall(
        lambda: proxy_api.select_proxy_node(proxy_api.ProxySelectIn(
            node={"type": "socks5", "url": "socks5://127.0.0.1:7891"})))
    assert stall < 0.25, f"事件循环被阻塞 {stall * 1000:.0f}ms"
