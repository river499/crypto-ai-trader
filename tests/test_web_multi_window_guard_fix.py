"""POST /api/backtest/multi-window：windows 参数校验 + 不阻塞事件循环。

修复前：
  1) `wins = [tuple(w) for w in ...]` 后解包 → windows 项不是二元组时 ValueError
     裸抛（HTTP 500，而非 400）；
  2) 窗口上界无上限（limit 的 5000 封顶管不到 windows），[[0, 10**9]] 会原样传给
     generate_demo/load_klines_cached；
  3) 数据准备与逐窗口回测全在事件循环上同步执行（实测 windows=[[0,100000]]
     冻结事件循环 669ms）。
"""
import asyncio
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from web.api import backtest as bt_api
from web.deps import get_db


@pytest.fixture
def api():
    app = FastAPI()
    app.include_router(bt_api.router)
    app.dependency_overrides[get_db] = lambda: None
    return TestClient(app, raise_server_exceptions=False)


def _post(api, windows):
    return api.post("/api/backtest/multi-window",
                    json={"data_source": "demo", "limit": 1000, "windows": windows})


def test_bad_window_arity_is_400(api):
    r = _post(api, [[0, 100, 200]])
    assert r.status_code == 400, f"应 400 参数错误，实际 {r.status_code}: {r.text[:120]}"
    assert "[start, end]" in r.json()["detail"]


def test_reversed_window_is_400(api):
    r = _post(api, [[500, 100]])
    assert r.status_code == 400 and "非法" in r.json()["detail"]


def test_oversized_window_is_400(api):
    r = _post(api, [[0, 10 ** 9]])
    assert r.status_code == 400, f"超上限窗口应 400，实际 {r.status_code}"
    assert "上限" in r.json()["detail"]


def test_oversized_window_never_reaches_data_loader(api, monkeypatch):
    """关键后果：校验必须发生在取数之前（否则单请求申请 10 亿根K线）。"""
    calls = []
    import backtest.data_loader as dl
    orig = dl.generate_demo
    monkeypatch.setattr(dl, "generate_demo",
                        lambda *a, **k: calls.append(k) or orig(n=100))
    _post(api, [[0, 10 ** 9]])
    assert calls == [], f"非法窗口不得触达取数：{calls}"


def test_normal_window_still_works(api):
    r = _post(api, [[0, 300], [300, 600]])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and len(body["windows"]) == 2
    assert [w["window"] for w in body["windows"]] == [[0, 300], [300, 600]]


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


async def test_multi_window_runs_off_the_event_loop(monkeypatch):
    """逐窗口回测（纯 Python 撮合循环）必须在线程池执行，不得占住事件循环。"""
    import backtest.engine as be

    def _slow(df, cfg, wins, bootstrap=False):
        time.sleep(0.5)                      # 模拟 CPU 密集回测
        return [{"window": list(w), "rows": 1, "metrics": {}} for w in wins]

    monkeypatch.setattr(be, "run_multi_window", _slow)
    body = bt_api.BacktestRequest(data_source="demo", limit=5000,
                                  windows=[[0, 300], [300, 600]])
    stall = await _max_loop_stall(lambda: bt_api.run_multi_window_api(body, db=None))
    assert stall < 0.25, f"事件循环被阻塞 {stall * 1000:.0f}ms（修复前为完整 500ms）"
