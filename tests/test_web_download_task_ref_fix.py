"""POST /api/data/download：后台下载任务必须保留强引用。

修复前 web/api/data.py 用 `asyncio.get_event_loop().create_task(_task())` 丢弃返回值：
asyncio 只对 task 持弱引用，挂起中的任务可能被循环 GC 回收
（"Task was destroyed but it is pending!"）——下载静默中止，而 _DL_STATUS 会回落成
「running=False + 空 last_message」，前端（index.html:7871）据此提示"下载完成"。
"""
import asyncio
import gc
import logging

import pytest

from web.api import data as data_api

_INITIAL = {"running": False, "symbol": "", "timeframe": "", "done": 0, "total": 0,
            "current_month": "", "saved_rows": 0, "errors": [], "finished_at": None,
            "last_message": ""}


@pytest.fixture(autouse=True)
async def _clean_status():
    """下载状态是模块级单例：用例前后都复位，避免相互污染。"""
    data_api._DL_STATUS.clear()
    data_api._DL_STATUS.update(_INITIAL)
    getattr(data_api, "_DL_TASKS", set()).clear()   # 修复前无此集合（见断言）
    yield
    for t in list(getattr(data_api, "_DL_TASKS", set())):
        t.cancel()
    await asyncio.sleep(0.05)          # 让 finally 跑完，避免遗留 pending task
    getattr(data_api, "_DL_TASKS", set()).clear()
    data_api._DL_STATUS.clear()
    data_api._DL_STATUS.update(_INITIAL)


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


def _download_tasks():
    return [t for t in asyncio.all_tasks()
            if (t.get_coro().cr_code.co_name if t.get_coro() else "") == "_task"]


def _request():
    return data_api.DownloadRequest(symbol="BTC/USDT", timeframe="1h",
                                    start_year=2024, start_month=1,
                                    end_year=2024, end_month=1)


async def test_download_task_survives_gc_and_status_stays_running(monkeypatch):
    import backtest.binance_history as bh

    async def fake_download(symbol, timeframe, start, end, on_progress=None):
        # 挂在无人引用的裸 future 上：task 与 future 形成内部引用环，
        # 无外部强引用时会被循环 GC 回收（这正是修复前的失效路径）
        await asyncio.get_running_loop().create_future()
        return {"downloaded_months": 1, "saved_rows": 1, "skipped": 0, "errors": []}

    monkeypatch.setattr(bh, "download_months", fake_download)
    cap = _Capture()
    logging.getLogger("asyncio").addHandler(cap)
    try:
        r = await data_api.start_download(_request())
        assert r["ok"] is True
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(_download_tasks()) == 1, "下载任务应已启动"

        for _ in range(3):
            gc.collect()
        await asyncio.sleep(0.05)

        assert len(_download_tasks()) == 1, "挂起中的下载任务被 GC 回收了（缺强引用）"
        assert not [m for m in cap.msgs if "destroyed" in m.lower()], \
            f"出现 Task 被销毁告警: {cap.msgs}"
        assert data_api._DL_STATUS["running"] is True, \
            "任务仍在下载中，状态不得回落成未运行（会导致前端误报下载完成）"
        assert data_api._DL_TASKS, "必须持有下载任务强引用"
    finally:
        logging.getLogger("asyncio").removeHandler(cap)


async def test_download_task_cancelled_settles_status(monkeypatch):
    """正常收尾：任务结束时 finally 仍把运行位置回 False。"""
    import backtest.binance_history as bh

    async def fake_download(symbol, timeframe, start, end, on_progress=None):
        await asyncio.get_running_loop().create_future()
        return {}

    monkeypatch.setattr(bh, "download_months", fake_download)
    await data_api.start_download(_request())
    await asyncio.sleep(0)
    for t in list(getattr(data_api, "_DL_TASKS", set())):
        t.cancel()
    await asyncio.sleep(0.05)
    assert data_api._DL_STATUS["running"] is False
    assert not getattr(data_api, "_DL_TASKS", set()), "任务结束后应自动从强引用集合移除"


async def test_second_download_rejected_while_running(monkeypatch):
    import backtest.binance_history as bh

    async def fake_download(symbol, timeframe, start, end, on_progress=None):
        await asyncio.get_running_loop().create_future()
        return {}

    monkeypatch.setattr(bh, "download_months", fake_download)
    await data_api.start_download(_request())
    await asyncio.sleep(0)
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as ei:
        await data_api.start_download(_request())
    assert ei.value.status_code == 409
