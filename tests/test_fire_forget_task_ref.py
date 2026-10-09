"""bug 搜查修复的回归保护：fire-and-forget 任务必须保存强引用、异常必须可见。

背景（2026-10 bug 搜查）：`core/notify.py::notify` 与 `engine/monitor.py::_publish`
都用 `loop.create_task(...)` 发了就丢——asyncio 文档明确要求保存返回值，否则任务
可能在执行途中被 GC 回收（"task disappearing mid-execution"），表现为**通知/告警
静默丢失**；同时异常无人取回，会打 "Task exception was never retrieved"。

本测试锁的是修复后的**契约**（挂起期间有强引用、结束即释放、异常被记录），
而不是去复现 GC 时序（那个依赖解释器内部时序，不稳定）。
"""
import asyncio
import gc
import logging

import pytest

from core import notify as notify_mod
from engine.monitor import AlertMonitor


@pytest.mark.asyncio
async def test_notify_holds_strong_ref_until_done(monkeypatch):
    """notify 在发送期间必须持有任务强引用，结束后清空（不泄漏）。"""
    started = asyncio.Event()
    release = asyncio.Event()
    calls = {"n": 0}

    async def _fake_send(db, title, message):
        calls["n"] += 1
        started.set()
        await release.wait()

    monkeypatch.setattr(notify_mod, "_send_all", _fake_send)
    notify_mod._PENDING.clear()

    await notify_mod.notify(None, "单元测试-强引用", "x", force=True)
    await asyncio.wait_for(started.wait(), timeout=2)

    gc.collect()                       # 主动 GC：有强引用时任务仍在挂起集合里
    assert notify_mod._PENDING, "发送期间必须保存任务强引用（否则可能被 GC 回收）"
    assert calls["n"] == 1

    release.set()
    for _ in range(50):
        await asyncio.sleep(0.01)
        if not notify_mod._PENDING:
            break
    assert not notify_mod._PENDING, "任务结束后必须从挂起集合移除（避免长期泄漏）"


@pytest.mark.asyncio
async def test_notify_surfaces_task_exception(monkeypatch, caplog):
    """发送任务内部异常必须被记录（原来无人取回 → 静默失败）。"""
    async def _boom(db, title, message):
        raise RuntimeError("渠道全部失败")

    monkeypatch.setattr(notify_mod, "_send_all", _boom)
    notify_mod._PENDING.clear()

    with caplog.at_level(logging.WARNING, logger=notify_mod.log.name):
        await notify_mod.notify(None, "单元测试-异常可见", "x", force=True)
        for _ in range(50):
            await asyncio.sleep(0.01)
            if not notify_mod._PENDING:
                break

    assert not notify_mod._PENDING
    assert any("渠道全部失败" in (r.getMessage() or "") for r in caplog.records), \
        "任务异常必须落到日志（否则失败无声无息）"


@pytest.mark.asyncio
async def test_monitor_publish_holds_strong_ref(tmp_path):
    """AlertMonitor 发布告警同样要持有强引用，且结束后释放。"""
    published = []
    started = asyncio.Event()
    release = asyncio.Event()

    class _Bus:
        async def publish(self, event):
            published.append(event)
            started.set()
            await release.wait()

    mon = AlertMonitor(bus=_Bus(), log_dir=str(tmp_path))
    mon.alert("info", "unit", "回归用", key="unit-key")
    await asyncio.wait_for(started.wait(), timeout=2)

    gc.collect()
    assert mon._pending_tasks, "发布期间必须保存任务强引用"

    release.set()
    for _ in range(50):
        await asyncio.sleep(0.01)
        if not mon._pending_tasks:
            break
    assert not mon._pending_tasks, "发布结束后必须释放引用"
    assert published and published[0].payload.get("message") == "回归用"
