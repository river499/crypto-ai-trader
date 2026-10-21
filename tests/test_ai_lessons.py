"""Round 3 回归：**AI 长期记忆（教训库）**（第 52 批，用户提出"让 AI 认识到一直以来的错误"）。

背景：AI 每次调用都是冷启动，历史失败（密度不足/过拟合/迭代门未过）从不被记住 ⇒ 重蹈覆辙
（真实库证据：修复前 23 次迭代全因同一原因被拒、5 次设计全死于密度门）。
实现：`ai/lessons.py::LessonsStore` 按执行器持久化教训（db.kv JSON），
并在 design()/iterate() 的**调用点**注入提示词（user 消息末尾）；失败发生时在**落点**记录。
"""
from __future__ import annotations

import inspect

import pytest

from ai.lessons import LessonsStore
from ai.strategy_designer import StrategyDesigner


class _KV:
    """与 db.kv_get/kv_set 契约一致的最小内存 KV。"""

    def __init__(self):
        self.store = {}

    async def kv_get(self, k):
        return self.store.get(k)

    async def kv_set(self, k, v):
        self.store[k] = v


@pytest.mark.asyncio
async def test_roundtrip_persists_and_renders_block():
    db = _KV()
    s = LessonsStore(db)
    assert await s.block() == "", "空库必须返回空串（不注入噪音）"
    await s.record("dual_ma", "density", "近 1000 根仅 2 笔/1000，被拒")
    await s.record("dual_ma", "overfit", "疑似过拟合：降低参数自由度")
    blk = await s.block()
    assert "[dual_ma · density]" in blk and "[dual_ma · overfit]" in blk
    assert "本软件在真实回测中累计的失败教训" in blk
    # 新实例（模拟重启后）仍能读到 —— 持久化不是进程内
    s2 = LessonsStore(db)
    assert "2 笔/1000" in await s2.block()


@pytest.mark.asyncio
async def test_cap_and_dedupe():
    db = _KV()
    s = LessonsStore(db)
    for i in range(15):
        await s.record("grid", "density", f"第{i}次密度失败")
    items = (await s.load())["grid"]
    assert len(items) == 10, "按执行器上限 10 条"
    assert items[0]["text"].startswith("第5"), "保留最新的 10 条"
    await s.record("grid", "density", "第14次密度失败")   # 重复
    assert len((await s.load())["grid"]) == 10, "完全重复不堆日志"


@pytest.mark.asyncio
async def test_block_filters_by_executor():
    db = _KV()
    s = LessonsStore(db)
    await s.record("price_action", "density", "pullback 才能提频")
    await s.record("dual_ma", "density", "dual_ma 教训")
    blk = await s.block(["price_action"])
    assert "pullback" in blk and "dual_ma 教训" not in blk


def test_design_injects_and_records_lessons():
    src = inspect.getsource(StrategyDesigner.design)
    assert "safe_block" in src and '"density"' in src, "design() 未接入教训库"
    assert 'lessons_block = await safe_block(self._db, list(allowed))' in src, \
        "设计调用点未注入教训块"
    assert "safe_record" in src, "设计通道没有记录失败教训的落点"


def test_iterate_injects_and_records_lessons():
    import ai.iteration as it
    src = inspect.getsource(it.StrategyIteration.iterate)
    assert "safe_block" in src, "iterate() 未接入教训库"
    assert 'lessons_block = await safe_block(self._db, [_ex] if _ex else None)' in src, \
        "迭代调用点未注入教训块（按父代执行器过滤）"
    assert '"gate"' in src, "迭代门被拒未记录教训"


@pytest.mark.asyncio
async def test_density_failure_records_a_lesson():
    """行为用例：一次真实密度被拒 ⇒ 教训落库，下次 block() 可见。"""
    import sqlite3
    from pathlib import Path

    import ai.strategy_designer as sd

    root = Path(".").resolve()
    con = sqlite3.connect(str(root / "data" / "klines.db"))
    try:
        rows = con.execute(
            "SELECT ts, open, high, low, close, volume FROM klines "
            "WHERE symbol='BTC/USDT' AND timeframe='1h' ORDER BY ts DESC LIMIT ?",
            (sd._DENSITY_ALT_CANDLES + 500,)).fetchall()
    finally:
        con.close()
    rows = list(reversed(rows))
    candles = [[int(r[0] / 1000 if r[0] < 1e11 else r[0]), float(r[1]), float(r[2]),
                float(r[3]), float(r[4]), float(r[5] or 0.0)] for r in rows]
    snap = {"symbol": "BTC/USDT", "timeframe": "1h", "price": float(candles[-1][4]),
            "candles": candles}

    class _Bus:
        def publish(self, *a, **k):
            pass

    class _Client:
        def __init__(self):
            self.calls = 0

        async def chat_json_validated(self, *a, **k):
            self.calls += 1
            from strategies.grid import GridStrategy
            return {"name": "e2e_grid", "title": "t", "description": "d", "logic": "l",
                    "executor": "grid", "params": dict(GridStrategy().params),
                    "risk_tips": []}

    db = _KV()
    des = StrategyDesigner(client=_Client(), db=db, bus=_Bus())
    out = await des.design(snap, recent_trades=[], guard_candles=candles)
    assert out.get("blocked_by_signal_density") or not out.get("registered"), \
        "grid 默认参数应被密度门拦下（预置条件）"
    blk = await LessonsStore(db).block()
    assert "[grid · density]" in blk, f"密度被拒后教训未落库；block()={blk!r}"
