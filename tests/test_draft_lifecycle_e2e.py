"""Round 3 回归：draft（未证明）标记在**整条链**上是否始终生效。

单点修复可能"各自正确、组合失效"，故这里端到端走一遍：
  落库 → 重启恢复 → 迭代父代（真实端点）→ 引擎 AI 参数热更新 → 改名，
并加一条**反向对照**（过了门的策略不得被这些守卫误伤）。
"""
from __future__ import annotations

import asyncio
import json

import pytest

from ai.strategy_designer import mark_status
from core.bus import EventBus
from core.database import AiStrategy, Database
from engine.trading_engine import TradingEngine
from strategies import (_DYNAMIC, get_dynamic, get_strategy, is_draft,
                        list_strategies, register_dynamic, remove_dynamic,
                        rename_dynamic)
from strategies.dynamic_store import restore_from_db

import web.api.ai as ai_api

DRAFT = "r3_draft_case"
RENAMED = "r3_draft_case_renamed"
CLEAN = "r3_clean_case"


class _SpyIteration:
    def __init__(self):
        self.calls = 0

    async def iterate(self, *a, **k):
        self.calls += 1
        return {}


class _SpyEngine:
    def __init__(self):
        self.strategy = get_strategy("dual_ma")
        self.iteration = _SpyIteration()
        self.client = None
        self.db = None
        self.snapped = 0

    async def _current_snapshot(self):
        self.snapped += 1
        return {"symbol": "BTC/USDT", "timeframe": "1h", "candles": [],
                "indicators": {"close": 100.0}}


async def _wait_task(task_id: int, timeout: float = 10.0) -> dict:
    waited = 0.0
    while waited < timeout:
        await asyncio.sleep(0.05)
        waited += 0.05
        with ai_api._AI_TASKS_LOCK:
            t = dict(ai_api._AI_TASKS.get(task_id) or {})
        if t.get("done"):
            return t
    return {}


@pytest.fixture
async def db():
    d = Database("sqlite+aiosqlite:///:memory:")
    await d.init()
    snap = dict(_DYNAMIC)
    try:
        yield d
    finally:
        _DYNAMIC.clear()
        _DYNAMIC.update(snap)
        for n in (DRAFT, RENAMED, CLEAN):
            try:
                remove_dynamic(n)
            except Exception:  # noqa: BLE001
                pass
        await d.close()


async def _seed_draft(db) -> str:
    spec = {"name": DRAFT, "title": "证据不足", "executor": "dual_ma",
            "params": {"fast_period": 10, "slow_period": 30},
            "created_by": "ai_design", "overfit_unverified": True}
    mark_status(spec)                       # 与 design() 同序：标记 → mark_status → 注册
    name = register_dynamic(DRAFT, spec)
    async with db.session() as s:
        s.add(AiStrategy(name=name, spec_json=json.dumps(spec, ensure_ascii=False)))
        await s.commit()
    return name


@pytest.mark.asyncio
async def test_draft_survives_registration_list_and_restart(db):
    name = await _seed_draft(db)
    assert is_draft(name)
    listed = next(r for r in list_strategies() if r["name"] == name)
    assert listed["status"] == "draft" and listed["draft_reason"]

    for n in list(_DYNAMIC):
        remove_dynamic(n)
    assert await restore_from_db(db) >= 1
    assert is_draft(DRAFT), "重启（持久化/恢复）后标记不得丢失"
    assert (get_dynamic(DRAFT) or {}).get("status") == "draft"


@pytest.mark.asyncio
async def test_draft_cannot_be_iteration_parent_and_ai_is_never_called(db):
    await _seed_draft(db)
    eng = _SpyEngine()
    res = await ai_api.iterate_strategy(payload={"strategy_name": DRAFT}, engine=eng)
    task = await _wait_task(int(res["task_id"]))
    assert "草稿" in str(task.get("error") or "")
    assert eng.iteration.calls == 0, "草稿父代绝不能触发 AI 迭代"
    assert eng.snapped == 0, "守卫必须在抓快照之前生效"


@pytest.mark.asyncio
async def test_draft_rejects_ai_param_update_without_running_backtest(db):
    await _seed_draft(db)
    teng = TradingEngine(db, EventBus())
    await teng.select_strategy(DRAFT)
    calls = {"n": 0}
    orig = teng._validation_df

    async def _spy(*a, **k):
        calls["n"] += 1
        return await orig(*a, **k)

    teng._validation_df = _spy            # type: ignore[assignment]
    ok, info = await teng._validate_param_update(
        DRAFT, {"fast_period": 12}, dict(teng.strategy.params))
    assert ok is False and info.get("draft") is True
    assert "草稿" in str(info.get("reason"))
    assert calls["n"] == 0, "草稿守卫必须在取验证数据/跑回测之前"


@pytest.mark.asyncio
async def test_rename_keeps_draft_flag(db):
    await _seed_draft(db)
    assert rename_dynamic(DRAFT, RENAMED)
    assert is_draft(RENAMED) and not is_draft(DRAFT)


@pytest.mark.asyncio
async def test_clean_strategy_is_not_caught_by_draft_guards(db):
    """反向对照：过了门的策略不得被草稿守卫误伤。"""
    name = register_dynamic(CLEAN, {"name": CLEAN, "executor": "dual_ma",
                                    "params": {"fast_period": 10, "slow_period": 30}})
    assert is_draft(name) is False
    teng = TradingEngine(db, EventBus())
    await teng.select_strategy(name)

    async def _no_data(*a, **k):
        return None

    teng._validation_df = _no_data        # type: ignore[assignment]
    ok, info = await teng._validate_param_update(
        name, {"fast_period": 12}, dict(teng.strategy.params))
    assert ok is False
    assert "草稿" not in str(info.get("reason")) and "数据不足" in str(info.get("reason"))
