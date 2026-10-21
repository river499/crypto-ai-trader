"""Round 3 回归：参数热更新必须活过重启（R3-13）。

修复前 `apply_strategy_params` 只改内存：重启时 `restore_from_db` 按 `spec_json` 重建，
参数静默回退设计值（实测 breakout_pct 0.0055 → 0.003），用户/AI 刚验证并应用的改动
"看着生效、重启即丢"。
"""
from __future__ import annotations

import json

import pytest
from sqlalchemy import select

from core.bus import EventBus
from core.database import AiStrategy, Database
from engine.trading_engine import TradingEngine
from strategies import _DYNAMIC, get_dynamic, remove_dynamic
from strategies.dynamic_store import restore_from_db

NAME = "r3_persist_test"
DESIGNED = {"fast_period": 10, "slow_period": 30, "stop_loss_pct": 0.03,
            "take_profit_pct": 0.06, "size_pct": 0.5}
TUNED = {"fast_period": 21, "slow_period": 55, "stop_loss_pct": 0.018,
         "take_profit_pct": 0.045, "size_pct": 0.35}


async def _seed(db) -> None:
    spec = {"name": NAME, "title": "t", "executor": "dual_ma", "params": dict(DESIGNED),
            "created_by": "ai_design"}
    async with db.session() as s:
        s.add(AiStrategy(name=NAME, spec_json=json.dumps(spec, ensure_ascii=False)))
        await s.commit()
    await restore_from_db(db)


async def _db_params(db, name: str) -> dict:
    async with db.session() as s:
        row = (await s.execute(
            select(AiStrategy).where(AiStrategy.name == name))).scalar_one_or_none()
    return (json.loads(row.spec_json or "{}").get("params") if row else None) or {}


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
        for n in (NAME,):
            try:
                remove_dynamic(n)
            except Exception:  # noqa: BLE001
                pass
        await d.close()


@pytest.mark.asyncio
async def test_hot_update_writes_to_registry_and_db(db):
    await _seed(db)
    eng = TradingEngine(db, EventBus())
    await eng.select_strategy(NAME)
    await eng.apply_strategy_params(NAME, TUNED)
    assert eng.strategy.params["slow_period"] == 55
    assert get_dynamic(NAME)["params"]["slow_period"] == 55
    assert (await _db_params(db, NAME))["slow_period"] == 55


@pytest.mark.asyncio
async def test_hot_updated_params_survive_restart(db):
    """核心不变量：清空注册表（模拟重启）后从 DB 恢复，参数必须是热更新后的值。"""
    await _seed(db)
    eng = TradingEngine(db, EventBus())
    await eng.select_strategy(NAME)
    await eng.apply_strategy_params(NAME, TUNED)

    for n in list(_DYNAMIC):
        remove_dynamic(n)
    assert NAME not in _DYNAMIC
    await restore_from_db(db)

    params = get_dynamic(NAME)["params"]
    assert params["slow_period"] == 55 and params["fast_period"] == 21
    assert params["slow_period"] != DESIGNED["slow_period"]


@pytest.mark.asyncio
async def test_builtin_strategy_is_not_persisted(db):
    """内置策略在策略库里没有 spec 行，热更新不该凭空造一行。"""
    eng = TradingEngine(db, EventBus())
    await eng.select_strategy("dual_ma")
    await eng.apply_strategy_params("dual_ma", {"fast_period": 7})
    assert eng.strategy.params["fast_period"] == 7      # 内存生效
    async with db.session() as s:
        rows = (await s.execute(
            select(AiStrategy).where(AiStrategy.name == "dual_ma"))).scalars().all()
    assert rows == [], "内置策略不得被写入策略库"
