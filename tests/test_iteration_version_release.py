"""Round 3 回归：未注册的迭代必须归还版本号（R3-19c/d）。

修复前：号一旦取走就不还 —— 连续两次被验证门拒后 kv 计数器停在 2、注册表里一条都没有，
下一次成功迭代直接是 v3，谱系出现"从未存在过"的 v1/v2 空洞。
归还用 compare-and-set（持同一把锁）：仅当计数器仍等于自己取走的值才回退，
避免把并发中别人占用的号收回来造成重号。
"""
from __future__ import annotations

import pytest

from backtest.data_loader import generate_demo
from core.database import Database
from strategies import _DYNAMIC, get_strategy, remove_dynamic

import ai.iteration as it

KEY = "ai_iter_count_dual_ma"


def _candles(n: int = 1400) -> list:
    df = generate_demo(n=n, start_price=100.0, timeframe="1h", seed=42)
    return [[int(ts.timestamp() * 1000), float(o), float(h), float(lo), float(c), float(v)]
            for ts, (o, h, lo, c, v) in zip(
                df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())]


class _FakeClient:
    def __init__(self, params: dict, boom: bool = False):
        self.params, self.boom = params, boom

    def _payload(self):
        return {"name": "dual_ma_iter", "title": "t", "description": "d", "logic": "l",
                "params": dict(self.params), "critique": "c", "improvements": [],
                "summary": "s", "risk_tips": [], "pine_code": ""}

    async def chat_json(self, *a, **k):
        if self.boom:
            raise it.AICallError("模拟 AI 调用失败")
        return self._payload()

    async def chat_json_validated(self, messages, feature="", ctx=None):
        return await self.chat_json()


async def _guard_unknown(name, params, snap, executor=None, **kw):
    return {"verdict": "无法判定", "score": 0.0, "flags": [], "data_source": "演示数据",
            "avg_oos_trades": 30.0}


async def _guard_pass(name, params, snap, executor=None, **kw):
    return {"verdict": "通过", "score": 90.0, "flags": [], "data_source": "演示数据",
            "avg_oos_trades": 30.0}


async def _direct(db, factory):
    return await factory()


@pytest.fixture(autouse=True)
def _patch_iteration(monkeypatch):
    monkeypatch.setattr(it, "_run_on_main", _direct)
    snap = dict(_DYNAMIC)
    try:
        yield
    finally:
        _DYNAMIC.clear()
        _DYNAMIC.update(snap)
        for n in ("dual_ma_v1", "dual_ma_v2", "dual_ma_v3", "dual_ma_iter"):
            try:
                remove_dynamic(n)
            except Exception:  # noqa: BLE001
                pass


async def _run(client, *, with_gate: bool, monkeypatch, guard):
    monkeypatch.setattr(it, "_guard_ai_strategy", guard)
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    try:
        parent = get_strategy("dual_ma")
        candles = _candles()
        snap = {"symbol": "BTC/USDT", "timeframe": "1h",
                "price": float(candles[-1][4]), "candles": candles}
        vdf = generate_demo(n=900, start_price=100.0, timeframe="1h", seed=7) if with_gate else None
        res = await it.StrategyIteration(client, db).iterate(
            parent, {}, snap, [], validation_df=vdf, require_improve=True)
        return res or {}, int(await db.kv_get(KEY) or 0)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_rejected_iterations_return_their_version(monkeypatch):
    """零改动候选被门拒两次 → 每次都归还，注册表无残留。"""
    parent_params = dict(get_strategy("dual_ma").params)
    for _ in range(2):
        res, counter = await _run(_FakeClient(parent_params), with_gate=True,
                                  monkeypatch=monkeypatch, guard=_guard_unknown)
        assert not res.get("registered")
        assert counter == 0, f"被拒后计数器应回到 0，实际 {counter}"
    assert not any(k.startswith("dual_ma_v") for k in _DYNAMIC)


@pytest.mark.asyncio
async def test_successful_iteration_after_rejections_gets_v1(monkeypatch):
    """修复前这里会是 v3（v1/v2 被吃掉了）。"""
    parent_params = dict(get_strategy("dual_ma").params)
    await _run(_FakeClient(parent_params), with_gate=True,
               monkeypatch=monkeypatch, guard=_guard_unknown)
    res, counter = await _run(_FakeClient({**parent_params, "fast_period": 12}),
                              with_gate=False, monkeypatch=monkeypatch, guard=_guard_pass)
    assert res.get("name") == "dual_ma_v1"
    assert counter == 1, "成功时不得归还"


@pytest.mark.asyncio
async def test_ai_failure_also_returns_the_version(monkeypatch):
    parent_params = dict(get_strategy("dual_ma").params)
    res, counter = await _run(_FakeClient(parent_params, boom=True), with_gate=False,
                              monkeypatch=monkeypatch, guard=_guard_pass)
    assert res == {}
    assert counter == 0


@pytest.mark.asyncio
async def test_release_is_compare_and_set():
    """并发安全：期间别人推进了计数器 → 不回退；确属自己取走的才回退。"""
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    try:
        inst = it.StrategyIteration(_FakeClient({}), db)
        v1 = await inst._next_version("dual_ma")
        assert v1 == 1
        await db.kv_set(KEY, "2")            # 模拟另一路迭代取走 v2
        await inst._release_version("dual_ma", v1)
        assert int(await db.kv_get(KEY) or 0) == 2, "不得误收他人占用的号"
        await inst._release_version("dual_ma", 2)
        assert int(await db.kv_get(KEY) or 0) == 1
    finally:
        await db.close()
