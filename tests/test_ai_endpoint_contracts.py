"""Round 3 回归：AI 相关 HTTP 端点的契约（返回体必须如实反映结果）。

对应三个曾被探针复现的缺陷：
  · `/ai/design-strategy` 门拦下**未注册**时仍返回 `ok: true`（studio F11）
  · Pine 导入的内置名护栏硬编码 3 个名字，漏了 3 个 ⇒ 能顶掉内置策略（R3-12）
  · `/ai/strategies` 裸 json.loads ⇒ 一条损坏记录让整页 500（R3-16）
"""
from __future__ import annotations

import asyncio
import threading

import pytest
from fastapi import HTTPException

from ai.client import AICallError, AINotConfigured
from core.database import AiStrategy, Database
from strategies import _DYNAMIC, _REGISTRY, remove_dynamic


class _StubEngine:
    def __init__(self, spec):
        self._spec = spec

    async def design_strategy(self, **kw):
        return dict(self._spec)


PINE = "\n".join([
    "//@version=5",
    'strategy("probe", shorttitle="{NAME}", overlay=true, '
    "default_qty_type=strategy.percent_of_equity, default_qty_value=50)",
    'mode        = input.string("breakout", "入场模式")',
    'breakoutPct = input.float(0.002, "突破幅度")',
    'volConfirm  = input.float(1.2, "放量倍数")',
    'rsiOB       = input.float(72, "RSI超买")',
    'slPct       = input.float(0.02, "止损")',
    'tpPct       = input.float(0.04, "止盈")',
    'useSRStop   = input.bool(true, "止损参考关键位")',
])


# ---------- /ai/design-strategy 的 ok 语义 ----------

@pytest.mark.asyncio
async def test_design_endpoint_ok_false_when_not_registered():
    """门拦下（未注册）时不得报 ok=true —— 否则脚本/curl 会把"不可应用"当成功。"""
    from web.api.ai import design_strategy

    spec = {"name": "blocked_probe", "blocked_by_signal_density": True,
            "signal_density": {"candles": 1000, "trades": 3, "min_trades": 15}}
    res = await design_strategy(payload={}, engine=_StubEngine(spec))
    assert res["ok"] is False and res["registered"] is False
    assert "3" in res["detail"] and "15" in res["detail"]


@pytest.mark.asyncio
async def test_design_endpoint_ok_true_when_registered():
    from strategies import register_dynamic
    from web.api.ai import design_strategy

    register_dynamic("r3_ok_contract", {"executor": "dual_ma", "params": {}})
    try:
        res = await design_strategy(payload={},
                                    engine=_StubEngine({"name": "r3_ok_contract"}))
        assert res["ok"] is True and res["registered"] is True and res["detail"] == ""
    finally:
        remove_dynamic("r3_ok_contract")
        _DYNAMIC.pop("r3_ok_contract", None)


@pytest.mark.asyncio
async def test_design_endpoint_ok_false_without_marker():
    """既没注册、也没有任何 blocked 标记（异常路径）同样不得报成功。"""
    from web.api.ai import design_strategy

    res = await design_strategy(payload={}, engine=_StubEngine({"name": "ghost_never"}))
    assert res["ok"] is False and res["detail"]


# ---------- Pine 导入的内置名护栏 ----------

@pytest.mark.asyncio
@pytest.mark.parametrize("builtin", sorted(_REGISTRY))
async def test_import_pine_prefixes_every_builtin_name(builtin):
    """**任何**内置策略名都要加前缀：此前硬编码 3 个，factor_signal / rl_adaptive /
    meta_controller 会被顶掉（get_strategy 动态版优先）。"""
    from strategies import list_strategies
    from web.api.strategy_repo import ImportPineIn, import_pine

    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    try:
        res = await import_pine(ImportPineIn(pine_code=PINE.replace("{NAME}", builtin),
                                             name=builtin, ai_check=False),
                                db=db, engine=None)
        name = res["strategy"]["name"]
        assert name == f"pine_{builtin}"
        assert name in _DYNAMIC, "必须确实注册了（否则'没被顶掉'是空断言）"
        assert builtin not in _DYNAMIC, "内置策略不得被动态策略顶掉"
        assert builtin in {s["name"] for s in list_strategies()}
    finally:
        remove_dynamic(f"pine_{builtin}")
        _DYNAMIC.pop(f"pine_{builtin}", None)
        await db.close()


# ---------- /ai/strategies 对损坏记录要容错 ----------

@pytest.mark.asyncio
async def test_list_ai_strategies_marks_broken_row_instead_of_500():
    from web.api.ai import list_ai_strategies

    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    try:
        async with db.session() as s:
            s.add(AiStrategy(name="broken_row", spec_json="{不是合法 JSON"))
            s.add(AiStrategy(name="good_row",
                             spec_json='{"executor": "dual_ma", "params": {}}'))
            await s.commit()
        out = await list_ai_strategies(db)
        names = {r["name"] for r in out}
        assert names == {"broken_row", "good_row"}, "损坏记录也要列出来（带标记），不能整页 500"
        broken = next(r for r in out if r["name"] == "broken_row")
        assert broken["spec"].get("broken") is True and broken["spec"].get("broken_reason")
        good = next(r for r in out if r["name"] == "good_row")
        assert not good["spec"].get("broken")
    finally:
        await db.close()


# ---------- 设计通道的总时长护栏与并发额度（studio F8 / F9） ----------

class _SlowEngine:
    def __init__(self, delay: float):
        self.delay = delay
        self.cancelled = False

    async def design_strategy(self, **kw):
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return {"name": "slow", "params": {"fast_period": 10}}


class _BoomEngine:
    def __init__(self, exc):
        self.exc = exc

    async def design_strategy(self, **kw):
        raise self.exc


@pytest.mark.asyncio
async def test_design_endpoint_times_out_with_504(monkeypatch):
    """此前完全没有总时长上限（最坏 ≈6.1 分钟才 502，理论上界 3.67h）。"""
    import web.api.ai as ai_api

    monkeypatch.setattr(ai_api, "_DESIGN_TIMEOUT", 0.2)
    monkeypatch.setattr(ai_api, "_AI_SEM", threading.Semaphore(2))
    eng = _SlowEngine(delay=5.0)
    with pytest.raises(HTTPException) as ei:
        await ai_api.design_strategy(payload={}, engine=eng)
    assert ei.value.status_code == 504
    assert "超时" in str(ei.value.detail)
    assert eng.cancelled, "超时必须真正取消底层调用，而不是放任它跑完"


@pytest.mark.asyncio
async def test_design_endpoint_returns_429_when_ai_quota_exhausted(monkeypatch):
    """设计通道此前不受 _AI_SEM 约束：点 5 次按钮 = 5 路并发真实 AI 调用。"""
    import web.api.ai as ai_api

    sem = threading.Semaphore(2)
    monkeypatch.setattr(ai_api, "_AI_SEM", sem)
    held = [sem.acquire(blocking=False) for _ in range(2)]
    assert all(held)
    try:
        with pytest.raises(HTTPException) as ei:
            await ai_api.design_strategy(payload={}, engine=_StubEngine({"name": "x"}))
        assert ei.value.status_code == 429
    finally:
        for _ in held:
            sem.release()


@pytest.mark.asyncio
async def test_design_endpoint_releases_quota_on_error(monkeypatch):
    """异常路径必须归还额度：否则失败两次后整条设计通道永久 429。"""
    import web.api.ai as ai_api

    sem = threading.Semaphore(2)
    monkeypatch.setattr(ai_api, "_AI_SEM", sem)
    for exc in (AINotConfigured("未配置"), RuntimeError("引擎未运行"), AICallError("调用失败")):
        with pytest.raises(HTTPException):
            await ai_api.design_strategy(payload={}, engine=_BoomEngine(exc))
        assert sem.acquire(blocking=False), f"{type(exc).__name__} 之后额度没归还"
        sem.release()
