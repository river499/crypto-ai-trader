"""Round 3 回归：**用户导入/手工调优的策略，AI 不得自动改写参数**（第 48 批）。

背景：`/strategy-repo/import-pine` 导入的是用户在 TradingView 上调好的参数，`pine_code`
原样留在 spec 里（用于图上画买卖点）。而 AI 自动优化（`/ai/auto-optimize` 与引擎周期优化）
都会拿 `engine.strategy` 去 `optimize_price_action` —— **没有任何来源护栏**：
参数被改写后 ① 用户的调优静默丢失；② 展示的 Pine 与实盘参数**分叉**；③ 界面显示"优化完成"。

修复：在 `optimize_price_action`（两条调用链的**唯一漏斗**）按 `created_by` 挡下，
返回 `skipped="user_imported"`；端点据此**如实报错**（而不是假装优化过）。
需要 AI 介入时的正确路径是**迭代**：产出新版本 + 过验证门，不覆盖用户这一份。
"""
from __future__ import annotations

import inspect

import pytest

import ai.optimizer as opt
import web.api.ai as ai_api
from strategies import get_dynamic, get_strategy, register_dynamic, remove_dynamic


class _NeverCalledClient:
    def __init__(self):
        self.calls = 0

    async def chat_json_validated(self, *a, **k):
        self.calls += 1
        raise AssertionError("来源受保护的策略不该调用 AI")


def _mk(name: str, created_by: str) -> str:
    if get_dynamic(name):
        remove_dynamic(name)
    return register_dynamic(name, {"name": name, "executor": "price_action",
                                   "params": {"mode": "pullback"},
                                   "created_by": created_by,
                                   "pine_code": "//@version=5\nstrategy('x')"})


@pytest.mark.asyncio
async def test_imported_strategy_is_skipped_and_ai_not_called():
    name = _mk("r3_pine_guard", "pine_import")
    client = _NeverCalledClient()
    optz = opt.ParamOptimizer(client=client, db=None)
    try:
        out = await optz.optimize_price_action(get_strategy(name), {}, {},
                                              apply=False)
        assert out is not None
        assert out.get("skipped") == "user_imported"
        assert client.calls == 0, "受保护的策略仍调用了 AI（护栏没生效）"
        assert out["params"] == dict(get_strategy(name).params), "参数必须原样返回、不改写"
        assert out["grid_center"] == {}, "不得给出网格扫描中心（否则会围绕它扫）"
    finally:
        remove_dynamic(name)


def test_the_guard_covers_exactly_the_user_sources():
    assert "pine_import" in opt._AI_IMMUTABLE_SOURCES
    for other in ("ai_design", "ai_iteration", "evolve_engine", "unittest"):
        assert other not in opt._AI_IMMUTABLE_SOURCES, f"{other} 不该被静默保护"


def test_guard_is_in_the_single_funnel():
    """两条调用链（端点与引擎周期优化）都经过 `optimize_price_action` ⇒ 挡在这里就够了。"""
    src = inspect.getsource(opt.ParamOptimizer.optimize_price_action)
    assert "_AI_IMMUTABLE_SOURCES" in src
    assert "_src in _AI_IMMUTABLE_SOURCES" in src


def test_endpoint_reports_the_skip_instead_of_pretending():
    """端点必须如实结束任务（否则界面显示"优化完成"而策略一字未改）。"""
    src = inspect.getsource(ai_api.auto_optimize)
    assert 'result.get("skipped")' in src
    assert "用户导入" in src and "迭代" in src     # 指出正确路径
