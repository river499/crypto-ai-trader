"""AI 参数配置 API 契约：GET 附带注册表元数据 + 白名单冻结 + POST 校验。

2026-10 软件强制（用户拍板）：可编辑面收窄到「品种 / 周期」，其余 72 项为软件强制
内置值——本文件锁死"注册表条目仍在（74）但写入口只剩 2 个"的口径。
"""
import pytest
from fastapi.testclient import TestClient


class _StubEvolve:
    """最小 EvolveEngine 桩：只提供 config_keys 与 apply_config。"""

    config_keys = {"engine_symbols": ["BTC/USDT"], "engine_timeframe": "15m",
                   "factor_episodes": 8, "strategy_enabled": False}

    async def apply_config(self, changes):
        return {"ok": True, "applied": changes, "persisted": False}


class _StubEngine:
    evolve = _StubEvolve()


@pytest.fixture
def api():
    from fastapi import FastAPI
    from web.api.evolve import router
    app = FastAPI()
    app.include_router(router)
    app.state.engine = _StubEngine()
    return TestClient(app)


def test_config_get_returns_registry_meta(api):
    """GET /config 同时返回当前值与分组元数据（注册表条目全量返回，不因软件强制而删）。"""
    r = api.get("/api/evolve/config")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["config"]["factor_episodes"] == 8
    groups = d["meta"]["groups"]
    assert [g["key"] for g in groups] == ["factor", "strategy", "evolve", "risk", "advanced"]
    assert sum(len(g["params"]) for g in groups) == 76  # 74→76：长历史轨 2 字段补注册
    adv = next(g for g in groups if g["key"] == "advanced")
    assert adv["collapsed"] is True
    # 2026-10 软件强制：74 项仍在注册表里（作为强制默认值文档 + UI 只读展示），
    # 但 editable 只对「品种 / 周期」为真——否则前端会渲染出改完必吃 422 的输入框。
    editable = sorted(p["key"] for g in groups for p in g["params"] if p["editable"])
    assert editable == ["engine_symbols", "engine_timeframe"], editable


def test_config_whitelist_frozen_contract():
    """白名单键集合冻结：改注册表不能悄悄加/减可热改项。

    2026-10 软件强制（用户拍板）：可编辑面收窄到「品种 / 周期」，其余 72 项为软件
    强制内置值——白名单因此 = 2 个注册表可编辑键 + 6 个非注册表键（降池确认位与
    交易所费率）。本用例锁死这个收缩口径：任何把旧的可热改项加回来的改动都会红。
    """
    from web.api.evolve import _CONFIG_KEYS
    expected = {
        # 仅存的可编辑项（EDITABLE_KEYS，与注册表 editable 同源）
        "engine_symbols", "engine_timeframe",
        # 非注册表键：降池保护确认位（操作位，非配置项）
        "confirm_shrink",
        # 非注册表键：交易所费率（回测默认值）
        "exchange_spot_maker_fee", "exchange_spot_taker_fee",
        "exchange_contract_maker_fee", "exchange_contract_taker_fee",
        "exchange_contract_funding_rate",
    }
    assert _CONFIG_KEYS == expected, (
        f"多: {sorted(_CONFIG_KEYS - expected)} 少: {sorted(expected - _CONFIG_KEYS)}")


def test_config_post_rejects_unknown_key(api):
    """未知键仍返回 422（白名单校验不因派生而放松）。"""
    r = api.post("/api/evolve/config", json={"not_a_param": 1})
    assert r.status_code == 422


def test_config_post_rejects_software_forced_keys(api):
    """软件强制语义：曾可热改的注册表键现在必须被 API 拒绝（不再接受修改）。

    覆盖 factor_episodes（因子训练轮数）、strategy_enabled（策略DRL总开关）、
    engine_rolling_window（滚动窗口）三个代表性键——它们都还在注册表里
    （GET /config 的 meta 里可见、值可读），但写入口已关闭。若哪天白名单被
    "顺手"放宽，必须显式改这条测试而不是悄悄放行。
    """
    for key, value in (("factor_episodes", 16), ("strategy_enabled", True),
                       ("engine_rolling_window", 8000)):
        r = api.post("/api/evolve/config", json={key: value})
        assert r.status_code == 422, f"{key} 应被拒绝，实际 {r.status_code}: {r.text}"
        assert "未知配置项" in r.json()["detail"]
        assert key in r.json()["detail"]


def test_config_post_accepts_editable_key(api):
    """仅存的可编辑键可提交（走 stub apply_config）：品种 / 周期。"""
    r = api.post("/api/evolve/config", json={"engine_timeframe": "1h"})
    assert r.status_code == 200, r.text
    assert r.json()["applied"]["engine_timeframe"] == "1h"
    r2 = api.post("/api/evolve/config", json={"engine_symbols": ["BTC/USDT"]})
    assert r2.status_code == 200, r2.text
    assert r2.json()["applied"]["engine_symbols"] == ["BTC/USDT"]
