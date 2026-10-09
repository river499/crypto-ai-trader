"""进化 API 与 ModelZoo 输入边界测试。"""

import asyncio

import pytest

from drl.model_zoo import ModelZoo


def test_model_zoo_rejects_path_traversal_name(tmp_path):
    zoo = ModelZoo(tmp_path / "models")
    with pytest.raises(ValueError, match="非法模型名"):
        zoo.list_versions("../outside")


def test_model_zoo_rejects_separator_name(tmp_path):
    zoo = ModelZoo(tmp_path / "models")
    with pytest.raises(ValueError, match="非法模型名"):
        zoo.best_version("nested/model")


def test_model_zoo_rejects_non_positive_version(tmp_path):
    zoo = ModelZoo(tmp_path / "models")
    with pytest.raises(ValueError, match="非法版本"):
        zoo.load_agent("factor_miner", 0)


def test_model_zoo_rejects_boolean_version(tmp_path):
    zoo = ModelZoo(tmp_path / "models")
    with pytest.raises(ValueError, match="非法版本"):
        zoo.load_agent("factor_miner", True)


class _ConfigStub:
    async def apply_config(self, changes):
        return {"ok": True, "applied": changes, "persisted": False}


class _ConfigEngineStub:
    def __init__(self):
        self._symbols = ["BTC/USDT"]
        self._symbol_idx = 0
        self._cycle_pipelines_done = set()
        self._last_tail_ts = {}


class _EvolveStub:
    def __init__(self):
        self.zoo = ModelZoo(__import__("pathlib").Path("data/models"))
        self._train_lock = asyncio.Lock()
        self._running = False

    async def trigger_factor_miner(self):
        return {"ok": False, "reason": "持续进化引擎未运行"}


def test_apply_config_rejects_string_symbols_at_engine_boundary(tmp_path):
    from drl.evolve_engine import EvolveEngine
    from tests.test_drl_optimizations import _MetaDB
    from core.bus import EventBus

    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    result = asyncio.run(eng.apply_config({"symbols": "BTC/USDT"}))
    assert result["ok"] is False
    assert "列表" in result["error"]


def test_apply_config_shrink_guard_rejects_silent_shrink(tmp_path, monkeypatch):
    """降池保护：多标池（≥2）被静默收缩必须拒绝——生产实录 3 次面板回写单标
    导致多标挖因子/级联注入链路整体失效。显式 confirm_shrink=true 才放行。

    测试卫生（2026-10 R2）：本用例的"带确认放行"分支会真的持久化——用
    isolate_config_apply 把写盘重定向到 tmp_path 并还原 settings，避免改写生产配置
    （与其他 pytest 进程并发时还会造成配置读写争用）。
    """
    from drl.evolve_engine import EvolveEngine
    from tests.test_drl_optimizations import _MetaDB, isolate_config_apply
    from core.bus import EventBus

    tmp_cfg = isolate_config_apply(monkeypatch, tmp_path, "evolve_symbols")
    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    eng._symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    # 无确认收缩 → 拒绝
    r1 = asyncio.run(eng.apply_config({"symbols": ["ETH/USDT"]}))
    assert r1["ok"] is False and "收缩" in r1["error"]
    assert eng._symbols == ["BTC/USDT", "ETH/USDT", "SOL/USDT"], "内存池不得被改动"
    # 带显式确认 → 放行
    r2 = asyncio.run(eng.apply_config({"symbols": ["ETH/USDT"], "confirm_shrink": True}))
    assert r2["ok"] is True
    assert eng._symbols == ["ETH/USDT"]
    # 扩池/等池不受限
    eng2 = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models2")
    eng2._symbols = ["BTC/USDT"]
    r3 = asyncio.run(eng2.apply_config({"symbols": ["BTC/USDT", "ETH/USDT"]}))
    assert r3["ok"] is True
    # 持久化只落在临时配置上（生产 config.yaml 不被改写）
    assert tmp_cfg.exists()


def test_apply_config_rejects_string_false_for_bool(tmp_path):
    from drl.evolve_engine import EvolveEngine
    from tests.test_drl_optimizations import _MetaDB
    from core.bus import EventBus

    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    result = asyncio.run(eng.apply_config({"cross_symbol_oos": "false"}))
    assert result["ok"] is False
    assert "布尔" in result["error"]


def test_apply_config_rejects_unknown_key(tmp_path):
    from drl.evolve_engine import EvolveEngine
    from tests.test_drl_optimizations import _MetaDB
    from core.bus import EventBus

    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    result = asyncio.run(eng.apply_config({"unexpected": 1}))
    assert result["ok"] is False
    assert "未知配置项" in result["error"]


def test_apply_config_rejects_boolean_for_numeric_setting(tmp_path):
    from drl.evolve_engine import EvolveEngine
    from tests.test_drl_optimizations import _MetaDB
    from core.bus import EventBus

    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    result = asyncio.run(eng.apply_config({"strategy_drl_episodes": True}))
    assert result["ok"] is False
    assert "数字" in result["error"]


def test_trigger_not_running_uses_reason_in_api():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from web.api.evolve import router

    app = FastAPI()
    app.state.engine = type("Engine", (), {"evolve": _EvolveStub()})()
    app.include_router(router)
    response = TestClient(app).post("/api/evolve/trigger/factor-miner")
    assert response.status_code == 400
    assert response.json()["detail"] == "持续进化引擎未运行"


def test_strategy_drl_enabled_switch_via_config(tmp_path, monkeypatch):
    """2026-10 架构决策：strategy_drl_enabled 可热更、持久化、非布尔拒绝。

    测试卫生（2026-10 R2）：`apply_config` 会 (a) 原地改全局 settings、
    (b) 把变更写回**真实** config/config.yaml。此前只备份/还原文件、不还原
    settings，且**并发跑测试时两个进程争用同一 config.yaml**——实测让全量会话里
    `test_engine_start_fail` 失败、随后整个 `test_evolve_*` 家族连锁报错。
    现统一用 `isolate_config_apply`：持久化写进 tmp_path，settings 由 monkeypatch 还原。
    """
    from drl.evolve_engine import EvolveEngine
    from tests.test_drl_optimizations import _MetaDB, isolate_config_apply
    from core.bus import EventBus
    from config.settings import settings

    tmp_cfg = isolate_config_apply(monkeypatch, tmp_path,
                                   "evolve_strategy_drl_enabled")
    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    # 非布尔 → 拒绝
    r0 = asyncio.run(eng.apply_config({"strategy_drl_enabled": "yes"}))
    assert r0["ok"] is False and "布尔" in r0["error"]
    # 关闭 → 生效并出现在 applied（持久化键）
    r1 = asyncio.run(eng.apply_config({"strategy_drl_enabled": False}))
    assert r1["ok"] is True
    assert r1["applied"].get("evolve_strategy_drl_enabled") is False
    assert getattr(settings, "evolve_strategy_drl_enabled") is False
    # config_keys 暴露（面板可见）
    assert "strategy_drl_enabled" in eng.config_keys
    # 循环工厂不再注册 strategy_drl（配置关闭的核心效果）
    factories = eng._loop_factories()
    assert "evolve_strategy_drl" not in factories
    assert "evolve_factor_miner" in factories
    # 重新打开 → 恢复注册（可逆）
    r2 = asyncio.run(eng.apply_config({"strategy_drl_enabled": True}))
    assert r2["ok"] is True
    assert "evolve_strategy_drl" in eng._loop_factories()
    # 持久化写进的是临时配置，生产 config.yaml 未被触碰
    assert tmp_cfg.exists() and "strategy_drl_enabled" in tmp_cfg.read_text(encoding="utf-8")
