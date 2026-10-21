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
    result = asyncio.run(eng.apply_config({"engine_symbols": "BTC/USDT"}))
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

    tmp_cfg = isolate_config_apply(monkeypatch, tmp_path, "engine_symbols")
    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    eng._symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    # 无确认收缩 → 拒绝
    r1 = asyncio.run(eng.apply_config({"engine_symbols": ["ETH/USDT"]}))
    assert r1["ok"] is False and "收缩" in r1["error"]
    assert eng._symbols == ["BTC/USDT", "ETH/USDT", "SOL/USDT"], "内存池不得被改动"
    # 带显式确认 → 放行
    r2 = asyncio.run(eng.apply_config({"engine_symbols": ["ETH/USDT"], "confirm_shrink": True}))
    assert r2["ok"] is True
    assert eng._symbols == ["ETH/USDT"]
    # 扩池/等池不受限
    eng2 = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models2")
    eng2._symbols = ["BTC/USDT"]
    r3 = asyncio.run(eng2.apply_config({"engine_symbols": ["BTC/USDT", "ETH/USDT"]}))
    assert r3["ok"] is True
    # 持久化只落在临时配置上（生产 config.yaml 不被改写）
    assert tmp_cfg.exists()


def test_apply_config_rejects_string_false_for_bool(tmp_path):
    from drl.evolve_engine import EvolveEngine
    from tests.test_drl_optimizations import _MetaDB
    from core.bus import EventBus

    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    result = asyncio.run(eng.apply_config({"risk_cross_symbol_oos": "false"}))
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
    result = asyncio.run(eng.apply_config({"strategy_episodes": True}))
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


def test_strategy_training_forced_off_via_config(tmp_path, monkeypatch):
    """2026-10 软件强制（用户拍板）：策略DRL训练在引擎层被强制关闭，配置改不动它。

    三层强制的第 1、2 层在这里锁定：
    1) apply_config 收到 strategy_enabled=true 一律落成 False（非布尔仍报错，接口
       契约不放松）；settings 字段也被强制归零；
    2) 循环清单（启动/热启用/保活共用的唯一来源）不再注册 evolve_strategy_drl。
    可逆性：本用例锁定的是 STRATEGY_TRAINING_ENABLED=False 这一决策——改回 True
    时本用例会红，提示"恢复策略训练"是有意为之的行为变更。

    测试卫生（2026-10 R2）：`apply_config` 会 (a) 原地改全局 settings、
    (b) 把变更写回**真实** config/config.yaml；统一用 `isolate_config_apply`
    把持久化重定向到 tmp_path 并由 monkeypatch 还原 settings。
    """
    from drl.evolve_engine import STRATEGY_TRAINING_ENABLED, EvolveEngine
    from tests.test_drl_optimizations import _MetaDB, isolate_config_apply
    from core.bus import EventBus
    from config.settings import settings

    assert STRATEGY_TRAINING_ENABLED is False, (
        "本用例锁定「已放弃 DRL 策略训练」的 2026-10 决策；若确要恢复，"
        "请连同本用例一起改回（不是悄悄放行）")

    tmp_cfg = isolate_config_apply(monkeypatch, tmp_path, "strategy_enabled")
    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    # 非布尔 → 拒绝（接口契约不放松）
    r0 = asyncio.run(eng.apply_config({"strategy_enabled": "yes"}))
    assert r0["ok"] is False and "布尔" in r0["error"]
    # 关闭 → 生效并出现在 applied（持久化键）
    r1 = asyncio.run(eng.apply_config({"strategy_enabled": False}))
    assert r1["ok"] is True
    assert r1["applied"].get("strategy_enabled") is False
    assert getattr(settings, "strategy_enabled") is False
    # config_keys 暴露（面板只读可见）
    assert "strategy_enabled" in eng.config_keys
    assert eng.config_keys["strategy_enabled"] is False
    # 循环工厂不再注册 strategy_drl（软件强制的核心效果）
    # 注：因子挖掘循环现由**它自己的**常量控制（2026-10 一并停用，
    # FACTOR_TRAINING_ENABLED=False）——本用例只锁策略开关，故先按"一行回退"
    # 把因子循环打开，验证"策略开关不牵连因子挖掘循环"（原断言语义不变）。
    monkeypatch.setattr("drl.evolve_engine.FACTOR_TRAINING_ENABLED", True)
    factories = eng._loop_factories()
    assert "evolve_strategy_drl" not in factories
    assert "evolve_factor_miner" in factories, "策略开关不得影响因子挖掘循环"
    # 试图打开 → 不报错但被强制回 False（配置/接口都改不动）
    r2 = asyncio.run(eng.apply_config({"strategy_enabled": True}))
    assert r2["ok"] is True, "开启请求不该报错：语义是「接受但强制为 False」"
    assert r2["applied"].get("strategy_enabled") is False, (
        "开启请求必须被强制回 False，否则面板会显示「已开启」而实际没训")
    assert getattr(settings, "strategy_enabled") is False
    assert "evolve_strategy_drl" not in eng._loop_factories()
    # 持久化写进的是临时配置（值恒 False），生产 config.yaml 未被触碰
    assert tmp_cfg.exists()
    import yaml
    doc = yaml.safe_load(tmp_cfg.read_text(encoding="utf-8")) or {}
    assert doc.get("strategy_enabled") is False


async def test_strategy_training_loop_never_starts_even_if_enabled(tmp_path, monkeypatch):
    """软件强制的第 3 层：即使配置被写成 True，策略训练任务也建不出来、状态不报运行中。

    与上一条（配置面）互补：这里走**启动/保活路径**端到端——引擎构造 + _spawn_loops()
    + 保活监督全部跑一遍，策略训练本体一次都不能被调用；status() 必须报
    strategy_enabled=False 且 strategy_drl 视图标注未启用（不把停用报成"在跑/马上跑"）。
    用手边已有的假 DB（_MetaDB）+ EventBus + tmp_path，无新增重依赖；
    真实训练循环换成 forever 桩（不碰交易所/CPU）。
    """
    from config.settings import settings
    from core.bus import EventBus
    from drl.evolve_engine import STRATEGY_TRAINING_ENABLED, EvolveEngine
    from tests.test_drl_optimizations import _MetaDB

    assert STRATEGY_TRAINING_ENABLED is False
    # 最坏情况：配置文件/接口把开关写成 true
    monkeypatch.setattr(settings, "strategy_enabled", True, raising=False)

    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    assert getattr(settings, "strategy_enabled") is False, (
        "构造引擎时应把残留的 true 一并归零（避免「引擎关了但 settings 还说开着」）")

    calls: list = []

    async def _spy_strategy(force: bool = False):
        calls.append(force)
        return False

    async def _forever():
        await asyncio.Event().wait()

    eng._train_strategy_drl_once = _spy_strategy   # 训练本体间谍
    eng._factor_miner_loop = _forever              # 不跑真实因子训练（需要交易所数据）
    eng._strategy_drl_loop = _forever              # 万一被注册也不真训练（但会被断言抓到）
    eng._running = True
    eng._enabled = True
    eng._RETRY_INTERVAL = 0.02

    assert "evolve_strategy_drl" not in eng._loop_names, (
        "循环清单里不该出现策略训练（保活监督会按它重建）")
    eng._spawn_loops()
    eng._spawn_supervisor()
    await asyncio.sleep(0.1)
    assert not any(t.get_name() == "evolve_strategy_drl" for t in eng._tasks), (
        "策略训练任务不得被创建")
    assert calls == [], "策略训练本体不得被调用"

    st = eng.status()
    assert st["strategy_enabled"] is False, "status() 必须报实际生效值 False"
    assert st["strategy_drl"]["enabled"] is False
    assert st["strategy_drl"]["active"] is False, "停用不得报成运行中"
    assert st["strategy_drl"]["next_run"] == 0, "停用不得报成「马上开跑」"
    assert st["strategy_drl"]["disabled_reason"], "停用原因需可读（前端只读状态展示）"
    assert "evolve_strategy_drl" not in st["supervisor"]["loops_alive"]
    # 接口面（手动触发）同样不启动
    r = await eng.trigger_strategy_drl()
    assert r["ok"] is False and r.get("disabled") is True
    assert "停用" in r["reason"], r
    assert calls == []
    await eng.stop()


def test_symbol_rotation_advances_without_strategy_pipeline(tmp_path, monkeypatch):
    """软件强制的连带修正：策略训练不跑后，标的轮换不能被"凑不齐两条管线"卡死。

    背景：`_mark_pipeline_done` 原先按 `len(self._models)==2` 判定"本轮管线跑齐"。
    策略训练被软件强制关闭后，strategy_drl 永远不会调用它（循环不注册 + 手动触发
    被拒）⇒ 品种池 ≥2 时训练标的**永久钉在第一个品种**（面板显示"训练池 3 个品种"，
    实际只训 BTC）——"全力因子挖掘"静默退化成单品种，且没有任何报错。
    本用例锁死新口径：只等**实际会跑的**管线；同时验证常量改回 True 时旧语义可逆。
    """
    from config.settings import settings
    from core.bus import EventBus
    from drl.evolve_engine import EvolveEngine
    from tests.test_drl_optimizations import _MetaDB

    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    eng._symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    eng._symbol_idx = 0
    eng._cycle_pipelines_done.clear()
    assert eng._active_pipelines() == ("factor_miner",)
    assert eng._next_symbol() == "BTC/USDT"
    eng._mark_pipeline_done("factor_miner")
    assert eng._next_symbol() == "ETH/USDT", "单管线（因子挖掘）完成即应推进标的"
    eng._mark_pipeline_done("factor_miner")
    assert eng._next_symbol() == "SOL/USDT"
    eng._mark_pipeline_done("factor_miner")
    assert eng._next_symbol() == "BTC/USDT", "池内应循环轮换"

    # 可逆性：把常量改回 True + 配置开 ⇒ 恢复"两管线齐全才切换"的旧语义
    monkeypatch.setattr("drl.evolve_engine.STRATEGY_TRAINING_ENABLED", True)
    monkeypatch.setattr(settings, "strategy_enabled", True, raising=False)
    assert eng._active_pipelines() == ("factor_miner", "strategy_drl")
    eng._cycle_pipelines_done.clear()
    eng._symbol_idx = 0
    eng._mark_pipeline_done("factor_miner")
    assert eng._next_symbol() == "BTC/USDT", "管线未齐全时不得推进标的"
    eng._mark_pipeline_done("strategy_drl")
    assert eng._next_symbol() == "ETH/USDT", "两条管线齐全后推进"



# ---- 2026-10-19 受控恢复：因子挖掘循环已恢复（用户选项A），封存结论不撤销 ----

def test_factor_mining_restored_and_sealed_conclusion_banner(tmp_path):
    """受控恢复契约（2026-10-19 用户选项A）。

    与旧「强制关闭」契约的区别（有意行为变更，旧测试已替换）：
    1) FACTOR_TRAINING_ENABLED=True（因子循环恢复）、STRATEGY_TRAINING_ENABLED 仍 False；
    2) _loop_names 恢复注册 evolve_factor_miner，且不牵连策略循环；
    3) 封存结论不撤销：_factor_miner_view() 带 route_note（明示无边缘/实验性），
       部署仍须过 oos_ret>0 + PBO/DSR 门（后者由 test_evolve_deploy_gate.py 覆盖）。
    """
    from core.bus import EventBus
    from drl.evolve_engine import (
        FACTOR_TRAINING_ENABLED, STRATEGY_TRAINING_ENABLED, EvolveEngine,
    )
    from tests.test_drl_optimizations import _MetaDB

    assert FACTOR_TRAINING_ENABLED is True, '2026-10-19 用户选项A：受控恢复'
    assert STRATEGY_TRAINING_ENABLED is False, '策略 DRL 维持关闭（未要求恢复）'

    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / 'models')
    assert 'evolve_factor_miner' in eng._loop_names, '因子循环应恢复注册'
    assert 'evolve_strategy_drl' not in eng._loop_names, '策略循环不跟着开'

    view = eng._factor_miner_view(None)
    assert view.get('enabled') is True
    note = view.get('route_note') or ''
    assert '受控实验' in note and '封存' in note, '状态必须明示封存结论/实验性'


async def test_factor_pipeline_spawns_after_restore(tmp_path):
    """受控恢复后 _spawn_loops 能建出因子任务（策略任务仍建不出）。"""
    import asyncio
    from core.bus import EventBus
    from drl.evolve_engine import EvolveEngine
    from tests.test_drl_optimizations import _MetaDB

    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / 'models')

    async def _forever():
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            return

    eng._factor_miner_loop = _forever
    eng._running = True
    eng._enabled = True
    try:
        assert eng._spawn_loops() == 1
        assert any(t.get_name() == 'evolve_factor_miner' for t in eng._tasks)
        assert not any(t.get_name() == 'evolve_strategy_drl' for t in eng._tasks)
    finally:
        await eng.stop()

