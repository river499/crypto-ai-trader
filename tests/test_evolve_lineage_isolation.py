"""TDD：策略 DRL 训练谱系隔离（2026-10 用户验收）。

用户口径：
1. 不同品种 / 不同训练配置 → **不同的训练文件**（新配置首次训练即新建）；
2. 选择**重复**的训练配置 → 延续之前的训练（同一谱系，续训/版本接续）；
3. 统一命名规则 `DRL_<品种>_<周期>`（实现为 + 配置指纹后缀，保证同配置可续、
   异配置可隔离）；
4. 训练策略被用户删除后，同名谱系下一轮**重新创建**训练文件（版本从 v1 起）；
5. 训练轮次曲线同样按谱系隔离（round_no 按谱系各自连号）。

本文件覆盖纯命名规则、谱系切换/回归、按谱系轮次编号、旧数据迁移幂等、
删除后重建，以及 `/api/evolve/lineages` 契约。
"""
import json
import re
import shutil

import pytest

from core.bus import EventBus
from core.database import Database, EvolveRound
from drl.agent import ACAgent
from drl.evolve_engine import (EvolveEngine, _sanitize_lineage_tag,
                               _strategy_lineage_name)
from drl.model_zoo import ModelZoo
from tests.test_drl_optimizations import _MetaDB as _FakeDB


def _agent():
    return ACAgent(state_dim=2, n_actions=2, hidden=(2, 2), seed=7)


# ---------------- 1. 命名规则与确定性 ----------------

def test_lineage_name_follows_unified_rule():
    """DRL_<品种>_<周期>_<配置指纹8>：品种/周期可读，指纹十六进制 8 位。"""
    name = _strategy_lineage_name("BTC/USDT", "15m", {"episodes": 8})
    assert re.fullmatch(r"DRL_BTC_USDT_15m_[0-9a-f]{8}", name), name
    # 品种里的分隔符（/ 与 :）规整成下划线，保证文件名/策略名安全字符集
    sym, tf = _sanitize_lineage_tag("BTC/USDT", "15m")
    assert (sym, tf) == ("BTC_USDT", "15m")
    assert _strategy_lineage_name("ETH/USDT:USDT", "1h", {}).startswith(
        "DRL_ETH_USDT_USDT_1h_")


def test_same_config_same_lineage_different_config_new_lineage():
    """同配置 → 同名（续训）；配置/品种/周期任一变化 → 新谱系名（新建文件）。"""
    base = _strategy_lineage_name("BTC/USDT", "15m", {"backbone": "mlp"})
    assert _strategy_lineage_name("BTC/USDT", "15m", {"backbone": "mlp"}) == base, \
        "同一配置必须得到同一谱系名——否则无法续训"
    assert _strategy_lineage_name("BTC/USDT", "15m", {"backbone": "gru"}) != base, \
        "训练配置变化必须落到新谱系（新训练文件）"
    assert _strategy_lineage_name("ETH/USDT", "15m", {"backbone": "mlp"}) != base, \
        "品种隔离：不同品种不得共用训练文件"
    assert _strategy_lineage_name("BTC/USDT", "1h", {"backbone": "mlp"}) != base, \
        "周期隔离：不同周期不得共用训练文件"


def test_lineage_name_is_zoo_safe(tmp_path):
    """谱系名必须通过 ModelZoo 名称白名单（否则训练写盘直接失败）。"""
    zoo = ModelZoo(tmp_path / "models")
    name = _strategy_lineage_name("BTC/USDT", "15m", {"episodes": 8})
    zoo.save_agent_best(_agent(), name, meta={"fitness": 0.5})
    assert zoo.best_version(name) == 1
    assert zoo.load_agent(name) is not None


# ---------------- 2. 配置切换 → 新谱系；改回 → 续训旧谱系 ----------------

@pytest.mark.asyncio
async def test_engine_lineage_follows_settings_and_resumes_when_reverted(tmp_path, monkeypatch):
    """引擎当前谱系随训练配置走：改配置=新谱系，改回来=旧谱系（可续训）。"""
    from config.settings import settings
    eng = EvolveEngine(_FakeDB(), EventBus(), tmp_path / "models")
    original = int(getattr(settings, "evolve_strategy_drl_episodes", 8))

    base = eng._strategy_lineage_for(eng._next_symbol())
    monkeypatch.setattr(settings, "evolve_strategy_drl_episodes", original + 8, raising=False)
    changed = eng._strategy_lineage_for(eng._next_symbol())
    assert changed != base, "训练配置变化后应切到新谱系（新建训练文件）"

    monkeypatch.setattr(settings, "evolve_strategy_drl_episodes", original, raising=False)
    assert eng._strategy_lineage_for(eng._next_symbol()) == base, \
        "配置改回原值应回到原谱系（延续之前的训练）"


@pytest.mark.asyncio
async def test_switching_config_does_not_reuse_previous_lineage_files(tmp_path, monkeypatch):
    """旧谱系已训到 v2；切到新配置后新谱系 best 为空（从零开始，不偷用旧权重）。"""
    from config.settings import settings
    eng = EvolveEngine(_FakeDB(), EventBus(), tmp_path / "models")
    base = eng._strategy_lineage_for(eng._next_symbol())
    # save_agent 递增版本（save_agent_best 只覆盖 best 不占版本名额）
    eng.zoo.save_agent(_agent(), base, meta={"fitness": 0.4, "data_source": "exchange"})
    eng.zoo.save_agent(_agent(), base, meta={"fitness": 0.5, "data_source": "exchange"})
    assert eng.zoo.best_version(base) == 2

    original = int(getattr(settings, "evolve_strategy_drl_episodes", 8))
    monkeypatch.setattr(settings, "evolve_strategy_drl_episodes", original + 8, raising=False)
    new_lineage = eng._strategy_lineage_for(eng._next_symbol())
    assert new_lineage != base
    assert not eng.zoo.best_version(new_lineage), "新配置谱系不得继承旧谱系版本"

    monkeypatch.setattr(settings, "evolve_strategy_drl_episodes", original, raising=False)
    assert eng.zoo.best_version(eng._strategy_lineage_for(eng._next_symbol())) == 2, \
        "改回原配置应看到原谱系的版本历史（续训）"


# ---------------- 3. 轮次按谱系各自连号 ----------------

@pytest.mark.asyncio
async def test_rounds_numbered_per_lineage(tmp_path):
    """evolve_rounds.model 记谱系名，round_no 在每个谱系内独立连号（曲线隔离）。"""
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    try:
        eng = EvolveEngine(db, EventBus(), tmp_path / "models")
        a = "DRL_BTC_USDT_15m_aaaaaaaa"
        b = "DRL_ETH_USDT_15m_bbbbbbbb"
        for lineage in (a, a, b):
            await eng._log_round("strategy_drl", "BTC/USDT", "15m", "exchange",
                                 0.1, status="rollback", lineage_name=lineage)
        from sqlalchemy import select
        async with db.session() as s:
            rows = (await s.execute(
                select(EvolveRound.model, EvolveRound.round_no)
                .order_by(EvolveRound.model, EvolveRound.round_no))).all()
        assert rows == [(a, 1), (a, 2), (b, 1)], f"轮次应按谱系隔离连号：{rows}"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_migrated_rounds_renumbered_from_one(tmp_path):
    """迁移过来的谱系轮次要重编号为 1..N（否则曲线/展示不从 1 起）。

    现场数据：BTC 谱系 501 行、round_no 却到 1907（沿用了旧的全局编号）——
    曲线 x 轴从 1400+ 起。重编号只动 round_no，历史(id/ts/fitness)保留。
    """
    from sqlalchemy import select

    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    try:
        eng = EvolveEngine(db, EventBus(), tmp_path / "models")
        lineage = eng._strategy_lineage_for(eng._next_symbol())
        async with db.session() as s:
            for rn in (1407, 1408, 1409):        # 旧全局编号
                s.add(EvolveRound(model="strategy_drl", symbol="BTC/USDT",
                                  timeframe="15m", round_no=rn, status="rollback"))
            await s.commit()

        await eng._migrate_strategy_lineage()      # 改写 model 键 → 谱系名
        out = await eng._renumber_lineage_rounds()

        async with db.session() as s:
            nums = [r[0] for r in (await s.execute(
                select(EvolveRound.round_no).where(EvolveRound.model == lineage)
                .order_by(EvolveRound.round_no))).all()]
        assert nums == [1, 2, 3], f"谱系轮次应从 1 连续编号：{nums}"
        assert out.get("rows") == 3

        again = await eng._renumber_lineage_rounds()
        assert again.get("skipped") is True, "重编号必须幂等（KV 标记）"
    finally:
        await db.close()


# ---------------- 3b. 轮次展示按谱系（卡片「N 轮」/KPI 累计轮次） ----------------

@pytest.mark.asyncio
async def test_round_display_follows_current_lineage(tmp_path, monkeypatch):
    """轮次展示必须读**当前谱系自己**的轮次数：换谱系立即归位，不沿用旧谱系累计值。

    现场症状（用户验收）：切到新配置后曲线为空，但曲线下方模型卡仍显示旧谱系的
    "1908 轮"——轮次不是从 1 开始。根因是展示层读的是进程内跨谱系累计计数。
    """
    from config.settings import settings

    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    try:
        eng = EvolveEngine(db, EventBus(), tmp_path / "models")
        sym = eng._next_symbol()
        lin_a = eng._strategy_lineage_for(sym)
        for _ in range(3):
            await eng._log_round("strategy_drl", sym, "15m", "exchange", 0.1,
                                 status="rollback", lineage_name=lin_a)

        st = eng.status()["strategy_drl"]
        assert st["episode"] == 3, f"当前谱系已训练 3 轮，展示应为 3：{st['episode']}"
        assert st["rounds_total"] == 3
        assert st.get("lineage_rounds") == 3

        # 换训练配置 → 新谱系：轮次立即归 0（下一轮训练即显示 1、2、3…）
        original = int(getattr(settings, "evolve_strategy_drl_episodes", 8))
        monkeypatch.setattr(settings, "evolve_strategy_drl_episodes", original + 8,
                            raising=False)
        lin_b = eng._strategy_lineage_for(sym)
        assert lin_b != lin_a
        st_new = eng.status()["strategy_drl"]
        assert st_new["episode"] == 0, \
            f"新谱系轮次应从 0 起，而不是沿用旧谱系：{st_new['episode']}"

        await eng._log_round("strategy_drl", sym, "15m", "exchange", 0.1,
                             status="rollback", lineage_name=lin_b)
        assert eng.status()["strategy_drl"]["episode"] == 1, "新谱系第一轮应显示 1"

        # 配置改回 → 回到原谱系，显示原谱系的 3（各谱系互不串号）
        monkeypatch.setattr(settings, "evolve_strategy_drl_episodes", original,
                            raising=False)
        assert eng.status()["strategy_drl"]["episode"] == 3
    finally:
        await db.close()


# ---------------- 4. 旧数据迁移（幂等） ----------------

@pytest.mark.asyncio
async def test_migrate_legacy_lineage_files_and_rounds_is_idempotent(tmp_path):
    """旧全局 strategy_drl → 当前配置谱系：文件复制 + 轮次改写，只执行一次。"""
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    try:
        eng = EvolveEngine(db, EventBus(), tmp_path / "models")
        eng.zoo.save_agent_best(_agent(), "strategy_drl", meta={"fitness": 0.7})
        async with db.session() as s:
            s.add(EvolveRound(model="strategy_drl", symbol="BTC/USDT",
                              timeframe="15m", round_no=1, status="ok"))
            await s.commit()

        champion = eng._strategy_lineage_for(eng._next_symbol())
        out = await eng._migrate_strategy_lineage()
        assert out["ok"] is True and out.get("skipped") is not True
        assert out["champion"] == champion
        assert eng.zoo.best_version(champion) == 1, "旧 best 应复制到当前谱系"
        assert eng.zoo.load_agent(champion) is not None
        assert eng.zoo.best_fitness(champion) == 0.7

        from sqlalchemy import select
        async with db.session() as s:
            models = [r[0] for r in (await s.execute(
                select(EvolveRound.model))).all()]
        assert models == [champion], "历史轮次应改写到谱系键（曲线接续显示）"

        again = await eng._migrate_strategy_lineage()
        assert again.get("skipped") is True, "迁移必须幂等（KV 标记）"
    finally:
        await db.close()


# ---------------- 5. 用户删除策略 → 下一轮重新创建 ----------------

@pytest.mark.asyncio
async def test_deleted_lineage_files_are_recreated_from_scratch(tmp_path):
    """删除谱系训练文件后（用户删策略），同名谱系再训练从 v1 重新建文件。"""
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    try:
        eng = EvolveEngine(db, EventBus(), tmp_path / "models")
        lineage = eng._strategy_lineage_for(eng._next_symbol())
        eng.zoo.save_agent_best(_agent(), lineage, meta={"fitness": 0.6})
        assert eng.zoo.best_version(lineage) == 1

        # 删除策略 = 删模型目录 + flat（web/api/drl.py 的谱系删除语义）
        shutil.rmtree(eng.zoo._model_dir(lineage), ignore_errors=True)
        eng.zoo._flat_path(lineage).unlink(missing_ok=True)
        assert not eng.zoo.best_version(lineage)

        # 同配置再训练：同名谱系重建，版本从 v1 起（不残留旧版本号）
        eng.zoo.save_agent_best(_agent(), lineage, meta={"fitness": 0.3})
        assert eng.zoo.best_version(lineage) == 1
    finally:
        await db.close()


# ---------------- 7. 删除「训练策略」必须连训练文件一起删 ----------------

@pytest.mark.asyncio
async def test_strategy_delete_also_drops_training_files(tmp_path):
    """策略工坊/全部策略里删除训练策略（谱系名）＝训练文件一并删除。

    用户口径："如果训练策略已经被用户删除则再次创建新的训练文件"——若只删策略
    注册而保留模型文件，下一轮同配置训练会继续读旧 best/flat 续训（用户以为已
    删除、实际仍沿用旧成果），与口径不符。
    """
    from types import SimpleNamespace

    from strategies import get_dynamic, remove_dynamic
    from web.api.strategy_repo import DeleteIn, repo_delete

    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    lineage = ""
    try:
        eng = EvolveEngine(db, EventBus(), tmp_path / "models")
        lineage = eng._strategy_lineage_for(eng._next_symbol())
        eng.zoo.save_agent_best(_agent(), lineage, meta={"fitness": 0.6})
        await eng._register_rl_evolve(lineage)
        model_dir = eng.zoo.models_dir / lineage
        flat = eng.zoo._flat_path(lineage)
        assert model_dir.exists() and flat.exists()

        engine_stub = SimpleNamespace(
            strategy=SimpleNamespace(name="some_builtin"), evolve=eng)
        await repo_delete(body=DeleteIn(name=lineage), db=db, engine=engine_stub)

        assert not model_dir.exists(), "删除训练策略必须删掉谱系模型目录"
        assert not flat.exists(), "删除训练策略必须删掉 flat 模型文件"
        assert get_dynamic(lineage) is None
        assert not eng.zoo.best_version(lineage)
    finally:
        if lineage:
            remove_dynamic(lineage)
        await db.close()


# ---------------- 8. 迁移/启动退役旧命名进化策略 ----------------

async def _seed_legacy_world(eng, db):
    """造旧世界：模型文件在 strategy_drl 名下，策略注册名是 rl_evolve（含库行）。"""
    from core.database import AiStrategy
    from strategies import register_dynamic, remove_dynamic
    remove_dynamic("rl_evolve")
    eng.zoo.save_agent_best(_agent(), "strategy_drl", meta={"fitness": 0.7})
    spec = {"name": "rl_evolve", "title": "RL持续进化（旧）", "executor": "rl_adaptive",
            "created_by": "evolve_engine", "version": "v1",
            "params": {"model_path": str(eng.zoo._flat_path("strategy_drl"))}}
    register_dynamic("rl_evolve", spec)
    async with db.session() as s:
        s.add(AiStrategy(name="rl_evolve",
                         spec_json=json.dumps(spec, ensure_ascii=False)))
        await s.commit()


@pytest.mark.asyncio
async def test_migration_retires_legacy_rl_evolve(tmp_path):
    """迁移到谱系名后，旧 rl_evolve 策略必须退役（内存注册 + 库行）。

    库行不删的话 restore_from_db 会在下次启动把旧策略恢复回来，策略列表里就会出现
    两份同源策略，且旧条目版本停在迁移前（破坏"版本显示跟随谱系"）。
    """
    from sqlalchemy import select

    from core.database import AiStrategy
    from strategies import get_dynamic, remove_dynamic

    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    lineage = ""
    try:
        eng = EvolveEngine(db, EventBus(), tmp_path / "models")
        lineage = eng._strategy_lineage_for(eng._next_symbol())
        await _seed_legacy_world(eng, db)

        out = await eng._migrate_strategy_lineage()
        assert out["ok"] is True and out.get("skipped") is not True

        assert eng.zoo.best_version(lineage) == 1, "旧模型文件应复制到谱系"
        assert get_dynamic("rl_evolve") is None, "旧 rl_evolve 策略应退役"
        async with db.session() as s:
            left = (await s.execute(select(AiStrategy).where(
                AiStrategy.name == "rl_evolve"))).scalar_one_or_none()
        assert left is None, "旧策略库行也要删（否则重启复活）"
        assert get_dynamic(lineage) is not None, "谱系策略应已注册"
    finally:
        remove_dynamic("rl_evolve")
        if lineage:
            remove_dynamic(lineage)
        await db.close()


@pytest.mark.asyncio
async def test_startup_restore_retires_legacy_for_already_migrated_install(tmp_path):
    """已写过迁移标记的老安装：启动恢复路径也要退役旧策略（迁移不会再跑）。"""
    from strategies import get_dynamic, remove_dynamic

    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init()
    lineage = ""
    try:
        eng = EvolveEngine(db, EventBus(), tmp_path / "models")
        lineage = eng._strategy_lineage_for(eng._next_symbol())
        await _seed_legacy_world(eng, db)
        await eng._migrate_strategy_lineage()
        remove_dynamic(lineage)          # 模拟谱系条目缺失（用户删掉后重启）
        reg = await eng._migrate_strategy_lineage()
        assert reg.get("skipped") is True, "第二次迁移应跳过（KV 幂等）"

        await eng._restore_evolve_strategies()

        assert get_dynamic("rl_evolve") is None, "启动恢复也要退役旧 rl_evolve"
        assert get_dynamic(lineage) is not None, "当前谱系策略应补注册"
    finally:
        remove_dynamic("rl_evolve")
        if lineage:
            remove_dynamic(lineage)
        await db.close()


# ---------------- 6. /api/evolve/lineages 契约 ----------------

class _ZooStub:
    def best_info(self, name):
        return {"version": 2, "fitness": 0.42}

    def best_version(self, name):
        return 2

    def best_fitness(self, name):
        return 0.42


class _EvolveStub:
    """最小引擎替身：/lineages 需要 db + zoo + 当前谱系解析。"""

    def __init__(self, db, current):
        self.db = db
        self.zoo = _ZooStub()
        self._current = current

    def _next_symbol(self):
        return "BTC/USDT"

    def _strategy_lineage_for(self, symbol):
        return self._current


def test_lineages_endpoint_lists_isolated_lineages(tmp_path):
    """/lineages 返回谱系名/品种/周期/指纹/轮次/版本，并标出当前活动谱系。"""
    import asyncio

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from web.api.evolve import router

    db = Database("sqlite+aiosqlite:///:memory:")
    asyncio.run(db.init())
    current = "DRL_BTC_USDT_15m_ab12cd34"
    other = "DRL_ETH_USDT_1h_deadbeef"

    async def _seed():
        async with db.session() as s:
            for rn in (1, 2, 3):
                s.add(EvolveRound(model=current, symbol="BTC/USDT", timeframe="15m",
                                  round_no=rn, fitness=0.4))
            s.add(EvolveRound(model=other, symbol="ETH/USDT", timeframe="1h",
                              round_no=1, fitness=0.1))
            await s.commit()
    asyncio.run(_seed())

    app = FastAPI()
    app.state.engine = type("Engine", (), {
        "evolve": _EvolveStub(db, current)})()
    app.include_router(router)
    client = TestClient(app)

    body = client.get("/api/evolve/lineages").json()
    assert body["current"] == current
    by_name = {row["name"]: row for row in body["lineages"]}
    assert set(by_name) == {current, other}

    act = by_name[current]
    assert act["active"] is True and act["alt"] is False
    assert act["rounds"] == 3 and act["round_no_max"] == 3
    assert act["best_version"] == 2
    assert act["symbol"] == "BTC/USDT" and act["timeframe"] == "15m"
    assert act["fingerprint"] == "ab12cd34"

    inactive = by_name[other]
    assert inactive["active"] is False
    assert body["lineages"][0]["name"] == current, "活动谱系应排在最前"

    asyncio.run(db.close())
