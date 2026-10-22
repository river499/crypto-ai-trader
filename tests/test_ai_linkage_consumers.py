"""AI 分析结论的消费端（BACKLOG C-03）+ 手动选策略退出 AI 接管（A-06）。

C-03 修复前：`EventType.AI_ANALYSIS` 有 2 处 publish、**0 处 subscribe** —— AI 每轮
分析完结论被扔进总线后什么都不发生（不落库、不评估、无法回看"AI 说得对不对"）。
A-06 修复前：手动选策略不清 `ai_trading_state` ⇒ 面板仍显示"AI 已接管"，
重启后引擎又把策略强制切回 `ai_trader`，用户手动选择被静默覆盖。
"""
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.bus import EventBus
from core.events import Event, EventType
from engine.ai_linkage import AILinkage
from engine.trading_engine import TradingEngine
from web.api.trading import router
from web.deps import get_db, get_engine


class _FakeDB:
    def __init__(self):
        self.kv = {}

    async def kv_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value):
        self.kv[key] = value

    async def kv_json_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_json_set(self, key, value, is_secret=False):
        self.kv[key] = value

    async def save_equity_snapshot(self, *a, **k):
        return None


def _snap(regime=None):
    return {"symbol": "BTC/USDT", "price": 100.0,
            "indicators": {"ma_fast": 100.5, "ma_slow": 100.0, "atr": 1.0,
                           "rsi": 55.0, "bb_width": 0.05}}


# ---------------- C-03：订阅者行为 ----------------

@pytest.mark.asyncio
async def test_record_persists_latest_and_attribution():
    db = _FakeDB()
    link = AILinkage(db, EventBus())
    latest = await link.record(_snap(), {"regime": "range", "confidence": 0.8})
    assert latest["ai_mode"] == "light"
    assert db.kv["ai_analysis_latest"]["ai_mode"] == "light", "最新结论必须落库（省重复 LLM 调用）"
    assert len(db.kv["ai_attribution"]) == 1, "对账台账必须留痕，否则无法评估 AI 增量"


@pytest.mark.asyncio
async def test_agreement_computed_against_rules():
    """AI 与规则口径一致时 agree=True，且统计口径可读。"""
    link = AILinkage(_FakeDB(), EventBus())
    await link.record(_snap(), {"regime": "range", "confidence": 0.9})
    st = link.state()
    assert st["samples"] == 1
    assert st["latest"]["rules_mode"] in ("light", "trend", "grid", None)
    assert st["comparable"] in (0, 1)


@pytest.mark.asyncio
async def test_conflict_alert_only_on_high_confidence():
    hits = []

    class _Mon:
        def alert(self, level, kind, message, key=None):
            hits.append((level, kind, message))
    db = _FakeDB()
    link = AILinkage(db, EventBus(), monitor=_Mon())
    # 低置信度：不告警
    await link.record(_snap(), {"regime": "random_unknown", "confidence": 0.2})
    assert hits == []
    # 手工制造"规则=trend、AI=light 且高置信"的冲突
    link._rules_mode = lambda snap: "trend"            # type: ignore[assignment]
    await link.record(_snap(), {"regime": "range", "confidence": 0.95})
    assert len(hits) == 1 and hits[0][1] == "ai_conflict"
    assert "人工复核" in hits[0][2], "冲突只提示、不自动改仓"


@pytest.mark.asyncio
async def test_low_confidence_yields_no_mode():
    """置信不足时**不得给出模式建议**。

    2026-10-22 语义变更：低置信度返回 `ABSTAIN`（显式弃权）而不是 None ——
    None 会被对账逻辑当成"没有结论"从而**排除出分母**，使一致率只统计
    "AI 敢表态"的样本、天然偏高 ⇒ 误导"AI 有无增量"的判断。
    弃权仍**不是**模式建议（不等于 light/trend/grid/martin 任何一个）。
    """
    from engine.ai_linkage import AILinkage as _L

    link = AILinkage(_FakeDB(), EventBus())
    latest = await link.record(_snap(), {"regime": "range", "confidence": 0.1})
    assert latest["ai_mode"] == _L.ABSTAIN, "置信不足应显式弃权"
    assert latest["ai_mode"] not in ("light", "trend", "grid", "martin"), \
        "置信不足不得给出模式建议"


@pytest.mark.asyncio
async def test_abstain_counts_as_disagreement_not_excluded():
    """弃权样本必须**计入分母**（agree=False），不得被排除。

    否则一致率会只统计"AI 敢表态"的样本 ⇒ 天然偏高 ⇒ 误导判断。
    """
    from engine.ai_linkage import AILinkage as _L

    link = AILinkage(_FakeDB(), EventBus())
    latest = await link.record(_snap(), {"regime": "range", "confidence": 0.1})
    assert latest["agree"] is False, "弃权应算不一致（而非 None 不可比）"
    # 且它要出现在可比样本里
    st = link.state()
    assert st["comparable"] >= 1, "弃权样本必须计入可比样本"
    assert st["samples"] >= 1
    assert _L.ABSTAIN == "abstain"


@pytest.mark.asyncio
async def test_attribution_capped_and_reloaded():
    db = _FakeDB()
    link = AILinkage(db, EventBus())
    # 2026-10-22：必须用**不同签名**（置信度微变），否则会被签名去重合并成一条
    for i in range(205):
        await link.record(_snap(), {"regime": "range", "confidence": 0.5 + i * 0.001})
    assert len(link.attribution) == 200, "台账必须有上限，防 KV 无限膨胀"
    link2 = AILinkage(db, EventBus())          # 模拟重启：从 KV 载入
    await link2._ensure_loaded()
    assert link2.state()["samples"] == 200, "台账必须跨重启累积（否则统计永远清零）"


# ---------------- C-03：引擎是否真的订阅 ----------------

@pytest.mark.asyncio
async def test_engine_subscribes_ai_analysis():
    """总线是"队列 + 消费循环"模型：publish 只入队，必须跑 run() 才分发。

    这也解释了为什么"零订阅"能长期不被发现——即使订阅了，没有分发循环同样静默。
    """
    import asyncio

    eng = TradingEngine(_FakeDB(), EventBus())
    assert EventType.AI_ANALYSIS in eng.bus._subs, "引擎启动时必须注册订阅者"
    task = asyncio.create_task(eng.bus.run())
    try:
        await eng.bus.publish(Event(EventType.AI_ANALYSIS,
                                    {"snapshot": _snap(),
                                     "result": {"regime": "range", "confidence": 0.8}},
                                    source="test"))
        for _ in range(50):
            if eng.ai_linkage.latest:
                break
            await asyncio.sleep(0.02)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert eng.ai_linkage.latest.get("ai_mode") == "light", \
        "引擎必须消费 AI_ANALYSIS（修复前零订阅，结论无人消费）"


# ---------------- A-06：手动选策略退出 AI 接管 ----------------

class _Eng:
    def __init__(self):
        self.name = "dual_ma"

    async def select_strategy(self, name):
        self.name = name
        return {"name": name, "params": {}, "symbols": ["BTC/USDT"]}


def _client(eng, db):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_engine] = lambda: eng
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


def test_manual_select_clears_ai_takeover():
    db = _FakeDB()
    db.kv["ai_trading_state"] = {"enabled": True, "mode": "grid", "updated_at": 1}
    c = _client(_Eng(), db)
    r = c.post("/api/trading/strategies/select", json={"name": "dual_ma"})
    assert r.status_code == 200
    assert r.json().get("ai_takeover_cleared") is True
    st = db.kv["ai_trading_state"]
    assert st["enabled"] is False and st["mode"] == "manual"
    assert st["manual_override"] is True and st["manual_strategy"] == "dual_ma"


@pytest.mark.asyncio
async def test_restore_skips_when_manual_override():
    """重启时不得把手动选择覆盖回 ai_trader。"""
    db = _FakeDB()
    db.kv["ai_trading_state"] = {"enabled": False, "manual_override": True,
                                 "mode": "manual"}
    eng = TradingEngine(db, EventBus())
    eng.symbols = ["BTC/USDT"]
    eng.symbol = "BTC/USDT"
    await eng._restore_contract_and_ai_state()
    assert eng.strategy.name != "ai_trader", "手动选择优先于 AI 接管恢复"


def test_manual_select_keeps_updated_at_fresh():
    db = _FakeDB()
    c = _client(_Eng(), db)
    before = int(time.time())
    c.post("/api/trading/strategies/select", json={"name": "ai_trend"})
    assert db.kv["ai_trading_state"]["updated_at"] >= before


# ---------------- 去重 + 端点直喂（2026-10-22） ----------------

@pytest.mark.asyncio
async def test_dedupe_same_signature_within_window():
    """同一次分析被"总线 + 端点"各喂一次时，只能计一条（否则一致率失真）。"""
    link = AILinkage(_FakeDB(), EventBus())
    res = {"regime": "range", "confidence": 0.8}
    await link.record(_snap(), res, source="bus")
    again = await link.record(_snap(), res, source="api")
    assert again.get("deduped") is True
    assert link.state()["samples"] == 1


@pytest.mark.asyncio
async def test_dedupe_expires_after_window():
    link = AILinkage(_FakeDB(), EventBus())
    res = {"regime": "range", "confidence": 0.8}
    await link.record(_snap(), res)
    link._last_sig_ts -= 10.0            # 模拟窗口过期
    await link.record(_snap(), res)
    assert link.state()["samples"] == 2, "超出窗口后同结论应重新记账（是两次真实分析）"


@pytest.mark.asyncio
async def test_endpoint_helper_records_without_bus():
    """引擎未启动（总线不消费）时，HTTP 端点也必须把结论落下来。"""
    from web.api.ai import _record_ai_analysis

    class _Eng:
        def __init__(self):
            self.ai_linkage = AILinkage(_FakeDB(), EventBus())

    eng = _Eng()
    await _record_ai_analysis(eng, _snap(), {"regime": "range", "confidence": 0.8})
    assert eng.ai_linkage.latest.get("ai_mode") == "light"
    assert eng.ai_linkage.latest.get("source") == "api"


@pytest.mark.asyncio
async def test_endpoint_helper_never_raises():
    from web.api.ai import _record_ai_analysis

    class _Bad:
        class ai_linkage:
            @staticmethod
            async def record(*a, **k):
                raise RuntimeError("boom")

    await _record_ai_analysis(_Bad(), _snap(), {"regime": "range"})   # 不抛


# ---------------- 研究披露挂在正确的策略上 ----------------

def test_research_note_attached_to_ai_trader_only():
    """2026-10-22：研究结论是关于 ai_trader(auto) 的，披露不能挂错策略。"""
    from web.api.ai_trading import _CATALOG
    by_name = {c["name"]: c for c in _CATALOG}
    assert "research_note" in by_name["ai_trader"], "auto 切换的研究披露必须挂在 ai_trader 上"
    for name in ("ai_light", "ai_trend", "ai_grid", "ai_martin"):
        assert "research_note" not in by_name[name], f"{name} 不该带 auto 切换的研究披露"


def test_catalog_endpoint_passes_research_note_through():
    """catalog 用 dict(item) 复制，附加字段必须能到前端。"""
    from web.api.ai_trading import _CATALOG
    item = next(c for c in _CATALOG if c["name"] == "ai_trader")
    copied = dict(item)
    assert copied.get("research_note"), "research_note 必须随 catalog 返回"
