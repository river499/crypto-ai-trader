"""回归：启动前就绪检查必须拦住"启动后必然失败"的配置。

背景（2026-10 事故复盘）：实盘模式开了 6 周、0 成交 —— 账户 $1 而风控
`min_order_value_usd=10`，每一个信号都被风控拒（`engine/risk.py:544`），而界面上
完全看不出来。现在启动前把这类矛盾一次性摊开，并且**阻断项存在时拒绝启动**
（除非显式 force=true，会记 WARNING + 告警留痕）。
"""
import asyncio

import pytest
from fastapi import HTTPException

from web.api import trading as T


class FakeDB:
    def __init__(self, kv=None, json_kv=None, secrets=None):
        self._kv = kv or {}
        self._json = json_kv or {}
        self._sec = secrets or {}

    async def kv_get(self, key, default=None):
        return self._kv.get(key, default)

    async def kv_json_get(self, key, default=None):
        return self._json.get(key, default)

    async def kv_get_secret(self, key):
        return self._sec.get(key, "")


class FakeMonitor:
    def __init__(self):
        self.records = []

    def alert(self, level, kind, message, key=""):
        self.records.append((level, kind, message, key))
        return object()          # 非 None = 未被去重


class FakeEngine:
    def __init__(self, strategy=None, portfolio=None):
        self.running = False
        self.exchange_id = "okx"
        self.symbol = "ETH/USDT"
        self.timeframe = "5m"
        self.strategy = strategy
        self.portfolio = portfolio
        self.monitor = FakeMonitor()
        self.started = False

    async def start(self):
        self.started = True

    def status(self) -> dict:
        return {"running": self.started}


class _Strategy:
    """最小策略桩：只提供 params/name（就绪检查用到的字段）。"""
    def __init__(self, name="dual_ma", size_pct=0.25):
        self.name = name
        self.params = {"size_pct": size_pct}


@pytest.fixture(autouse=True)
def _stub_live_balance(monkeypatch):
    """打桩交易所余额拉取：单测不得依赖真实网络（否则离线/CI 上会飘）。"""
    async def fake(exchange_id, api_key, secret, password):
        return {"equity": None, "cash": None, "positions_value": None, "positions": [],
                "error": f"测试环境：{exchange_id} 私有接口探测被打桩"}
    monkeypatch.setattr("web.api.portfolio._fetch_live_balance", fake)


def _live_db(level="live", start_cash=1.0, min_order=10.0):
    return FakeDB(
        kv={"trading_mode": level},
        json_kv={"live_trading_config": {"exchange": "okx", "symbol": "ETH/USDT",
                                         "timeframe": "5m", "start_cash": start_cash,
                                         "strategy": "dual_ma"},
                 "risk_rules": {"min_order_value_usd": min_order},
                 "notify_config": {}},
        secrets={"exchange_okx_api_key": "k", "exchange_okx_secret": "s"},
    )


def test_preflight_flags_capital_below_min_order():
    """$1 × 25% = $0.25 < $10 → 必须报阻断（这正是 6 周 0 成交的直接原因）。"""
    eng = FakeEngine(strategy=_Strategy(size_pct=0.25))       # portfolio=None → 私有接口不可探
    pf = asyncio.run(T._preflight(_live_db(), eng))

    names = {b["name"] for b in pf["blockers"]}
    assert "min_order_vs_capital" in names, f"应报资金/最小下单额矛盾，实际 {names}"
    assert "exchange_private" in names, "读不到余额也必须报阻断（否则实盘下不了单）"
    assert pf["ok"] is False
    hit = next(b for b in pf["blockers"] if b["name"] == "min_order_vs_capital")
    assert "$0.25" in hit["detail"] and "$10.00" in hit["detail"], hit["detail"]
    # 2026-10：阻断信息必须告诉用户"该入多少"（按仓位反推），而不是只报"不够"
    assert "$40.00" in hit["detail"] and "≥ $40.00" in hit["detail"], \
        f"应给出按仓位反推的最低入金额，实际：{hit['detail']}"


def test_start_refuses_when_blockers_exist():
    """有阻断项时必须 400 拒绝启动，且**不得**真的启动引擎。"""
    eng = FakeEngine(strategy=_Strategy(size_pct=0.25))
    with pytest.raises(HTTPException) as ei:
        asyncio.run(T.start(body=None, db=_live_db(), engine=eng))
    assert ei.value.status_code == 400
    detail = ei.value.detail
    assert isinstance(detail, dict) and detail["blockers"], detail
    assert "min_order_vs_capital" in {b["name"] for b in detail["blockers"]}
    assert eng.started is False, "有阻断项却仍然启动了引擎（真钱风险）"


def test_force_start_bypasses_but_leaves_alert():
    """force=true 允许绕过，但必须留下 CRITICAL 告警痕迹。"""
    eng = FakeEngine(strategy=_Strategy(size_pct=0.25))
    result = asyncio.run(T.start(body=T.StartIn(force=True), db=_live_db(), engine=eng))
    assert eng.started is True and result["ok"] is True
    kinds = [r[1] for r in eng.monitor.records]
    assert "start_forced" in kinds, f"强制启动必须留痕，实际告警 {kinds}"
    assert any(r[0] == "CRITICAL" for r in eng.monitor.records)


def test_paper_mode_has_no_capital_blocker():
    """纸面模式：资金/最小下单额只是提醒（不阻断），且可正常启动。"""
    eng = FakeEngine(strategy=_Strategy(size_pct=0.5))
    db = _live_db(level="paper", start_cash=10000.0)
    pf = asyncio.run(T._preflight(db, eng))
    assert pf["ok"] is True, f"纸面模式不应有阻断，实际 {[b['name'] for b in pf['blockers']]}"
    assert asyncio.run(T.start(body=None, db=db, engine=eng))["ok"] is True
    assert eng.started is True
