"""B-14 + A-07 回归：资产 summary 与引擎/风控同口径；preflight 杠杆与撮合同源。

B-14（`/api/portfolio/summary` 口径分叉）：
  · 实盘分支从交易所**现货余额**推持仓——做空时 base total 恒 0 ⇒ 空头整体消失，
    `unrealized_pnl` 恒 0；
  · 纸面分支的成本基准用 `PaperAccount.avg_price()`（只看多头 FIFO `lots`）⇒ 空头
    成本恒 0.0，浮盈被算成 `(price-0)*qty`（实测 0.1 BTC 空头在 45000 时给出
    -4500，真值 +500）；
  · equity 一度有三套式子。现统一到引擎账本 + 引擎自己的估值函数/权益式子。

A-07（preflight 杠杆口径）：
  `_preflight` 估算下单额曾直接用 `settings.contract_leverage`，而实际撮合/风控走
  `resolve_spec(settings).leverage`（总开关 `contract_enabled=False` 时钳成 1×）
  ⇒ "关掉合约但留着 10×" 的配置按 10× 估算，"最低入金额"被低估 10 倍。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from engine.portfolio import PortfolioManager
from exchange.paper import PaperAccount
from web.api import portfolio as P
from web.api import trading as T


# ---------------------------------------------------------------- 测试替身

class _Bus:
    async def publish(self, *a, **k):
        return None


class _KVDB:
    """最小 DB 替身：只覆盖 summary/preflight 用到的 KV 读取。"""

    def __init__(self, mode="paper", cfg=None, rules=None, secrets=None):
        self._mode = mode
        self._cfg = cfg or {}
        self._rules = rules or {}
        self._secrets = secrets or {}

    async def kv_get(self, key, default=None):
        return self._mode if key == "trading_mode" else default

    async def kv_json_get(self, key, default=None):
        if key == "live_trading_config":
            return dict(self._cfg)
        if key == "risk_rules":
            return dict(self._rules)
        return default

    async def kv_get_secret(self, key):
        return self._secrets.get(key, "")


@pytest.fixture(autouse=True)
def _reset_live_cache():
    """summary 的实盘缓存是模块级全局，测试间必须隔离。"""
    P._live_cache.update({"ts": 0.0, "data": None})
    yield
    P._live_cache.update({"ts": 0.0, "data": None})


def _paper_engine(acct: PaperAccount, prices: dict[str, float], symbols=None):
    """构造持有真实 PaperAccount 的引擎桩（portfolio 是真的，别的一概不需要）。"""
    pf = PortfolioManager(None, _Bus(), True, acct, None)
    pf.update_prices(dict(prices))
    syms = symbols or ["BTC/USDT"]
    return SimpleNamespace(portfolio=pf, paper=True, symbol=syms[0], symbols=syms)


def _short_account(qty: float = 0.1, entry: float = 50000.0,
                   cash: float = 10000.0) -> PaperAccount:
    """开一笔纸面空头（合约口径：10x / 允许做空）。"""
    acct = PaperAccount(start_cash=cash, leverage=10.0, short_enabled=True)
    acct.apply_fill("BTC/USDT", "sell", qty, entry)
    return acct


# ---------------------------------------------------------------- B-14：纸面空头

async def test_short_position_reported_with_sign_and_real_pnl():
    """有空头时：数量带符号、方向 short、unrealized_pnl 非 0 且符号正确。

    旧口径（成本=avg_price()=0）会给 (45000-0)*(-0.1) = -4500，方向完全相反。
    """
    acct = _short_account(qty=0.1, entry=50000.0)
    eng = _paper_engine(acct, {"BTC/USDT": 45000.0})

    res = await P.summary(db=_KVDB("paper"), engine=eng)
    rows = res["positions"]

    assert len(rows) == 1, f"空头不得被丢弃，实际 {rows}"
    row = rows[0]
    assert row["qty"] == pytest.approx(-0.1)
    assert row["side"] == "short"
    assert row["avg_price"] == pytest.approx(50000.0), "空头成本必须取 short_lots 均价"
    assert row["last_price"] == pytest.approx(45000.0)
    # 价格下跌 ⇒ 空头浮盈为正
    assert row["unrealized_pnl"] == pytest.approx((45000.0 - 50000.0) * -0.1)
    assert row["unrealized_pnl"] > 0
    assert res["source"] == "engine_paper"

    # 反向变动（价格涨到 55000）⇒ 浮亏，符号仍正确
    eng.portfolio.update_prices({"BTC/USDT": 55000.0})
    res2 = await P.summary(db=_KVDB("paper"), engine=eng)
    assert res2["positions"][0]["unrealized_pnl"] == pytest.approx(-500.0)


async def test_equity_matches_engine_state():
    """同一输入下 summary.equity 必须等于引擎状态（cash + Σqty×最新价）。"""
    acct = _short_account(qty=0.1, entry=50000.0)
    prices = {"BTC/USDT": 45000.0}
    eng = _paper_engine(acct, prices)

    res = await P.summary(db=_KVDB("paper"), engine=eng)
    engine_equity = acct.cash + acct.positions_value(prices)      # 风控同式（risk.py:584）
    assert res["equity"] == pytest.approx(engine_equity)
    assert res["cash"] == pytest.approx(acct.cash)
    assert res["positions_value"] == pytest.approx(acct.positions_value(prices))

    # 与引擎自己的快照口径也一致（同一份账户、同一组价）
    snap = await eng.portfolio.snapshot(persist=False)
    assert res["equity"] == pytest.approx(snap["equity"])
    assert res["positions_value"] == pytest.approx(snap["positions_value"])


async def test_long_position_unchanged():
    """多头口径不得回归：数量/成本/浮盈与旧行为一致。"""
    acct = PaperAccount(start_cash=10000.0, leverage=1.0, short_enabled=False)
    acct.apply_fill("BTC/USDT", "buy", 0.05, 40000.0)
    eng = _paper_engine(acct, {"BTC/USDT": 50000.0})

    res = await P.summary(db=_KVDB("paper"), engine=eng)
    row = res["positions"][0]
    assert row["qty"] == pytest.approx(0.05)
    assert row["side"] == "long"
    assert row["avg_price"] == pytest.approx(40000.0)
    assert row["unrealized_pnl"] == pytest.approx(500.0)
    assert res["equity"] == pytest.approx(acct.cash + 0.05 * 50000.0)


async def test_empty_positions_equity_is_cash():
    acct = PaperAccount(start_cash=1234.0)
    eng = _paper_engine(acct, {"BTC/USDT": 50000.0})
    res = await P.summary(db=_KVDB("paper"), engine=eng)
    assert res["positions"] == []
    assert res["equity"] == pytest.approx(1234.0)
    assert res["positions_value"] == pytest.approx(0.0)
    assert res["source"] == "engine_paper"


# ---------------------------------------------------------------- B-14：实盘账本叠回

async def test_live_summary_includes_short_from_engine_ledger(monkeypatch):
    """实盘：现货余额里看不见的空头必须由引擎带符号账本补齐，浮盈按 FIFO 成本算。"""
    async def _fake_fetch(*a, **k):
        # 交易所现货视角：只有 USDT，没有 base（做空时 base total=0）
        return {"equity": 10000.0, "cash": 10000.0, "positions_value": 0.0,
                "positions": [], "source": "live_exchange"}

    monkeypatch.setattr(P, "_fetch_live_balance", _fake_fetch)

    om = SimpleNamespace(_position_book=lambda sym: (-0.2, 50000.0))
    eng = SimpleNamespace(
        portfolio=SimpleNamespace(paper=False, _last_prices={"BTC/USDT": 45000.0}),
        order_manager=om, symbol="BTC/USDT", symbols=["BTC/USDT"])

    db = _KVDB("live", cfg={"exchange": "okx", "symbol": "BTC/USDT"},
               secrets={"exchange_okx_api_key": "k", "exchange_okx_secret": "s"})
    res = await P.summary(db=db, engine=eng)

    rows = res["positions"]
    assert [r["symbol"] for r in rows] == ["BTC/USDT"]
    row = rows[0]
    assert row["qty"] == pytest.approx(-0.2)
    assert row["side"] == "short"
    assert row["avg_price"] == pytest.approx(50000.0)
    assert row["unrealized_pnl"] == pytest.approx(1000.0)          # (45000-50000)*-0.2
    # 权益 = 现金 + 带符号持仓市值（与实盘引擎同一式子）
    assert res["positions_value"] == pytest.approx(-9000.0)
    assert res["equity"] == pytest.approx(10000.0 - 9000.0)


async def test_live_summary_without_engine_ledger_unchanged(monkeypatch):
    """引擎无账本（未启动/无持仓）时，实盘返回值保持交易所视角不变。"""
    raw = {"equity": 100.0, "cash": 100.0, "positions_value": 0.0,
           "positions": [], "source": "live_exchange"}

    async def _fake_fetch(*a, **k):
        return dict(raw)

    monkeypatch.setattr(P, "_fetch_live_balance", _fake_fetch)
    eng = SimpleNamespace(portfolio=SimpleNamespace(paper=False, _last_prices={}),
                          order_manager=None, symbol="BTC/USDT", symbols=["BTC/USDT"])
    db = _KVDB("live", cfg={"exchange": "okx"},
               secrets={"exchange_okx_api_key": "k", "exchange_okx_secret": "s"})

    assert await P.summary(db=db, engine=eng) == raw


# ---------------------------------------------------------------- A-07：preflight 杠杆

def _preflight_engine():
    """preflight 只需要 running/exchange_id/symbol/timeframe/strategy。"""
    return SimpleNamespace(running=False, exchange_id="okx", symbol="ETH/USDT",
                           timeframe="5m", strategy=None, portfolio=None,
                           monitor=SimpleNamespace(alert=lambda *a, **k: object()))


def _preflight_db(start_cash=100.0, min_order=60.0):
    return _KVDB("paper", cfg={"start_cash": start_cash},
                 rules={"min_order_value_usd": min_order})


def _min_order_check(pf: dict) -> dict:
    return next(c for c in pf["checks"] if c["name"] == "min_order_vs_capital")


def test_preflight_uses_resolved_leverage_when_contract_disabled(monkeypatch):
    """总开关关闭 + contract_leverage=10 ⇒ 必须按 1× 估算（修复前按 10×）。

    $100 × 50% × 1x = $50 < 最小下单额 $60 ⇒ 必须报"每单都会被拒"；
    修复前按 10× 算成 $500 ⇒ 误放行（真跑起来必然全被风控拒）。
    """
    from config.settings import settings

    monkeypatch.setattr(settings, "contract_enabled", False, raising=False)
    monkeypatch.setattr(settings, "contract_leverage", 10.0, raising=False)

    pf = asyncio.run(T._preflight(_preflight_db(), _preflight_engine()))
    hit = _min_order_check(pf)
    assert hit["ok"] is False, f"按 1× 应判定资金不足，实际 detail={hit['detail']}"
    assert "$50.00" in hit["detail"], hit["detail"]        # 100 × 50% × 1x
    assert "≥ $120.00" in hit["detail"], hit["detail"]     # 60 / (50% × 1x)
    assert "1x" in hit["detail"], "估算必须标注实际生效杠杆（1x）"


def test_preflight_uses_ten_x_when_contract_enabled(monkeypatch):
    """同一份资金配置，合约开启（10×）时估算随之放大 10 倍——证明杠杆来自 resolve_spec。"""
    from config.settings import settings

    monkeypatch.setattr(settings, "contract_enabled", True, raising=False)
    monkeypatch.setattr(settings, "contract_leverage", 10.0, raising=False)

    # 最小下单额抬到 $1000：只有 10×（$100×50%×10 = $500）仍不够，但估算值必须是 $500
    pf = asyncio.run(T._preflight(_preflight_db(min_order=1000.0), _preflight_engine()))
    hit = _min_order_check(pf)
    assert hit["ok"] is False
    assert "$500.00" in hit["detail"], hit["detail"]     # 100 × 50% × 10x
    assert "≥ $200.00" in hit["detail"], hit["detail"]   # 1000 / (50% × 10x)
    assert "10x" in hit["detail"], hit["detail"]
