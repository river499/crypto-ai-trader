"""模块 E 契约测试：全局合约配置 API / 回测透传 / 策略做空默认值（2026-10-19）。

覆盖项目经理锁定的契约（`docs/全局做空与合约交易-契约.md`）：
  · `GET  /api/trading/contract` 返回 enabled/leverage/margin_mode/maint_margin_rate/
    short_enabled/spec/liq_hint；
  · `POST /api/trading/contract` 校验范围（leverage 1~100、margin_mode 枚举、
    mmr 0~0.5）→ 非法值一律 400；合法值写 settings + KV `contract_config`，
    合约开启时调用 `engine.apply_contract_config(...)`（引擎暂无该方法时安全跳过）；
  · 回测请求体带 leverage/contract_short/margin_mode/maint_margin_rate/funding_rate，
    默认保持现货语义，并透传到 `BacktestConfig`；metrics 原样带出
    liquidations/funding_paid；
  · 六个支持做空的策略默认 True，schema label 统一「允许做空（合约）」；
    ai_grid/ai_martin 做空语义不适用（纯多头网格/马丁），保持无做空开关。
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.database import Database
from web.api import backtest as B
from web.api import trading as T

_CONTRACT_FIELDS = ("contract_short", "contract_leverage", "contract_margin_mode",
                    "contract_maint_margin_rate", "strategy_short_enabled")


@pytest.fixture
def clean_settings():
    """保存/恢复 settings 合约字段（端点会写全局 settings，测试不得互相污染）。"""
    from config.settings import settings

    snap = {k: getattr(settings, k) for k in _CONTRACT_FIELDS}
    had_enabled = "contract_enabled" in getattr(settings, "__dict__", {})
    old_enabled = getattr(settings, "contract_enabled", None)
    yield settings
    for k, v in snap.items():
        setattr(settings, k, v)
    if had_enabled:
        object.__setattr__(settings, "contract_enabled", old_enabled)
    else:
        settings.__dict__.pop("contract_enabled", None)


@pytest.fixture
async def db(tmp_path):
    d = Database(f"sqlite+aiosqlite:///{tmp_path / 'contract_api.db'}")
    await d.init()
    try:
        yield d
    finally:
        await d.close()


def _req(database):
    """最小 Request 替身：端点只读取 request.app.state.db。"""
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=database)))


class _FakeEngine:
    def __init__(self):
        self.calls: list[dict] = []

    async def apply_contract_config(self, **kwargs):
        self.calls.append(kwargs)
        return {"ok": True}


class _EngineWithoutHook:
    """模拟模块 D 尚未交付 apply_contract_config 的引擎。"""


# ---------------- GET 契约 ----------------

async def test_get_contract_defaults_are_spot(db, clean_settings):
    res = await T.get_contract_config(request=_req(db), db=db)
    assert res["enabled"] is False
    assert res["leverage"] == 1.0
    assert res["margin_mode"] == "cross"
    assert res["maint_margin_rate"] == pytest.approx(0.005)
    assert res["short_enabled"] is False
    assert res["spec"]["leverage"] == 1.0
    assert res["spec"]["margin_mode"] == "cross"
    assert res["spec"]["maint_margin_rate"] == pytest.approx(0.005)
    assert res["spec"]["is_contract"] is False
    assert isinstance(res["liq_hint"], dict)
    assert res["liq_hint"]["text"]


# ---------------- POST 契约：写入 settings + KV + 引擎 ----------------

async def test_post_contract_persists_settings_kv_and_calls_engine(db, clean_settings):
    from core.contract import ISOLATED, allow_short

    engine = _FakeEngine()
    res = await T.set_contract_config(
        T.ContractConfigIn(enabled=True, leverage=5.0, margin_mode="isolated",
                           maint_margin_rate=0.01, short_enabled=True),
        request=_req(db), db=db, engine=engine)

    # 返回生效值
    assert res["enabled"] is True
    assert res["leverage"] == 5.0
    assert res["margin_mode"] == ISOLATED
    assert res["maint_margin_rate"] == pytest.approx(0.01)
    assert res["short_enabled"] is True
    assert res["spec"]["is_contract"] is True

    # settings 属性
    assert clean_settings.contract_leverage == 5.0
    assert clean_settings.contract_margin_mode == ISOLATED
    assert clean_settings.contract_maint_margin_rate == pytest.approx(0.01)
    assert clean_settings.contract_short is True
    assert allow_short(clean_settings) is True

    # KV 落库
    kv = await db.kv_json_get("contract_config")
    assert kv is not None
    assert kv["enabled"] is True and kv["leverage"] == 5.0
    assert kv["margin_mode"] == ISOLATED and kv["short_enabled"] is True
    assert kv["maint_margin_rate"] == pytest.approx(0.01)

    # 引擎热更新：合约开启时调用，且带 spec
    assert len(engine.calls) == 1
    call = engine.calls[0]
    assert call["leverage"] == 5.0 and call["margin_mode"] == ISOLATED
    assert call["short_enabled"] is True and call["enabled"] is True
    assert call["spec"].leverage == 5.0

    # GET 与 POST 回显一致
    got = await T.get_contract_config(request=_req(db), db=db)
    for key in ("enabled", "leverage", "margin_mode", "maint_margin_rate", "short_enabled"):
        assert got[key] == res[key]


async def test_post_contract_works_without_engine_hook(db, clean_settings):
    """引擎暂无 apply_contract_config：只做 settings+KV，不得 500。"""
    res = await T.set_contract_config(
        T.ContractConfigIn(enabled=True, leverage=3.0, margin_mode="cross",
                           maint_margin_rate=0.005, short_enabled=True),
        request=_req(db), db=db, engine=_EngineWithoutHook())
    assert res["enabled"] is True and res["leverage"] == 3.0


async def test_post_contract_disabled_skips_engine(db, clean_settings):
    engine = _FakeEngine()
    await T.set_contract_config(
        T.ContractConfigIn(enabled=False, leverage=1.0, margin_mode="cross",
                           maint_margin_rate=0.005, short_enabled=False),
        request=_req(db), db=db, engine=engine)
    # 2026-10-20 P0：关闭时**必须**也热更引擎（让运行中的引擎退回 1x 现货），
    # 否则"关掉合约"只是界面上关了，引擎仍按旧杠杆下单。
    assert engine.calls, "合约关闭时也必须调用引擎热更新"
    assert engine.calls[-1].get("enabled") is False


async def test_post_partial_body_keeps_current_values(db, clean_settings):
    """文档验收示例只发 enabled/leverage/short_enabled：其余字段沿用当前值。"""
    res = await T.set_contract_config(
        T.ContractConfigIn(enabled=True, leverage=5.0, short_enabled=True),
        request=_req(db), db=db, engine=_FakeEngine())
    assert res["margin_mode"] == "cross"
    assert res["maint_margin_rate"] == pytest.approx(0.005)


async def test_disable_short_also_turns_off_legacy_alias(db, clean_settings):
    """short_enabled=False 必须真正关闭全局做空（allow_short 是 OR 语义）。"""
    from core.contract import allow_short

    # 2026-10-20：总开关是 allow_short 的前置条件（关掉就真关）
    clean_settings.contract_enabled = True
    clean_settings.strategy_short_enabled = True
    assert allow_short(clean_settings) is True

    res = await T.set_contract_config(
        T.ContractConfigIn(enabled=True, leverage=5.0, margin_mode="cross",
                           maint_margin_rate=0.005, short_enabled=False),
        request=_req(db), db=db, engine=_FakeEngine())
    assert res["short_enabled"] is False
    assert clean_settings.contract_short is False
    assert clean_settings.strategy_short_enabled is False, "旧字段也必须关，否则 OR 仍放行"
    assert allow_short(clean_settings) is False


class _KVStore:
    """TestClient 用的内存 KV（避免 aiosqlite 跨线程事件循环问题）。"""

    def __init__(self):
        self.data: dict = {}

    async def kv_json_get(self, key, default=None):
        return self.data.get(key, default)

    async def kv_json_set(self, key, obj):
        self.data[key] = obj


def _client(store, engine):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from web.deps import get_db, get_engine

    app = FastAPI()
    app.include_router(T.router)
    app.state.db = store
    app.dependency_overrides[get_db] = lambda: store
    app.dependency_overrides[get_engine] = lambda: engine
    return TestClient(app)


def test_http_get_and_post_contract_roundtrip(clean_settings):
    store, engine = _KVStore(), _FakeEngine()
    client = _client(store, engine)

    got = client.get("/api/trading/contract")
    assert got.status_code == 200, got.text
    body = got.json()
    assert set(body) == {"enabled", "leverage", "margin_mode", "maint_margin_rate",
                         "short_enabled", "spec", "liq_hint"}

    posted = client.post("/api/trading/contract", json={
        "enabled": True, "leverage": 5.0, "margin_mode": "isolated",
        "maint_margin_rate": 0.01, "short_enabled": True})
    assert posted.status_code == 200, posted.text
    assert posted.json()["leverage"] == 5.0
    assert store.data["contract_config"]["margin_mode"] == "isolated"
    assert engine.calls and engine.calls[0]["leverage"] == 5.0

    assert client.get("/api/trading/contract").json()["short_enabled"] is True


@pytest.mark.parametrize("payload", [
    {"leverage": 0},
    {"leverage": 101},
    {"margin_mode": "hedge"},
    {"maint_margin_rate": -0.1},
    {"maint_margin_rate": 0.5},
])
def test_http_invalid_contract_payload_returns_400(clean_settings, payload):
    store = _KVStore()
    client = _client(store, _FakeEngine())
    base = {"enabled": True, "leverage": 5.0, "margin_mode": "cross",
            "maint_margin_rate": 0.005, "short_enabled": True}
    r = client.post("/api/trading/contract", json={**base, **payload})
    assert r.status_code == 400, r.text
    assert "detail" in r.json()
    assert "contract_config" not in store.data, "校验失败不得落 KV"


# ---------------- POST 契约：非法值一律 400 ----------------

@pytest.mark.parametrize("override,needle", [
    ({"leverage": 0.5}, "leverage"),
    ({"leverage": 100.1}, "leverage"),
    ({"leverage": float("inf")}, "leverage"),
    ({"leverage": float("nan")}, "leverage"),
    ({"margin_mode": "hedge"}, "margin_mode"),
    ({"margin_mode": ""}, "margin_mode"),
    ({"maint_margin_rate": -0.01}, "maint_margin_rate"),
    ({"maint_margin_rate": 0.5}, "maint_margin_rate"),
    ({"maint_margin_rate": float("nan")}, "maint_margin_rate"),
    ({"maint_margin_rate": float("inf")}, "maint_margin_rate"),
])
async def test_post_invalid_values_return_400(db, clean_settings, override, needle):
    base = dict(enabled=True, leverage=5.0, margin_mode="cross",
                maint_margin_rate=0.005, short_enabled=True)
    body = T.ContractConfigIn(**{**base, **override})
    with pytest.raises(HTTPException) as ei:
        await T.set_contract_config(body, request=_req(db), db=db, engine=_FakeEngine())
    assert ei.value.status_code == 400, ei.value
    assert needle in str(ei.value.detail).lower(), ei.value.detail
    # 校验失败不得写半成品
    assert clean_settings.contract_leverage == 1.0
    assert await db.kv_json_get("contract_config") is None


# ---------------- 回测 API 透传 ----------------

def test_backtest_request_carries_contract_fields_with_spot_defaults():
    r = B.BacktestRequest()
    assert r.leverage == 1.0
    assert r.contract_short is False
    assert r.funding_rate == 0.0
    assert r.margin_mode == "cross"
    assert r.maint_margin_rate == pytest.approx(0.005)


def test_grid_scan_and_portfolio_requests_carry_contract_fields():
    for model in (B.GridScanIn, B.PortfolioRequest, B.CostScanRequest):
        assert "margin_mode" in model.model_fields
        assert "maint_margin_rate" in model.model_fields
        assert "leverage" in model.model_fields
        assert "contract_short" in model.model_fields


def test_contract_kwargs_pass_margin_fields_when_config_supports(monkeypatch):
    """模块 B 落地 margin_mode/maint_margin_rate 后，API 自动透传（无需再改 E）。"""
    import backtest.engine as be

    @dataclass
    class _Cfg:
        leverage: float = 1.0
        contract_short: bool = False
        funding_rate: float = 0.0
        margin_mode: str = "cross"
        maint_margin_rate: float = 0.005

    monkeypatch.setattr(be, "BacktestConfig", _Cfg)
    body = B.BacktestRequest(leverage=3.0, contract_short=True, funding_rate=0.0001,
                             margin_mode="isolated", maint_margin_rate=0.01)
    kw = B._contract_kwargs(body)
    assert kw == {"leverage": 3.0, "contract_short": True, "funding_rate": 0.0001,
                  "margin_mode": "isolated", "maint_margin_rate": 0.01}


def test_contract_kwargs_omit_margin_fields_when_config_lacks_them(monkeypatch):
    """并行开发容错：BacktestConfig 尚未声明保证金字段时不得抛 TypeError。"""
    import backtest.engine as be

    @dataclass
    class _LegacyCfg:
        leverage: float = 1.0
        contract_short: bool = False
        funding_rate: float = 0.0

    monkeypatch.setattr(be, "BacktestConfig", _LegacyCfg)
    body = B.BacktestRequest(leverage=2.0, contract_short=True,
                             margin_mode="isolated", maint_margin_rate=0.01)
    kw = B._contract_kwargs(body)
    assert kw == {"leverage": 2.0, "contract_short": True, "funding_rate": 0.0}


def test_contract_metrics_are_carried_into_metrics():
    result = {"metrics": {"sharpe": 1.0, "total_return": 0.1},
              "liquidations": 2, "funding_paid": -3.5}
    out = B._carry_contract_metrics(result)
    assert out["metrics"]["liquidations"] == 2
    assert out["metrics"]["funding_paid"] == pytest.approx(-3.5)
    assert out["metrics"]["sharpe"] == 1.0


def test_contract_metrics_do_not_overwrite_engine_values():
    result = {"metrics": {"liquidations": 9, "funding_paid": 1.0},
              "liquidations": 2, "funding_paid": -3.5}
    out = B._carry_contract_metrics(result)
    assert out["metrics"]["liquidations"] == 9
    assert out["metrics"]["funding_paid"] == pytest.approx(1.0)


# ---------------- 策略做空默认值 ----------------

_SHORT_CASES = [
    ("dual_ma", "short_enabled"),
    ("factor_signal", "use_short"),
    ("grid", "use_short"),
    ("price_action", "use_short"),
    ("ai_light", "use_short"),
    ("ai_trend", "use_short"),
    # 2026-10-20：ai_grid/ai_martin 已补真实空头侧（网格空头库存/马丁镜像熔断）
    ("ai_grid", "use_short"),
    ("ai_martin", "use_short"),
]


@pytest.mark.parametrize("name,key", _SHORT_CASES)
def test_short_capable_strategy_defaults_true(name, key):
    from strategies import get_strategy

    st = get_strategy(name)
    assert st.default_params[key] is True, f"{name}.{key} 默认应为 True（用户决策）"
    assert st.params[key] is True
    assert st.param_schema[key]["type"] == "bool"
    assert st.param_schema[key]["label"] == "允许做空（合约）", \
        f"{name}.{key} label 未统一"


@pytest.mark.parametrize("name,key", _SHORT_CASES)
def test_short_capable_strategy_defaults_within_schema(name, key):
    from strategies import get_strategy

    st = get_strategy(name)
    for k, v in st.default_params.items():
        assert k in st.param_schema, f"{name}.{k} 缺 schema"
        spec = st.param_schema[k]
        if spec.get("min") is not None:
            assert float(v) >= float(spec["min"]), f"{name}.{k} 低于下限"
        if spec.get("max") is not None:
            assert float(v) <= float(spec["max"]), f"{name}.{k} 高于上限"


@pytest.mark.parametrize("name", ["ai_grid", "ai_martin"])
def test_ai_grid_and_martin_now_support_short(name):
    """2026-10-20：网格/马丁补了真实空头侧（不再是纯多头）。

    网格：锚点上方开/加空（库存感知）、回落止盈、向上破位止损；
    马丁：RSI 超买做空、上涨加空（倍投）、上涨熔断与均价止盈。
    """
    from strategies import get_strategy

    st = get_strategy(name)
    assert st.params.get("use_short") is True
    assert st.param_schema["use_short"]["type"] == "bool"
