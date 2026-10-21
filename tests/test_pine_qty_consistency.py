"""Round 3 回归：Pine 仓位口径（`default_qty_*`）的解析/检查自洽 + 写入侧 note 不撒谎。

修复前：
  · `parse_pine_params` **无条件**读 `default_qty_value` ⇒
    `default_qty_type=strategy.fixed, default_qty_value=1`（1 张合约）被读成 size_pct=0.01；
    `strategy.cash, default_qty_value=1000` 被读成 10.0（再被 schema 夹到 1.0 = 满仓）。
    设计通道里 **Pine 优先**（`applied = {**applied, **pine_params}`）⇒ 一段正常的
    固定手数 Pine 会**静默改掉仓位**。
  · `check_pine_consistency` 把 size_pct 当普通参数要求 `sizePct` input，而约定是
    `default_qty_value` ⇒ **本模块模板自己的输出**都过不了这条检查（假告警）。
  · `design()` 在 AI 没交 Pine 时写"本次策略无图表自动交易代码"，而读取侧
    `resolve_pine` 会按模板生成代码 ⇒ 库里的话与详情页自相矛盾。
"""
from __future__ import annotations

import asyncio

import pytest

import ai.strategy_designer as sd
from backtest.data_loader import generate_demo
from core.bus import EventBus
from core.database import Database
from strategies import (_DYNAMIC, get_strategy, register_dynamic, remove_dynamic)
from strategies.pine_utils import (PINE_TEMPLATE_EXECUTORS, build_price_action_pine,
                                   check_pine_consistency, parse_pine_params,
                                   resolve_pine)


# ---------------- 一、解析：只认约定口径 ----------------
@pytest.mark.parametrize("code,expect", [
    ('strategy("t", default_qty_type=strategy.percent_of_equity, default_qty_value=50)', 0.5),
    ('strategy("t", default_qty_type=strategy.percent_of_equity, default_qty_value=10)', 0.1),
])
def test_percent_of_equity_is_parsed(code, expect):
    assert parse_pine_params(code)["size_pct"] == expect


@pytest.mark.parametrize("code", [
    'strategy("t", default_qty_type=strategy.fixed, default_qty_value=1)',
    'strategy("t", default_qty_type=strategy.cash, default_qty_value=1000)',
    'strategy("t", default_qty_value=1)',
])
def test_non_percent_qty_is_not_misread_as_size_pct(code):
    """资金安全不变量：非百分比口径**不得**被当成 size_pct（否则 Pine 优先会改仓位）。"""
    assert parse_pine_params(code).get("size_pct") is None


def test_fixed_qty_pine_does_not_override_size_pct():
    """端到端语义：AI 交固定手数 Pine 时，设计通道合并后 size_pct 保持 JSON 的值。"""
    json_params = dict(get_strategy("price_action").params)      # size_pct=0.5
    pine_params = parse_pine_params(
        '//@version=5\nstrategy("t", default_qty_type=strategy.fixed, default_qty_value=1)\n')
    merged = {**json_params, **pine_params}
    assert merged["size_pct"] == json_params["size_pct"]


# ---------------- 二、检查：与解析同源 ----------------
def test_template_output_passes_its_own_check():
    spec = {"name": "x", "executor": "price_action",
            "params": dict(get_strategy("price_action").params)}
    ck = check_pine_consistency(build_price_action_pine(spec), "price_action", spec["params"])
    assert ck["ok"] and ck["missing"] == [], ck["missing"]


def test_convention_compliant_pine_is_not_flagged_for_size_pct():
    code = ('//@version=5\nstrategy("t", overlay=true,'
            ' default_qty_type=strategy.percent_of_equity, default_qty_value=50)\n'
            'sizePct_unused = 0.0\n')
    ck = check_pine_consistency(code, "price_action", {"size_pct": 0.5})
    assert not any("size_pct" in m for m in ck["missing"]), ck["missing"]


def test_fixed_qty_pine_is_still_flagged_for_size_pct():
    """反向对照：用固定手数承载仓位时，检查仍应指出 size_pct 没被表达。"""
    code = ('//@version=5\nstrategy("t", default_qty_type=strategy.fixed, default_qty_value=1)\n')
    ck = check_pine_consistency(code, "price_action", {"size_pct": 0.5})
    assert any("size_pct" in m for m in ck["missing"]), ck["missing"]


# ---------------- 三、design() 写入侧 note 不撒谎（端到端，密度门放行） ----------------
class _FakeClient:
    def __init__(self, payload: dict):
        self.payload = payload

    async def chat_json(self, *a, **k):
        return dict(self.payload)

    async def chat_json_validated(self, messages, feature="", ctx=None):
        return dict(self.payload)


async def _guard_ok(name, params, snap, executor=None, **kw):
    return {"verdict": "通过", "score": 90.0, "flags": [], "data_source": "演示数据",
            "avg_oos_trades": 30.0}


async def _direct(db, factory):
    return await factory()


def _candles(n: int = 1400) -> list:
    df = generate_demo(n=n, start_price=100.0, timeframe="1h", seed=42)
    return [[int(ts.timestamp() * 1000), float(o), float(h), float(lo), float(c), float(v)]
            for ts, (o, h, lo, c, v) in zip(
                df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())]


def _density_ok(executor_, params, candles, symbol, timeframe):
    """形状照抄 `_measure_signal_density` 的返回（缺键会让 design() 在读 passed 时炸）。"""
    return {"required_candles": 1000, "symbol": symbol, "timeframe": timeframe,
            "min_trades_per_1000": 15, "verified": True, "available": True,
            "passed": True, "trades": 30, "candles": 1000, "min_trades": 15,
            "trades_per_1000": 30.0, "reason": ""}


@pytest.fixture
def design_stubs(monkeypatch):
    """把设计通道的三个外部依赖换成桩，**由 monkeypatch 自动还原**。

    ⚠️ 必须走 fixture：早前版本在函数里直接赋值且不还原，导致
    `tests/test_ai_optim_items.py` 的密度门测试拿到本文件的桩（实测 2 项失败）。
    """
    monkeypatch.setattr(sd, "_guard_ai_strategy", _guard_ok)
    monkeypatch.setattr(sd, "_run_on_main", _direct)
    monkeypatch.setattr(sd, "_measure_signal_density", _density_ok)


def _design(strategy_type: str, name: str, pine: str = "") -> dict:
    """走真实 design()（密度门/守卫由 `design_stubs` 放行）。"""
    executor = sd.STRATEGY_TYPE_EXECUTOR[strategy_type]
    payload = {"name": name, "title": "设计产物", "description": "验证写入侧 note",
               "logic": "按执行器规则入场出场", "executor": executor,
               "params": dict(get_strategy(executor).params), "risk_tips": [],
               "pine_code": pine}
    db = Database("sqlite+aiosqlite:///:memory:")
    snap_dyn = dict(_DYNAMIC)
    try:
        asyncio.run(db.init())
        candles = _candles()
        designer = sd.StrategyDesigner(_FakeClient(payload), db, EventBus())
        res = asyncio.run(designer.design(
            {"symbol": "BTC/USDT", "timeframe": "1h", "price": float(candles[-1][4]),
             "candles": candles}, strategy_type=strategy_type, guard_candles=candles))
        return dict(_DYNAMIC.get((res or {}).get("name") or "") or {})
    finally:
        _DYNAMIC.clear()
        _DYNAMIC.update(snap_dyn)
        try:
            remove_dynamic(name)
        except Exception:  # noqa: BLE001
            pass


def test_template_executor_note_does_not_claim_there_is_no_code(design_stubs):
    reg = _design("breakout", "r3_pine_tpl_case")
    assert reg, "设计未注册（用例前提不成立）"
    assert reg["executor"] in PINE_TEMPLATE_EXECUTORS
    note = str(reg.get("pine_note") or "")
    code, _ = resolve_pine(reg)
    assert "无图表" not in note, f"note={note!r}"
    assert code, "读取侧会给模板代码 —— 所以那句『无代码』是假话"


def test_non_template_executor_note_is_truthful(design_stubs):
    reg = _design("trend", "r3_pine_notpl_case")
    assert reg and reg["executor"] == "dual_ma"
    note = str(reg.get("pine_note") or "")
    code, read_note = resolve_pine(reg)
    assert note and "无等价模板" in note
    assert not code and read_note == note


# 与"双均线"毫无关系、但结构完整的 Pine（结构检查会放行）
FOREIGN_PINE = (
    '//@version=5\n'
    'strategy("rsi reversal", overlay=false, default_qty_type=strategy.percent_of_equity,'
    ' default_qty_value=50)\n'
    'r = ta.rsi(close, 14)\n'
    'if r < 30\n'
    '    strategy.entry("L", strategy.long)\n'
    'if r > 70\n'
    '    strategy.close("L")\n'
)
CAVEAT_KEY = "没有对应保证"


def test_foreign_executor_ai_pine_gets_a_caveat(design_stubs):
    """非模板执行器上，AI 手写 Pine 与引擎逻辑无法比对 ⇒ 必须显式免责。"""
    reg = _design("trend", "r3_foreign_pine_case", FOREIGN_PINE)
    assert reg and "ta.rsi" in str(reg.get("pine_code") or "")
    note = str(reg.get("pine_note") or "")
    assert CAVEAT_KEY in note, f"note={note!r}"
    code, read_note = resolve_pine(reg)
    assert code and CAVEAT_KEY in read_note, "读取侧也要带出去，否则提醒到不了前端"


def test_template_executor_ai_pine_gets_no_caveat(design_stubs):
    """反向对照：price_action 有逐参数同源模板，不能给它加这句免责。"""
    pine = build_price_action_pine({"name": "x", "executor": "price_action",
                                    "params": dict(get_strategy("price_action").params)})
    reg = _design("breakout", "r3_pa_pine_case", pine)
    note = str(reg.get("pine_note") or "")
    assert CAVEAT_KEY not in note, f"note={note!r}"


def test_resolve_pine_caveat_is_limited_to_ai_designed():
    """进化/DRL 产物的 Pine 是**从模型导出**的，与策略天然对应 → 不得误加免责。"""
    base = {"params": {}, "pine_code": FOREIGN_PINE}
    _, ai_note = resolve_pine({**base, "executor": "dual_ma", "created_by": "ai_design"})
    assert CAVEAT_KEY in ai_note
    _, evo_note = resolve_pine({**base, "executor": "rl_adaptive", "created_by": "evolve"})
    assert evo_note == "", f"{evo_note!r}"


def test_resolve_pine_passes_spec_note_through_when_code_exists():
    spec = {"executor": "dual_ma", "params": {}, "pine_code": FOREIGN_PINE,
            "pine_note": "自定义说明"}
    code, note = resolve_pine(spec)
    assert code and note == "自定义说明"


@pytest.mark.asyncio
async def test_repo_all_passes_pine_note_through():
    """API 层不得因为"有代码"就把 note 抹掉（否则上面的免责永远到不了前端）。"""
    import json

    import web.api.strategy_repo as repo
    from core.database import AiStrategy

    name = "r3_repo_note_case"
    snap = dict(_DYNAMIC)
    db = Database("sqlite+aiosqlite:///:memory:")
    try:
        await db.init()
        spec = {"name": name, "executor": "dual_ma",
                "params": dict(get_strategy("dual_ma").params),
                "pine_code": FOREIGN_PINE, "pine_note": "AI 手写的图表代码：仅供人工参考"}
        register_dynamic(name, spec)
        async with db.session() as s:
            s.add(AiStrategy(name=name, spec_json=json.dumps(spec, ensure_ascii=False)))
            await s.commit()
        rows = (await repo.repo_all(db=db))["strategies"]
        row = next(r for r in rows if r["name"] == name)
        assert row["has_pine"] is True
        assert row["pine_note"] == "AI 手写的图表代码：仅供人工参考", row["pine_note"]
    finally:
        _DYNAMIC.clear()
        _DYNAMIC.update(snap)
        try:
            remove_dynamic(name)
        except Exception:  # noqa: BLE001
            pass
        await db.close()
