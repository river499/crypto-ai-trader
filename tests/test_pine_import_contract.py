"""Round 3 回归：Pine 反向导入（`POST /strategy-repo/import-pine`）的执行器与成败判定。

修复前：
  · 导入的 spec **不带 executor** ⇒ 落到 `register_dynamic` 的兜底启发式
    「名字以 rl_ 开头 ⇒ rl_adaptive」：用户把名字填成 `rl_xxx`（或 Pine 的 shorttitle
    就叫这个）时，实测取回实例 executor='rl_adaptive'、params 变成 rl_adaptive 的出厂值
    （model_path='' 等）——**导入的参数全部丢失**，跑的根本不是导入的策略。
  · `register_dynamic` 的返回值被忽略：漏斗拒收时端点仍报 ok=True 并**照写数据库**
    ⇒ 注册表里没有、DB 里有一条（重启 restore 再次被拒），用户拿到"导入成功"的假象。
"""
from __future__ import annotations

import pytest
from sqlalchemy import select

from core.database import AiStrategy, Database
from strategies import _DYNAMIC, get_strategy, remove_dynamic

import web.api.strategy_repo as repo

PINE = (
    '//@version=5\n'
    'strategy("my breakout", overlay=true, default_qty_type=strategy.percent_of_equity,'
    ' default_qty_value=50)\n'
    'mode = input.string("breakout", "mode")\n'
    'breakoutPct = input.float(0.001, "breakoutPct")\n'
    'volConfirm = input.float(1.2, "volConfirm")\n'
    'slPct = input.float(0.02, "slPct")\n'
    'tpPct = input.float(0.04, "tpPct")\n'
)


@pytest.fixture
async def db():
    d = Database("sqlite+aiosqlite:///:memory:")
    await d.init()
    snap = dict(_DYNAMIC)
    try:
        yield d
    finally:
        _DYNAMIC.clear()
        _DYNAMIC.update(snap)
        for n in ("rl_my_strategy", "pine_named_case", "dual_ma", "pine_dual_ma",
                  "pine_rejected_case"):
            try:
                remove_dynamic(n)
            except Exception:  # noqa: BLE001
                pass
        await d.close()


async def _import(db, name: str, ai_check: bool = False) -> dict:
    return await repo.import_pine(
        body=repo.ImportPineIn(pine_code=PINE, name=name, ai_check=ai_check),
        db=db, engine=None)


@pytest.mark.asyncio
async def test_import_registers_price_action_with_params(db):
    res = await _import(db, "pine_named_case")
    spec = res["strategy"]
    assert spec["executor"] == "price_action"
    reg = _DYNAMIC[spec["name"]]
    assert reg["executor"] == "price_action"
    st = get_strategy(spec["name"])
    assert st.executor == "price_action"
    assert st.params["breakout_pct"] == pytest.approx(0.001)
    assert st.params["size_pct"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_rl_prefixed_name_does_not_hijack_the_executor(db):
    """名字前缀不得决定行为：`rl_` 开头的导入名仍必须是 price_action + 原参数。"""
    res = await _import(db, "rl_my_strategy")
    spec = res["strategy"]
    reg = _DYNAMIC[spec["name"]]
    assert reg["executor"] == "price_action", f"被启发式改成了 {reg['executor']!r}"
    st = get_strategy(spec["name"])
    assert st.executor == "price_action"
    assert st.params["breakout_pct"] == pytest.approx(0.001), (
        "导入的参数被别的执行器 schema 丢掉了")


@pytest.mark.asyncio
async def test_builtin_name_is_prefixed(db):
    """既有护栏不回归：用内置策略名导入会被加前缀，不能顶掉内置策略。"""
    res = await _import(db, "dual_ma")
    assert res["strategy"]["name"] == "pine_dual_ma"
    assert get_strategy("dual_ma").executor == "dual_ma"


@pytest.mark.asyncio
async def test_refused_registration_reports_failure_and_writes_nothing(db, monkeypatch):
    """漏斗拒收 ⇒ 报错 + 不写库（此前是 ok=True + 写库）。"""
    monkeypatch.setattr(repo, "register_dynamic", lambda name, spec, **kw: None)
    with pytest.raises(repo.HTTPException) as ei:
        await _import(db, "pine_rejected_case")
    assert ei.value.status_code == 400
    assert "注册被拒" in str(ei.value.detail)
    async with db.session() as s:
        row = (await s.execute(select(AiStrategy).where(
            AiStrategy.name == "pine_rejected_case"))).scalar_one_or_none()
    assert row is None, "注册表没有、DB 却有 ⇒ 重启后是一条永远用不上的死记录"
    assert "pine_rejected_case" not in _DYNAMIC


@pytest.mark.asyncio
async def test_empty_pine_is_rejected(db):
    with pytest.raises(repo.HTTPException) as ei:
        await repo.import_pine(body=repo.ImportPineIn(pine_code="   ", name="", ai_check=False),
                               db=db, engine=None)
    assert ei.value.status_code == 400


@pytest.mark.asyncio
async def test_pine_without_recognisable_params_is_rejected(db):
    with pytest.raises(repo.HTTPException) as ei:
        await repo.import_pine(
            body=repo.ImportPineIn(pine_code='//@version=5\nstrategy("x")\nplot(close)\n',
                                   name="", ai_check=False),
            db=db, engine=None)
    assert ei.value.status_code == 400


# ---------------- AI 审查（ai_check）的契约 ----------------

class _StubAIClient:
    """只回一个符合 `validate_pine_messages` 契约的字典，并记录收到的 feature。"""

    def __init__(self):
        self.features: list[str] = []

    async def chat_json_validated(self, messages, feature="", ctx=None):
        self.features.append(feature)
        from ai.validator import validate_ai_output
        payload = {"ok": False, "warnings": ["止盈 4% 小于止损 6%，盈亏比不划算"]}
        validate_ai_output(feature, payload, ctx or {})     # 真校验：feature 不匹配就会抛
        return payload


class _StubEngine:
    def __init__(self, client):
        self.ai_client = client


@pytest.mark.asyncio
async def test_ai_check_uses_a_matching_feature_and_returns_warnings(db):
    """修复前用的是 `market_analysis`（要求 regime/bias/confidence/summary）⇒ 必然失败。"""
    client = _StubAIClient()
    res = await repo.import_pine(
        body=repo.ImportPineIn(pine_code=PINE, name="pine_ai_check_case", ai_check=True),
        db=db, engine=_StubEngine(client))
    assert client.features == ["pine_review"], f"实际 feature={client.features}"
    assert res["warnings"] == ["止盈 4% 小于止损 6%，盈亏比不划算"], res["warnings"]
    remove_dynamic("pine_ai_check_case")


def test_pine_review_contract_is_registered():
    from ai.validator import _VALIDATORS, ValidationError, validate_ai_output
    assert "pine_review" in _VALIDATORS
    validate_ai_output("pine_review", {"ok": True, "warnings": []}, {})   # 不抛
    with pytest.raises(ValidationError):
        validate_ai_output("pine_review", {"ok": True, "warnings": "有风险"}, {})
