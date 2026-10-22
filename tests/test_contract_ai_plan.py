"""合约口径 AI 方案评估器（engine/contract_ai_plan.py）的行为测试。

设计要点（2026-10-22）：
- **诚实拒绝**：没有组合通过门槛 ⇒ `recommendation=None` + 说明理由，
  绝不"挑一个最好的"充数。
- **门槛可解释**：每条门槛的通过/失败原因都写进 `gates`。
- **单位陷阱**：资金费是**百分比**、收益是**小数** ⇒ 比较前必须换算
  （初版直接比较 ⇒ 门槛恒失败/恒通过，都是 bug）。
- **现货结论不能外推到合约**（研究：docs/research/limit-and-contract-cost.md）。
"""
import numpy as np
import pandas as pd
import pytest

from engine.contract_ai_plan import (
    AI_MODES,
    ModeResult,
    _gates,
    evaluate_contract_modes,
    load_funding_series,
)


def _df(n=400):
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(5)
    close = 100 + np.cumsum(rng.normal(0, 0.25, n))
    return pd.DataFrame({"open": close, "high": close + 0.3, "low": close - 0.3,
                         "close": close, "volume": 1000.0}, index=idx)


def _healthy_oos(**kw):
    """健康的样本外（锚定前推）结果。"""
    base = dict(ok=True, folds=[], positive_folds=4, n_folds=5,
                total_return=0.06, total_trades=30, max_drawdown=0.04,
                funding_share=0.1)
    base.update(kw)
    return base


def _res(**kw):
    base = dict(mode="martin", leverage=2.0, ret_total=0.10,
                seg_returns=[0.05, 0.03, 0.02, 0.0], positive_segments=3,
                worst_segment=0.0, max_drawdown=0.03, trades=40, funding_paid=0.0,
                oos=_healthy_oos())
    base.update(kw)
    return ModeResult(**base)


# ---------- 门槛逻辑 ----------

def test_all_gates_pass_for_healthy_result():
    r = _res()
    _gates(r, 3, 0.10, 8)
    assert r.passed, [g.detail for g in r.gates if not g.passed]
    assert len(r.gates) == 6, ("门槛应覆盖：正段数/回撤/样本量/收益下限/资金费占比"
                               "/样本外(锚定前推)")


def test_oos_gate_passes_with_healthy_walk_forward():
    r = _res()
    _gates(r, 3, 0.10, 8)
    assert any(g.name == "oos_walk_forward" and g.passed for g in r.gates), \
        [g.detail for g in r.gates]


def test_oos_gate_fails_when_oos_negative():
    """样本外总收益为负 ⇒ 不得判定为可部署（连续分段再好看也不行）。"""
    r = _res(oos=_healthy_oos(total_return=-0.02))
    _gates(r, 3, 0.10, 8)
    assert not r.passed
    assert any(g.name == "oos_walk_forward" and not g.passed for g in r.gates)


def test_oos_gate_fails_when_too_few_folds_positive():
    r = _res(oos=_healthy_oos(positive_folds=1, n_folds=5))
    _gates(r, 3, 0.10, 8)
    assert not r.passed
    assert any(g.name == "oos_walk_forward" and not g.passed for g in r.gates)


def test_oos_gate_fails_when_unavailable():
    """无法评估样本外 ⇒ 不得判定为可部署（无样本外证据 ⇒ 不可部署）。"""
    r = _res(oos={"ok": False, "reason": "数据不足", "folds": []})
    _gates(r, 3, 0.10, 8)
    assert not r.passed
    assert any(g.name == "oos_walk_forward" and not g.passed for g in r.gates)


def test_oos_gate_fails_on_drawdown():
    r = _res(oos=_healthy_oos(max_drawdown=0.5))
    _gates(r, 3, 0.10, 8)
    assert not r.passed
    assert any(g.name == "oos_walk_forward" and not g.passed for g in r.gates)


def test_positive_segments_gate_fails_when_too_few():
    r = _res(seg_returns=[0.1, 0.1, -0.1, -0.1], positive_segments=2)
    _gates(r, 3, 0.10, 8)
    assert not r.passed
    assert any(g.name == "positive_segments" and not g.passed for g in r.gates)


def test_funding_share_gate_uses_matching_units():
    """资金费是百分比、收益是小数 ⇒ 必须换算后再比。

    回归：初版拿 `funding_paid=4.99`（%）直接比 `ret_total=0.0492`（小数）
    ⇒ 门槛恒失败（4.99 > 0.0738）⇒ 所有组合被误判不合格。
    """
    # 付出 1%，收益 10% ⇒ 占比 10% ⇒ 应通过（≤50%）
    ok = _res(ret_total=0.10, funding_paid=1.0)
    _gates(ok, 3, 0.10, 8)
    assert any(g.name == "funding_share" and g.passed for g in ok.gates)
    # 付出 9%，收益 10% ⇒ 占比 90% ⇒ 应失败
    bad = _res(ret_total=0.10, funding_paid=9.0)
    _gates(bad, 3, 0.10, 8)
    assert any(g.name == "funding_share" and not g.passed for g in bad.gates)


def test_funding_receipt_is_not_penalised():
    """资金费**收取**（负数）是加分项，不该占用额度。"""
    r = _res(ret_total=0.10, funding_paid=-9.0)
    _gates(r, 3, 0.10, 8)
    assert any(g.name == "funding_share" and g.passed for g in r.gates)


def test_min_return_gate_rejects_thin_profit():
    thin = _res(ret_total=0.001)
    _gates(thin, 3, 0.10, 8, min_total_return=0.02)
    assert any(g.name == "min_return" and not g.passed for g in thin.gates)
    fat = _res(ret_total=0.10)
    _gates(fat, 3, 0.10, 8, min_total_return=0.02)
    assert any(g.name == "min_return" and g.passed for g in fat.gates)


def test_drawdown_and_sample_size_gates():
    r = _res(max_drawdown=0.5, trades=1)
    _gates(r, 3, 0.10, 8)
    failed = {g.name for g in r.gates if not g.passed}
    assert "max_drawdown" in failed and "sample_size" in failed


# ---------- 端到端 ----------

@pytest.mark.asyncio
async def test_evaluator_refuses_when_nothing_passes():
    """不达标 ⇒ recommendation=None（诚实拒绝，不挑一个充数）。"""
    rep = await evaluate_contract_modes(_df(), symbol="BTC/USDT", timeframe="1h",
                                        windows=2, min_positive_segments=99,
                                        min_trades=10_000)
    assert rep["recommendation"] is None
    assert "不建议" in rep["reason"] or "没有" in rep["reason"]
    assert rep["results"], "仍要返回每个组合的明细（供人判断）"
    for r in rep["results"]:
        assert r["passed"] is False
        assert r["gates"], "每个组合都要有门槛明细"


@pytest.mark.asyncio
async def test_evaluator_reports_cost_profile_and_note():
    rep = await evaluate_contract_modes(_df(), symbol="BTC/USDT", timeframe="1h",
                                        windows=2, modes=("light",), leverages=(1.0,))
    assert rep["costs"]["maker_fee"] > 0
    assert rep["costs"]["taker_fee"] >= rep["costs"]["maker_fee"]
    assert rep["funding_source"] in ("real_series", "constant")
    assert "不能" in rep["note"], "必须写明现货/合约结论不可互相外推"
    assert len(rep["results"]) == 1


@pytest.mark.asyncio
async def test_evaluator_covers_all_modes_by_default():
    rep = await evaluate_contract_modes(_df(), windows=2, modes=AI_MODES,
                                        leverages=(1.0,))
    assert {r["mode"] for r in rep["results"]} == set(AI_MODES)


def test_load_funding_series_returns_series_or_none():
    s = load_funding_series()
    assert s is None or isinstance(s, pd.Series)
    if s is not None:
        assert isinstance(s.index, pd.DatetimeIndex)
        assert len(s) > 0
