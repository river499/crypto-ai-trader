"""回归：evolve 部署链的策略可信度硬门（2026-10 第 2 项）。

背景（取证，evolve_rounds #4874 / ai_strategies.evolve_combo_ETH_USDT）：
- 部署轮 `oos_ret=-0.231207`（样本外净收益 -23%），却通过部署门并注册成 active 策略，
  被实盘用了 6 周 —— 因为 `_oos_gate_passed` 此前只看 IC（相关性），净收益只被
  `_log_round` 落库、从不参与判定。
- spec 的 `evolve_meta.oos_report` 只有 IC 指标、无 oos_ret，注册层无法判断
  "这策略证明过能盈利吗" ⇒ `_draft_reason_from_flags` 无从下手。
- 手写 `valid:true`、缺 rank_ic 的老报告可绕过 IC 门（rank_ic=None ⇒ direction_ok=None
  ⇒ `valid = signal_ok and (direction_ok is not False) = True`）。
- `base_timeframe=15m` 而 live 配置 5m：训练周期与实盘周期漂移，等于跑未经验证的变体。

修复：净收益硬门 + rank_ic 存在性 + 部署周期一致性 + spec 携带 oos_ret 并据此判 draft。
"""
import asyncio

import pytest

from drl import evolve_rules as ER
from drl.evolve_engine import EvolveEngine
from strategies import _draft_reason_from_flags, remove_dynamic

# 与生产部署轮 #4874 逐位一致的报告（IC 层面合法）
_OK_IC_REPORT = {"enabled": True, "valid": True, "reason": "",
                 "rank_ic": 0.034699, "icir": 1.290065, "turnover": 0.0729,
                 "fitness": 0.0981, "samples": 1250}


async def _noop_upsert(name, spec):  # noqa: ANN001,ANN201
    return None


class _FakeDB:
    def __init__(self, kv=None, jkv=None):
        self._kv = kv or {}
        self._jkv = jkv or {}

    async def kv_get(self, key, default=None):
        return self._kv.get(key, default)

    async def kv_json_get(self, key, default=None):
        return self._jkv.get(key, default)


def _engine(live_tf="5m", train_tf="15m", symbol="ETH/USDT", mode="live"):
    eng = object.__new__(EvolveEngine)
    eng.db = _FakeDB(kv={"trading_mode": mode},
                     jkv={"live_trading_config": {"symbol": symbol,
                                                  "timeframe": live_tf}})
    eng._effective_timeframe = lambda: train_tf
    eng._combo_strategy_name = lambda s: "evolve_combo_ETH_USDT"
    eng._upsert_ai_strategy = _noop_upsert
    return eng


# ---------- ① 样本外净收益硬门 ----------

def test_oos_gate_rejects_negative_net_return():
    """部署轮 #4874 场景：IC 合格但 oos_ret=-0.23 ⇒ 必须拒绝部署。"""
    ok, reason = ER._oos_gate_passed(_OK_IC_REPORT, -0.231207)
    assert ok is False
    assert "非正" in reason and "-0.2312" in reason, reason


def test_oos_gate_rejects_missing_net_return():
    """哨兵/NaN/缺键 = 未测得 ⇒ fail-closed（不可证不部署）。"""
    ok, reason = ER._oos_gate_passed(_OK_IC_REPORT, None)
    assert ok is False and "未测得" in reason, reason
    ok, reason = ER._oos_gate_passed(_OK_IC_REPORT, -9.0)      # FACTOR_OOSRET_NA
    assert ok is False and "未测得" in reason, reason
    ok, reason = ER._oos_gate_passed({**_OK_IC_REPORT, "oos_ret": float("nan")})
    assert ok is False and "未测得" in reason, reason


def test_oos_gate_rejects_spoofed_report_without_rank_ic():
    """手写 valid:true、缺 rank_ic 的报告不得绕过 IC 门。"""
    ok, reason = ER._oos_gate_passed({"enabled": True, "valid": True}, 0.05)
    assert ok is False and "秩IC" in reason, reason


def test_oos_gate_passes_positive_net_return():
    """IC 合格 + 净收益为正 ⇒ 放行。"""
    ok, reason = ER._oos_gate_passed(_OK_IC_REPORT, 0.05)
    assert ok is True, reason


# ---------- ② 注册层 draft 判定 ----------

def test_draft_rule_evolve_requires_net_return():
    """注册层：evolve 产物没有正净收益证据 ⇒ 一律草稿（可人工启用）。"""
    base = {"created_by": "evolve_engine", "evolve_meta": {}}
    assert _draft_reason_from_flags(dict(base)), "无 oos_ret ⇒ 必须草稿"
    assert _draft_reason_from_flags(
        {**base, "evolve_meta": {"oos_ret": -0.231207}}), "负净收益 ⇒ 必须草稿"
    assert not _draft_reason_from_flags(
        {**base, "evolve_meta": {"oos_ret": 0.05}}), "正净收益 ⇒ 非草稿"
    assert not _draft_reason_from_flags({}), "非 evolve 产物不受影响"


# ---------- ③ 部署周期一致性 ----------

def test_live_timeframe_helper():
    """只读实盘已武装标的的周期；未武装/非 live/异标返回 None。"""
    eng = _engine(live_tf="5m")
    assert asyncio.run(eng._live_timeframe_for("ETH/USDT")) == "5m"
    assert asyncio.run(eng._live_timeframe_for("BTC/USDT")) is None
    assert asyncio.run(_engine(mode="paper")._live_timeframe_for("ETH/USDT")) is None


def test_deploy_refuses_timeframe_mismatch():
    """训练 15m / 实盘武装 5m ⇒ 部署必须拒绝（这正是 6 周事故的配置）。"""
    eng = _engine(live_tf="5m", train_tf="15m")

    async def _go():
        with pytest.raises(RuntimeError, match="周期不一致"):
            await eng._deploy_factor_strategy(
                "ETH/USDT", {"f1": 1.0}, dict(_OK_IC_REPORT), {"oos_ret": 0.05})

    asyncio.run(_go())


def test_deploy_ok_when_timeframes_agree():
    """周期一致 ⇒ 正常注册；spec 携带 oos_ret，且正净收益 ⇒ 非草稿。"""
    name = "evolve_combo_ETH_USDT"
    eng = _engine(live_tf="15m", train_tf="15m")

    async def _go():
        return await eng._deploy_factor_strategy(
            "ETH/USDT", {"f1": 1.0}, dict(_OK_IC_REPORT), {"oos_ret": 0.05})

    try:
        dep = asyncio.run(_go())
        spec = dep["spec"]
        assert spec["evolve_meta"]["oos_ret"] == 0.05, "部署必须把净收益带进 spec"
        assert spec["base_timeframe"] == "15m"
        assert _draft_reason_from_flags(spec) == "", "正净收益 + 周期一致 ⇒ 非草稿"
    finally:
        remove_dynamic(name)


# ---------- ④ PBO/DSR 过拟合门（部署后降级） ----------

def test_overfit_gate_failed_thresholds():
    """有证据才判：PBO>0.5 或 DSR<0.5 ⇒ 过拟合；证据缺失不判（不误伤）。"""
    from drl.evolve_rules import overfit_gate_failed

    ok, why = overfit_gate_failed(0.6, None)
    assert ok and "PBO" in why and "60%" in why, why
    ok, why = overfit_gate_failed(None, 0.3)
    assert ok and "DSR" in why, why
    ok, why = overfit_gate_failed(0.2, 0.99)
    assert not ok, why
    ok, _ = overfit_gate_failed(None, None)
    assert not ok, "无证据 ⇒ 不判"
    ok, _ = overfit_gate_failed(float("nan"), 0.99)
    assert not ok, "NaN ⇒ 不判"
    ok, _ = overfit_gate_failed("bad", None)
    assert not ok, "非法值 ⇒ 不判"


class _FakeOverfitReport:
    def __init__(self, pbo=0.7, dsr=0.2):
        self.pbo = pbo
        self.dsr = dsr
        self.verdict = "疑似过拟合"
        self.score = 40.0


def test_overfit_downgrade_to_draft(monkeypatch):
    """后台检测判过拟合 ⇒ 已部署策略自动降级为草稿 + 证据落进 spec。"""
    from backtest import overfit as _of
    from backtest.data_loader import generate_demo
    from strategies import get_dynamic, is_draft, register_dynamic

    name = "evolve_combo_ETH_USDT"
    spec = {"name": name, "created_by": "evolve_engine", "executor": "factor_signal",
            "params": {"size_pct": 0.5}, "version": "v1",
            "base_timeframe": "15m", "evolve_meta": {"oos_ret": 0.05}}
    register_dynamic(name, spec)

    eng = object.__new__(EvolveEngine)
    eng._factor_miner_status = {}
    eng._effective_timeframe = lambda: "15m"
    eng.db = _FakeDB()
    eng._upsert_ai_strategy = _noop_upsert
    monkeypatch.setattr(_of, "detect_overfit",
                        lambda *a, **k: _FakeOverfitReport(pbo=0.7, dsr=0.2))

    df = generate_demo(timeframe="1h", n=400, seed=1)
    try:
        asyncio.run(eng._assess_combo_overfit(name, "ETH/USDT", df, "v1", spec))
        cur = get_dynamic(name)
        assert cur["evolve_meta"]["backtest"]["pbo"] == 0.7, "证据必须落进 spec"
        assert is_draft(name), "PBO 高危 ⇒ 必须降级为草稿"
        assert "过拟合" in (cur.get("draft_reason") or ""), cur.get("draft_reason")
        assert eng._factor_miner_status["combo_overfit_error"] in ("", None)
    finally:
        remove_dynamic(name)


def test_overfit_pass_keeps_active(monkeypatch):
    """PBO 低 + DSR 显著 ⇒ 保持 active，且证据仍落进 spec（可审计）。"""
    from backtest import overfit as _of
    from backtest.data_loader import generate_demo
    from strategies import get_dynamic, is_draft, register_dynamic

    name = "evolve_combo_ETH_USDT"
    spec = {"name": name, "created_by": "evolve_engine", "executor": "factor_signal",
            "params": {"size_pct": 0.5}, "version": "v1",
            "base_timeframe": "15m", "evolve_meta": {"oos_ret": 0.05}}
    register_dynamic(name, spec)

    eng = object.__new__(EvolveEngine)
    eng._factor_miner_status = {}
    eng._effective_timeframe = lambda: "15m"
    eng.db = _FakeDB()
    eng._upsert_ai_strategy = _noop_upsert
    monkeypatch.setattr(_of, "detect_overfit",
                        lambda *a, **k: _FakeOverfitReport(pbo=0.2, dsr=0.99))

    df = generate_demo(timeframe="1h", n=400, seed=1)
    try:
        asyncio.run(eng._assess_combo_overfit(name, "ETH/USDT", df, "v1", spec))
        cur = get_dynamic(name)
        assert cur["evolve_meta"]["backtest"]["pbo"] == 0.2
        assert not is_draft(name), "PBO 低 + DSR 显著 ⇒ 不得降级"
    finally:
        remove_dynamic(name)
