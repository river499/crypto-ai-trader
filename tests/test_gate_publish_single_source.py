"""b 修复（2026-10-11）：因子发布判据必须**单一真源**，门与引擎不得各有一套口径。

修复前：
  - `factors.analysis.factor_quality_gate` 用 **|rank_ic|** 判 `valid`
  - `drl.evolve_rules._oos_gate_passed` 另有一份 `rank_ic > 0`
  ⇒ 同一份产物"一个门说过、另一个门说不过"（4h 长窗复检实测：long300 组 9 seed 中
    6 个 `valid=True` 而 rank_IC 全为负）。

核心断言（本文件的主测试）：**给定同一份输入，门的发布判据与引擎的判据结论必须一致**
（正 IC 都过、负 IC 都不过，自定义阈值也一起翻转）。
"""
import numpy as np
import pandas as pd
import pytest

import factors.analysis as fa
from drl.evolve_rules import _oos_gate_passed
from factors.analysis import (
    DEFAULT_GATES,
    factor_fitness,
    factor_publish_verdict,
    factor_quality_gate,
)


def _fixture(neg: bool = False, n: int = 400, roll: int = 5,
             vol: float = 0.0002, seed: int = 11):
    """确定性夹具：信号与下一根收益强相关 ⇒ 信号层四条判据全部有富余。

    实测（正 IC）：rank_ic≈0.41、|icir|≈3.2、turnover≈0.21、n_ic=13。
    neg=True 逐位取负 ⇒ rank_ic 变号，信号强度与换手完全不变。
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))), index=idx)
    fwd = close.shift(-1) / close - 1.0
    s = (fwd.rolling(roll).mean() + rng.normal(0, vol, n)).fillna(0.0)
    return (-s if neg else s), close


def _report(gate: dict, enabled: bool = True) -> dict:
    """把门结果包成引擎消费的报告（与 factor_miner 产出的 report 同构）。"""
    rep = dict(gate)
    rep["enabled"] = enabled
    return rep


# ---------------- 核心：两个门结论必须一致 ----------------

@pytest.mark.parametrize("neg", [False, True])
@pytest.mark.parametrize("gates", [None, {"min_abs_ic": 0.03}, {"min_abs_ic": 0.99},
                                   {"max_turnover": 0.01}, {"min_abs_icir": 99.0}])
def test_gate_and_engine_verdicts_agree(neg, gates):
    """同一输入 ⇒ `factor_quality_gate` 的发布判据 与 `_oos_gate_passed` 必须同结论。

    这是本轮的核心断言：任何一侧单独改阈值/符号都会让本测试红。

    2026-10（策略可信度硬门）后引擎门是**分层**的：
        共享 IC 判定 ∧ 方向证据存在 ∧ 样本外净收益 > 0
    本测试固定"净收益为正"这一层，以继续锁定 IC 层不得分叉。
    """
    s, close = _fixture(neg=neg)
    gate = factor_quality_gate(s, close, h=1, gates=gates)
    engine_ok, _reason = _oos_gate_passed(_report(gate), 0.05)
    assert gate["publish_ok"] is engine_ok
    assert gate["valid"] is engine_ok


def test_engine_gate_adds_net_return_layer_on_top_of_shared_verdict():
    """新增层不改变 IC 结论：共享门过 + 净收益 ≤0 ⇒ 引擎仍拒（只多不少）。"""
    s, close = _fixture()
    gate = factor_quality_gate(s, close, h=1)
    assert gate["publish_ok"] is True                     # IC 层过
    ok, reason = _oos_gate_passed(_report(gate), -0.231207)
    assert ok is False and "非正" in reason               # 净收益层拒


def test_positive_ic_passes_both_gates():
    s, close = _fixture()
    gate = factor_quality_gate(s, close, h=1)
    assert gate["rank_ic"] > 0.03
    assert gate["valid"] is True and gate["publish_ok"] is True
    assert gate["direction_ok"] is True and gate["valid_signal_only"] is True
    assert gate["reason"] == ""
    assert _oos_gate_passed(_report(gate), 0.05) == (True, "")


def test_negative_ic_fails_both_gates_and_keeps_signal_info():
    """负 IC：两个门都必须拒（修复前门会放行），且"信号存在但方向反了"要留下。"""
    s, close = _fixture(neg=True)
    gate = factor_quality_gate(s, close, h=1)
    assert gate["rank_ic"] < -0.03
    assert gate["valid"] is False and gate["publish_ok"] is False
    assert gate["direction_ok"] is False
    assert gate["valid_signal_only"] is True          # ← 信息不丢：信号其实很强
    assert abs(gate["fitness"]) > 0.5                 # fitness 仍按 |rank_ic| 给分
    assert "方向反转" in gate["reason"]
    ok, reason = _oos_gate_passed(_report(gate))
    assert ok is False and "方向反转" in reason


def test_zero_and_invalid_rank_ic_rejected():
    """rank_ic=0 与非法值一律不可发布（边界）。"""
    for bad in (0.0, -0.0, float("nan"), "abc", None if False else ""):
        v = factor_publish_verdict(bad, signal_ok=True)
        assert v["valid"] is False and v["direction_ok"] is False


# ---------------- 语义分层：fitness 仍是 |rank_ic|（BRAIN 式，不改） ----------------

def test_fitness_score_is_sign_blind():
    """信号强度评分用 |rank_ic|：正负同分（BRAIN 口径不变）。"""
    s, close = _fixture()
    g_pos = factor_quality_gate(s, close, h=1)
    g_neg = factor_quality_gate(-s, close, h=1)
    assert g_pos["fitness"] == g_neg["fitness"]
    assert g_pos["fitness"] == pytest.approx(factor_fitness(g_pos["rank_ic"],
                                                            g_pos["turnover"]), abs=1e-4)
    assert g_pos["turnover"] == g_neg["turnover"]


def test_legacy_keys_all_present():
    """向后兼容：新增键不删旧键（调用方 web/api、factors.mining 仍在读旧键）。"""
    s, close = _fixture()
    gate = factor_quality_gate(s, close, h=1)
    for k in ("valid", "reason", "ic", "rank_ic", "icir", "ic_win_rate", "turnover",
              "fitness", "spread", "monotonic", "samples", "n_ic"):
        assert k in gate, k
    for k in ("valid_signal_only", "direction_ok", "publish_ok",
              "reason_signal", "reason_direction"):
        assert k in gate, k


def test_custom_gates_drive_both_sides_together():
    """单一真源：只改阈值（不改符号规则）时，两个门的结论一起翻，且引擎用的是门的理由。"""
    s, close = _fixture()
    strict = {"min_abs_ic": 0.99}
    gate = factor_quality_gate(s, close, h=1, gates=strict)
    assert gate["valid_signal_only"] is False and gate["valid"] is False
    ok, reason = _oos_gate_passed(_report(gate))
    assert ok is False
    assert reason == gate["reason_signal"] and "|rank_ic|" in reason


# ---------------- 引擎侧：老报告兼容 + 真的调用共享函数 ----------------

@pytest.mark.parametrize("report,oos_ret,expected", [
    # 2026-10（策略可信度硬门）后的引擎门 = 共享 IC 判定 ∧ 方向证据存在 ∧ 净收益>0。
    # 老报告（无 rank_ic）此前靠 `valid:true` 直接放行 —— 本轮收紧为不可证不部署。
    ({"enabled": True, "valid": True}, 0.05, False),                        # 无方向证据
    ({"enabled": True, "valid": True, "rank_ic": 0.05}, None, False),       # IC 过、无净收益
    ({"enabled": True, "valid": True, "rank_ic": 0.05}, 0.05, True),        # 唯一放行形态
    ({"enabled": True, "valid": True, "rank_ic": -0.0416}, 0.05, False),    # 负 IC 仍被拒
    ({"enabled": True, "valid": True, "rank_ic": 0.05}, -0.231207, False),  # 净收益非正被拒
    ({"enabled": True, "valid": False, "reason": "ICIR 不足"}, 0.05, False),
    ({"enabled": False, "valid": True, "rank_ic": 0.05}, 0.05, False),
    (None, 0.05, False),
])
def test_engine_gate_layered_contract(report, oos_ret, expected):
    """引擎门=共享判定∧方向证据∧净收益>0（与 test_evolve_oos_gate.py 同口径更新）。"""
    assert _oos_gate_passed(report, oos_ret)[0] is expected


def test_engine_rejection_reason_is_gates_signal_reason():
    report = {"enabled": True, "valid": False, "reason": "ICIR 不足"}
    ok, reason = _oos_gate_passed(report)
    assert ok is False and reason == "ICIR 不足"


def test_engine_consumes_shared_verdict(monkeypatch):
    """结构性保证：引擎的发布判据必须来自 factor_publish_verdict（而不是自带一份）。"""
    calls = []
    orig = fa.factor_publish_verdict

    def spy(*a, **k):
        calls.append((a, k))
        return orig(*a, **k)

    monkeypatch.setattr(fa, "factor_publish_verdict", spy)
    assert _oos_gate_passed({"enabled": True, "valid": True, "rank_ic": 0.05},
                            0.05) == (True, "")
    assert calls, "引擎没有调用共享发布判据（口径又会分叉）"


def test_default_gates_unchanged():
    """本轮不动阈值（只统一符号口径）。"""
    assert DEFAULT_GATES == {"min_abs_ic": 0.03, "min_abs_icir": 0.1,
                             "max_turnover": 0.5, "min_samples": 20}
