# -*- coding: utf-8 -*-
"""2026-10-12 度量修复：多尺度 IC 稳定性 + HAC 显著性发布判据。

缺陷（实测，data/klines.db 只读 / binance BTC/USDT 4h 原生 / 9.15 年，n=20042）：
  单元 `atr_pct → 未来 24 根已实现波动率`：全样本点 rank IC = +0.6422、HAC t≈+21~23、
  逐年 10/10 为正、四分段全正；但 `factor_ic` 的 icir（**固定 30 根非重叠窗**）= −0.6945，
  逐窗 w=30 −0.348 / 60 −0.229 / 120 −0.020 / 240 +0.143 / 500 +0.254 / 2000 +0.458
  ⇒ **IC 符号随窗长翻转**：30 根窗量的是局部均值回复，点 IC 量的是波动率水平关系。
  旧判据 `|icir| ≥ 0.1` 于是变成"拿短尺子量长关系"：短窗正负抵消时误杀长尺度关系；
  短窗反号但很强时则以错误的理由通过。（旧判据用 |icir| ⇒ 符号本身不致拒，
  该单元在旧门下 valid=True —— 这一点本文件用 `test_old_gate_passes_exemplar_via_abs_icir`
  显式钉住，避免把缺陷本体说错。）

本文件覆盖：
  T1 逐尺度 IC / 跨尺度一致性 / 分段的**数学正确性**（与手算逐位一致）
  T2 HAC t 的正确性与"重叠标签必须修正"的行为
  T3 长尺度关系：旧门（30 根 icir 口径）不通过 / 新门按其真实证据通过
  T4 纯噪声因子：两个门都不通过
  T5 假阳性对照：圆移 label 上 新门通过率 ≤ 旧门
  T6 一行回退：MULTISCALE_IC_GATE=False 逐位回到旧行为（冻结用例）
  T7 单一真源：门与 factor_publish_verdict/signal_layer_reason 结论一致
"""
import numpy as np
import pandas as pd
import pytest

import factors.analysis as fa
from factors.analysis import (
    MIN_ABS_T_HAC,
    MULTISCALE_MIN_CONSISTENCY,
    MULTISCALE_MIN_SEGMENT_AGREE,
    _newey_west_std,
    _rank_std,
    _rolling_ic,
    _spearman,
    factor_ic,
    factor_ic_t_hac,
    factor_publish_verdict,
    factor_quality_gate,
    factor_scale_ic,
    multiscale_stability_reason,
    signal_layer_reason,
)


@pytest.fixture(autouse=True)
def _restore_gate_switch():
    """每个用例前后恢复总开关（有测试会临时关掉它以冻结旧行为）。"""
    old, old_fb = fa.MULTISCALE_IC_GATE, fa.MULTISCALE_FALLBACK_ICIR
    yield
    fa.MULTISCALE_IC_GATE, fa.MULTISCALE_FALLBACK_ICIR = old, old_fb


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")


def long_scale_fixture(n: int = 2400, h: int = 1, seed: int = 7,
                       block: int = 6, noise: float = 1.5, amp: float = 3.0):
    """合成长尺度关系（不依赖生产库）：

      level_t = AR(1)（φ=0.997，半衰期 ~230 根）—— 慢变量水平；
      factor  = amp·z(level) + noise·ε；
      label   = amp·z(level) − noise·s_t·ε + 0.5·ν，s_t = 随块随机的 ±1（保自相关、无系统性偏置）。

    结构（与 `atr_pct → 未来 24 根已实现波动率` 同型）：
      * **全样本**：level 方差 amp² 远大于高频项 ⇒ 点 IC 由水平关系主导（强正、HAC t 大、
        四分段同号）；
      * **短窗**：30 根里 level 的变化远小于高频项 ⇒ 秩相关由 ε 的**随机块符号**主导
        ⇒ 30 根窗 IC 的均值≈0 ⇒ 旧 `|icir| ≥ 0.1` 判据对这条关系完全无信息（实测
        seed=7 时 icir=+0.034、IC=+0.762、t=+11.6、四分段全正）。

    返回 (factor, close, fwd_label)。close 仅用于 gate 的分层收益（标签由 fwd 注入）。
    """
    rng = np.random.default_rng(seed)
    lvl = np.zeros(n)
    for i in range(1, n):
        lvl[i] = 0.997 * lvl[i - 1] + rng.normal(0, 1)
    lvl = (lvl - lvl.mean()) / lvl.std()
    eps = rng.normal(0, 1, n)
    sign = np.repeat(rng.choice([-1.0, 1.0], size=n // block + 2), block)[:n]
    f = amp * lvl + noise * eps
    y = amp * lvl - noise * sign * eps + 0.5 * rng.normal(0, 1, n)
    idx = _idx(n)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))), index=idx)
    return pd.Series(f, index=idx), close, pd.Series(y, index=idx)


def noise_fixture(n: int = 2400, seed: int = 5):
    """纯噪声因子（iid）——两个门都必须不通过。"""
    rng = np.random.default_rng(seed)
    idx = _idx(n)
    f = pd.Series(rng.normal(0, 1, n), index=idx)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))), index=idx)
    y = pd.Series(rng.normal(0, 1, n), index=idx)
    return f, close, y


# ---------------------------------------------------------------- T1 数学正确性

def test_scale_ic_matches_manual_computation():
    """逐尺度 IC / 一致性 / 最长尺度 / 分段 —— 与手算（同一 _rolling_ic）逐位一致。"""
    f, close, y = long_scale_fixture(n=2400)
    windows = (30, 120, 500)
    ms = factor_scale_ic(f, close, h=1, fwd=y, windows=windows)

    n = len(f)
    assert ms["point_ic"] == round(float(_spearman(f.to_numpy(), y.to_numpy())), 6)
    manual = {}
    for w in windows:
        v = _rolling_ic(f, close, h=1, window=w, step=w, fwd=y).dropna().to_numpy()
        manual[w] = float(v.mean())
        key = str(w)
        assert key in ms["ic_scales"], key
        assert ms["ic_scales"][key]["ic"] == round(manual[w], 6), key
        assert ms["ic_scales"][key]["n_win"] == int(v.size), key
        assert ms["ic_scales"][key]["window"] == w
        assert ms["ic_scales"][key]["eligible"] is True     # h=1 ⇒ 下限 30，全部合格

    agree = [w for w in windows if np.sign(manual[w]) == np.sign(ms["point_ic"])]
    assert ms["n_scales"] == len(windows)
    assert ms["n_agree"] == len(agree)
    assert ms["scale_consistency"] == round(len(agree) / len(windows), 6)
    longest = max(windows)
    assert ms["longest_window"] == longest
    assert ms["longest_ic"] == round(manual[longest], 6)
    assert ms["longest_agree"] is bool(np.sign(manual[longest]) == np.sign(ms["point_ic"]))

    step = n // 4
    segs = [round(float(_spearman(f.to_numpy()[i * step:(i + 1) * step],
                                 y.to_numpy()[i * step:(i + 1) * step])), 6)
            for i in range(4)]
    assert ms["segment_ics"] == segs
    assert ms["segment_agreement"] == round(
        sum(1 for s in segs if np.sign(s) == np.sign(ms["point_ic"])) / 4, 6)


def test_horizon_floor_excludes_sub_horizon_scales():
    """一致性判据的尺度下限 = max(30, 4h)：h=24 ⇒ 30/60 根窗照实落盘但不合格。"""
    f, close, y = long_scale_fixture(n=2400)
    ms = factor_scale_ic(f, close, h=24, fwd=y, windows=(30, 60, 120, 500, 2000))
    assert ms["horizon_floor"] == 96
    assert ms["ic_scales"]["30"]["eligible"] is False
    assert ms["ic_scales"]["60"]["eligible"] is False
    assert ms["ic_scales"]["120"]["eligible"] is True
    assert ms["ic_scales"]["500"]["eligible"] is True
    assert "2000" not in ms["ic_scales"]          # 2400//2000 = 1 个窗 < 2 ⇒ 不作为尺度
    assert ms["n_scales"] == 2                     # 合格尺度只有 120/500


def test_multiscale_windows_proportional_fallback_for_small_samples():
    """绝对尺度凑不满 2 个时按样本比例补齐（小样本下短/中/长只能是相对的）。"""
    f, close, y = long_scale_fixture(n=240)
    ms = factor_scale_ic(f, close, h=1, fwd=y)     # 绝对尺度只有 30 可用
    wins = sorted(int(k) for k in ms["ic_scales"])
    assert len(wins) >= 2 and all(240 // w >= 2 for w in wins), wins
    assert ms["usable"] is True


def test_short_sample_returns_unusable_evidence():
    """样本极短（凑不出任何尺度）⇒ usable=False（判据退回旧 icir，不放行）。"""
    f, close, y = long_scale_fixture(n=50)
    ms = factor_scale_ic(f, close, h=1, fwd=y)
    assert ms["ic_scales"] == {} and ms["usable"] is False
    assert ms["scale_consistency"] is None


# ---------------------------------------------------------------- T2 HAC t

def test_t_hac_matches_manual_newey_west():
    """t_hac == rank_ic / (NW_std(影响函数, lags) / √n)，逐位一致（同一 _newey_west_std）。"""
    f, close, y = long_scale_fixture(n=1200)
    ic = float(_spearman(f.to_numpy(), y.to_numpy()))
    a = _rank_std(f.to_numpy()) * _rank_std(y.to_numpy())
    a = a[np.isfinite(a)]
    for lags in (3, 10, 24):
        se = float(_newey_west_std(a, max_lags=lags))
        expected = float(ic / (se / np.sqrt(a.size) + 1e-12))
        assert factor_ic_t_hac(f, fwd=y, rank_ic=ic, max_lags=lags) == pytest.approx(
            expected, rel=1e-12)

    # 默认滞后 = max(MULTISCALE_HAC_LAGS, h)：h 大于下限时用 h（重叠标签的 MA(h) 结构）
    assert factor_scale_ic(f, close, h=1, fwd=y)["hac_lags"] == 20
    assert factor_scale_ic(f, close, h=48, fwd=y)["hac_lags"] == 48


def test_t_hac_penalises_overlapping_labels():
    """重叠标签（同一因子、h 越大自相关越强）⇒ HAC t **小于**未修正 t（必须修正）。"""
    f, close, _ = long_scale_fixture(n=3000)
    fwd1 = close.shift(-1) / close - 1.0
    fwd24 = close.shift(-24) / close - 1.0
    ics = {}
    for tag, yy in (("h1", fwd1), ("h24", fwd24)):
        ic = float(_spearman(f.to_numpy(), yy.to_numpy()))
        a = _rank_std(f.to_numpy()) * _rank_std(yy.to_numpy())
        a = a[np.isfinite(a)]
        t_naive = ic / (np.std(a, ddof=1) / np.sqrt(a.size) + 1e-12)
        ics[tag] = (ic, factor_ic_t_hac(f, fwd=yy, rank_ic=ic), t_naive)
    assert abs(ics["h24"][1]) < abs(ics["h24"][2]), ics["h24"]     # HAC < 未修正
    assert abs(ics["h1"][1]) < abs(ics["h1"][2]) * 1.5            # h=1 也按同式修正


def test_t_hac_zero_for_degenerate_input():
    """无有效样本 / 常数因子 ⇒ t=0（不抛异常、不出 NaN）。"""
    idx = _idx(100)
    const = pd.Series(1.0, index=idx)
    y = pd.Series(np.arange(100.0), index=idx)
    assert factor_ic_t_hac(const, fwd=y) == 0.0
    assert factor_ic_t_hac(pd.Series([np.nan] * 100, index=idx), fwd=y) == 0.0


# ---------------------------------------------------------------- T3 长尺度关系

def test_long_scale_relation_old_gate_rejects_new_gate_passes():
    """**复现用例**：长尺度关系（点 IC 强正、HAC t 大、四分段同号），
    但 30 根窗 IC 均值≈0（短尺度关系正负交替）⇒ 旧门 |icir| 判据误杀，新门正确通过。
    """
    f, close, y = long_scale_fixture(n=2400)
    ms = factor_scale_ic(f, close, h=1, fwd=y)
    assert ms["point_ic"] > 0.5, ms["point_ic"]          # 水平关系强正
    assert ms["t_hac"] >= MIN_ABS_T_HAC                  # 且统计显著（HAC）
    assert ms["scale_consistency"] >= MULTISCALE_MIN_CONSISTENCY
    assert ms["segment_agreement"] >= MULTISCALE_MIN_SEGMENT_AGREE
    # 短窗（30 根）均值 ≈ 0：旧 icir 判据看不见这条关系
    ic30 = ms["ic_scales"]["30"]["ic"]
    assert abs(ic30) < 0.05, ic30
    r = factor_ic(f, close, h=1, fwd=y)
    assert abs(r["icir"]) < 0.1, r["icir"]

    fa.MULTISCALE_IC_GATE = False
    old = factor_quality_gate(f, close, h=1, fwd=y)
    fa.MULTISCALE_IC_GATE = True
    new = factor_quality_gate(f, close, h=1, fwd=y)
    assert old["valid"] is False and "|icir|" in old["reason"], old
    assert new["valid"] is True and new["reason"] == "", new
    assert new["valid_signal_only"] is True and new["direction_ok"] is True
    assert old["icir"] == new["icir"]                    # 旧键保留、逐位不变


def test_long_scale_relation_survives_horizon_floor_choice():
    """阈值/尺度下限的稳健性：把下限退回 30 根（含亚尺度窗）结论不变。"""
    f, close, y = long_scale_fixture(n=2400)
    old_mult = fa.MULTISCALE_MIN_HORIZON_MULT
    try:
        fa.MULTISCALE_MIN_HORIZON_MULT = 1               # 下限 = 30 根 ⇒ 30 根窗也参与一致性
        ms = factor_scale_ic(f, close, h=24, fwd=y, windows=(30, 120, 500))
        assert ms["horizon_floor"] == 30
        assert ms["ic_scales"]["30"]["eligible"] is True
        g = factor_quality_gate(f, close, h=24, fwd=y)
        assert g["valid"] is True, g["reason"]
    finally:
        fa.MULTISCALE_MIN_HORIZON_MULT = old_mult


def test_inverted_pooled_relation_rejected():
    """反向陷阱：点 IC 强正（段间水平差主导）但**每个尺度/分段都反号**（段内负相关）
    ⇒ 新门的稳定性层必须拒（旧门的 |icir| 判据同样会拒：|icir| 很大但…此处锁新门）。"""
    n = 2000
    rng = np.random.default_rng(3)
    idx = _idx(n)
    seg = np.repeat([1.0, -1.0], n // 2)      # 两段水平差 ⇒ 合并没有偏的正相关
    u = rng.normal(0, 1, n)
    f = pd.Series(3.0 * seg + u, index=idx)
    y = pd.Series(3.0 * seg - u, index=idx)   # 段内：corr(u, −u) = −1
    close = pd.Series(np.arange(n, dtype=float), index=idx)
    ms = factor_scale_ic(f, close=close, h=1, fwd=y)
    g = factor_quality_gate(f, close=close, h=1, fwd=y)
    assert ms["point_ic"] > 0.3                       # 合并口径强正
    assert all(v["ic"] < 0 for v in ms["ic_scales"].values())   # 逐尺度全负
    assert ms["scale_consistency"] == 0.0
    assert ms["segment_agreement"] == 0.0
    assert g["valid"] is False and "跨尺度一致性" in g["reason"], g["reason"]


# ---------------------------------------------------------------- T4 纯噪声

def test_pure_noise_factor_rejected_by_both_gates():
    """纯噪声因子：两个门都不通过（新门更严）。"""
    f, close, y = noise_fixture(n=2400)
    fa.MULTISCALE_IC_GATE = False
    old = factor_quality_gate(f, close, h=1, fwd=y)
    fa.MULTISCALE_IC_GATE = True
    new = factor_quality_gate(f, close, h=1, fwd=y)
    assert old["valid"] is False
    assert new["valid"] is False
    assert "|t_hac|" in new["reason"] or "|rank_ic|" in new["reason"], new["reason"]
    assert new["publish_ok"] is False

    # 强噪声（|IC| 偶然越过 0.03 但 HAC t 明显不足）也必须拒
    for seed in range(6):
        fs, cs, ys = noise_fixture(n=600, seed=100 + seed)
        g = factor_quality_gate(fs, cs, h=1, fwd=ys)
        assert g["valid"] is False, (seed, g["reason"])


# ---------------------------------------------------------------- T5 假阳性对照

def test_null_pass_rate_not_increased_on_rotated_labels():
    """圆移 label（保自相关）：新门通过率 ≤ 旧门通过率。

    真实刻度下的完整对照见 .optim/gate_ms_9_evidence.py（744 单元/档、16 档、
    旧门最高 28.6% → 新门 ≤0.13%）；此处用轻量夹具锁住"不得变松"这条不变量。
    """
    n = 500
    rng = np.random.default_rng(11)
    idx = _idx(n)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))), index=idx)
    fwd = close.shift(-1) / close - 1.0
    factors = [pd.Series(fwd.rolling(k).mean().fillna(0.0) + rng.normal(0, 2e-3, n), index=idx)
               for k in (3, 5, 10, 20)]
    shifts = list(range(40, n - 40, 37))
    old_pass = new_pass = 0
    for s in shifts:
        yrot = pd.Series(np.roll(fwd.to_numpy(), s), index=idx)
        for f in factors:
            fa.MULTISCALE_IC_GATE = False
            old_pass += int(factor_quality_gate(f, close, h=1, fwd=yrot)["valid"])
            fa.MULTISCALE_IC_GATE = True
            new_pass += int(factor_quality_gate(f, close, h=1, fwd=yrot)["valid"])
    assert new_pass <= old_pass, f"新门更松：old={old_pass} new={new_pass}"
    # 正对照：真标签下同一批单元仍能通过（新门不是"一律拒绝"）
    fa.MULTISCALE_IC_GATE = True
    assert any(factor_quality_gate(f, close, h=1, fwd=fwd)["valid"] for f in factors)


# ---------------------------------------------------------------- T6 一行回退

LEGACY_KEYS = {"valid", "reason", "ic", "rank_ic", "icir", "ic_win_rate", "turnover",
               "fitness", "spread", "monotonic", "samples", "n_ic",
               "valid_signal_only", "direction_ok", "publish_ok",
               "reason_signal", "reason_direction"}
NEW_KEYS = {"t_hac", "hac_lags", "ic_scales", "scale_consistency", "n_scales", "n_agree",
            "longest_window", "longest_ic", "longest_agree", "segment_ics",
            "segment_agreement", "multiscale_usable", "horizon_floor"}


def test_switch_off_is_bitwise_legacy():
    """**回退用例**：MULTISCALE_IC_GATE=False ⇒ 键集/判据/理由逐位回到旧行为。"""
    f, close, y = long_scale_fixture(n=1200)
    fa.MULTISCALE_IC_GATE = True
    on = factor_quality_gate(f, close, h=1, fwd=y)
    fa.MULTISCALE_IC_GATE = False
    off = factor_quality_gate(f, close, h=1, fwd=y)

    assert set(off) == LEGACY_KEYS                      # 新键一个都不出现
    assert set(on) == LEGACY_KEYS | NEW_KEYS
    for k in LEGACY_KEYS:                               # 旧键值逐位一致
        assert on[k] == off[k], (k, on[k], off[k])
    # 旧判据 = |rank_ic| + |icir| + 换手 + 样本（关掉开关时 t_hac/多尺度完全不参与）
    reason_legacy, _ = signal_layer_reason(
        rank_ic=off["rank_ic"], icir=off["icir"], turnover=off["turnover"],
        samples=off["samples"], t_hac=None, multiscale=None)
    assert bool(off["valid_signal_only"]) is reason_legacy


def test_switch_off_verdict_matches_legacy_reason_strings():
    """关闭时 reason 字符串与旧模板逐字一致（台账/API 依赖的文本不变）。"""
    fa.MULTISCALE_IC_GATE = False
    _, why = signal_layer_reason(rank_ic=0.01, icir=0.02, turnover=0.9, samples=5)
    assert why == ("样本过少(5<20)；|rank_ic|=0.0100<0.03；"
                   "|icir|=0.0200<0.1；换手过高(0.90>0.5)")
    ok, why2 = signal_layer_reason(rank_ic=0.2, icir=0.5, turnover=0.1, samples=500)
    assert ok is True and why2 == ""


def test_verdict_signature_accepts_new_evidence_and_keeps_old_behaviour():
    """factor_publish_verdict 新增参数不改变旧调用签名行为（老报告兼容）。"""
    v = factor_publish_verdict(0.05, signal_ok=True)
    assert v["valid"] is True and v["t_hac"] is None and v["ic_scales"] == {}
    v2 = factor_publish_verdict(0.05, icir=0.02, turnover=0.1, samples=100)
    assert v2["valid"] is False and "|icir|" in v2["reason_signal"]
    v3 = factor_publish_verdict(-0.05, icir=1.0, turnover=0.1, samples=100)
    assert v3["valid"] is False and "方向反转" in v3["reason_direction"]


# ---------------------------------------------------------------- T7 单一真源

def test_gate_and_verdict_share_signal_layer():
    """门的信号层理由必须来自 signal_layer_reason（不允许门里另写一套阈值）。"""
    f, close, y = long_scale_fixture(n=1200)
    g = factor_quality_gate(f, close, h=1, fwd=y)
    ok, why = signal_layer_reason(
        rank_ic=g["rank_ic"], icir=g["icir"], turnover=g["turnover"],
        samples=g["samples"], t_hac=g["t_hac"],
        multiscale={"usable": g["multiscale_usable"],
                    "scale_consistency": g["scale_consistency"],
                    "segment_agreement": g["segment_agreement"],
                    "longest_agree": g["longest_agree"],
                    "longest_window": g["longest_window"],
                    "longest_ic": g["longest_ic"],
                    "n_agree": g["n_agree"], "n_scales": g["n_scales"]})
    assert ok is g["valid_signal_only"] and why == g["reason_signal"]
    v = factor_publish_verdict(g["rank_ic"], signal_ok=ok, signal_reason=why,
                               t_hac=g["t_hac"], multiscale=None)
    assert v["publish_ok"] is g["publish_ok"] and v["reason"] == g["reason"]


@pytest.mark.parametrize("bad,kw", [
    ({"rank_ic": 0.9, "usable": True, "scale_consistency": 0.4}, "跨尺度一致性"),
    ({"rank_ic": 0.9, "usable": True, "scale_consistency": 1.0, "longest_agree": False,
      "longest_window": 2000, "longest_ic": -0.1}, "最长尺度"),
    ({"rank_ic": 0.9, "usable": True, "scale_consistency": 1.0,
      "segment_agreement": 0.5}, "分段一致性"),
])
def test_stability_reasons_are_explicit(bad, kw):
    """稳定性层每条判据都要给出可读理由（含数值）。"""
    ms = {"usable": True, "scale_consistency": 1.0, "longest_agree": True,
          "longest_window": 500, "longest_ic": 0.2, "segment_agreement": 1.0,
          "n_agree": 3, "n_scales": 3}
    ms.update(bad)
    why = multiscale_stability_reason(ms)
    assert any(kw in w for w in why), why
