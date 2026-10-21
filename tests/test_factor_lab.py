"""AI因子实验室体系测试（factors/lab.py，**加密口径**）。

覆盖：周期换算（7×24×365、timeframe→bar）、模板库与模板族、加密净额铁律
（调仓换手 × 成本 × 每年调仓次数 + **资金费率**、365 天年化、方向选择）、
L0 预检（**归一化等价去重**）、L1/L2 分级（模板首见全验 / 族已验证才 L1）、
L3 证伪门（调仓换手 / 暴露中性化 / 短窗塌陷 / **样本外塌陷**）、走查方向一致性、
**自动中性化变体**、冗余正交化（含内置参照池）、组合模拟、登记表行键与多重检验。
"""
import numpy as np
import pandas as pd
import pytest

from factors import lab as L
from factors.mining import mine_prompt_system, validate_expression


def _df(n: int = 600, seed: int = 7) -> pd.DataFrame:
    """合成行情：慢变漂移 + 噪声（含可预测成分，便于出现非平凡判定）。"""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0, 1.0, n // 20 + 1), 20)[:n]
    ret = drift * 0.004 + rng.normal(0, 0.004, n)
    close = 100.0 * np.exp(np.cumsum(ret))
    high = close * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.002, n)))
    open_ = close * (1 + rng.normal(0, 0.001, n))
    volume = np.abs(rng.normal(1000, 200, n))
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": volume}, index=idx)


def _df_is_only_signal(n: int = 800, seed: int = 13) -> pd.DataFrame:
    """决策段趋势可预测、样本外段 24 期反转 → 验"样本外塌陷"证伪门（k=0.3 实测翻转）。"""
    rng = np.random.default_rng(seed)
    n_is = int(n * 0.8)
    close = np.zeros(n)
    close[0] = 100.0
    drift = np.repeat(rng.normal(0, 1.0, n // 24 + 1), 24)[:n]
    for i in range(1, n):
        noise = rng.normal(0, 0.0025)
        if i < n_is:
            ret = drift[i] * 0.004 + noise
        else:
            mom = close[i - 1] / close[i - 25] - 1.0     # 上一期 24-bar 动量
            ret = -0.3 * mom + noise                      # 反转（动量在此失效并反向）
        close[i] = close[i - 1] * (1.0 + ret)
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    return pd.DataFrame({"open": close, "high": close * 1.001, "low": close * 0.999,
                         "close": close, "volume": np.abs(rng.normal(1000, 200, n))},
                        index=idx)


# ---------- 0. 加密周期换算（7×24×365，非 A 股 252 交易日） ----------

def test_crypto_calendar_is_365_not_252():
    """回归锁：年化基准必须是加密 365 天，而不是 A 股 252 交易日。"""
    assert L.DAYS_PER_YEAR == 365
    assert L.bars_per_year("1h") == pytest.approx(365 * 24)
    assert L.bars_per_year("1d") == pytest.approx(365)
    assert L.bars_per_year("15m") == pytest.approx(365 * 96)


@pytest.mark.parametrize("tf,bars", [("1m", 1440), ("5m", 288), ("15m", 96),
                                     ("1h", 24), ("4h", 6), ("1d", 1)])
def test_bars_per_day(tf, bars):
    assert L.bars_per_day(tf) == pytest.approx(bars)


def test_rebalance_and_window_bars():
    assert L.rebalance_bars("1h", 1.0) == 24
    assert L.rebalance_bars("15m", 1.0) == 96
    assert L.rebalance_bars("1d", 1.0) == 1
    assert L.rebalance_bars("15m", 4 / 24) == 16
    assert L.window_bars("1h", 7) == 168
    assert L.window_bars("15m", 1) == 96
    assert L.window_bars("1d", 1) == 2


def test_lab_config_reports_crypto_numbers():
    cfg = L.lab_config("1h", 1.0, cost_round_trip=0.002)
    assert cfg["days_per_year"] == 365
    assert cfg["bars_per_day"] == pytest.approx(24)
    assert cfg["hold_bars"] == 24
    assert cfg["rebalances_per_year"] == pytest.approx(365)
    assert cfg["cost_round_trip"] == pytest.approx(0.002)
    assert cfg["funding_daily"] == pytest.approx(L.CRYPTO_LAB["funding_daily"])
    assert cfg["oos_ratio"] == pytest.approx(L.CRYPTO_LAB["oos_ratio"])
    assert cfg["wf_folds"] == L.CRYPTO_LAB["wf_folds"]
    cfg2 = L.lab_config("15m", 4 / 24)
    assert cfg2["hold_bars"] == 16
    assert cfg2["rebalances_per_year"] == pytest.approx(2190)


# ---------- 1. 模板库与模板族 ----------

def test_templates_valid_and_timeframe_scaled():
    t1h = L.build_templates("1h")
    t15 = L.build_templates("15m")
    assert len(t1h) >= 6
    for t in t1h:
        assert validate_expression(t["expr"]), t["id"]
        assert t["name"] and t["origin"] and t["logic"]
    short_1h = next(t for t in t1h if t["id"] == "t_rev_short")["expr"]
    short_15 = next(t for t in t15 if t["id"] == "t_rev_short")["expr"]
    assert ",24)" in short_1h and ",96)" in short_15


def test_expression_normalization_and_family():
    """归一化：别名/空白/数字写法等价；族骨架：窗口不同的同族构造。"""
    canon = L.normalize_expression("ma(close, 24) - rank(volume)")
    assert canon == "(ma(close,24)-rank(volume))"          # 渲染为规范形（含括号）
    assert L.normalize_expression("ma(c,24.0)") == L.normalize_expression("ma(close, 24)")
    assert L.expression_skeleton("ma(close,48)") == L.expression_skeleton("ma(close,24)")
    # 同族（窗口不同）→ 命中同一模板；异族 → None
    t = next(x for x in L.build_templates("1h") if x["id"] == "t_mom_smooth")
    variant = t["expr"].replace(",72)", ",48)").replace(",24)", ",12)")
    fam = L.template_family(variant, "1h")
    assert fam and fam["id"] == "t_mom_smooth"
    assert L.template_family("close/delay(close,5)-1", "1h") is None
    # 原文命中（精确）与族命中的区别
    assert L.match_template(t["expr"], "1h") is not None
    assert L.match_template(variant, "1h") is None


# ---------- 2. 加密净额铁律（含资金费率） ----------

def test_turnover_uses_position_change_not_only_sign():
    df = _df(600)
    mono = pd.Series(np.linspace(-1, 1, len(df)), index=df.index)
    assert L.turnover_at(mono, 24) < 0.1
    osc = pd.Series(np.sin(np.arange(len(df)) / 2.0), index=df.index)
    assert L.turnover_at(osc, 24) > L.turnover_at(mono, 24)


def test_net_metrics_crypto_annualization_and_funding():
    df = _df(600)
    s = df["close"].pct_change().rolling(24).mean()
    m = L.net_metrics(s, df["close"], timeframe="1h", hold_days=1.0,
                      cost_round_trip=0.002, funding_daily=0.0003)
    assert m["hold_bars"] == 24 and m["horizon_bars"] == 24
    assert m["rebalances_per_year"] == pytest.approx(365, rel=1e-3)
    assert m["bars_per_year"] == pytest.approx(8760, rel=1e-3)
    # 交易成本 = 调仓换手 × 单次成本 × 每年调仓次数（365 天口径）
    assert m["annual_cost"] == pytest.approx(m["turnover"] * 0.002 * m["rebalances_per_year"], abs=1e-4)
    # 资金费率成本 = 平均仓位 × 日费率 × 365
    assert m["funding_cost"] == pytest.approx(m["avg_abs_weight"] * 0.0003 * 365, abs=1e-4)
    assert m["total_cost"] == pytest.approx(m["annual_cost"] + m["funding_cost"], abs=1e-4)
    if m["net_excess"] is not None:
        assert m["net_excess"] == pytest.approx(m["gross_ann"] - m["total_cost"], abs=1e-4)
    # 不同周期/持有期的调仓次数差异
    m15 = L.net_metrics(s, df["close"], timeframe="15m", hold_days=4 / 24)
    assert m15["hold_bars"] == 16
    assert m15["rebalances_per_year"] == pytest.approx(2190, rel=1e-3)


# ---------- 3. L0 预检（含归一化等价去重） ----------

def test_l0_rejects_invalid_expression():
    df = _df(200)
    r = L.grade_candidate({"name": "bad", "expression": "close **"}, df)
    assert r["stage"] == "L0" and r["status"] == "rejected"
    assert r["verdict"] == "abandon"


def test_l0_dedupes_normalized_equivalents():
    """等价书写（空格/别名/数字写法）也算重复候选，不再重复测。"""
    df = _df(300)
    expr = L.build_templates("1h")[0]["expr"]
    reg = {L.normalize_expression(expr)}
    r = L.grade_candidate({"name": "dup", "expression": "  " + expr + " "}, df,
                          registry_exprs=reg, timeframe="1h")
    assert r["stage"] == "L0" and r["status"] == "rejected"
    assert r["gate_violations"] == ["L0 重复候选"]
    # 别名写法（c/v）等价
    alias = "ma(c,24)-ma(v,24)"
    reg2 = {L.normalize_expression("ma(close,24)-ma(volume,24)")}
    r2 = L.grade_candidate({"name": "dup2", "expression": alias}, df,
                           registry_exprs=reg2, timeframe="1h")
    assert r2["status"] == "rejected"


# ---------- 4. L1 / L2 分级（模板首见全验，族验证过才 L1） ----------

def test_template_first_sight_is_l2_and_verified_family_is_l1():
    df = _df(500)
    t = next(x for x in L.build_templates("1h") if x["id"] == "t_mom_smooth")
    # 首见：即使原文命中模板，也走 L2 全验（体系纪律：没在加密数据上验过不给免检）
    first = L.grade_candidate({"name": "tpl", "expression": t["expr"]}, df, timeframe="1h")
    assert first["stage"] in ("L2", "L3")
    assert first["template"] and first["template"]["id"] == "t_mom_smooth"
    assert first["template_exact"] is True
    # 族已验证 → 变体走 L1
    variant = t["expr"].replace(",72)", ",48)").replace(",24)", ",12)")
    verified = L.grade_candidate({"name": "var", "expression": variant}, df,
                                 timeframe="1h", verified_templates={"t_mom_smooth"})
    assert verified["stage"] in ("L1", "L3")
    assert verified["template_exact"] is False
    # 未验证 → 同一变体只能 L2
    unverified = L.grade_candidate({"name": "var", "expression": variant}, df, timeframe="1h")
    assert unverified["stage"] in ("L2", "L3")


# ---------- 5. 证伪门 ----------

def test_exposure_gate_falsifies_pure_volatility_proxy():
    df = _df(600)
    r = L.grade_candidate({"name": "vol_only", "expression": "rank(std(pct_change(close,1),168))"},
                          df, timeframe="1h", hold_days=1.0, oos_ratio=0.0)
    assert r["exposure_name"] == "波动率暴露"
    assert abs(r["exposure_corr"]) > L.LAB_GATES["neutral_corr"]
    assert r["stage"] == "L3" and r["status"] == "falsified"
    assert any("暴露中性化" in v for v in r["gate_violations"])


def test_high_turnover_gate_wiring(monkeypatch):
    df = _df(600)
    monkeypatch.setitem(L.LAB_GATES, "high_turnover", 0.15)
    r = L.grade_candidate({"name": "noisy", "expression": "delta(close,1)-delta(close,2)"},
                          df, timeframe="1h", hold_days=1.0, oos_ratio=0.0)
    assert r["net"]["turnover"] > 0.15
    assert r["stage"] == "L3" and r["status"] == "falsified"
    assert any("调仓换手" in v for v in r["gate_violations"])


def test_oos_holdout_falsifies_when_signal_only_in_decision_window():
    """样本外纪律：尾部留出段塌陷 → 证伪（决策段 IC 再好也不算数）。"""
    df = _df_is_only_signal(800)
    r = L.grade_candidate({"name": "is_only", "expression": "ma(close/delay(close,24)-1,24)"},
                          df, timeframe="1h", hold_days=1.0, oos_ratio=0.2)
    assert r["oos_skipped"] is False
    assert r["oos_ok"] is False
    assert r["status"] == "falsified"
    assert any("样本外" in v for v in r["gate_violations"])
    # 关闭样本外（oos_ratio=0）时不因留出段被拒 → 证明判决来自留出段
    r2 = L.grade_candidate({"name": "is_only", "expression": "ma(close/delay(close,24)-1,24)"},
                           df, timeframe="1h", hold_days=1.0, oos_ratio=0.0)
    assert r2["oos_skipped"] is True and r2["oos_ok"] is None
    assert "样本外" not in "；".join(r2.get("gate_violations") or [])


def test_short_window_collapse_gate(monkeypatch):
    """短窗高 IC、决策段塌陷 → 证伪（regime 放大不可信）。

    用 probe 分支的**定向桩**验证接线：只把 probe 段的 rank_ic 换成高值，
    决策段保持真实（该模板实测 |IC|=0.029 < 门槛 0.03）。
    """
    df = _df(600)
    real_gate = L.factor_quality_gate
    probe_len = int(len(df) * 0.35) + 5
    decision_len = int(len(df) * 0.8) - 5

    def fake_gate(series, close, h=1, **kw):
        out = real_gate(series, close, h=h, **kw)
        if len(series) <= probe_len:                 # probe 段：短窗"很有效"
            out = {**out, "rank_ic": 0.25}
        elif len(series) >= decision_len:            # 决策段：塌陷到门槛以下
            out = {**out, "rank_ic": 0.01}
        return out

    monkeypatch.setattr(L, "factor_quality_gate", fake_gate)
    t = next(x for x in L.build_templates("1h") if x["id"] == "t_wick_pressure")
    r = L.grade_candidate({"name": "wick", "expression": t["expr"]}, df,
                          timeframe="1h", oos_ratio=0.0)
    assert r["probe_rank_ic"] == pytest.approx(0.25)
    assert abs(r["rank_ic"]) < L.DEFAULT_GATES["min_abs_ic"]
    assert r["stage"] == "L3" and r["status"] == "falsified"
    assert any("短窗" in v for v in r["gate_violations"])


# ---------- 6. 判定不变量 / 走查 / 复现性 ----------

def test_pipeline_invariants():
    df = _df(800)
    res = L.run_pipeline([{"name": "ai1", "expression": "rank(ma(close,10))-rank(ma(volume,30))",
                           "title": "ai1", "logic": ""}], df, timeframe="1h", hold_days=1.0)
    assert res, "管线必须返回结果"
    ics = [abs(r.get("rank_ic") or 0.0) for r in res]
    assert ics == sorted(ics, reverse=True)
    assert {r["stage"] for r in res} <= {"L0", "L1", "L2", "L3"}
    for r in res:
        assert r["status"] in ("escalate", "marginal", "abandon", "falsified", "rejected")
        assert r["verdict"] in ("escalate", "orthogonalize", "abandon")
        assert r["direction"] in (1, -1)
        assert "oos_ok" in r and "wf_ok" in r and "decision_bars" in r
        if r["status"] == "escalate":
            assert abs(r["rank_ic"]) >= L.DEFAULT_GATES["min_abs_ic"]
            assert r["net"]["net_excess"] > 0
            assert r["net"]["turnover"] <= L.LAB_GATES["high_turnover"]
            assert not r.get("gate_violations")
            assert r["oos_ok"] is not False and r["wf_ok"] is True
        if r["status"] == "falsified":
            assert r.get("gate_violations")


def test_template_candidates_included_and_variants_tagged():
    df = _df(400)
    res = L.run_pipeline([], df, timeframe="1h", hold_days=1.0, include_templates=True)
    tpl_names = {c["name"] for c in L.template_candidates("1h")}
    got = {r["name"] for r in res}
    assert tpl_names <= got
    assert len(res) >= len(L.build_templates("1h"))       # 可能附带中性化变体
    for v in [r for r in res if r.get("neutralized_from")]:
        assert v["name"].endswith("_neu")
        assert "rank(" in v["expression"]
    # 关掉中性化 → 只回模板与显式候选
    plain = L.run_pipeline([], df, timeframe="1h", hold_days=1.0,
                           include_templates=True, neutralize=False)
    assert len(plain) == len(L.build_templates("1h"))


def test_reference_series_redundancy_with_builtin_pool(monkeypatch):
    """内置因子库作参照池：与内置因子高度相关的候选 → 正交化（首轮池子为空也有效）。"""
    df = _df(600)
    ref = {"内置:fake": df["close"].pct_change(24)}
    r = L.grade_candidate({"name": "corr", "expression": "pct_change(close,24)"}, df,
                          timeframe="1h", oos_ratio=0.0, reference_series=ref)
    assert r["max_corr"] is not None and abs(r["max_corr"]) > 0.99
    assert r["corr_with"] == "内置:fake"
    assert r["status"] == "marginal" and r["verdict"] == "orthogonalize"


def test_redundancy_downgrades_escalate_to_orthogonalize():
    """体系离线闭环：与参照池 |rho|>0.7 的候选降级 marginal（正交化），不重复占池。"""
    df = _df(600)
    tpl = next(t for t in L.build_templates("1h") if t["id"] == "t_range_pos")
    ref = f"({tpl['expr']})*0.999"
    solo = L.grade_candidate({"name": "x", "expression": tpl["expr"]}, df,
                             timeframe="1h", oos_ratio=0.0)
    assert solo["status"] == "escalate"
    assert solo["max_corr"] is None and solo["corr_with"] is None
    withref = L.grade_candidate({"name": "x", "expression": tpl["expr"]}, df,
                                timeframe="1h", oos_ratio=0.0, reference_exprs=[ref])
    assert abs(withref["max_corr"]) > L.LAB_GATES["redundancy"]
    assert withref["status"] == "marginal" and withref["verdict"] == "orthogonalize"
    assert "冗余" in withref["reason"]
    assert withref["gate_violations"] == []


def test_neutralization_variant_is_generated_for_exposure_violation():
    """体系"中性化翻正"：暴露超标 → 自动生成 rank(X) − β·rank(暴露基准) 变体并复验。

    2026-10 修复：旧式 `(X) − rank(base)` 只对基准转秩、量纲错配，实测 8 模板
    暴露相关全部向 ±1 恶化；现为**秩残差**（β 决策段拟合嵌入表达式），复验后
    暴露相关应显著**回落**（旧式是上升；残差是否跌破 0.7 门槛取决于数据，
    未跌破则按"仍未中性化"证伪——这是正确行为，不是假救活）。
    """
    df = _df(600)
    src = {"name": "exp_heavy", "title": "暴露重", "expression": "rank(ma(close,24))",
           "logic": ""}
    # 原候选的暴露相关（用于对比"回落"方向）
    orig = L.grade_candidate({**src}, df, timeframe="1h", hold_days=1.0)
    orig_corr = orig.get("exposure_corr")
    assert orig_corr is not None and abs(orig_corr) > L.LAB_GATES["neutral_corr"]

    res = L.run_pipeline([src], df, timeframe="1h", hold_days=1.0,
                         include_templates=False, neutralize=True)
    neu = [r for r in res if r.get("neutralized_from")]
    assert neu, "应对暴露超标的候选生成中性化变体"
    v = neu[0]
    # 秩残差形式：rank(原式) − β·rank(暴露基准)，β 为常量（决策段拟合）
    assert v["expression"].startswith("rank(rank(ma(close,24))) - ")
    assert "* rank(" in v["expression"]
    assert v["neutralized_exposure"] in ("波动率暴露", "量能暴露", "趋势暴露")
    # 核心修复断言：秩残差必须**降低** |暴露相关|（旧式 `(X) − rank(base)` 实测是升高）
    assert abs(v["exposure_corr"]) < abs(orig_corr), \
        f"秩残差中性化后暴露相关应回落（原 {abs(orig_corr):.3f} → 变体 {abs(v['exposure_corr']):.3f}）"


def test_neutralization_drops_factor_that_is_the_exposure_itself():
    """原因子=暴露本身（如 -rank(std)）→ 中性化变体与原因子秩相关≈1 → 丢弃，
    不生成垃圾变体（2026-10 修复：旧式同样丢弃，秩残差下由 0.999 检查兜底）。"""
    df = _df(600)
    src = {"name": "vol_itself", "title": "即暴露", "expression": "-rank(std(pct_change(close,1),168))",
           "logic": ""}
    res = L.run_pipeline([src], df, timeframe="1h", hold_days=1.0,
                         include_templates=False, neutralize=True)
    neu = [r for r in res if r.get("neutralized_from")]
    assert not neu, "原因子=暴露本身时中性化无意义，不应生成变体"


def test_neutralization_only_for_exposure_violations(monkeypatch):
    """2026-10 修复：仅暴露相关超标的候选生成中性化变体——因换手/OOS 被证伪的
    候选中性化救不了，不再生成垃圾变体污染登记表分母。"""
    df = _df(600)
    monkeypatch.setitem(L.LAB_GATES, "high_turnover", 0.15)
    # 换手超标候选：暴露相关不高 → 不应生成 _neu 变体
    res = L.run_pipeline([{"name": "noisy", "expression": "delta(close,1)-delta(close,2)",
                           "title": "noisy", "logic": ""}], df,
                         timeframe="1h", hold_days=1.0, include_templates=False,
                         neutralize=True)
    neu = [r for r in res if r.get("neutralized_from")]
    assert not neu, "换手超标候选不该生成中性化变体"


# ---------- 7. 组合模拟（体系离线闭环） ----------

def test_pool_simulation_reports_composite_and_correlation():
    df = _df(800)
    rows = [
        {"row_key": "a#1", "name": "a", "expression": "rank(ma(close,24))", "direction": 1,
         "status": "escalate"},
        {"row_key": "b#1", "name": "b", "expression": "-rank(std(pct_change(close,1),168))",
         "direction": 1, "status": "pooled"},
        {"row_key": "c#1", "name": "c", "expression": "rank(ma(close,24))", "direction": 1,
         "status": "escalate"},                      # 与 a 等价 → 去重
        {"row_key": "d#1", "name": "d", "expression": "rank(ma(close,5))", "direction": 1,
         "status": "abandon"},                        # 非池内 → 忽略
    ]
    sim = L.pool_simulation(rows, df, timeframe="1h", hold_days=1.0)
    assert sim["n"] == 2
    assert {m["name"] for m in sim["members"]} == {"a", "b"}
    assert sim["composite_rank_ic"] is not None
    assert sim["net"]["hold_bars"] == 24
    assert sim["suggestion"]


def test_pool_simulation_empty_pool_is_graceful():
    df = _df(300)
    sim = L.pool_simulation([], df)
    assert sim["n"] == 0 and sim["members"] == []
    assert "先跑一轮" in sim["reason"]


def test_pool_simulation_same_name_across_rounds_not_collapsed():
    """2026-10 修复：同名跨轮（row_key 不同、表达式不同）是两个独立候选——
    组合模拟此前按 name 索引静默覆盖后写者（实测 2 行只合成 1 个）。"""
    df = _df(800)
    rows = [
        {"row_key": "rev20#1", "name": "rev20", "expression": "-rank(pct_change(close,24))",
         "direction": 1, "status": "escalate"},
        {"row_key": "rev20#3", "name": "rev20", "expression": "ma(close/delay(close,72)-1,24)",
         "direction": 1, "status": "escalate"},
    ]
    sim = L.pool_simulation(rows, df, timeframe="1h", hold_days=1.0)
    assert sim["n"] == 2, f"同名跨轮必须各自计入组合（实测 n={sim['n']}）"
    assert len(sim["members"]) == 2
    names = [m["name"] for m in sim["members"]]
    assert names == ["rev20", "rev20"]


# ---------- 7b. 数据长度守卫（2026-10：窗口 > 数据 → 跳过/可读原因，不再误导性 abandon） ----------

def test_template_candidates_skip_when_data_too_short():
    """模板最大窗口（7 天 @tf）> 数据长度 → 带 skipped 标记，由管线跳过不测。"""
    cands = L.template_candidates("5m", max_bars=1000)
    skipped = [c for c in cands if c.get("skipped")]
    assert skipped, "5m 下 7 天窗口(2016 根) > 1000 根数据，模板应被跳过"
    assert all("skip_reason" in c for c in skipped)
    # 1h 下 1000 根数据足够 7 天窗口(168 根) → 不跳过
    cands1h = L.template_candidates("1h", max_bars=1000)
    assert not [c for c in cands1h if c.get("skipped")]


def test_run_pipeline_drops_unfeasible_templates():
    df = _df(600)
    res = L.run_pipeline([], df, timeframe="1h", hold_days=1.0,
                         include_templates=True, max_template_bars=100)
    names = {r["name"] for r in res}
    # 7 天窗口(168 根) 超过 max_template_bars=100 → 相关模板被跳过
    assert "trevshort" not in names or "tlowvol" not in names
    # 不跳过模板时（max_template_bars=1000）应全部出现
    res_full = L.run_pipeline([], df, timeframe="1h", hold_days=1.0,
                              include_templates=True, max_template_bars=1000)
    assert len(res_full) >= len(L.build_templates("1h"))


def test_grade_candidate_all_nan_gives_data_short_reason():
    """因子求值全 NaN（窗口 > 数据）→ 可读的"数据长度不足"原因，而非"样本不足"。"""
    df = _df(150)
    r = L.grade_candidate({"name": "long_win", "expression": "ma(close,200)"}, df,
                          timeframe="1h", hold_days=1.0)
    assert r["status"] == "rejected"
    assert r.get("data_short") is True
    assert "数据长度不足" in r["reason"]


def test_probe_and_oos_use_decision_horizon_or_skip():
    """2026-10 修复：probe/OOS 视界必须与决策段 hh 一致；段太短则跳过留痕，
    不再偷换成更短视界（5m 下 112/80 根 vs 决策 288 根的假证伪源）。"""
    # 1h + 持有 1 天：hh=24，probe/OOS 段长度足够 → 不跳过、视界 = 决策 hh
    df = _df(800)
    r = L.grade_candidate({"name": "x", "expression": "ma(close/delay(close,24)-1,24)"},
                          df, timeframe="1h", hold_days=1.0, oos_ratio=0.2)
    assert r["probe_skipped"] is False
    assert r["oos_skipped"] is False
    # 持有 7 天（hh=168）但数据短（300 根）：probe 段（35% × 300 ≈ 105）不足
    # hh+10 → probe 跳过留痕，不再用更短视界"假验证"
    df_short = _df(300)
    r7 = L.grade_candidate({"name": "x", "expression": "ma(close/delay(close,24)-1,24)"},
                           df_short, timeframe="1h", hold_days=7.0, oos_ratio=0.2)
    assert r7["probe_skipped"] is True


def test_position_weights_no_full_sample_lookahead():
    """2026-10 修复：仓位权重用展开窗口（expanding）——某根权重只用截至当期的信息，
    不再用全样本均值/标准差（换手/资金费率口径的前视源）。"""
    import numpy as np
    ser = pd.Series(np.arange(1, 101, dtype=float) * 0.01)
    w = L.position_weights(ser)
    # 展开口径：早期根（<20）无统计量 → NaN；后期权重只用过去信息
    assert np.isnan(w.iloc[0]) or w.iloc[0] == 0.0
    # 与全样本口径的权重必须不同（全样本会用未来的均值/标准差）
    full = pd.Series(ser.astype(float))
    z_full = ((full - full.mean()) / (full.std() + 1e-12)).clip(-1.0, 1.0)
    assert not np.allclose(w.fillna(0.0).to_numpy(), z_full.to_numpy())


# ---------- 8. 登记表与多重检验 ----------

def test_registry_row_carries_row_key_evidence_and_oos():
    df = _df(600)
    r = L.grade_candidate({"name": "x", "title": "X因子", "expression": "rank(ma(close,5))",
                           "logic": "逻辑", "category": "trend"}, df,
                          timeframe="1h", hold_days=1.0)
    row = L.registry_row(r, round_no=3, source="template")
    assert row["row_key"] == "x#3"
    assert row["round"] == 3 and row["source"] == "template"
    assert row["expr_norm"] == L.normalize_expression("rank(ma(close,5))")
    assert row["timeframe"] == "1h" and row["hold_bars"] == 24
    assert "oos_ok" in row and "wf_agree" in row and "total_cost" in row
    assert "publish_blocked" in row and "deploy_valid" in row
    assert row["created_at"]


def test_multiple_testing_threshold_and_t_crit():
    assert L.multiple_testing_threshold(20) == pytest.approx(0.0025)
    assert L.multiple_testing_threshold(0) == pytest.approx(0.05)
    # N 越大阈值越严；t 临界值随 N 单调上升，且现实 N 下仍低于发布门硬门槛 6.0
    assert L.mt_t_crit(500) > L.mt_t_crit(5)
    assert L.mt_t_crit(10 ** 6) < 6.0


def test_status_counts():
    rows = [{"status": "escalate"}, {"status": "escalate"}, {"status": "abandon"}]
    assert L.status_counts(rows) == {"escalate": 2, "abandon": 1}


# ---------- 9. 回归锁：不再硬塞提示词 ----------

def test_mine_prompt_has_no_legacy_stuffing():
    prompt = mine_prompt_system()
    assert "因子大赛遗产" not in prompt
    assert "市值中性化" not in prompt
    import inspect
    assert "legacy" not in inspect.signature(mine_prompt_system).parameters


def test_mine_prompt_consumes_registry_feedback():
    """反馈闭环：登记表里的证伪原因必须出现在提示词里（教训固化）。"""
    fb = [{"name": "bad1", "expression": "delta(close,1)", "rank_ic": -0.01, "icir": 0.0,
           "falsified": True, "reason": "调仓换手 0.72>0.6 未平滑"},
          {"name": "good1", "expression": "ma(close,24)", "rank_ic": 0.11, "icir": 0.5,
           "falsified": False}]
    prompt = mine_prompt_system(fb)
    assert "登记表反馈" in prompt
    assert "已证伪" in prompt and "调仓换手 0.72>0.6 未平滑" in prompt
    assert "入池候选" in prompt
