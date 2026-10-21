"""Round 3 回归：AI 设计策略链路的「参数合理性」与执行器路由。

每个用例都对应一个曾被独立探针复现的缺陷（探针：.optim/bughunt/round3/）：
  1. `bool` 强转把字符串 "false" 变成 True（开空开关被反向打开）
  2. 未知/错拼参数被**静默**丢弃（B5 红线：不许静默失败）
  3. 跨字段语义无校验：快线周期 > 慢线周期（均线交叉语义反转）原样接受，
     且反转参数可能恰好高频成交、能通过密度门 ⇒ 以 active 注册
  4. `{"fast_period": inf}` 抛未捕获 OverflowError，打断整条设计链路
  5. P0：动态策略实例丢 `executor` 身份 ⇒ `needs_sr` 判 False ⇒ 回测恒 0 成交，
     而实盘经 ws_market 快照恒带 sr/pa、照样下单（回测/实盘口径分叉）
  6. 密度门「未能完成检测」曾被当成「通过」并注册为 active
"""
from __future__ import annotations

import pytest

from strategies import _draft_reason_from_flags, get_strategy, register_dynamic, remove_dynamic
from strategies.dual_ma import DualMAStrategy


# ---------- 1) bool 解析 ----------

@pytest.mark.parametrize("raw", ["false", "False", "FALSE", "0", "", "no", "off", "null",
                                 " none ", 0, 0.0, False])
def test_bool_string_false_is_not_coerced_to_true(raw):
    """字符串/数值形态的 false 必须解析成 False（此前 bool('false') is True）。"""
    st = DualMAStrategy()
    applied = st.update_params({"short_enabled": raw})
    assert applied["short_enabled"] is False


@pytest.mark.parametrize("raw", ["true", "True", "1", "yes", "on", 1, 1.0, True])
def test_bool_string_true(raw):
    st = DualMAStrategy()
    assert st.update_params({"short_enabled": raw})["short_enabled"] is True


def test_bool_unparseable_keeps_previous_value_and_warns():
    st = DualMAStrategy()
    st.update_params({"short_enabled": True})
    applied = st.update_params({"short_enabled": "maybe"})
    assert applied["short_enabled"] is True, "无法识别的值不得被猜测成 True/False"
    assert any("short_enabled" in w for w in st.param_warnings)


# ---------- 2) 未知键不再静默 ----------

def test_unknown_param_is_reported_not_silent():
    st = DualMAStrategy()
    applied = st.update_params({"fast_ma": 10, "slow_ma": 30, "fast_period": 7})
    assert applied["fast_period"] == 7
    assert "fast_ma" not in applied and "slow_ma" not in applied
    joined = " ".join(st.param_warnings)
    assert "fast_ma" in joined and "slow_ma" in joined, "未知键必须留下可读记录（B5）"


# ---------- 3) 跨字段语义约束 ----------

def test_fast_slower_than_slow_is_repaired_and_reported():
    st = DualMAStrategy()
    applied = st.update_params({"fast_period": 120, "slow_period": 5})
    assert applied["fast_period"] < applied["slow_period"], "快线必须短于慢线"
    assert applied["fast_period"] == 5 and applied["slow_period"] == 120
    assert any("快线" in w for w in st.param_warnings)


def test_valid_pair_untouched_and_no_warning():
    st = DualMAStrategy()
    applied = st.update_params({"fast_period": 10, "slow_period": 30})
    assert (applied["fast_period"], applied["slow_period"]) == (10, 30)
    assert st.param_warnings == []


def test_default_params_satisfy_constraints():
    """出厂默认参数不得被约束改写（否则会静默改变既有策略行为）。"""
    st = DualMAStrategy()
    before = dict(st.params)
    st.update_params({})
    assert st.params == before


# ---------- 4) inf / NaN ----------

@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan"), "abc", None])
def test_non_finite_or_garbage_does_not_raise(bad):
    """此前 inf 会抛未捕获的 OverflowError，打断设计链路。"""
    st = DualMAStrategy()
    applied = st.update_params({"fast_period": bad})
    assert isinstance(applied["fast_period"], int)
    assert st.param_warnings, "无法解析的值必须留下记录"


def test_out_of_range_is_clamped_and_reported():
    st = DualMAStrategy()
    applied = st.update_params({"fast_period": 0})
    assert applied["fast_period"] == 2          # schema min
    assert any("越界" in w for w in st.param_warnings)


# ---------- 5) P0：动态策略的 executor 身份与 needs_sr 路由 ----------

def test_dynamic_strategy_carries_executor_identity():
    """动态策略实例必须显式带 executor —— needs_sr 依赖它判定是否要算 S/R。"""
    register_dynamic("r3_ident", {"executor": "dual_ma", "params": {}})
    try:
        st = get_strategy("r3_ident")
        assert getattr(st, "executor", None) == "dual_ma"
        assert st.name == "r3_ident"
    finally:
        remove_dynamic("r3_ident")


def test_needs_sr_true_for_dynamic_price_action():
    """P0 回归：动态名的 price_action 策略必须被判为"需要 S/R"。

    否则撮合循环不注入 sr/pa → breakout/pullback 两个入场分支恒不成立 → 回测 0 成交，
    而实盘路径经 ws_market 快照恒带 sr/pa、照常下单（回测与实盘口径分叉）。
    """
    from backtest._matching import needs_sr
    register_dynamic("r3_pa", {"executor": "price_action", "params": {}})
    try:
        st = get_strategy("r3_pa")
        assert needs_sr(st.name, st) is True
        # 兜底路径：即便实例上没挂 executor，也要能按名字回查注册表
        st2 = get_strategy("r3_pa")
        del st2.executor
        assert needs_sr("r3_pa", st2) is True
    finally:
        remove_dynamic("r3_pa")


def test_dynamic_price_action_backtest_produces_trades():
    """P0 回归（端到端）：同一份数据/参数，动态名与内置名的成交数必须一致（不为 0）。"""
    from backtest.data_loader import generate_demo
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    from strategies.price_action import PriceActionStrategy

    df = generate_demo(n=1200, start_price=100.0, timeframe="1h", seed=42)
    params = dict(PriceActionStrategy.default_params)

    def trades(sname: str) -> int:
        cfg = BacktestConfig(symbol="BTC/USDT", timeframe="1h", strategy_name=sname,
                             strategy_params=dict(params))
        m = (run_backtest_fast(df.copy(), cfg) or {}).get("metrics") or {}
        return int(m.get("total_trades") or 0)

    register_dynamic("r3_pa_bt", {"executor": "price_action", "params": dict(params)})
    try:
        assert trades("r3_pa_bt") == trades("price_action"), \
            "动态名与内置名的成交数必须一致（修复前动态名恒 0）"
    finally:
        remove_dynamic("r3_pa_bt")


# ---------- 6) 密度门未验证 ⇒ draft ----------

def test_density_unverified_yields_draft_reason():
    assert _draft_reason_from_flags({"density_unverified": True}) != ""


@pytest.mark.parametrize("flag", ["density_unverified", "overfit_unverified",
                                  "overfit_suspected", "overfit_inconclusive",
                                  "blocked_by_overfit"])
def test_every_unproven_flag_yields_draft(flag):
    """所有"未证明"标记都必须让策略落到 draft（注册层单一数据源）。"""
    assert _draft_reason_from_flags({flag: True}) != ""
    register_dynamic(f"r3_flag_{flag}", {"executor": "dual_ma", "params": {}, flag: True})
    try:
        from strategies import get_dynamic
        assert get_dynamic(f"r3_flag_{flag}")["status"] == "draft"
    finally:
        remove_dynamic(f"r3_flag_{flag}")


def test_overfit_unverified_and_suspected_are_distinct_reasons():
    """两个新标记各有独立、可读的原因（不是同一句话）。"""
    a = _draft_reason_from_flags({"overfit_unverified": True})
    b = _draft_reason_from_flags({"overfit_suspected": True})
    assert a and b and a != b


def test_density_unverified_registers_as_draft():
    register_dynamic("r3_draft", {"executor": "dual_ma", "params": {},
                                  "density_unverified": True})
    try:
        from strategies import get_dynamic
        assert get_dynamic("r3_draft")["status"] == "draft"
    finally:
        remove_dynamic("r3_draft")


def test_clean_spec_registers_as_active():
    register_dynamic("r3_active", {"executor": "dual_ma", "params": {}})
    try:
        from strategies import get_dynamic
        assert get_dynamic("r3_active")["status"] == "active"
    finally:
        remove_dynamic("r3_active")


def test_draft_reason_single_source():
    """`ai.strategy_designer.draft_reason_for` 必须与注册层同一条规则（不得双份漂移）。"""
    from ai.strategy_designer import draft_reason_for
    for spec in ({"density_unverified": True}, {"blocked_by_overfit": True},
                 {"overfit_inconclusive": True}, {"overfit_suspected": True},
                 {"overfit_unverified": True}, {}):
        assert bool(draft_reason_for(dict(spec))) == bool(_draft_reason_from_flags(dict(spec)))


# ---------- 7) 坏记录不得进注册表 / 不得让整站起不来 ----------

def test_register_dynamic_rejects_bad_executor():
    """executor 不在注册表 → 拒收（否则 get_strategy 抛异常，默认策略时整站起不来）。"""
    assert register_dynamic("r3_bad_exec", {"executor": "ghost_exec", "params": {}}) is None
    from strategies import _DYNAMIC, get_dynamic
    assert "r3_bad_exec" not in _DYNAMIC and get_dynamic("r3_bad_exec") is None
    remove_dynamic("r3_bad_exec")


def test_register_dynamic_rejects_non_dict_params():
    """params 非 dict → 拒收（否则 list_strategies() 抛异常 ⇒ 策略列表 500）。"""
    assert register_dynamic("r3_bad_params",
                            {"executor": "dual_ma", "params": "notadict"}) is None
    from strategies import _DYNAMIC
    assert "r3_bad_params" not in _DYNAMIC
    remove_dynamic("r3_bad_params")


def test_register_dynamic_rejects_non_dict_spec():
    assert register_dynamic("r3_bad_spec", ["not", "a", "dict"]) is None
    from strategies import _DYNAMIC
    assert "r3_bad_spec" not in _DYNAMIC
    remove_dynamic("r3_bad_spec")


def test_register_dynamic_accepts_good_spec():
    # 成功时返回**实际注册用的名字**（R3-14 起），调用方据此落库
    assert register_dynamic("r3_good", {"executor": "dual_ma", "params": {}}) == "r3_good"
    try:
        assert get_strategy("r3_good").executor == "dual_ma"
    finally:
        remove_dynamic("r3_good")


def test_register_dynamic_renames_on_conflict_when_asked():
    """on_conflict='rename'：同名时在锁内改名并返回新名（并发同名设计不再撞唯一约束）。"""
    register_dynamic("r3_dup", {"executor": "dual_ma", "params": {}})
    try:
        got = register_dynamic("r3_dup", {"executor": "dual_ma", "params": {}},
                               on_conflict="rename")
        assert got and got != "r3_dup" and got.startswith("r3_dup_v")
        assert get_strategy(got).name == got
    finally:
        remove_dynamic("r3_dup")
        remove_dynamic("r3_dup_v1")


def test_register_dynamic_overwrite_is_default():
    """默认仍是覆盖（迭代/仓库刻意用同名覆盖，见 get_strategy 的优先级注释）。"""
    register_dynamic("r3_ovw", {"executor": "dual_ma", "params": {"fast_period": 10}})
    try:
        assert register_dynamic("r3_ovw",
                                {"executor": "dual_ma", "params": {"fast_period": 21}}) == "r3_ovw"
        assert get_strategy("r3_ovw").params["fast_period"] == 21
    finally:
        remove_dynamic("r3_ovw")


def test_list_strategies_survives_no_bad_records():
    """拒收的坏记录不会留在注册表里 ⇒ 列表接口不会因它抛异常。"""
    from strategies import list_strategies
    register_dynamic("r3_bad_exec2", {"executor": "ghost_exec", "params": {}})
    register_dynamic("r3_bad_params2", {"executor": "dual_ma", "params": "x"})
    try:
        assert isinstance(list_strategies(), list)
    finally:
        remove_dynamic("r3_bad_exec2")
        remove_dynamic("r3_bad_params2")


def test_engine_falls_back_when_default_strategy_missing():
    """默认策略不可用时退回内置 dual_ma，而不是让 lifespan 失败（整站起不来）。"""
    from config.settings import settings
    from core.bus import EventBus
    from engine.trading_engine import TradingEngine
    from tests.test_reconcile import FakeDB

    original = settings.default_strategy
    settings.default_strategy = "r3_definitely_missing_strategy"
    try:
        eng = TradingEngine(FakeDB(), EventBus())
        assert eng.strategy.name == "dual_ma"
        fb = getattr(eng, "default_strategy_fallback", None)
        assert fb and fb["configured"] == "r3_definitely_missing_strategy"
    finally:
        settings.default_strategy = original
