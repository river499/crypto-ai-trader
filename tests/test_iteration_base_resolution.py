"""Round 3 回归：迭代链**基线策略已被删除/改名**时必须明确报错（不得只报"回测失败"）。

实测（改前）：`ai/iteration.py` 用 `dyn.get("executor") or base_name` 拿"根名"当执行器，
例如迭代 `r3_missing_root_v1` 而根 `r3_missing_root` 已被删：
`evaluate_iteration_gate(base=("r3_missing_root", ...))` →
`ValueError: 未知策略: r3_missing_root，可用: ['dual_ma', 'grid', ...]`，
而外层只报"迭代回测验证失败 → 该候选不予注册" ⇒ **错误信息不指向真实原因**（B5）：
用户看到"回测失败"，不知道是自己删掉了链条的根。

改后：`_resolve_base_spec` 在根缺失时抛 RuntimeError，文案直说"基线策略已不在策略库"并给出出路。
（该路径原本已是 fail-closed：不予注册 ✓，本次修的是**报错保真**。）
"""
from __future__ import annotations

import inspect

import pandas as pd
import pytest

import ai.iteration as it
from ai.iteration import _resolve_base_spec, evaluate_iteration_gate


def test_missing_root_raises_a_clear_error():
    with pytest.raises(RuntimeError) as ei:
        _resolve_base_spec("r3_missing_root", "r3_missing_root_v1", {},
                           "dual_ma", {"fast_period": 12})
    msg = str(ei.value)
    assert "已不在策略库" in msg and "r3_missing_root" in msg
    assert "不予注册" in msg and "重新设计" in msg      # 给出出路，不只是报错


def test_iterating_the_root_itself_uses_its_own_params():
    ex, params = _resolve_base_spec("dual_ma", "dual_ma", {}, "dual_ma",
                                    {"fast_period": 10, "slow_period": 30})
    assert ex == "dual_ma" and params == {"fast_period": 10, "slow_period": 30}


def test_builtin_root_falls_back_to_its_name_as_executor():
    """内置策略名恰好等于执行器名 ⇒ 根不在 `_DYNAMIC` 也应能解析（既有行为，不能修坏）。"""
    ex, _ = _resolve_base_spec("dual_ma", "dual_ma_v1", {}, "dual_ma", {"fast_period": 12})
    assert ex == "dual_ma"


def test_dynamic_root_prefers_its_declared_executor():
    ex, params = _resolve_base_spec(
        "r3_root", "r3_root_v2", {"executor": "grid", "params": {"grid_pct": 0.02}},
        "dual_ma", {"fast_period": 12})
    assert ex == "grid" and params == {"grid_pct": 0.02}


def test_dynamic_root_without_params_falls_back_to_parent_params():
    ex, params = _resolve_base_spec("r3_root", "r3_root_v2",
                                    {"executor": "grid"}, "dual_ma", {"fast_period": 12})
    assert ex == "grid" and params == {"fast_period": 12}


def test_base_is_resolved_before_the_version_is_allocated():
    """顺序不变量：解析基线（可能抛错）**必须早于**分配版本号。

    第 38 批我把 `_resolve_base_spec` 放到了 `_next_version` 之后 —— 它会抛错，而 4 个
    `_release_version` 调用点都在其后的正常路径上 ⇒ 每次"根缺失"都会**吃掉一个版本号**
    （与第 12 批修过的"连拒留 v 空洞"同类）。第 39 批把它前移，并用本测试锁住顺序。
    """
    src = inspect.getsource(it.StrategyIteration.iterate)
    i_resolve = src.find("_resolve_base_spec(")
    i_alloc = src.find("_next_version(base_name")
    assert i_resolve > 0 and i_alloc > 0, "找不到解析/分配调用（改名了？）"
    assert i_resolve < i_alloc, "基线解析又跑到版本分配后面了 —— 抛错会吃掉版本号"


def test_the_gate_still_explodes_on_an_invalid_executor_directly():
    """记录底层行为：`evaluate_iteration_gate` 对非法执行器是抛 ValueError 的。

    所以调用方**必须**先解析合法基线（第 38 批修复点），不能把"根名"直接当执行器传下去。
    """
    df = pd.DataFrame({"open": [100.0] * 500, "high": [101.0] * 500, "low": [99.0] * 500,
                       "close": [100.5] * 500, "volume": [10.0] * 500},
                      index=pd.date_range("2026-01-01", periods=500, freq="h", tz="UTC"))
    with pytest.raises(ValueError):
        evaluate_iteration_gate(df, symbol="BTC/USDT", timeframe="1h",
                                base=("r3_missing_root", {"fast_period": 10}),
                                parent=("r3_missing_root_v1", {"fast_period": 12}),
                                new=("dual_ma", {"fast_period": 8, "slow_period": 20}))
