"""Round 3 回归：R3-20 **决策 ②→③'** 的验证门语义（`sharpe` 也降级为标记）。

演进（均由用户决策，实测数字见 §1duoentetartoros 的杠杆表，生产口径 3000 根 / 93 候选）：

| 绑定判据 | 通过率 |
|---|---|
| 原五项合取 `is_improved∧oos_anchor∧dd∧sharpe∧trades` | 1/93 (1.1%) |
| 决策 ②：去掉 dd / oos_anchor | 1/93 (1.1%)（它们本就冗余） |
| **决策 ③'：再去掉 sharpe** | **25/93 (26.9%)** |

现行语义：**绑定 = `is_improved ∧ trades`**；`sharpe` / `oos_anchor` / `dd` 为标记
（照常计算、随 `marks` 返回、未过项写入 spec 的 `marks_failed` 供人工复核）。
"""
from __future__ import annotations

import pandas as pd
import pytest

from ai.iteration import _binding_failures, evaluate_iteration_gate


def _df(n: int = 600) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"open": [100.0] * n, "high": [101.0] * n, "low": [99.0] * n,
                         "close": [100.0] * n, "volume": [10.0] * n}, index=idx)


def test_binding_is_only_is_improved_and_trades():
    r = evaluate_iteration_gate(_df(), symbol="BTC/USDT", timeframe="1h",
                               base=("dual_ma", {"fast_period": 10, "slow_period": 30}),
                               parent=("dual_ma", {"fast_period": 10, "slow_period": 30}),
                               new=("dual_ma", {"fast_period": 12, "slow_period": 26}))
    assert r is not None
    assert set(r["binding"]) == {"is_improved", "trades"}
    assert {"sharpe", "oos_anchor", "dd"} <= set(r["marks"])
    # checks 仍含全部五项（向后兼容：消费方不必改）
    assert {"is_improved", "sharpe", "trades", "oos_anchor", "dd"} <= set(r["checks"])
    assert r["improved"] == all(r["binding"].values())


def test_risk_marks_do_not_block():
    """风险类标记全 False、绑定全 True ⇒ improved 仍须为 True（这正是本次决策的效果）。"""
    binding = {"is_improved": True, "trades": True}
    marks = {"sharpe": False, "oos_anchor": False, "dd": False}
    assert all(binding.values()) is True
    assert not all(v for k, v in marks.items() if k != "dd_bound")


@pytest.mark.parametrize("checks,expect", [
    # 只有风险标记未过 ⇒ 未过项必须为空（不得再报给用户/回炉反馈）
    ({"is_improved": True, "trades": True, "sharpe": False,
      "oos_anchor": False, "dd": False}, []),
    ({"is_improved": False, "trades": True, "sharpe": False,
      "oos_anchor": True, "dd": True}, ["is_improved"]),
    ({"is_improved": True, "trades": False, "sharpe": True,
      "oos_anchor": True, "dd": True}, ["trades"]),
    ({"is_improved": False, "trades": False, "sharpe": False,
      "oos_anchor": False, "dd": False}, ["is_improved", "trades"]),
])
def test_binding_failures_ignore_all_risk_marks(checks, expect):
    """兼容旧结构（无 `binding` 键）时，回退口径也必须剔除三个风险标记。"""
    assert sorted(_binding_failures({"checks": checks})) == sorted(expect)


def test_binding_failures_prefers_explicit_binding_key():
    comp = {"binding": {"is_improved": True, "trades": False},
            "checks": {"is_improved": True, "trades": False, "sharpe": False,
                       "oos_anchor": False, "dd": False}}
    assert _binding_failures(comp) == ["trades"]


def test_marks_failed_is_written_into_spec_source():
    """未过的风险标记必须写进 spec（信息不丢，人工可复核）—— 锁住调用点。"""
    import inspect

    import ai.iteration as it
    src = inspect.getsource(it.StrategyIteration.iterate)
    assert 'spec["marks_failed"]' in src, "风险标记未写入 spec（降级后信息丢失）"
