"""engine/contract_ai_plan.py 的**限价（maker）执行口径**回归测试（2026-10-23）。

背景：docs/research/contract-limit-execution.md 记录了「限价执行救活 trend」
的实测结论，但它此前只能靠 .optim/ 手工脚本复现。
本文件锁定三件事：
1. **向后兼容**：`limit_offsets` 默认 `(0.0,)` ⇒ 市价口径，结果与旧版一致；
2. **限价维度确实生效**：`limit_offset_pct>0` 时开仓单走限价（maker 费率）；
3. **结果字段完整**：`limit_offset_pct` / `queue_penalty` 出现在 results 与
   recommendation 里（否则调用方无法知道推荐是基于什么执行口径）。

⚠️ 门槛判定**不在**本文件断言（那是研究结论，会随市场变化；
本文件只锁定"机制正确"）。
"""
from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
import pytest

from engine.contract_ai_plan import (ModeResult, _run_contract,
                                     evaluate_contract_modes)


def _df(n=1500, seed=3, trend=0.0):
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(trend, 0.4, n))
    return pd.DataFrame({"open": close, "high": close * 1.001,
                         "low": close * 0.999, "close": close,
                         "volume": 10000.0}, index=idx)


def test_default_is_market_execution_unchanged():
    """默认参数 ⇒ 市价口径（`limit_offset_pct=0`），且 results 里明确标注。"""
    df = _df()
    rep = asyncio.run(evaluate_contract_modes(
        df, symbol="BTC/USDT", timeframe="1h", modes=("trend",),
        leverages=(1.0,), windows=2, oos_folds=0))
    assert len(rep["results"]) == 1
    r = rep["results"][0]
    assert r["limit_offset_pct"] == 0.0
    assert r["queue_penalty"] == 0.0
    assert rep["gates_config"]["limit_offsets"] == [0.0]


def test_limit_execution_changes_fills_and_is_recorded():
    """打开限价 ⇒ 成交笔数与结果都变化，且口径被记录。"""
    df = _df(n=1200, seed=9)
    market = _run_contract(df, "trend", 1.0, "BTC/USDT", "1h", None, 0.00000313)
    limit = _run_contract(df, "trend", 1.0, "BTC/USDT", "1h", None, 0.00000313,
                           limit_offset_pct=0.005)
    # 限价下未成交的单会被撤单 ⇒ 成交笔数不同（不一定更少，取决于行情）
    assert market[2] != limit[2] or market[0] != limit[0]

    rep = asyncio.run(evaluate_contract_modes(
        df, symbol="BTC/USDT", timeframe="1h", modes=("trend",),
        leverages=(1.0,), windows=2, oos_folds=0,
        limit_offsets=(0.0, 0.005)))
    assert len(rep["results"]) == 2
    offs = sorted(r["limit_offset_pct"] for r in rep["results"])
    assert offs == [0.0, 0.005]
    assert rep["gates_config"]["limit_offsets"] == [0.0, 0.005]


def test_queue_penalty_is_propagated():
    """`queue_penalty` 必须传到引擎（否则"队列惩罚"就是摆设）。"""
    df = _df(n=800, seed=13)
    a = _run_contract(df, "trend", 1.0, "BTC/USDT", "1h", None, 0.00000313,
                      limit_offset_pct=0.005, queue_penalty=0.0)
    b = _run_contract(df, "trend", 1.0, "BTC/USDT", "1h", None, 0.00000313,
                      limit_offset_pct=0.005, queue_penalty=0.6)
    assert a[0] != b[0] or a[2] != b[2], "queue_penalty 未生效"

    rep = asyncio.run(evaluate_contract_modes(
        df, symbol="BTC/USDT", timeframe="1h", modes=("trend",),
        leverages=(1.0,), windows=2, oos_folds=0,
        limit_offsets=(0.005,), queue_penalty=0.6))
    assert rep["results"][0]["queue_penalty"] == 0.6
    assert rep["gates_config"]["queue_penalty"] == 0.6


def test_mode_result_dict_has_execution_fields():
    """`to_dict()` 必须暴露执行口径（调用方要能据此复现）。"""
    d = ModeResult(mode="trend", leverage=2.0, limit_offset_pct=0.005,
                   queue_penalty=0.3).to_dict()
    assert d["limit_offset_pct"] == 0.005
    assert d["queue_penalty"] == 0.3


def test_limit_execution_never_explodes():
    """限价口径下也不许出现权益爆炸（P0 回归防护覆盖新路径）。"""
    df = _df(n=1000, seed=21, trend=-0.03)
    r = _run_contract(df, "trend", 3.0, "BTC/USDT", "1h", None, 0.00000313,
                      limit_offset_pct=0.005, queue_penalty=0.3)
    assert abs(r[0]) < 100.0, f"收益异常：{r[0]}"
    assert r[1] < 0.95, f"回撤异常：{r[1]}"


@pytest.mark.parametrize("offset", [0.0, 0.002, 0.005])
def test_execution_variants_run_without_error(offset):
    """三种执行口径都要能跑通（不抛异常）。"""
    df = _df(n=600, seed=31)
    r = _run_contract(df, "trend", 1.0, "ETH/USDT", "1h", None, 0.00000313,
                      limit_offset_pct=offset)
    assert isinstance(r[0], float)
    assert r[2] >= 0
