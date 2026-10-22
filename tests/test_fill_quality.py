"""成交质量统计（engine/fill_quality.py）的行为测试。

背景：2026-10-22 研究结论是「限价挂单与市价**收益无差异**」，其价值只在
**省手续费**（maker 0.02% vs taker 0.05%）—— 但那依赖"限价单真的以 maker 成交"
这一**未被验证的前提**。回测里 `_order_fee_rate` 对限价单直接按 maker 计费，
而没有任何指标能回答"到底成交了多少、以什么身份成交"。

本模块补上这个可观测性缺口。
"""
import pytest

from engine.fill_quality import (
    new_fill_counters,
    record_fill,
    record_limit_expired,
    summarize,
)


def test_market_fills_counted_as_taker():
    c = new_fill_counters()
    record_fill(c, order_type="market", notional=100.0,
                maker_fee=0.0002, taker_fee=0.0005)
    s = summarize(c)
    assert s["taker_fills"] == 1
    assert s["maker_fills"] == 0
    assert s["maker_share"] == 0.0
    assert s["maker_fee_saved"] == 0.0, "市价单没有 maker 节省"


def test_limit_fills_counted_as_maker_with_ratio():
    c = new_fill_counters()
    record_fill(c, order_type="limit", fill_ratio=0.6, notional=100.0,
                maker_fee=0.0002, taker_fee=0.0005)
    s = summarize(c)
    assert s["maker_fills"] == 1
    assert s["maker_share"] == 1.0
    assert s["limit_fill_ratio_avg"] == pytest.approx(0.6)
    # 理论节省 = (0.0005-0.0002) * 100
    assert s["maker_fee_saved"] == pytest.approx(0.03, rel=1e-6)


def test_limit_order_counting_and_expire_rate():
    c = new_fill_counters()
    record_limit_expired(c)
    record_limit_expired(c)
    record_limit_expired(c)
    s = summarize(c)
    assert s["limit_orders"] == 3
    assert s["limit_expire_rate"] is None or s["limit_expire_rate"] >= 0.0


def test_empty_counters_summary_is_safe():
    s = summarize(new_fill_counters())
    assert s["total_fills"] == 0
    assert s["maker_share"] is None
    assert s["limit_fill_ratio_avg"] is None
    assert s["source"] == "backtest"
    assert "caveat" in s, "必须带上口径声明（回测≠实盘实测）"


def test_summarize_handles_missing_keys():
    """旧数据/半初始化 counters 也不能崩。"""
    s = summarize({})
    assert s["total_fills"] == 0
    assert s["maker_fills"] == 0


def test_maker_fee_saved_not_negative_when_maker_gt_taker():
    c = new_fill_counters()
    record_fill(c, order_type="limit", notional=100.0,
                maker_fee=0.0006, taker_fee=0.0005)   # 反常：maker 更贵
    s = summarize(c)
    assert s["maker_fee_saved"] == 0.0, "不得出现负的节省额"


def test_engine_exposes_fill_quality_in_metrics():
    """回测结果里必须能看到 fill_quality（否则统计做了也没人看得到）。"""
    import numpy as np
    import pandas as pd
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast

    n = 400
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(11)
    close = 100 + np.cumsum(rng.normal(0, 0.3, n))
    df = pd.DataFrame({"open": close, "high": close + 0.4, "low": close - 0.4,
                       "close": close, "volume": 1000.0}, index=idx)
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="1h", strategy_name="dual_ma",
                         start_cash=10000.0, fee_rate=0.0005, slippage=0.0005,
                         maker_fee_rate=0.0002, taker_fee_rate=0.0005)
    out = run_backtest_fast(df, cfg)
    fq = (out.get("metrics") or {}).get("fill_quality")
    assert fq is not None, "metrics 必须带 fill_quality"
    assert fq["total_fills"] >= 0
    assert fq["source"] == "backtest"
