"""量化研究页可用性修复回归测试（#2 数据源健壮 + #3 产出可落地）。"""
import asyncio

import pytest
from fastapi import HTTPException

from web.api import factors as F
from web.api.factors import FactorComputeIn


def _body(**over):
    kw = {"data_source": "demo", "symbol": "BTC/USDT", "timeframe": "1h",
          "horizon": 1}
    kw.update(over)
    return FactorComputeIn(**kw)


def test_exchange_fetch_failure_gives_actionable_502(monkeypatch):
    """exchange 拉取抛异常 → 502 + 换源提示（此前静默失败/空表）。"""
    async def boom(body, symbol, timeframe, limit):
        raise RuntimeError("no api key")
    import backtest.data_loader as _dl
    monkeypatch.setattr(_dl, "load_klines_cached", boom)
    with pytest.raises(HTTPException) as ei:
        asyncio.run(F._load_df(_body(data_source="exchange")))
    assert ei.value.status_code == 502
    assert "demo / CSV" in ei.value.detail or "config/config.yaml" in ei.value.detail


def test_exchange_empty_data_gives_400(monkeypatch):
    """exchange 返回空 → 400（明确提示换源）。"""
    async def empty(body, symbol, timeframe, limit):
        return None
    import backtest.data_loader as _dl2
    monkeypatch.setattr(_dl2, "load_klines_cached", empty)
    with pytest.raises(HTTPException) as ei:
        asyncio.run(F._load_df(_body(data_source="exchange")))
    assert ei.value.status_code == 400


def test_compute_carries_data_source_and_note():
    """compute 响应带 data_source/data_note（demo 明确标注仅供演示）。"""
    r = asyncio.run(F.compute_factors(_body()))
    assert r["data_source"] == "demo"
    assert "演示" in r["data_note"]


def test_usage_recommended_carries_backtest_summary():
    """usage 推荐方案自带绩效摘要（页面可在部署按钮旁展示预期绩效）。"""
    r = asyncio.run(F.factor_usage(_body()))
    assert r["data_source"] == "demo" and "演示" in r["data_note"]
    rec = r.get("recommended")
    if rec:  # demo 数据可能无非中性信号 → recommended 为 None，仅在有推荐时断言
        bts = rec.get("backtest_summary")
        assert bts is not None and "total_return" in bts and "sharpe" in bts
