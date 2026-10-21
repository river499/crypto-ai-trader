"""AI 行情分析：大一级周期支撑/阻力（2026-10）。

用户需求：行情分析需包含 **当前周期 + 大周期** 的支撑压力位置。
- 当前周期 S/R：快照 indicators.sr（既有，_sr_pa_block 渲染）。
- 大周期 S/R：新增 —— /ai/analyze 另拉大一级周期 K 线（higher_timeframe）→
  indicators.technical.sr_from_ohlcv → snap["htf"] → 提示词新增【大周期关键位】块。
本测试锁住：周期映射 / S/R 计算包装 / 提示词渲染 / 端点附加逻辑（含失败降级）。
"""
import asyncio
import math

import pytest

from ai.market_sr import clear_htf_cache
from ai.prompts import _htf_sr_block, market_analysis_messages
from backtest.data_loader import higher_timeframe
from indicators.technical import sr_from_ohlcv
from web.api.ai import _attach_htf_sr


@pytest.fixture(autouse=True)
def _clean_htf_cache():
    """大周期结果有进程内 TTL 缓存：用例间必须清空，否则后者会命中前者的缓存。"""
    clear_htf_cache()
    yield
    clear_htf_cache()


# ---------- 大一级周期映射 ----------

def test_higher_timeframe_mapping():
    # 2026-10-18 用户口径：大周期用 30m / 1h 档
    assert higher_timeframe("5m") == "30m"
    assert higher_timeframe("15m") == "30m"
    assert higher_timeframe("30m") == "1h"
    assert higher_timeframe("1h") == "2h"    # ≥1h 仍走标准阶梯
    assert higher_timeframe("1d") == "3d"
    assert higher_timeframe("1w") == "1M"
    assert higher_timeframe("1M") == "1M", "已是最大周期：原样返回（调用方据此跳过）"
    assert higher_timeframe("xyz") == "2h", "未知周期按 1h 起算 → 2h"


# ---------- sr_from_ohlcv 包装 ----------

def _ohlcv(n=200, base=100.0, amp=6.0):
    """正弦振荡 + 两个明确的摆动带，保证能聚类出支撑/阻力。"""
    rows = []
    for i in range(n):
        v = base + amp * math.sin(i / 9.0) + 0.3 * math.sin(i / 3.0)
        o = v - 0.4
        h = v + 0.8
        lo = v - 0.8
        c = v + 0.2
        rows.append([1_700_000_000_000 + i * 300_000, round(o, 2), round(h, 2),
                     round(lo, 2), round(c, 2), 1000])
    return rows


def test_sr_from_ohlcv_structure():
    sr = sr_from_ohlcv(_ohlcv())
    for k in ("support", "resistance", "support_levels", "resistance_levels",
              "close", "bars", "distance_to_support", "distance_to_resistance"):
        assert k in sr, f"缺 {k}"
    assert sr["bars"] == 200
    assert math.isclose(sr["close"], _ohlcv()[-1][4], abs_tol=0.01)
    # 最少要识别出一侧关键位（正弦振荡有稳定摆动带）
    assert sr["support"] is not None or sr["resistance"] is not None


def test_sr_from_ohlcv_short_input():
    sr = sr_from_ohlcv(_ohlcv(n=8))
    assert sr["support"] is None and sr["resistance"] is None
    assert sr["bars"] == 8
    # 自审核 P3-1：不足分支必须与全量分支同构（直取键不得 KeyError）
    for k in ("broken_resistance", "at_support", "at_resistance",
              "distance_to_support", "distance_to_resistance"):
        assert k in sr, f"不足分支缺 {k}"


# ---------- 提示词块 ----------

def test_htf_sr_block_absent_when_no_htf():
    assert _htf_sr_block({"indicators": {}}) == ""


def test_htf_sr_block_renders_levels():
    snap = {"htf": {"timeframe": "15m", "bars": 200,
                    "sr": {"support": 99.0, "resistance": 105.0,
                           "support_levels": [99.0, 97.5],
                           "resistance_levels": [105.0, 107.0],
                           "distance_to_support": 0.01,
                           "distance_to_resistance": 0.05}}}
    block = _htf_sr_block(snap)
    assert "大周期" in block and "15m" in block and "99.0" in block and "105.0" in block


def test_htf_sr_block_no_levels_no_hallucination():
    snap = {"htf": {"timeframe": "1h", "bars": 30,
                    "sr": {"support": None, "resistance": None, "close": 100.0}}}
    block = _htf_sr_block(snap)
    assert "未识别出明确支撑/阻力" in block
    assert "禁止引用" in block


def test_market_analysis_messages_include_htf_block():
    snap = {
        "symbol": "ETH/USDT", "timeframe": "5m",
        "candles": _ohlcv(n=30), "closes": [c[4] for c in _ohlcv(n=30)],
        "indicators": {"close": 100.0},
        "htf": {"timeframe": "15m", "bars": 200,
                "sr": {"support": 98.0, "resistance": 106.0}},
    }
    msgs = market_analysis_messages(snap, position=0.0, recent_trades=[])
    texts = "".join(m["content"] for m in msgs)
    assert "【大周期关键位】" in texts
    assert "15m" in texts and "98.0" in texts


# ---------- 端点附加逻辑（含失败降级） ----------

class _FakeEngine:
    def __init__(self, ohlcv, fail=False):
        self._ohlcv = ohlcv
        self._fail = fail
        self.calls = []

    async def _fetch_vision_ohlcv(self, limit=150, symbol=None, timeframe=None):
        self.calls.append((symbol, timeframe, limit))
        if self._fail:
            raise TimeoutError("boom")
        return self._ohlcv


def test_attach_htf_sr_sets_snap():
    eng = _FakeEngine(_ohlcv(n=200))
    snap = {"symbol": "ETH/USDT", "timeframe": "5m"}
    asyncio.run(_attach_htf_sr(eng, snap))
    htf = snap.get("htf")
    assert htf is not None and htf["timeframe"] == "30m", "5m 的大周期按用户口径取 30m"
    assert htf["bars"] == 200 and htf["last_ts"] > 0
    assert htf["sr"]["support"] is not None or htf["sr"]["resistance"] is not None
    assert ("ETH/USDT", "30m", 200) in eng.calls


def test_attach_htf_sr_degrades_on_failure():
    """拉取失败 ⇒ 不设 htf、不抛异常（大周期是增强，不能拖垮分析）。"""
    eng = _FakeEngine([], fail=True)
    snap = {"symbol": "ETH/USDT", "timeframe": "5m"}
    asyncio.run(_attach_htf_sr(eng, snap))
    assert "htf" not in snap


def test_attach_htf_sr_skips_at_max_timeframe():
    eng = _FakeEngine(_ohlcv(n=50))
    snap = {"symbol": "ETH/USDT", "timeframe": "1M"}
    asyncio.run(_attach_htf_sr(eng, snap))
    assert "htf" not in snap and eng.calls == [], "已是最大周期不得拉取"


def test_attach_htf_sr_cache_reuses_without_network():
    """自审核 P2-1：TTL 内重复附加命中缓存，不得再发网络请求。"""
    data = _ohlcv(n=200)
    eng1 = _FakeEngine(data)
    eng2 = _FakeEngine(data)
    snap1 = {"symbol": "BTC/USDT", "timeframe": "5m"}
    snap2 = {"symbol": "BTC/USDT", "timeframe": "5m"}
    asyncio.run(_attach_htf_sr(eng1, snap1))
    assert len(eng1.calls) == 1
    asyncio.run(_attach_htf_sr(eng2, snap2))
    assert eng2.calls == [], "缓存命中不得重复网络拉取"
    assert snap2["htf"]["last_ts"] == snap1["htf"]["last_ts"]


# ---------- 前端展示用的 _math.htf 段 ----------

def _math_snap(with_htf: bool) -> dict:
    rows = _ohlcv(n=60)
    snap = {"symbol": "ETH/USDT", "timeframe": "5m", "candles": rows,
            "closes": [c[4] for c in rows], "indicators": {"close": rows[-1][4]}}
    if with_htf:
        snap["htf"] = {"timeframe": "30m", "bars": 200,
                       "sr": {"support": 95.0, "resistance": 108.0}}
    return snap


def test_math_analysis_exposes_htf_levels_for_frontend():
    from ai.math_analysis import math_analysis
    out = math_analysis(_math_snap(True))
    assert out, "数学分析不应为空（输入足够）"
    htf = out.get("htf")
    assert htf is not None and htf["timeframe"] == "30m"
    assert htf["support"] == 95.0 and htf["resistance"] == 108.0


def test_math_analysis_htf_none_without_htf():
    from ai.math_analysis import math_analysis
    out = math_analysis(_math_snap(False))
    assert out and out.get("htf") is None, "无大周期数据时前端不渲染"
