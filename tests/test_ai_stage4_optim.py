"""阶段四（AI 行情分析优化）回归测试。

锁定本轮改动：
A. 输入清洗/上下文构造
   - 周期缺失时"每根K线="口径一致（不再印空）
   - K 线行缺失/非数值/NaN 时显式标注，且不让 float() 抛异常拖垮解读
   - 大周期 S/R 与当前周期同窗口（SR_LOOKBACK），并在提示词里如实标注
B. 幻觉与一致性（validator 补缺口）
   - summary 引用快照中不存在/未知的指标 → 拒绝；诚实的不确定性措辞放行
   - evidence 引用白名单指标但快照缺失 → 拒绝；白名单外推导位保持兼容
   - bias=neutral 却给方向性 trade_plan → 拒绝（三价契约的方向一致性）
C. 可观测/降级
   - /ai/analyze 的 _perf 带 data_source / htf（时间戳/数据源/年龄）/ degraded
   - 上下文失败、大周期不可用、超时降级都可见
D. 评测集
   - 新检查能在 golden set 上抓住"summary 引用不存在指标"的产出
"""
import asyncio

import pytest

from ai.prompts import _snapshot_block, _htf_sr_block
from ai.validator import ValidationError, validate_ai_output
from ai.market_sr import attach_htf_sr, clear_htf_cache


# ============ A. 输入清洗 / 上下文构造 ============

def test_snapshot_block_unknown_timeframe_is_consistent():
    """周期缺失时两处都写"未知"（此前 `每根K线=` 会印空串）。"""
    block = _snapshot_block({"symbol": "BTC/USDT", "timeframe": "",
                             "candles": [], "indicators": {"close": 100.0}})
    assert "周期: 未知" in block
    assert "每根K线=未知" in block
    assert "每根K线=，" not in block


def test_snapshot_block_skips_malformed_candles_without_crashing():
    """坏 K 线行（非数值/NaN/短行）不得抛异常、不得印 None/nan。"""
    good = [[1767322800000 + i * 3600000, 100.0, 101.0, 99.0, 100.5, 1000.0]
            for i in range(8)]
    candles = [["bad-row"], [1767322800000, None, None, None, None, None],
               [1767322800000, float("nan"), 1.0, 1.0, 1.0, 1.0]] + good
    block = _snapshot_block({"symbol": "BTC/USDT", "timeframe": "1h",
                             "candles": candles, "indicators": {"close": 100.5}})
    assert "None" not in block and "nan" not in block
    assert "最近8根摘要" in block          # 只有 8 根有效行被计入
    assert "O=100.0" in block


def test_snapshot_block_all_invalid_annotates_unavailable():
    block = _snapshot_block({"symbol": "BTC/USDT", "timeframe": "1h",
                             "candles": [[1, None, None, None, None, None]],
                             "indicators": {"close": 100.5}})
    assert "最近K线数据不可用" in block
    assert "禁止编造" in block


def test_htf_block_labels_sr_window_when_different_from_fetched():
    snap = {"htf": {"timeframe": "30m", "bars": 200, "sr_bars": 120,
                    "sr": {"support": 95.0, "resistance": 108.0}}}
    block = _htf_sr_block(snap)
    assert "S/R窗口=120根" in block


def _htf_rows(n=200, base=100.0):
    import math
    rows = []
    for i in range(n):
        v = base + 6.0 * math.sin(i / 9.0)
        rows.append([1_700_000_000_000 + i * 300_000, round(v - 0.4, 2),
                     round(v + 0.8, 2), round(v - 0.8, 2), round(v + 0.2, 2), 1000])
    return rows


class _HtfEngine:
    def __init__(self, ohlcv, fail=False, exchange_id=""):
        self._ohlcv = ohlcv
        self._fail = fail
        self.exchange_id = exchange_id
        self.calls = []

    async def _fetch_vision_ohlcv(self, limit=150, symbol=None, timeframe=None):
        self.calls.append((symbol, timeframe, limit))
        if self._fail:
            raise TimeoutError("boom")
        return self._ohlcv


@pytest.fixture(autouse=True)
def _clean_htf():
    clear_htf_cache()
    yield
    clear_htf_cache()


def test_attach_htf_uses_same_sr_window_as_current_period():
    """大周期 S/R 必须与当前周期同 lookback 窗口（SR_LOOKBACK=120），
    而不是把拉到的 200 根全喂进去（否则两个周期"方法同名、窗口不同"）。"""
    from indicators.technical import SR_LOOKBACK
    eng = _HtfEngine(_htf_rows(200))
    snap = {"symbol": "ETH/USDT", "timeframe": "5m"}
    asyncio.run(attach_htf_sr(eng, snap))
    htf = snap["htf"]
    assert htf["bars"] == 200, "拉取根数如实记录"
    assert htf["sr_bars"] == SR_LOOKBACK == 120, "S/R 窗口与当前周期同源"
    assert htf["sr"]["bars"] == 120, "sr_from_ohlcv 实际只看到 120 根"


def test_attach_htf_records_source_vision():
    eng = _HtfEngine(_htf_rows(200))
    snap = {"symbol": "ETH/USDT", "timeframe": "5m"}
    asyncio.run(attach_htf_sr(eng, snap))
    assert snap["htf"]["source"] == "vision"


def test_attach_htf_records_exchange_fallback_source(monkeypatch):
    import pandas as pd
    import ai.market_sr as ms
    df = pd.DataFrame({"open": [100.0] * 200, "high": [101.0] * 200,
                       "low": [99.0] * 200, "close": [100.5] * 200,
                       "volume": [1000.0] * 200},
                      index=pd.date_range("2026-01-01", periods=200, freq="30min", tz="UTC"))

    async def _fake_load(*a, **k):
        return df

    monkeypatch.setattr(ms, "load_klines_cached", _fake_load)
    eng = _HtfEngine([], fail=True, exchange_id="okx")
    snap = {"symbol": "ETH/USDT", "timeframe": "5m"}
    asyncio.run(attach_htf_sr(eng, snap))
    assert snap["htf"]["source"] == "exchange:okx"


def test_math_analysis_htf_exposes_observability_fields():
    from ai.math_analysis import math_analysis
    rows = _htf_rows(60)
    snap = {"symbol": "ETH/USDT", "timeframe": "5m", "candles": rows,
            "closes": [c[4] for c in rows], "indicators": {"close": rows[-1][4]},
            "htf": {"timeframe": "30m", "bars": 200, "sr_bars": 120,
                    "last_ts": 1_700_000_000_000, "source": "vision",
                    "sr": {"support": 95.0, "resistance": 108.0}}}
    out = math_analysis(snap)
    htf = out["htf"]
    assert htf["last_ts"] == 1_700_000_000_000
    assert htf["source"] == "vision" and htf["bars"] == 200 and htf["sr_bars"] == 120


# ============ B. 幻觉与一致性（validator 补缺口） ============

def _base(**kw):
    d = {"regime": "震荡", "bias": "neutral", "confidence": 0.4,
         "summary": "震荡整理", "warnings": [], "signals": []}
    d.update(kw)
    return d


def _errs(data, snap):
    try:
        validate_ai_output("market_analysis", data, {"snap": snap})
        return []
    except ValidationError as e:
        return e.errors


def test_summary_citing_missing_indicator_rejected():
    """summary 引用快照中不存在的指标（快照里是"未知"）→ 拒绝。"""
    errs = _errs(_base(summary="RSI 72 明显超买，回调在即"),
                 {"indicators": {"close": 100.0}})
    assert any(e["field"] == "summary" and "不存在" in e["reason"] for e in errs), errs


def test_summary_uncertainty_phrase_not_rejected():
    """诚实的不确定性措辞（"RSI数据不足"）不是断言，不拦截。"""
    errs = _errs(_base(summary="RSI数据不足，方向不明，保持观望"),
                 {"indicators": {"close": 100.0}})
    assert not any(e["field"] == "summary" for e in errs), errs


def test_summary_citing_present_indicator_passes():
    errs = _errs(_base(summary="RSI 72 超买，但价格仍在均线上方"),
                 {"indicators": {"close": 100.0, "rsi": 72.0,
                                 "ma_fast": 99.0, "ma_slow": 98.0}})
    assert not any(e["field"] == "summary" for e in errs), errs


def test_evidence_known_name_missing_in_snapshot_rejected():
    """evidence 引用白名单指标但快照缺失（模型看到的是"未知"）→ 拒绝。"""
    errs = _errs(_base(evidence=[{"name": "bb_position", "value": 0.8}]),
                 {"indicators": {"close": 100.0}})
    assert any(e["field"] == "evidence[0]" and "未知" in e["reason"] for e in errs), errs


def test_evidence_derived_unknown_name_still_allowed():
    """白名单外的名称（推导位）保持既有兼容语义：不拦截。"""
    errs = _errs(_base(evidence=[{"name": "pivot_low", "value": 98.0}]),
                 {"indicators": {"close": 100.0}})
    assert not any(e["field"].startswith("evidence") for e in errs), errs


def test_evidence_present_but_mismatched_still_rejected():
    """既有行为不回归：引用快照存在的指标但数值编造 → 拒绝。"""
    errs = _errs(_base(evidence=[{"name": "rsi", "value": 99.0}]),
                 {"indicators": {"close": 100.0, "rsi": 55.0}})
    assert any("不一致" in e["reason"] for e in errs), errs


def test_neutral_bias_with_directional_trade_plan_rejected():
    """bias=neutral 却给方向性三价方案 → 拒绝（历史样本 #71 实证）。"""
    data = _base(bias="neutral", confidence=0.45,
                 trade_plan={"side": "long", "entry": 100.0, "stop_loss": 99.0,
                             "take_profit": 103.0, "win_rate": 0.55})
    errs = _errs(data, {"indicators": {"close": 100.0}})
    assert any(e["field"] == "trade_plan" and "neutral" in e["reason"] for e in errs), errs


def test_neutral_bias_without_trade_plan_passes():
    errs = _errs(_base(bias="neutral", confidence=0.45),
                 {"indicators": {"close": 100.0}})
    assert errs == []


def test_full_valid_output_still_passes_after_new_checks():
    """完整合法输出（summary 引用真实指标 + 方向性方案 + evidence）不回归。"""
    data = {"regime": "趋势", "bias": "long", "confidence": 0.7,
            "summary": "价格站上 MA10，RSI 55 中性偏强，突破前高后回踩确认",
            "warnings": [], "signals": ["回踩 100.5 做多，止损 99.0，目标 103.0"],
            "trade_plan": {"side": "long", "entry": 100.5, "stop_loss": 99.0,
                           "take_profit": 103.0, "win_rate": 0.55},
            "evidence": [{"name": "rsi", "value": 55.0},
                         {"name": "ma_fast", "value": 100.0}]}
    snap = {"indicators": {"close": 100.5, "ma_fast": 100.0, "ma_slow": 98.0,
                           "rsi": 55.0}}
    assert _errs(data, snap) == []


# ============ C. 可观测 / 降级（/ai/analyze） ============

import web.api.ai as ai_api  # noqa: E402


class _FakeAnalyst:
    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls = 0

    async def analyze(self, snap, position=0.0, recent_trades=None):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        return {"bias": "neutral", "confidence": 0.45, "summary": "x"}


def _fresh_snap(symbol="BTC/USDT", timeframe="1h", n=150):
    import time as _t
    last = int(_t.time() * 1000)
    base = last - n * 3600_000
    candles = [[base + i * 3600_000, 100.0, 101.0, 99.0, 100.0 + i * 0.01, 10.0]
               for i in range(n)]
    return {"symbol": symbol, "timeframe": timeframe, "candles": candles,
            "closes": [c[4] for c in candles], "indicators": {"rsi": 55.0}}


class _AnalyzeEngine:
    def __init__(self, snap=None, ctx_boom=False, htf_fail=False):
        self.symbol = "BTC/USDT"
        self.timeframe = "1h"
        self.hub = None
        self.exchange_id = ""
        self.analyst = _FakeAnalyst()
        self.snap = snap or _fresh_snap()
        self.ctx_boom = ctx_boom
        self.htf_fail = htf_fail

    async def _current_snapshot(self):
        return self.snap

    async def _fetch_vision_ohlcv(self, limit=150, symbol=None, timeframe=None):
        if self.htf_fail and timeframe and timeframe != self.snap.get("timeframe"):
            return []
        return [[int(c[0]), c[1], c[2], c[3], c[4], c[5]] for c in self.snap["candles"]]

    async def _analysis_context(self, snap):
        if self.ctx_boom:
            raise RuntimeError("exchange down")
        return 0.0, []


@pytest.fixture(autouse=True)
def _clean_cache():
    ai_api._ANALYZE_CACHE.clear()
    yield
    ai_api._ANALYZE_CACHE.clear()


@pytest.fixture(autouse=True)
def _stub_math(monkeypatch):
    monkeypatch.setattr(ai_api, "_math_analysis", lambda snap: {"trend": "up"})


@pytest.mark.asyncio
async def test_perf_has_data_source_and_htf_observability():
    r = await ai_api.analyze_now({}, engine=_AnalyzeEngine())
    perf = r["result"]["_perf"]
    assert perf["data_source"] == "engine"
    assert perf["htf"]["timeframe"] == "2h"       # 1h 的大周期
    assert perf["htf"]["source"] == "vision"
    assert perf["htf"]["last_ts"] > 0 and perf["htf"]["age_sec"] >= 0
    assert perf["degraded"] == []


@pytest.mark.asyncio
async def test_perf_marks_context_unavailable():
    r = await ai_api.analyze_now({}, engine=_AnalyzeEngine(ctx_boom=True))
    assert "context_unavailable" in r["result"]["_perf"]["degraded"]


@pytest.mark.asyncio
async def test_perf_marks_htf_unavailable():
    r = await ai_api.analyze_now({}, engine=_AnalyzeEngine(htf_fail=True))
    perf = r["result"]["_perf"]
    assert perf["htf"] is None
    assert "htf_unavailable" in perf["degraded"]


@pytest.mark.asyncio
async def test_cache_hit_preserves_observability_fields():
    eng = _AnalyzeEngine()
    r1 = await ai_api.analyze_now({}, engine=eng)
    r2 = await ai_api.analyze_now({}, engine=eng)
    perf2 = r2["result"]["_perf"]
    assert perf2["cached"] is True
    assert perf2["htf"]["timeframe"] == r1["result"]["_perf"]["htf"]["timeframe"]
    assert perf2["degraded"] == []


@pytest.mark.asyncio
async def test_llm_timeout_message_names_degradation_path(monkeypatch):
    monkeypatch.setattr(ai_api, "_ANALYZE_LLM_TIMEOUT", 0.15)
    eng = _AnalyzeEngine()
    eng.analyst = _FakeAnalyst(delay=1.0)
    with pytest.raises(Exception) as ei:
        await ai_api.analyze_now({}, engine=eng)
    detail = str(getattr(ei.value, "detail", ei.value))
    assert "超时" in detail
    assert "数学结论" in detail, "超时降级应说明程序数学结论仍可参考"


# ============ D. 评测集（golden set） ============

def test_evals_catches_summary_hallucination():
    """golden set（快照只有 close）上，summary 引用 RSI 的产出通过率应为 0。"""
    from ai.evals import evaluate_prompt, GOLDEN_SET

    def produce(snap):
        return {"regime": "震荡", "bias": "neutral", "confidence": 0.4,
                "summary": "RSI 72 超买，等待回落", "signals": []}

    m = evaluate_prompt(produce)
    assert m["cases"] == len(GOLDEN_SET)
    assert m["validator_pass_rate"] == 0.0


def test_evals_clean_output_still_passes():
    from ai.evals import evaluate_prompt

    def produce(snap):
        return {"regime": "震荡", "bias": "neutral", "confidence": 0.4,
                "summary": "区间震荡，等待方向选择", "signals": []}

    m = evaluate_prompt(produce)
    assert m["validator_pass_rate"] == 1.0
