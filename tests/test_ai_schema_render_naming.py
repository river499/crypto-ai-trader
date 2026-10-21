"""Round 3 回归：schema 契约 / 缺失值渲染 / 命名单一事实源。

对应三个被探针实测确认后修复的缺陷：
  · `STRATEGY_DESIGN` 声明 `additionalProperties: false` 却没有 `executor`
    （而校验器要求它 —— 开启 `ai_use_json_schema` 后该 schema 会作为
    `response_format=json_schema` 发出，schema 与 prompt/校验器自相矛盾）
  · 实盘增量指标没有 bb_position/bb_width/ma_slope ⇒ 提示词恒有 2 行渲染出字面量 `None`
  · `sanitize_name` 有两份实现（空输入 `"ai_strategy"` vs `""`）
"""
from __future__ import annotations

import pytest

from ai.prompts import _snapshot_block, _val
from ai.schemas import (FEATURE_SCHEMAS, STRATEGY_DESIGN, STRATEGY_ITERATE,
                        _STRATEGY_BASE)
from ai.strategy_designer import sanitize_name
from web.api.strategy_repo import _sanitize_name

# ---------- schema 契约 ----------

DESIGN_SAMPLE = {"name": "ai_x", "title": "t", "description": "d", "logic": "l",
                 "executor": "dual_ma", "params": {"fast_period": 10},
                 "risk_tips": [], "pine_code": ""}


def test_design_schema_declares_executor():
    assert "executor" in STRATEGY_DESIGN["properties"]
    assert "executor" in STRATEGY_DESIGN["required"]
    assert STRATEGY_DESIGN["additionalProperties"] is False


def test_iterate_schema_does_not_declare_executor():
    """迭代的 executor 取自父代，不由 AI 决定。"""
    assert "executor" not in STRATEGY_ITERATE["properties"]


def test_design_sample_conforms_to_design_schema():
    props = STRATEGY_DESIGN["properties"]
    assert [k for k in STRATEGY_DESIGN["required"] if k not in DESIGN_SAMPLE] == []
    assert [k for k in DESIGN_SAMPLE if k not in props] == []


def test_schemas_do_not_share_property_dicts():
    """`dict(_STRATEGY_BASE)` 是浅拷贝：共享 properties 会让改动互相污染。"""
    assert STRATEGY_DESIGN["properties"] is not _STRATEGY_BASE["properties"]
    assert STRATEGY_ITERATE["properties"] is not _STRATEGY_BASE["properties"]
    STRATEGY_DESIGN["properties"]["__probe__"] = {"type": "string"}
    try:
        assert "__probe__" not in STRATEGY_ITERATE["properties"]
        assert "__probe__" not in _STRATEGY_BASE["properties"]
    finally:
        del STRATEGY_DESIGN["properties"]["__probe__"]


def test_feature_schemas_keeps_design_entry():
    assert FEATURE_SCHEMAS["strategy_design"] is STRATEGY_DESIGN


# ---------- 缺失值渲染 ----------

@pytest.mark.parametrize("v,want", [
    (None, "未知"), (float("nan"), "未知"), (float("inf"), "未知"),
    (1.5, "1.5"), (2, "2"), (True, "True"),
])
def test_val_renders_missing_as_unknown(v, want):
    assert _val(v) == want


def test_val_applies_suffix_only_to_real_numbers():
    assert _val(2.0, "%") == "2.0%"
    assert _val(None, "%") == "未知"


def test_snapshot_block_never_prints_literal_none():
    """活口径（增量指标）缺 bb_position/bb_width/ma_slope，此前会打印 `None`。"""
    live_ind = {"close": 100.5, "ma_fast": 100.0, "ma_slow": 99.0, "macd": 1.5,
                "macd_signal": 1.2, "macd_hist": 0.6, "rsi": 55.0, "bb_upper": 101.0,
                "bb_mid": 100.0, "bb_lower": 99.0, "atr_pct": 1.05,
                "volume": 1234.0, "vol_ratio": 1.2}
    candles = [[1767322800000 + i * 3600000, 100.0, 101.0, 99.0, 100.5, 1000.0]
               for i in range(30)]
    block = _snapshot_block({"symbol": "BTC/USDT", "timeframe": "1h",
                             "candles": candles, "indicators": live_ind})
    assert "None" not in block
    assert "未知" in block


def test_snapshot_block_keeps_real_values():
    full = {"close": 100.5, "ma_fast": 100.0, "ma_slow": 99.0, "macd": 1.5,
            "macd_signal": 1.2, "macd_hist": 0.6, "rsi": 55.0, "bb_upper": 101.0,
            "bb_mid": 100.0, "bb_lower": 99.0, "bb_position": 0.75, "bb_width": 2.0,
            "atr_pct": 1.05, "ma_slope": 0.3, "volume": 1234.0, "vol_ratio": 1.2}
    block = _snapshot_block({"symbol": "BTC/USDT", "timeframe": "1h", "candles": [],
                             "indicators": full})
    assert "未知" not in block and "None" not in block
    assert "0.75" in block and "1.05" in block


# ---------- 命名单一事实源 ----------

@pytest.mark.parametrize("raw", ["My Strategy!", "  Dual-MA v2  ", "a" * 60,
                                 "已经_中文", "ok_name", "!!!", "A"])
def test_name_sanitizers_agree(raw):
    assert sanitize_name(raw) == _sanitize_name(raw)


def test_name_sanitizers_differ_only_by_explicit_empty_fallback():
    assert sanitize_name("") == "ai_strategy"   # 设计通道兜底
    assert _sanitize_name("") == ""             # 策略库保留空串，其 400 守卫依赖这个语义
