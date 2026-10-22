"""回归：AI **弃权（abstain）**的统计口径（2026-10-22）。

问题：低置信度时 `_regime_to_mode` 返回 None ⇒ `agree=None` ⇒ 该样本被
**排除在分母外** ⇒ 一致率只统计"AI 敢表态"的样本，天然偏高 ⇒
误导"AI 有无增量"的判断。实测 DB 里只有 1 条样本且 `agree=null`（不可比）。

修法：
- 低置信度返回显式 `ABSTAIN`（不是 None，也不是任何模式建议）；
- `ABSTAIN` 计为**不一致**（agree=False）⇒ 计入分母；
- 只有"规则口径也拿不到"（rules_mode is None）才是真正的不可比。
"""
import pytest

from engine.ai_linkage import AILinkage


class _FakeDB:
    def __init__(self):
        self.kv = {}

    async def kv_json_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_json_set(self, key, obj):
        self.kv[key] = obj


def _snap():
    return {"symbol": "BTC/USDT", "price": 100.0, "indicators": {}}


def test_abstain_constant_value():
    assert AILinkage.ABSTAIN == "abstain"


def test_low_confidence_returns_abstain_not_none():
    assert AILinkage._regime_to_mode("range", "neutral", 0.1) == AILinkage.ABSTAIN
    assert AILinkage._regime_to_mode("trend", "long", 0.2) == AILinkage.ABSTAIN


def test_abstain_is_not_a_mode_suggestion():
    """弃权**不得**等于任何真实模式（否则会被当成"建议了 light"）。"""
    from strategies import get_strategy
    real = set(get_strategy("ai_trader").param_schema.get("mode", {}).get("choices", []))
    assert AILinkage.ABSTAIN not in real


def test_high_confidence_still_maps_to_real_modes():
    assert AILinkage._regime_to_mode("range", "neutral", 0.8) == "light"
    assert AILinkage._regime_to_mode("trend", "long", 0.8) == "trend"


@pytest.mark.asyncio
async def test_abstain_is_counted_as_disagreement():
    link = AILinkage(_FakeDB(), None)
    latest = await link.record(_snap(), {"regime": "range", "confidence": 0.1})
    assert latest["ai_mode"] == AILinkage.ABSTAIN
    assert latest["agree"] is False, "弃权必须算不一致（不能是 None/不可比）"


@pytest.mark.asyncio
async def test_abstain_enters_comparable_denominator():
    link = AILinkage(_FakeDB(), None)
    for i in range(3):
        await link.record(_snap(), {"regime": "range", "confidence": 0.1 + i * 0.01})
    st = link.state()
    assert st["comparable"] == 3, f"弃权样本必须计入分母，实际 {st['comparable']}"
    assert st["samples"] == 3
    assert st["agreement"] == 0.0, "全是弃权 ⇒ 一致率 0"


@pytest.mark.asyncio
async def test_rules_mode_missing_is_still_incomparable():
    """规则口径也拿不到 ⇒ 真正的不可比（agree=None，不进分母）。"""
    link = AILinkage(_FakeDB(), None)
    # 让 _rules_mode 失败 ⇒ 返回 None
    link._rules_mode = lambda snap: None
    latest = await link.record(_snap(), {"regime": "range", "confidence": 0.9})
    assert latest["agree"] is None, "规则口径缺失时不可比"
    st = link.state()
    assert st["comparable"] == 0
