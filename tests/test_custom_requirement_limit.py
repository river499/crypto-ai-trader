"""Round 3 回归：`custom_requirement` 自由文本必须**限长**且**明说**。

修复前：1:1 原样进提示词（实测 10 万字输入 → 10.6 万字提示词，基线 6.2k），
而它头上挂着"必须严格执行" ⇒ 一段粘贴长文会盖过行情快照/参数/规则，
设计质量直接崩（用户感受即"AI 设计的策略明显不合理"），也白烧 token。
同文件对 Pine 代码本就有 `code[:4000]`，此处是遗漏。
"""
from __future__ import annotations

from ai.prompts import _CUSTOM_REQ_MAX, design_strategy_messages
from ai.strategy_designer import design_executor_catalog

SNAP = {"symbol": "BTC/USDT", "timeframe": "1h", "price": 100.0,
        "candles": [[1767322800000 + i * 3600000, 100.0, 101.0, 99.0, 100.5, 1000.0]
                    for i in range(30)],
        "indicators": {"close": 100.5, "ma_fast": 100.0, "ma_slow": 99.0}}


def _prompt(req: str) -> str:
    return "\n".join(m["content"] for m in design_strategy_messages(
        SNAP, [], executor_catalog=design_executor_catalog(), custom_requirement=req))


def test_short_requirement_is_kept_verbatim():
    text = _prompt("只做多、不加仓、止损 1.5%")
    assert "只做多、不加仓、止损 1.5%" in text
    assert "节选" not in text


def test_long_requirement_is_capped():
    base = len(_prompt(""))
    grown = len(_prompt("买" * 100_000)) - base
    assert grown < _CUSTOM_REQ_MAX + 200, f"提示词多出 {grown} 字（上限 {_CUSTOM_REQ_MAX}）"


def test_truncation_is_disclosed_in_prompt():
    """不许静默丢弃用户输入：提示词里要说明这是节选、原文多少字。"""
    text = _prompt("买" * (_CUSTOM_REQ_MAX + 500))
    assert "节选" in text and str(_CUSTOM_REQ_MAX + 500) in text


def test_boundary_exactly_at_limit_is_not_truncated():
    text = _prompt("买" * _CUSTOM_REQ_MAX)
    assert "节选" not in text
    assert "买" * _CUSTOM_REQ_MAX in text


def test_blank_requirement_adds_no_block():
    assert "用户自定义要求" not in _prompt("   ")
