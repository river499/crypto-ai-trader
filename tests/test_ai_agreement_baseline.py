"""回归：一致率的零假设基线改为**多数类**（比"随机 50%"严格）。

为什么：AI 的 regime→mode 映射与规则口径**共享趋势强度/带宽阈值** ⇒ 两者在多数
行情下本就同源。若用"随机 50%"作零假设，会把"两个同源规则碰巧一致"算成 AI 的功劳。
多数类基线（"AI 永远猜规则最常给的那个模式"）是更公平也更严格的零假设。
"""
import pytest

from engine.ai_linkage import _agreement_stats, _majority_baseline


def test_majority_baseline_is_most_common_rules_mode():
    modes = ["trend"] * 20 + ["grid"] * 5 + ["light"] * 3
    assert _majority_baseline(modes) == pytest.approx(20 / 28)


def test_majority_baseline_falls_back_to_random_for_small_samples():
    """样本太少时分布噪声大 ⇒ 退回 0.5（避免用 2 条样本算出 100% 基线）。"""
    assert _majority_baseline(["trend", "grid"]) == 0.5
    assert _majority_baseline([]) == 0.5
    assert _majority_baseline([None, None]) == 0.5


def test_majority_baseline_ignores_none_modes():
    modes = ["trend"] * 10 + [None] * 5
    assert _majority_baseline(modes) == pytest.approx(1.0)


def test_majority_baseline_is_stricter_than_random():
    """同一一致率下，多数类基线更高 ⇒ 判定更严格（可能从"显著"变成"无差异"）。"""
    # 一致率 70%，n=100：随机基线下显著高于 50%
    rand = _agreement_stats(70, 100, baseline=0.5, baseline_kind="random")
    assert rand["significant"] is True
    # 多数类基线 71% ⇒ 区间 [61%, 78%] 跨过 71% ⇒ 不显著
    maj = _agreement_stats(70, 100, baseline=0.71, baseline_kind="majority")
    assert maj["significant"] is False
    assert "多数类基线" in maj["verdict"]


def test_stats_reports_baseline_kind_and_value():
    st = _agreement_stats(50, 100, baseline=0.6, baseline_kind="majority")
    assert st["baseline"] == pytest.approx(0.6)
    assert st["baseline_kind"] == "majority"
    assert "多数类基线 60%" in st["verdict"]


def test_state_uses_majority_baseline_when_enough_samples():
    """state() 的判定要用多数类基线（不是随机 50%）。"""
    from engine.ai_linkage import AILinkage

    class _DB:
        def __init__(self):
            self.kv = {}

        def kv_json_get(self, key, default=None):
            return self.kv.get(key, default)

        def kv_json_set(self, key, value):
            self.kv[key] = value

    link = AILinkage(_DB(), None)
    # 造 40 条：规则多给 trend，AI 多数时候也说 trend
    link.attribution = [
        {"ts": 0, "symbol": "BTC/USDT", "ai_mode": "trend",
         "rules_mode": "trend" if i < 30 else "grid",
         "agree": True if i < 28 else False, "conf": 0.6}
        for i in range(40)
    ]
    st = link.state()
    assert st["significance"]["baseline_kind"] == "majority"
    assert st["significance"]["baseline"] > 0.5, "多数类基线应高于 50%"
