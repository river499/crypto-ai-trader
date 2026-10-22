"""AI 一致率的统计判定（item 3）。

背景：一致率此前是**裸比率**——n=3 时 100% 与 n=300 时 100% 完全不同，
直接展示会误导决策。⇒ 补 Wilson 置信区间 + 样本充分性/显著性判定。
"""
import pytest

from engine.ai_linkage import MIN_COMPARABLE, _agreement_stats, _wilson_ci


def test_wilson_ci_basic_properties():
    lo, hi = _wilson_ci(50, 100)
    assert lo < 0.5 < hi, "50/100 的区间应跨过 0.5"
    lo2, hi2 = _wilson_ci(100, 100)
    assert lo2 > 0.5, "100% 时下界应高于 0.5"
    assert hi2 == pytest.approx(1.0), "100% 时上界应≈1.0（浮点误差容忍）"
    lo3, hi3 = _wilson_ci(0, 100)
    assert hi3 < 0.5, "0% 时上界应低于 0.5"


def test_wilson_ci_wider_for_small_n():
    lo_s, hi_s = _wilson_ci(3, 3)
    lo_l, hi_l = _wilson_ci(300, 300)
    assert (hi_s - lo_s) > (hi_l - lo_l), "小样本区间必须更宽"


def test_wilson_ci_zero_n():
    assert _wilson_ci(0, 0) == (0.0, 1.0)


def test_no_samples_gives_no_conclusion():
    st = _agreement_stats(0, 0)
    assert st["significant"] is None
    assert st["rate"] is None
    assert "暂无可比样本" in st["verdict"]


def test_insufficient_samples_refuses_to_conclude():
    """3/3 = 100% 也不能下结论（区间跨过 50%）。"""
    st = _agreement_stats(3, 3)
    assert st["significant"] is None
    assert st["ci"][0] < 0.5 < st["ci"][1]
    assert "样本不足" in st["verdict"]


def test_sufficient_samples_significant_high():
    st = _agreement_stats(30, 30)
    assert st["n"] >= MIN_COMPARABLE
    assert st["significant"] is True
    assert "显著高于" in st["verdict"]


def test_sufficient_samples_no_difference():
    st = _agreement_stats(15, 30)
    assert st["significant"] is False
    assert "无显著差异" in st["verdict"]


def test_sufficient_samples_significant_low():
    st = _agreement_stats(20, 100)
    assert st["significant"] is False
    assert st["ci"][1] < 0.5
    assert "显著低于" in st["verdict"]


def test_state_exposes_statistics():
    """state() 必须把区间与判定一起给前端（否则等于没做）。"""
    from engine.ai_linkage import AILinkage

    class _DB:
        def __init__(self):
            self.kv = {}

        def kv_json_get(self, key, default=None):
            return self.kv.get(key, default)

        def kv_json_set(self, key, value):
            self.kv[key] = value

    link = AILinkage(_DB(), None)
    st = link.state()
    assert "agreement_ci" in st
    assert "significance" in st
    assert st["significance"]["n"] == 0
