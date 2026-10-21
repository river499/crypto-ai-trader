"""Round 3 回归：网格扫描候选必须**按 schema 钳制并去重**。

修复前：候选按 ±20% 生成、**不看 min/max** ⇒ 越界候选被 `update_params` 悄悄钳制，
导致 ① **报的 ≠ 测的**（`best["params"]` 是越界原值，回测实际用钳制值）；
② 钳制后**重复候选**被反复回测（白烧算力）。
"""
from __future__ import annotations


from strategies import get_strategy
from web.api.ai import _grid_candidates

PA = get_strategy("price_action").param_schema


def _keys(cands: list[dict]) -> set[tuple]:
    return {tuple(sorted((k, str(v)) for k, v in c.items())) for c in cands}


def test_candidates_are_clamped_into_schema_range():
    """volume_confirm 中心 0.5（min=0.5）⇒ 0.4 必须被钳到 0.5，不得越界。"""
    cands, clamped, dupes = _grid_candidates({"volume_confirm": 0.5}, PA)
    assert all(c["volume_confirm"] >= PA["volume_confirm"]["min"] for c in cands)
    assert all(c["volume_confirm"] <= PA["volume_confirm"]["max"] for c in cands)
    assert clamped >= 1 and dupes >= 1          # 0.4→0.5 与中心重复


def test_rsi_ob_clamped_and_deduped():
    cands, clamped, dupes = _grid_candidates({"rsi_ob": 61}, PA)
    vals = sorted(c["rsi_ob"] for c in cands)
    assert min(vals) >= PA["rsi_ob"]["min"]      # 48.8 → 60
    assert len(vals) == len(set(vals)) == len(cands) - (len(cands) - len(vals))


def test_no_duplicate_candidates_ever():
    cands, _, _ = _grid_candidates({"volume_confirm": 0.5, "rsi_ob": 61, "size_pct": 1.0}, PA)
    assert len(_keys(cands)) == len(cands), "存在重复候选（会被重复回测）"


def test_in_range_center_is_untouched_and_keeps_three_way():
    cands, clamped, dupes = _grid_candidates({"size_pct": 0.5}, PA)
    assert clamped == 0 and dupes == 0
    assert sorted(c["size_pct"] for c in cands) == [0.4, 0.5, 0.6]


def test_non_numeric_params_are_not_perturbed():
    cands, _, _ = _grid_candidates({"mode": "pullback", "use_sr_stop": True}, PA)
    assert cands == [{"mode": "pullback", "use_sr_stop": True}]


def test_bool_is_not_treated_as_number():
    """isinstance(True, int) 为真 —— 不得把布尔当数值做 ±20%（会得到 True ± 0.2）。"""
    cands, _, _ = _grid_candidates({"use_sr_stop": True}, PA)
    assert cands == [{"use_sr_stop": True}]


def test_empty_center_yields_single_empty_candidate():
    cands, clamped, dupes = _grid_candidates({}, PA)
    assert cands == [{}] and clamped == 0 and dupes == 0


def test_unknown_key_is_stepped_but_not_clamped():
    """schema 里没有的键：仍做 ±20% 步进，但**不做范围钳制**（无从得知范围）。

    生产路径上未知键到不了这里（注册/校验漏斗已拒），此处只锁定"不崩、不瞎猜范围"。
    """
    cands, clamped, dupes = _grid_candidates({"unknown_key": 1.0}, PA)
    assert sorted(c["unknown_key"] for c in cands) == [0.8, 1.0, 1.2]
    assert clamped == 0 and dupes == 0
