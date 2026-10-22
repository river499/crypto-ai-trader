"""回归：参数取值非法（不在 schema choices 内）必须**可见**（B5 静默失败红线）。

2026-10-22 复盘发现：`base.update_params` 的 choices 分支只追加 `param_warnings`、
**不打日志** ⇒ 用户设错值时界面无任何提示，实际跑默认值。
实测：`ai_trader` 的 `mode` 传 `"ai_light"`（合法值 light/trend/grid/martin）
⇒ 静默退回 `auto`，4 组回测结果完全相同，一度误判"限价功能没生效"。
"""
import logging

from strategies import get_strategy


def test_invalid_choice_is_recorded_in_param_warnings():
    st = get_strategy("ai_trader")
    st.update_params({"mode": "ai_light"})       # 非法取值（合法：light/trend/grid/martin）
    warns = " ".join(getattr(st, "param_warnings", []) or [])
    assert "mode" in warns, "非法取值必须记入 param_warnings（供界面提示）"
    # 关键：实际生效的仍是默认值（未被非法值污染）
    assert st.params.get("mode") in ("auto", "light", "trend", "grid", "martin")


def test_invalid_choice_emits_log_warning(caplog):
    """必须打日志（与"未知键"分支对齐）—— 否则运维/日志里看不到。"""
    st = get_strategy("ai_trader")
    with caplog.at_level(logging.WARNING, logger="crypto_ai_trader.strategies.base"):
        st.update_params({"mode": "definitely_not_a_mode"})
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "mode" in text, f"非法取值必须打 WARNING 日志，实际日志：{text!r}"


def test_invalid_choice_does_not_change_effective_value():
    """非法取值 ⇒ 保持原值（不是默认值，也不是非法值）。"""
    st = get_strategy("ai_trader")
    st.update_params({"mode": "trend"})
    st.update_params({"mode": "bogus"})
    assert st.params.get("mode") == "trend", "非法取值不得改变已生效的合法取值"


def test_valid_choices_still_work():
    st = get_strategy("ai_trader")
    for m in ("light", "trend", "grid", "martin", "auto"):
        st.update_params({"mode": m})
        assert st.params.get("mode") == m
