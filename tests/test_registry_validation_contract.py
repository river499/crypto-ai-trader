"""Round 3 回归：动态策略注册漏斗的校验、schema 别名与报错保真。

修复前：
  · 漏斗只校验 executor/params —— `param_schema` 非 dict 时 `list_strategies()`
    的 `dict(spec.get("param_schema", {}))` 抛 ValueError ⇒ 策略列表 500
  · `setdefault("param_schema", _REGISTRY[executor].param_schema)` 共享类属性对象
  · `get_strategy` 报错消息里直接调 `list_strategies()`，它一抛异常真因就被顶掉
"""
from __future__ import annotations

import pytest

from strategies import (_DYNAMIC, _REGISTRY, get_strategy, list_strategies,
                        register_dynamic, remove_dynamic)


@pytest.fixture(autouse=True)
def _restore_registry():
    snap = dict(_DYNAMIC)
    try:
        yield
    finally:
        _DYNAMIC.clear()
        _DYNAMIC.update(snap)
        for n in ("r3_bad_schema", "r3_legacy_bad", "r3_schema_probe"):
            try:
                remove_dynamic(n)
            except Exception:  # noqa: BLE001
                pass


def test_non_dict_param_schema_is_rejected():
    assert register_dynamic("r3_bad_schema", {"executor": "dual_ma", "params": {},
                                              "param_schema": "not-a-dict"}) is None
    assert "r3_bad_schema" not in _DYNAMIC


def test_bypassing_the_funnel_breaks_the_list_endpoint():
    """这条断言是上面那条校验的**理由**：坏记录会让策略列表接口 500。"""
    _DYNAMIC["r3_legacy_bad"] = {"executor": "dual_ma", "params": {},
                                 "param_schema": "not-a-dict"}
    with pytest.raises(Exception):
        list_strategies()


def test_get_strategy_error_is_not_masked_by_broken_listing():
    """真因必须可见：不能被 list_strategies 的异常顶掉。"""
    _DYNAMIC["r3_legacy_bad"] = {"executor": "dual_ma", "params": {},
                                 "param_schema": "not-a-dict"}
    with pytest.raises(ValueError) as ei:
        get_strategy("nope_never_exists")
    msg = str(ei.value)
    assert "未知策略" in msg and "nope_never_exists" in msg
    assert "列举失败" in msg, "列举失败本身也要如实写进消息，而不是抛另一个异常"


def test_get_strategy_error_lists_names_when_healthy():
    with pytest.raises(ValueError) as ei:
        get_strategy("nope_never_exists")
    msg = str(ei.value)
    assert "dual_ma" in msg and "price_action" in msg
    assert "列举失败" not in msg


def test_registered_param_schema_is_a_deep_copy():
    name = register_dynamic("r3_schema_probe", {"executor": "dual_ma", "params": {}})
    spec = _DYNAMIC[name]
    assert spec["param_schema"] is not _REGISTRY["dual_ma"].param_schema
    assert spec["param_schema"].get("fast_period"), "schema 内容必须仍在"
    spec["param_schema"]["__r3_alias_probe__"] = {"type": "float"}
    try:
        assert "__r3_alias_probe__" not in _REGISTRY["dual_ma"].param_schema
    finally:
        spec["param_schema"].pop("__r3_alias_probe__", None)


def test_existing_rejection_paths_unchanged():
    assert register_dynamic("r3_bad_exec", {"executor": "ghost", "params": {}}) is None
    assert register_dynamic("r3_bad_params", {"executor": "dual_ma", "params": []}) is None
    assert register_dynamic("r3_good", {"executor": "dual_ma",
                                        "params": {"fast_period": 10}}) == "r3_good"


# ---------------- R3-12：内置名不得被 AI 产物遮蔽 ----------------

def test_rename_never_shadows_a_builtin():
    """`rename` 语义下内置名也算冲突：AI 把策略命名为 dual_ma 必须被改名。

    此前只查 `_DYNAMIC`（内置名在 `_REGISTRY`）⇒ 直接注册同名动态策略，
    `get_strategy("dual_ma")` 就变成 AI 那份（实测 fast_period 10 → 99）。
    """
    before = dict(get_strategy("dual_ma").params)
    got = register_dynamic("dual_ma", {"name": "dual_ma", "executor": "dual_ma",
                                       "params": {"fast_period": 99, "slow_period": 200}},
                           on_conflict="rename")
    try:
        assert got == "dual_ma_v1", got
        assert dict(get_strategy("dual_ma").params) == before, "内置策略被遮蔽了"
        assert [s["name"] for s in list_strategies()].count("dual_ma") == 1
    finally:
        if got:
            remove_dynamic(got)


def test_overwrite_semantics_kept_but_warned(caplog):
    """覆盖语义**有意保留**（tests/test_strategy_interop.py 锁定"不得出现两条同名"），
    但必须大声告警：那等于用动态策略替换掉内置实现。"""
    import logging
    with caplog.at_level(logging.WARNING, logger="strategies"):
        got = register_dynamic("dual_ma", {"name": "dual_ma", "executor": "dual_ma",
                                          "params": {"fast_period": 99}})
    try:
        assert got == "dual_ma"                      # 行为不变
        assert any("内置策略同名" in r.getMessage() for r in caplog.records), \
            [r.getMessage() for r in caplog.records]
    finally:
        remove_dynamic("dual_ma")
