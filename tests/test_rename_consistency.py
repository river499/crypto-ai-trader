"""Round 3 回归：改名（`/strategy-repo/rename`）的两条一致性要求。

第 46 批修的两处（此前都真实存在）：

1. **DB 落库失败不许静默**：旧代码把 `spec_json` 解析/更新包在 `try: ... except: pass` 里，
   注册表已改名、DB 未改，接口却返回 `ok=True` ⇒ ① 列表出现"注册表里没有的旧记录"；
   ② **重启后 restore 读 DB 又把旧名建回来**（用户看到"改名在重启后神秘回退"）。
   现在：失败则**回滚注册表改名**并返回 500。
2. **血缘一并改写**：子代的 `based_on` 原指旧名 ⇒ 改个名就把迭代链打断
   （子代再迭代报"基线策略已不在策略库中"）。现在注册表 + DB 两处都改写。
"""
from __future__ import annotations

import inspect

import pytest

import web.api.strategy_repo as repo
from strategies import (_DYNAMIC, get_dynamic, register_dynamic, remove_dynamic,
                        rename_dynamic, retarget_lineage)


def _mk(name: str, **extra):
    if get_dynamic(name):
        remove_dynamic(name)
    return register_dynamic(name, {"name": name, "executor": "dual_ma",
                                   "params": {"fast_period": 10}, **extra})


# ---------------- 1. 血缘改写 ----------------

def test_retarget_lineage_rewrites_children_only():
    parent = _mk("r3_rn_parent")
    child = _mk("r3_rn_child", based_on=parent)
    other = _mk("r3_rn_other", based_on="unrelated_root")
    try:
        assert rename_dynamic(parent, "r3_rn_parent2") is True
        n = retarget_lineage(parent, "r3_rn_parent2")
        assert n == 1, f"应只改写一个子代，实际 {n}"
        assert get_dynamic(child).get("based_on") == "r3_rn_parent2"
        assert get_dynamic(other).get("based_on") == "unrelated_root"   # 无关者不动
    finally:
        for nm in ("r3_rn_parent2", child, other):
            try:
                remove_dynamic(nm)
            except Exception:  # noqa: BLE001
                pass


def test_retarget_lineage_ignores_the_renamed_strategy_itself():
    """被改名的策略自己若 based_on 指向旧名（自指），不该被自己改写。"""
    name = _mk("r3_rn_self", based_on="r3_rn_self")
    try:
        assert rename_dynamic(name, "r3_rn_self2") is True
        retarget_lineage(name, "r3_rn_self2")
        assert get_dynamic("r3_rn_self2").get("based_on") == "r3_rn_self"  # 保持原值
    finally:
        remove_dynamic("r3_rn_self2")


def test_retarget_lineage_returns_zero_when_nothing_references_it():
    name = _mk("r3_rn_lonely")
    try:
        assert rename_dynamic(name, "r3_rn_lonely2") is True
        assert retarget_lineage(name, "r3_rn_lonely2") == 0
    finally:
        remove_dynamic("r3_rn_lonely2")


# ---------------- 2. 不许静默失败 ----------------

def test_rename_does_not_swallow_db_failures():
    src = inspect.getsource(repo.repo_rename)
    assert "except Exception:  # noqa: BLE001\n                    pass" not in src, \
        "改名又出现静默吞异常（DB 未改却报成功）"
    assert "rename_dynamic(new, old)" in src, "缺少失败回滚"
    assert "status_code=500" in src, "落库失败应报 500（而不是 200/ok=True）"


@pytest.mark.asyncio
async def test_rename_rolls_back_when_db_write_fails():
    """行为用例：DB 写入抛错 ⇒ 注册表**回滚**、抛 500，且不留半改名状态。"""
    name = _mk("r3_rn_rollback")

    class _DB:
        def session(self, *a, **k):
            raise RuntimeError("db down")

    eng = type("E", (), {"strategy": type("S", (), {"name": "other"})(),
                         "select_strategy": staticmethod(lambda *a, **k: None)})()
    body = repo.RenameIn(old_name=name, new_name="r3_rn_rollback2")
    try:
        with pytest.raises(repo.HTTPException) as ei:
            await repo.repo_rename(body=body, db=_DB(), engine=eng)
        assert ei.value.status_code == 500
        # 关键：注册表必须回到旧名（否则就是"注册表 A 版 / DB B 版"的分裂）
        assert get_dynamic(name) is not None, "注册表没有回滚"
        assert get_dynamic("r3_rn_rollback2") is None, "回滚后仍留新名"
    finally:
        remove_dynamic(name)
        remove_dynamic("r3_rn_rollback2")
        _DYNAMIC.pop("r3_rn_rollback2", None)
