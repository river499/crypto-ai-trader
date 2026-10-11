"""进化状态机修复回归测试：被拒/回退轮不得记 last_success=True。

此前两条管线的被拒路径（rollback/oos_rejected/cross_rejected/longwindow_rejected）
多返回裸 None，与成功轮（隐式 None）不可区分，_run_loop 的 else 分支把每条
被拒/回退轮都记成 last_success=True——前端"上次成功训练"系统性撒谎。
"""
import inspect

from drl.evolve_engine import _apply_train_result


def _st():
    return {"last_run": 0.0, "last_success": True}


def test_false_skip_does_not_touch_accounting():
    """False（增量门/禁用演示跳过）：last_run/last_success 均不更新。"""
    st = _st()
    _apply_train_result(st, False, "factor_miner")
    assert st["last_run"] == 0.0 and st["last_success"] is True


def test_rejected_markers_never_record_success():
    """全部被拒/回退标记：训练发生了但不得记成功。"""
    for marker in ("demo", "save_error", "oos_rejected",
                   "rollback", "cross_rejected", "longwindow_rejected"):
        st = _st()
        _apply_train_result(st, marker, "factor_miner")
        assert st["last_success"] is False, marker
        assert st["last_run"] > 0.0, marker  # last_run 仍推进（训练确实发生了）


def test_success_path_records_success():
    """成功轮（隐式 None）记成功。"""
    st = _st()
    _apply_train_result(st, None, "strategy_drl")
    assert st["last_success"] is True


def test_once_return_sentinels_present():
    """被拒/回退路径必须返回显式标记（防回退为裸 return 的回归）。"""
    from drl import evolve_engine as M
    src = inspect.getsource(M)
    for marker in ('"rollback"', '"oos_rejected"', '"cross_rejected"',
                   '"longwindow_rejected"'):
        assert marker in src, f"缺少显式 sentinel {marker}"


def test_run_loop_uses_helper():
    """_run_loop 必须经 _apply_train_result 记账（防内联 if/elif 回归）。"""
    from drl import evolve_engine as M
    src = inspect.getsource(M)
    run_loop_body = src[src.index("async def _run_loop"):src.index("async def _supervise_loop")]
    assert "_apply_train_result(status, _res, name)" in run_loop_body
