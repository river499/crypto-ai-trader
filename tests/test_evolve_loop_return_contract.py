"""bug 搜查回归：训练循环对 train_fn 返回值的处理契约。

契约（drl/evolve_engine.py::_run_loop）：
  · False        → 本轮跳过（无新增K线）：不动 last_run/last_success，不标记管线完成
  · "demo"       → 演示数据降级轮：更新 last_run，但 last_success=False
  · "save_error" → 模型存档失败轮：更新 last_run，但 last_success=False（2026-10 修）
  · 其它（含 None）→ 正常成功轮：last_success=True

修复前的缺陷：`_train_strategy_drl_once` 在"接受路径存档失败"分支里裸 `return`，
于是 `_run_loop` 记 last_success=True——而该分支刚写了 `last_error="模型存档失败: …"`，
前端"上次成功训练"会显示一个模型根本没落盘的时刻（代码注释里明确警告的自相矛盾状态）。
"""
import asyncio

import pytest

from drl.evolve_engine import EvolveEngine


class _Bus:
    async def publish(self, *a, **k):
        return None


def _engine(tmp_path):
    import core.database as dbmod

    db = dbmod.Database("sqlite+aiosqlite:///:memory:")
    eng = EvolveEngine(db, _Bus(), tmp_path / "models")
    # 循环首行是 `while self._running and not self._stop_event.is_set()`
    # —— 不置位则循环立刻退出、train_fn 根本不会被调用（本测试 harness 的坑）。
    eng._running = True
    eng._enabled = True
    eng._supervise_interval = 0.05
    eng._RETRY_INTERVAL = 0.02
    return eng


async def _run_once_with(eng, result, status):
    """让 _run_loop 跑一轮（train_fn 第一次返回给定值，之后抛 CancelledError 收尾）。"""
    calls = {"n": 0}

    async def _train():
        calls["n"] += 1
        if calls["n"] > 1:
            raise asyncio.CancelledError()
        return result

    task = asyncio.create_task(eng._run_loop(status, _train, 0.01, "测试", start_delay=0))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 3.0
    while loop.time() < deadline and calls["n"] < 1:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)          # 让首轮收尾（写 last_success）完成
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):  # noqa: BLE001
        pass
    return status


@pytest.mark.asyncio
async def test_save_error_round_not_marked_success(tmp_path):
    """存档失败轮必须 last_success=False（修复前会被记为成功）。"""
    eng = _engine(tmp_path)
    status = {"active": False, "last_error": "模型存档失败: 磁盘满",
              "last_success": True, "_demo_streak": 0, "loop_beat": 0.0}
    await _run_once_with(eng, "save_error", status)
    assert status["last_success"] is False, \
        "存档失败轮不得记成功（否则与 last_error 自相矛盾）"
    assert status["last_run"] > 0, "本轮确实跑过，应更新 last_run"


@pytest.mark.asyncio
async def test_demo_round_not_marked_success(tmp_path):
    """演示数据轮同样不得记成功（原有契约，防回归）。"""
    eng = _engine(tmp_path)
    status = {"active": False, "last_error": "", "last_success": True,
              "_demo_streak": 0, "loop_beat": 0.0}
    await _run_once_with(eng, "demo", status)
    assert status["last_success"] is False


@pytest.mark.asyncio
async def test_normal_round_marked_success(tmp_path):
    """正常成功轮（含隐式 None）仍记成功——不要改坏主路径。"""
    eng = _engine(tmp_path)
    for ret in (True, None):
        status = {"active": False, "last_error": "", "last_success": False,
                  "_demo_streak": 0, "loop_beat": 0.0}
        await _run_once_with(eng, ret, status)
        assert status["last_success"] is True, f"返回 {ret!r} 的普通轮应记成功"


@pytest.mark.asyncio
async def test_skip_round_keeps_flags_untouched(tmp_path):
    """False（无新增K线）不更新 last_run/last_success、不标记管线完成。"""
    eng = _engine(tmp_path)
    status = {"active": False, "last_error": "", "last_success": True,
              "_demo_streak": 0, "loop_beat": 0.0}
    before = status.get("last_run")
    await _run_once_with(eng, False, status)
    assert status.get("last_run", before) == before, "跳过轮不应更新 last_run"
    assert status["last_success"] is True, "跳过轮不应改动 last_success"


def test_save_error_branch_actually_returns_sentinel():
    """源码契约守卫：`save_agent` 失败的 except 分支必须 `return "save_error"`。

    为什么用源码级断言：上面几条只验证"_run_loop 如何处理哨兵"，而**训练函数是否
    真的发出哨兵**要跑完一整轮真实训练（分钟级）再让存档失败才可观测，不适合放进
    单元测试。这个 bug 恰恰是"分支裸 return 导致静默记成功"，用 AST 把这条契约钉住，
    防止将来有人把 return 改回去或挪走。
    """
    import ast
    from pathlib import Path

    src_path = Path(__file__).resolve().parents[1] / "drl" / "evolve_engine.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.AsyncFunctionDef)
              and n.name == "_train_strategy_drl_once")

    # 找到"接受路径存档失败"的 except 处理器（唯一同时写 last_error 与
    # status="save_error" 的分支），检查其返回。
    # 注意：不能用"模型存档失败"做锚点——同函数里还有"被拦截/跨标被拦/长窗被拦
    # 模型存档失败"等只记日志的分支，会把守卫匹配到错的处理器上（曾因此误报）。
    src = src_path.read_text(encoding="utf-8")
    found_handler = False
    for node in ast.walk(fn):
        if isinstance(node, ast.ExceptHandler) and node.body:
            seg = ast.get_source_segment(src, node) or ""
            if 'status="save_error"' not in seg:
                continue
            found_handler = True
            returns = [s for s in ast.walk(node) if isinstance(s, ast.Return)]
            assert returns, "存档失败分支必须有显式 return（否则 _run_loop 会记成功）"
            vals = [ast.literal_eval(r.value) for r in returns
                    if isinstance(r.value, ast.Constant)]
            assert "save_error" in vals, \
                f"存档失败分支必须 return 'save_error'，实际 {vals}"
    assert found_handler, "未找到『模型存档失败』分支——实现变了？请同步更新本测试"
