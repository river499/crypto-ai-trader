"""低效代码守卫：观测闭包内的部署权重文件只读一次（不在折循环/费用档循环内重复读）。

背景（2026-10 低效代码专项）：_observe_strategy_drl_walkforward._run 与
_observe_gap01._run_tier 曾在**每个折**内 exists()+read_text()+json.loads() 同一份
_cascade_weights_<symbol>.json（GAP-01 更是 每费用档 × 每折 各读一次）。该文件与折无关，
已上提为每次 _run/_run_tier 读一次。
"""
import ast
import inspect

from drl import evolve_observations as M


def _closures_with_for():
    """含折循环的观测闭包（模块内另有一个无循环的 _run，不参与本守卫）。"""
    tree = ast.parse(inspect.getsource(M))
    out = []
    for n in ast.walk(tree):
        if not (isinstance(n, ast.FunctionDef) and n.name in ("_run", "_run_tier")):
            continue
        if any(isinstance(x, ast.For) for x in ast.walk(n)):
            out.append(n)
    return out


def test_weights_file_read_hoisted_out_of_fold_loop():
    fns = _closures_with_for()
    assert len(fns) >= 2, f"应至少找到 _run 与 _run_tier 两个闭包，实际 {len(fns)}"
    for fn in fns:
        for_node = next((x for x in ast.walk(fn) if isinstance(x, ast.For)), None)
        assert for_node is not None, f"{fn.name} 应含折循环"
        # 折循环内不得再出现 read_text（读取必须上提）
        for sub in ast.walk(for_node):
            if isinstance(sub, ast.Call):
                name = getattr(sub.func, "attr", "")
                assert name != "read_text", f"{fn.name} 的折循环内仍在读文件（低效回归）"
        # 但闭包体内必须仍有一次上提的读取（保证功能未被误删）
        body_calls = [getattr(s.func, "attr", "") for s in ast.walk(fn) if isinstance(s, ast.Call)]
        assert body_calls.count("read_text") == 1, f"{fn.name} 应恰好读一次部署权重文件"


def test_deployed_weights_guard_present():
    """读取受状态维度门控（factor_composite 优先；无因子列需求时不读）。"""
    src = inspect.getsource(M)
    assert "_deployed_w = None" in src
    assert src.count("_deployed_w = _json.loads(") == 2
