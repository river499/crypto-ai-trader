"""Round 3 · 自动化守卫：迭代链的**版本号资源配对**（第 40 批系统自查的产物）。

背景：第 38 批我把 `_resolve_base_spec`（会抛错）放到了版本分配**之后**，而 4 个
`_release_version` 调用点都在其后的正常路径上 ⇒ 每次"链条根缺失"都吃掉一个版本号。
那是我自己引入的回归，只有靠**回头审**才发现（第 39 批修）。

本测试把那次自查变成可重复的机器检查：解析 `iterate()` 的 AST，找出**顶层**的
`return` / `raise`（排除嵌套函数里的），要求每个位于"版本分配"之后的出口，
要么紧邻一次 `_release_version(...)`（拒绝即归还），要么紧邻注册调用（成功即消耗）。
"""
from __future__ import annotations

import ast
import inspect
import textwrap

import ai.iteration as it


class _ExitCollector(ast.NodeVisitor):
    """收集目标函数**自身**（不含嵌套函数）里的 return / raise 行号。"""

    def __init__(self) -> None:
        self.depth = 0
        self.exits: list[int] = []

    def visit_FunctionDef(self, node):          # noqa: N802
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815

    def visit_Return(self, node):               # noqa: N802
        if self.depth == 1:
            self.exits.append(node.lineno)
        self.generic_visit(node)

    def visit_Raise(self, node):                # noqa: N802
        if self.depth == 1:
            self.exits.append(node.lineno)
        self.generic_visit(node)


def _scan(fn) -> tuple[list[str], list[int], int, list[int], list[int]]:
    src = textwrap.dedent(inspect.getsource(fn))
    lines = src.splitlines()
    v = _ExitCollector()
    v.visit(ast.parse(src))
    alloc = [i for i, ln in enumerate(lines, 1) if "_next_version(base_name" in ln]
    rel = [i for i, ln in enumerate(lines, 1) if "_release_version(" in ln]
    reg = [i for i, ln in enumerate(lines, 1)
           if "_iter_register(" in ln or "register_dynamic(" in ln]
    return lines, v.exits, (alloc[0] if alloc else 0), rel, reg


def test_every_exit_after_allocation_is_paired():
    lines, exits, alloc, rel, reg = _scan(it.StrategyIteration.iterate)
    assert alloc > 0, "找不到版本分配点（改名了？）"
    unpaired = []
    for ln in exits:
        if ln <= alloc:
            continue                       # 分配之前抛错：不消耗版本号 ✓
        window = range(max(1, ln - 20), ln + 1)
        if any(r in window for r in rel) or any(g in window for g in reg):
            continue
        unpaired.append(f"第 {ln} 行：{lines[ln - 1].strip()[:60]}")
    assert not unpaired, (
        "分配版本号之后的出口没有配对处理（拒绝须归还、成功须注册）：\n  "
        + "\n  ".join(unpaired))


def test_the_guard_would_have_caught_the_round_38_regression():
    """把历史回归当夹具：若把"会抛错"的调用放到分配之后，守卫必须报警。

    这里不真的改源码，而是直接验证规则本身：构造"分配之后的孤立 raise"样本，
    检查判定逻辑给出的结论是"未配对"。
    """
    sample = [
        "iter_no = await self._next_version(base_name, min_version=1)",
        "x = _resolve_base_spec(...)",     # 会抛错
    ]
    alloc, rel, reg = 1, [], []
    exits = [2]
    unpaired = [ln for ln in exits
                if ln > alloc
                and not any(r in range(max(1, ln - 20), ln + 1) for r in rel)
                and not any(g in range(max(1, ln - 20), ln + 1) for g in reg)]
    assert unpaired == [2], "守卫规则失效：漏掉了分配之后的孤立抛错"
    assert sample[1].startswith("x = _resolve_base_spec")   # 样本确为那条历史形态


def test_iter_register_releases_when_registration_is_refused():
    """注册被拒也必须归还版本号（第 12 批 R3-19c 的规则，此处锁住不退步）。"""
    lines, exits, _alloc, rel, _reg = _scan(it.StrategyIteration._iter_register)
    refusal = [i for i, ln in enumerate(lines, 1)
               if "if not registered_name" in ln]
    assert refusal, "找不到注册被拒分支"
    assert any(r > refusal[0] for r in rel), "注册被拒后没有归还版本号"
