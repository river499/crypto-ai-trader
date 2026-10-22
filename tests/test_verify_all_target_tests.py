"""pre-commit「定向测试档」的映射逻辑测试（2026-10-22）。

背景：本轮真实踩到 —— 在 `backtest/fast_engine.py` 插入 helper 时抢走了
`@research_scope` 装饰器 ⇒ `run_backtest_fast` 丢了装饰器 ⇒
`test_backtest_reproducible_across_liveness_changes[fast]` 失败。
而 pre-commit 走 `--skip-pytest`（只跑 lint/编译）⇒ **坏代码直接进提交**，
直到门禁跑全量 pytest 才暴露。

补这档「中间档」：暂存了逻辑代码 ⇒ 跑**相关**测试模块（秒级，不是全量）。
"""
import importlib.util
import pathlib

ROOT = pathlib.Path(r"C:\Users\sbxg\Desktop\crypto_ai_trader")


def _load():
    spec = importlib.util.spec_from_file_location(
        "verify_all_mod", str(ROOT / "scripts" / "verify_all.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _names(files):
    m = _load()
    return [pathlib.Path(x).name for x in m.pick_target_tests(files)]


def test_logic_file_maps_to_related_tests():
    got = _names(["backtest/fast_engine.py"])
    assert got, "暂存 backtest/ 代码必须映射到相关测试"
    assert any("factor_liveness_scope" in g for g in got), \
        "fast_engine 改动必须带上回测确定性测试（就是本次事故的拦截者）"


def test_engine_and_strategies_map_to_tests():
    assert _names(["engine/risk.py"]), "engine/ 改动必须有对应测试"
    assert _names(["strategies/ai_trading.py"]), "strategies/ 改动必须有对应测试"


def test_docs_and_web_only_do_not_trigger_tests():
    """只改文档/前端接口时不该触发测试（保持秒级，不阻塞提交）。"""
    assert _names(["README.md", "docs/adr/0001-x.md"]) == []
    assert _names(["web/static/index.html"]) == []


def test_non_python_files_are_ignored():
    assert _names(["backtest/data.csv", "docs/x.md"]) == []


def test_mapped_tests_exist_on_disk():
    """映射出的测试文件必须真实存在（防止写错路径导致静默不跑）。"""
    for f in _names(["backtest/fast_engine.py", "engine/risk.py"]):
        assert (ROOT / "tests" / f).exists(), f"{f} 不存在"


def test_script_style_test_files_are_excluded():
    """`tests/test_ai_guards.py` 是**脚本**（模块级 sys.exit()）。

    `tests/conftest.py` 的 `collect_ignore` **只在按目录收集时生效**；
    显式指定文件路径时 pytest 仍会导入它 ⇒ `SystemExit: 0` ⇒
    **pytest INTERNALERROR（exit=3）** ⇒ 定向档整个崩掉（2026-10-22 实际发生）。
    """
    m = _load()
    ignored = m._pytest_ignored_tests()
    assert "test_ai_guards.py" in ignored, "应能从 conftest 读到 collect_ignore 名单"
    got = _names(["strategies/ai_trading.py"])     # 会匹配到 test_ai_guards.py
    assert not any("test_ai_guards.py" in g for g in got), \
        "脚本式测试文件不得进入定向档（会 INTERNALERROR）"


def test_ignored_list_is_read_from_conftest_not_hardcoded():
    """名单必须来自 conftest（单一事实来源），不能硬编码成集合字面量。"""
    m = _load()
    cf = (ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    assert "collect_ignore" in cf
    src = (ROOT / "scripts" / "verify_all.py").read_text(encoding="utf-8")
    # 不得出现**硬编码集合/列表字面量**（注释与文档里提到文件名是允许的）
    import re
    literal = re.search(r"\{[^}]*test_ai_guards[^}]*\}", src)
    assert literal is None, "忽略名单必须动态读取 conftest，不得硬编码成集合字面量"
    # 且必须真的读到了 conftest 的名单
    assert "test_ai_guards.py" in m._pytest_ignored_tests()
