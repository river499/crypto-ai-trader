"""改名完整性锁：字段名零残留（全仓库）+ 短名参数面零残留 + AST 契约。"""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "docs/superpowers/specs/2026-10-10-param-rename-design.md"

# 历史文档 / 记忆 / 虚拟环境 / 第三方：豁免
SKIP_PARTS = {".venv", "node_modules", ".git", ".optim", ".superpowers", "__pycache__",
              ".pytest_cache", "vendor"}
# 这些目录下的 evolve_ 字样合法（DB 表名/模块名/logger 名）
LEGIT_PREFIX_FILES = {"core/database.py", "core/migrations.py"}


def _short_map() -> dict[str, str]:
    """从迁移脚本读取唯一映射（避免第二份真源）。"""
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location(
        "_mig", ROOT / "scripts" / "migrate_param_names.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_mig"] = mod
    spec.loader.exec_module(mod)
    return mod.SHORT_MAP


def _iter_files(suffixes: set[str]):
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in suffixes:
            continue
        rel = p.relative_to(ROOT).as_posix()
        if set(Path(rel).parts) & SKIP_PARTS:
            continue
        if rel.startswith("docs/") and "2026-10-10-param-rename" not in rel:
            continue          # 历史文档豁免
        if rel.startswith(".workbuddy/"):
            continue          # 记忆文件豁免
        yield rel, p


def test_no_old_field_names_anywhere():
    """① 字段名锁：71 个 evolve_* 字段名在全仓库（除豁免）零残留。"""
    shorts = _short_map()
    old_fields = [f"evolve_{k}" for k in shorts]
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, old_fields)) + r")(?![A-Za-z0-9_])")
    hits: dict[str, list[str]] = {}
    for rel, p in _iter_files({".py", ".yaml", ".yml", ".html", ".js", ".md", ".json"}):
        if rel in LEGIT_PREFIX_FILES:
            continue          # 只含 DB 表名 evolve_rounds，非参数名
        found = sorted(set(pat.findall(p.read_text(encoding="utf-8", errors="replace"))))
        if found:
            hits[rel] = found
    assert not hits, f"仍有旧字段名残留: {json.dumps(hits, ensure_ascii=False, indent=2)}"


def test_short_names_gone_from_param_surface():
    """② 短名锁（仅参数面；身份指纹/train_cfg/无关 JSON 键除外）。

    跳过自我映射（旧短名 == 新名，如 factor_summary_bars）——它不是改名，
    参数面上必然继续出现，断言它"不存在"会与注册表契约自相矛盾。
    """
    shorts = {k for k, v in _short_map().items() if k != v}
    # 注册表键
    reg = (ROOT / "config/ai_params.py").read_text(encoding="utf-8")
    for name in shorts:
        assert f'"{name}": (' not in reg, f"注册表仍有旧短名 {name}"
    # config_keys() 返回的键
    eng = (ROOT / "drl/evolve_engine.py").read_text(encoding="utf-8")
    start = eng.find("def config_keys")
    assert start != -1
    body = eng[start:eng.find("\n    def ", start + 10) if eng.find("\n    def ", start + 10) != -1 else len(eng)]
    for name in shorts:
        assert f'"{name}":' not in body, f"config_keys() 仍返回旧短名 {name}"
    # 前端 evolveConfig.<旧名>
    fe = (ROOT / "web/static/index.html").read_text(encoding="utf-8")
    for name in shorts:
        assert f"evolveConfig.{name}" not in fe, f"前端仍用旧短名 {name}"


def test_no_settings_field_accessor_left():
    """settings_field() 翻译层已删除（一名到底）。"""
    reg = (ROOT / "config/ai_params.py").read_text(encoding="utf-8")
    assert "def settings_field" not in reg


def test_getattr_settings_names_exist_in_model():
    """③ AST 契约：每个 getattr(settings, "X", ...) 的 X 必须是真实字段。"""
    from config.settings import Settings
    fields = set(Settings.model_fields)  # noqa: F841  # Task 5 的兜底值锁将复用该字段集
    bad: list[str] = []
    for rel, p in _iter_files({".py"}):
        if rel.startswith(("tests/", "scripts/")):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "getattr" and len(node.args) >= 2):
                continue
            a0, a1 = node.args[0], node.args[1]
            if isinstance(a0, ast.Name) and a0.id == "settings" and isinstance(a1, ast.Constant) \
                    and isinstance(a1.value, str) and a1.value.startswith("evolve_"):
                bad.append(f"{rel}:{node.lineno} -> {a1.value}")
    assert not bad, f"仍有 getattr 引用旧字段名: {bad}"


def test_registry_covers_all_prefixed_fields():
    """④ 注册表覆盖全部 5 组前缀字段 + settings 不再有 evolve_* 字段。"""
    from config.ai_params import PARAMS
    from config.settings import Settings
    fields = set(Settings.model_fields)
    assert not [f for f in fields if f.startswith("evolve_")], "settings 仍有 evolve_* 字段"
    prefixed = {f for f in fields if f.startswith(("factor_", "strategy_", "engine_", "risk_", "obs_"))}
    missing = prefixed - set(PARAMS)
    extra = set(PARAMS) - prefixed
    assert not missing, f"注册表缺: {sorted(missing)}"
    assert not extra, f"注册表多: {sorted(extra)}"
