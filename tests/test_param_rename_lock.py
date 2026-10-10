"""改名完整性锁：字段名零残留（运行时代码/脚本/测试/前端/配置）+ 短名参数面零残留 + AST 契约。

豁免：`docs/`（文档需原样引用旧名）、`EXEMPT_TEST_FILES`（以旧名作夹具的测试）、
`.workbuddy/`（记忆）、`SKIP_PARTS`（虚拟环境/第三方/工作产物）。
"""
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
# 测试豁免：这些文件按设计**必须**写旧字段名字面量（迁移夹具 / 本锁自身），
# 豁免它们不会削弱锁——锁保护的是运行时代码与配置，不是"测旧名的测试"。
EXEMPT_TEST_FILES = {
    "tests/test_param_rename_migration.py",   # 需要旧键字面量作夹具
    "tests/test_param_rename_lock.py",        # 本锁自身引用旧名
}
# 新名字的 5 组前缀（注册表 / settings 字段的命名空间）
_PREFIXES = ("factor_", "strategy_", "engine_", "risk_", "obs_")
# 既有死引用（改名前后都不存在对应字段 → 引擎永远走内联兜底值，无法配置）：
#   engine_stall_rounds / engine_rounds_keep / engine_stop_training_grace
# 本次改名顺带发现，属遗留缺陷，另行处理；此处显式记录以免锁失效。
_KNOWN_DEAD_REFS = {"engine_stall_rounds", "engine_rounds_keep", "engine_stop_training_grace"}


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
        if rel.startswith("docs/"):
            continue          # 文档（含本阶段 spec/plan）需原样引用旧名，豁免
        if rel.startswith(".workbuddy/"):
            continue          # 记忆文件豁免
        if rel in EXEMPT_TEST_FILES:
            continue          # 以旧名作夹具的测试，豁免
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


def _status_payload_keys() -> set[str]:
    """AST：`EvolveEngine.status()` 函数体内所有字典字面量的常量键。

    这是第 5 个参数面（展示载荷）：值来源不动，但键名必须与 settings/config.yaml/
    注册表/面板读点一致。用 AST 而非文本匹配，避免注释与相邻函数干扰。
    """
    src = (ROOT / "drl/evolve_engine.py").read_text(encoding="utf-8", errors="replace")
    keys: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "status":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    keys |= {k.value for k in sub.keys
                             if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    return keys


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
    # status() 展示载荷的键（第 5 个参数面；Task 3 收口，防未来漂移回旧短名）
    payload = _status_payload_keys()
    # 反空转守卫：AST 锚点漂移/字典被掏空时 payload 会退化成"任意键集合"，
    # 那样下面的"不含旧短名"断言会永远通过——故先钉住 7 个已改名的新键。
    _renamed_in_status = {"engine_enabled", "engine_symbols", "engine_timeframe",
                          "factor_interval", "strategy_interval",
                          "engine_rolling_window", "engine_rollback_threshold"}
    missing = sorted(_renamed_in_status - payload)
    assert not missing, f"status() 载荷缺少已改名的新键（AST 锚点漂移或键被删）: {missing}"
    for name in shorts:
        assert name not in payload, f"status() 载荷仍返回旧短名 {name}"
    # 前端 evolveConfig.<旧名> / evolveStatus.<旧名>
    fe = (ROOT / "web/static/index.html").read_text(encoding="utf-8")
    for name in shorts:
        assert f"evolveConfig.{name}" not in fe, f"前端仍用旧短名 {name}"
        assert f"evolveStatus.{name}" not in fe, f"前端仍读 evolveStatus.{name}"
        # intKey 是 evolveStatus[d.intKey] 的间接读点（KPI 磁贴），字面量同样必须新名
        assert f"intKey:'{name}'" not in fe, f"前端 intKey 仍指向旧短名 {name}"


def test_no_settings_field_accessor_left():
    """settings_field() 翻译层已删除（一名到底）。"""
    reg = (ROOT / "config/ai_params.py").read_text(encoding="utf-8")
    assert "def settings_field" not in reg


def test_getattr_settings_names_exist_in_model():
    """③ AST 契约：每个 getattr(settings, "X", ...) 的 X 必须是真实字段。

    改名后不存在任何 evolve_* 字段名，故按 5 组新前缀判定"该是字段名"，
    并显式记录 3 个既有死引用（见 _KNOWN_DEAD_REFS），不静默放过。
    """
    from config.settings import Settings
    fields = set(Settings.model_fields)
    # 死引用豁免集自身必须真的"死"：若哪天补上了字段，这里会先红，
    # 避免豁免集把真实字段名掩蔽成永久盲区。
    resurrected = sorted(_KNOWN_DEAD_REFS & fields)
    assert not resurrected, f"_KNOWN_DEAD_REFS 中的名字已变成真实字段，请移出豁免集: {resurrected}"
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
                    and isinstance(a1.value, str) and a1.value.startswith(_PREFIXES) \
                    and a1.value not in _KNOWN_DEAD_REFS and a1.value not in fields:
                bad.append(f"{rel}:{node.lineno} -> {a1.value}")
    assert not bad, f"getattr 引用了不存在的 settings 字段: {bad}"


def test_getattr_inline_fallbacks_match_field_defaults():
    """⑤ 兜底值锁：内联兜底必须等于字段默认值。

    `getattr(settings, "<字段>", <字面量>)` 的兜底值在 pydantic 字段恒存在时永不生效，
    所以它与真实默认值漂移**不会报错、只在漏改调用点时静默取错值**（如 strategy_enabled
    兜底 True 而默认 False → 已关闭的策略DRL 会静默复活）。故此处锁死二者一致。
    非字面量兜底（表达式）与显式豁免的死引用不参与。
    """
    from config.settings import Settings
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
                    and node.func.id == "getattr" and len(node.args) >= 3):
                continue
            a0, a1, a2 = node.args[0], node.args[1], node.args[2]
            if not (isinstance(a0, ast.Name) and a0.id == "settings"
                    and isinstance(a1, ast.Constant) and isinstance(a1.value, str)):
                continue
            name = a1.value
            field = Settings.model_fields.get(name)
            if field is None or not isinstance(a2, ast.Constant):
                continue
            if a2.value != field.default:
                bad.append(f"{rel}:{node.lineno} {name} 兜底={a2.value!r} 默认={field.default!r}")
    assert not bad, "兜底值与默认值不一致（漏改时会静默取错值）:\n" + "\n".join(bad)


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
