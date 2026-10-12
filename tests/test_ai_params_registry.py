"""AI 参数注册表契约：74 个参数字段（5 组前缀）全覆盖 + 元数据完整 + 分组有效
+ 与引擎的边界/键集单向一致（注册表服从 drl/evolve_engine.py）。

2026-10 软件强制（用户拍板）：注册表 74 项**全保留**（强制默认值的文档 + 配置门禁的
派生依据），但可编辑面只剩「品种 / 周期」2 项——见 test_editable_surface_frozen_*。
"""
import ast
import re
from pathlib import Path

CJK = re.compile(r"[\u4e00-\u9fff]")

# 引擎源码（源码契约提取用）。相对路径按仓库根解析（与其余测试一致）。
ENGINE_SRC = Path("drl/evolve_engine.py").read_text(encoding="utf-8")


def _engine_func(name: str) -> ast.AST:
    """取 drl/evolve_engine.py 里的顶层/方法级函数节点（找不到直接失败）。"""
    for node in ast.walk(ast.parse(ENGINE_SRC)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"drl/evolve_engine.py 里找不到 {name}()")


def _engine_check_bounds() -> dict[str, dict[str, float]]:
    """从 apply_config 的 `_check("参数名", ..., min_v=?, max_v=?)` 调用点抽边界。

    用 ast 而非正则：调用点存在跨行与嵌套括号写法（如
    `conv=lambda v: max(1000, int(v))`），正则的非贪婪括号匹配会错位。
    """
    out: dict[str, dict[str, float]] = {}
    for node in ast.walk(_engine_func("apply_config")):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "_check"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant) \
                or not isinstance(node.args[0].value, str):
            continue
        bound: dict[str, float] = {}
        for kw in node.keywords:
            v = kw.value
            if kw.arg in ("min_v", "max_v") and isinstance(v, ast.Constant) \
                    and isinstance(v.value, (int, float)) and not isinstance(v.value, bool):
                bound[kw.arg[:3]] = v.value  # min_v -> min / max_v -> max
        out[node.args[0].value] = bound
    return out


# 参数面字段的 5 组前缀（改名后：一名到底，键名即字段名）
PARAM_PREFIXES = ("factor_", "strategy_", "engine_", "risk_", "obs_")


def _param_fields() -> set[str]:
    """settings 里全部参数面字段名（按 5 组前缀，用类属性避免 pydantic 废弃告警）。"""
    from config.settings import Settings
    return {k for k in Settings.model_fields if k.startswith(PARAM_PREFIXES)}


def test_registry_covers_all_param_fields():
    """注册表必须覆盖 settings 的全部参数字段（一个不漏、不多余）。"""
    from config.ai_params import PARAMS
    covered = set(PARAMS)
    fields = _param_fields()
    assert len(fields) == 76, f"settings 参数字段数变化: {len(fields)}"
    # （71→74：2026-10 遗留清理把 3 个原"死设置" engine_stall_rounds/
    #  engine_rounds_keep/engine_stop_training_grace 补成可配置字段）
    # （74→76：2026-10 长历史轨把 factor_history_bars /
    #  factor_long_history_min_interval_sec 补为真实字段，注册表同步补条目）
    assert covered == fields, f"缺: {sorted(fields - covered)} 多: {sorted(covered - fields)}"


def test_every_param_has_group_label_editable():
    """每参数必须有合法分组、中文标签、editable 布尔。"""
    from config.ai_params import GROUPS, PARAMS
    group_keys = {g["key"] for g in GROUPS}
    for short, meta in PARAMS.items():
        assert meta["group"] in group_keys, f"{short} 分组非法: {meta['group']}"
        assert CJK.search(meta["label"]), f"{short} 标签需含中文"
        assert isinstance(meta["editable"], bool), f"{short} editable 非布尔"


def test_core_params_have_desc_and_are_few():
    """核心参数必须有说明，且总数 ≤14（默认展开的参数不能多）。"""
    from config.ai_params import PARAMS
    core = {k: v for k, v in PARAMS.items() if v.get("core")}
    assert 5 <= len(core) <= 14, f"核心参数数量异常: {len(core)}"
    for short, meta in core.items():
        assert meta.get("desc"), f"核心参数 {short} 缺 desc"


def test_editable_matches_config_whitelist():
    """注册表 editable 与 web 白名单中的 evolve 键完全一致（单一真源）。"""
    from config.ai_params import editable_keys
    from web.api.evolve import _CONFIG_KEYS
    evolve_keys = {k for k in _CONFIG_KEYS if not k.startswith("exchange_")} - {"confirm_shrink"}
    assert editable_keys() == evolve_keys, (
        f"仅注册表: {sorted(editable_keys() - evolve_keys)} "
        f"仅白名单: {sorted(evolve_keys - editable_keys())}")


def test_registry_shape_for_ui():
    """registry() 返回 UI 可直消费的分组结构，参数按核心优先排序。"""
    from config.ai_params import GROUPS, registry
    reg = registry()
    assert [g["key"] for g in reg["groups"]] == [g["key"] for g in GROUPS]
    total = 0
    for g in reg["groups"]:
        assert g["params"], f"{g['key']} 组为空"
        cores = [bool(p.get("core")) for p in g["params"]]
        assert cores == sorted(cores, reverse=True), f"{g['key']} 组内核心参数未排前"
        for p in g["params"]:
            for key in ("key", "label", "type", "editable"):
                assert key in p, f"{g['key']}.{p.get('key')} 缺 {key}"
        total += len(g["params"])
    assert total == 76  # 74→76：长历史轨 2 字段补注册，见 test_registry_covers_all_param_fields


def test_editable_surface_frozen_to_symbols_and_timeframe():
    """2026-10 软件强制（用户拍板）：可编辑面只剩「品种 / 周期」两把钥匙。

    注册表条目**一个都不能删**（它们是软件强制默认值的文档 + validate_config 的
    派生依据 + 前端只读展示），但 editable 必须只剩 2 项：UI 靠 p.editable 决定
    是否渲染输入框，标错就会渲染出"改完保存必被 API 拒"的假可编辑项。
    EDITABLE_KEYS 是唯一真源；本用例同时锁常量与函数返回值（防两处漂移）。
    """
    from config.ai_params import EDITABLE_KEYS, PARAMS, editable_keys, registry
    assert set(EDITABLE_KEYS) == {"engine_symbols", "engine_timeframe"}
    assert editable_keys() == {"engine_symbols", "engine_timeframe"}
    assert len(PARAMS) == 76, "注册表条目不得因软件强制而删除（74→76：长历史轨 2 字段）"
    flagged = sorted(k for k, m in PARAMS.items() if m["editable"])
    assert flagged == ["engine_symbols", "engine_timeframe"], flagged
    # registry() 透给前端的 editable 必须与 editable_keys() 同口径（不是 _TABLE 的历史标记）
    reg_flag = sorted(p["key"] for g in registry()["groups"]
                      for p in g["params"] if p["editable"])
    assert reg_flag == flagged, f"registry 与 editable_keys 口径分裂: {reg_flag}"


def test_software_forced_params_keep_recommended_docs():
    """软件强制的 74 项仍须保留推荐值/说明（内置值可被审计，不是黑洞）。"""
    from config.ai_params import PARAMS, editable_keys
    forced = [k for k in PARAMS if k not in editable_keys()]
    assert len(forced) == 74, f"软件强制项数量异常: {len(forced)}"
    for k in forced:
        meta = PARAMS[k]
        assert meta["desc"], f"{k} 缺 desc（强制内置值也得说清是什么）"
    # 代表性强参数必须保留推荐值（用户拍板的"软件强制默认值"就写在这里）
    for k in ("factor_episodes", "strategy_enabled", "engine_rolling_window"):
        assert "recommended" in PARAMS[k], f"{k} 缺 recommended（强制默认值丢失）"


def test_list_annotations_get_list_type():
    """annotation 含 list 的字段必须注册为 list（防 _infer_type 顺序回归）。"""
    from config.ai_params import PARAMS
    from config.settings import Settings
    for name in Settings.model_fields:
        if name.startswith(PARAM_PREFIXES) and "list" in str(Settings.model_fields[name].annotation):
            assert PARAMS[name]["type"] == "list", f"{name} 应为 list 实为 {PARAMS[name]['type']}"


def test_calibrated_defaults_match_registry_recommended():
    """已校准项的 settings 代码默认值 == 注册表推荐值（防两处漂移）。"""
    from config.settings import Settings
    from config.ai_params import PARAMS
    calibrated = ["strategy_enabled", "factor_episodes",
                  "strategy_episodes", "risk_vol_penalty", "risk_oos_min_bars",
                  "engine_rolling_window", "engine_rollback_threshold",
                  "factor_train_time_budget",
                  "factor_cost_per_turn", "factor_fitness_mode",
                  "factor_interval"]
    for name in calibrated:
        field = Settings.model_fields[name]
        assert field.default == PARAMS[name]["recommended"], (
            f"{name}: settings 默认 {field.default!r} != 注册表推荐 "
            f"{PARAMS[name]['recommended']!r}")


def test_registry_bounds_never_exceed_engine_bounds():
    """注册表 min/max 只允许比引擎更窄，否则整批保存被事务性丢弃。

    背景（终审 CRITICAL）：UI 输入框用注册表 min/max 做提示（index.html 的
    :min="p.min" :max="p.max"），真正的校验权威是 apply_config 里的 _check(...)；
    apply_config 是事务性的——任何一个越界值都会让**同批其它编辑一起丢失**且只回
    一条错误。此测试锁死不变式：registry.min >= engine.min 且 registry.max <= engine.max
    （任一侧缺省即该侧不约束）。
    """
    from config.ai_params import PARAMS
    engine = _engine_check_bounds()
    # 抓取失效（调用形态变化）必须显式失败，不能静默空跑变成假通过
    assert len(engine) >= 30, f"引擎 _check 调用点只抓到 {len(engine)} 个（提取逻辑失效？）"
    mismatched: list[str] = []
    checked = 0
    for short, meta in PARAMS.items():
        declared = engine.get(short)
        if not declared:
            continue
        rmin, rmax = meta.get("min"), meta.get("max")
        if rmin is None and rmax is None:
            continue
        checked += 1
        emin, emax = declared.get("min"), declared.get("max")
        if rmin is not None and emin is not None and rmin < emin:
            mismatched.append(f"{short}.min 注册表 {rmin} < 引擎 {emin}")
        if rmax is not None and emax is not None and rmax > emax:
            mismatched.append(f"{short}.max 注册表 {rmax} > 引擎 {emax}")
    assert checked >= 9, f"注册表声明边界且引擎有 _check 边界的参数只剩 {checked} 个（提取失效？）"
    assert not mismatched, (
        "注册表边界超出引擎 _check 边界（会让整批保存被丢弃）: " + "; ".join(mismatched))


def test_editable_keys_all_returned_by_engine_config_keys():
    """UI 依赖方向锁：editable 参数名必须全部是 config_keys() 返回字典的键。

    面板读 evolveConfig[p.key]，引擎不返回该键 → 值恒为 undefined → 保存时被
    `v !== undefined` 守卫静默跳过：参数"看得见、改不了、不报错"。断言的是
    config_keys 里 return 字典字面量的**键**（比"文中出现过引号字符串"更强）。
    """
    from config.ai_params import editable_keys
    keys: set[str] = set()
    for node in ast.walk(_engine_func("config_keys")):
        if isinstance(node, ast.Dict):
            keys |= {k.value for k in node.keys
                     if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    assert len(keys) >= 40, f"config_keys 返回字典只抓到 {len(keys)} 个键（提取逻辑失效？）"
    missing = sorted(k for k in editable_keys() if k not in keys)
    assert not missing, f"引擎 config_keys 未返回这些可热改参数（面板改不了）: {missing}"
