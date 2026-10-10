"""AI 参数注册表契约：71 个 evolve_* 字段全覆盖 + 元数据完整 + 分组有效。"""
import re

CJK = re.compile(r"[\u4e00-\u9fff]")


def _evolve_fields() -> set[str]:
    """settings 里全部 evolve_* 字段名（用类属性，避免 pydantic 废弃告警）。"""
    from config.settings import Settings
    return {k for k in Settings.model_fields if k.startswith("evolve_")}


def test_registry_covers_all_evolve_fields():
    """注册表必须覆盖 settings 的全部 evolve_* 字段（一个不漏、不多余）。"""
    from config.ai_params import PARAMS, settings_field
    covered = {settings_field(short) for short in PARAMS}
    fields = _evolve_fields()
    assert len(fields) == 71, f"settings evolve_* 字段数变化: {len(fields)}"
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
    assert total == 71


def test_list_annotations_get_list_type():
    """annotation 含 list 的字段必须注册为 list（防 _infer_type 顺序回归）。"""
    from config.ai_params import PARAMS
    from config.settings import Settings
    for name in Settings.model_fields:
        if name.startswith("evolve_") and "list" in str(Settings.model_fields[name].annotation):
            short = name[len("evolve_"):]
            assert PARAMS[short]["type"] == "list", f"{short} 应为 list 实为 {PARAMS[short]['type']}"


def test_calibrated_defaults_match_registry_recommended():
    """已校准项的 settings 代码默认值 == 注册表推荐值（防两处漂移）。"""
    from config.settings import Settings
    from config.ai_params import PARAMS, settings_field
    calibrated = ["strategy_drl_enabled", "factor_miner_episodes",
                  "strategy_drl_episodes", "vol_penalty", "oos_min_bars",
                  "rolling_window", "rollback_threshold", "train_time_budget",
                  "factor_miner_cost_per_turn", "factor_miner_fitness_mode",
                  "factor_miner_interval"]
    for short in calibrated:
        field = Settings.model_fields[settings_field(short)]
        assert field.default == PARAMS[short]["recommended"], (
            f"{short}: settings 默认 {field.default!r} != 注册表推荐 "
            f"{PARAMS[short]['recommended']!r}")
