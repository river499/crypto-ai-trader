"""配置 schema 校验回归：类型/范围/枚举/格式/未知键行为。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _write_yaml(tmp_path, content: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(content, encoding="utf-8")
    return p


def test_valid_config_passes(tmp_path):
    from scripts.validate_config import validate
    p = _write_yaml(tmp_path, "default_exchange: binance\ndefault_timeframe: 1h\n"
                                "default_start_cash: 10000.0\nweb_port: 8000\n")
    errs = validate(p)
    assert errs == [], f"合法配置不应报错: {errs}"


def test_wrong_type_fails(tmp_path):
    from scripts.validate_config import validate
    p = _write_yaml(tmp_path, "default_start_cash: 'not-a-number'\n")
    errs = validate(p)
    assert any("default_start_cash" in e for e in errs), f"类型错误应被拦截: {errs}"


def test_enum_violation_fails(tmp_path):
    from scripts.validate_config import validate
    p = _write_yaml(tmp_path, "default_timeframe: 1H\n")  # 大写 H 不在枚举
    errs = validate(p)
    assert any("default_timeframe" in e for e in errs)


def test_range_violation_fails(tmp_path):
    from scripts.validate_config import validate
    p = _write_yaml(tmp_path, "web_port: 99999\n")  # 超 65535
    errs = validate(p)
    assert any("web_port" in e for e in errs)


def test_symbol_pattern_fails(tmp_path):
    from scripts.validate_config import validate
    p = _write_yaml(tmp_path, "default_symbol: btcusdt\n")  # 缺斜杠
    errs = validate(p)
    assert any("default_symbol" in e for e in errs)


def test_unknown_key_warns_not_blocks(tmp_path, capsys):
    """未知键：非 strict 仅警告不报错；strict 才报错。"""
    from scripts.validate_config import validate
    p = _write_yaml(tmp_path, "future_key: 1\n")
    errs = validate(p)
    assert errs == [], "非 strict 下未知键不应阻断"
    errs_strict = validate(p, strict=True)
    assert any("future_key" in e for e in errs_strict), "strict 下未知键应报错"


def _legacy_key() -> str:
    """旧键名由迁移映射反查：本文件不在字段名锁豁免表内，故不写旧字段名字面量。"""
    from scripts.migrate_param_names import SHORT_MAP
    return next(f"evolve_{k}" for k, v in SHORT_MAP.items() if v == "engine_symbols")


def test_legacy_param_key_fails_even_without_strict(tmp_path):
    """漏迁告警之三：evolve_* 旧键必须**明确报错**（会被 Settings 静默忽略）而非普通警告。"""
    from scripts.validate_config import validate
    legacy = _legacy_key()
    p = _write_yaml(tmp_path, f"{legacy}: [BTC/USDT]\nengine_enabled: true\n")
    errs = validate(p)
    assert any(legacy in e for e in errs), f"旧键必须报错: {errs}"
    msg = next(e for e in errs if legacy in e)
    assert "旧参数名" in msg and "migrate_param_names.py" in msg, msg
    assert "未知键" not in msg, "旧键不该混同为普通未知键警告"


def test_missing_file_fails(tmp_path):
    from scripts.validate_config import validate
    errs = validate(tmp_path / "nope.yaml")
    assert errs and "不存在" in errs[0]


def test_main_returns_zero_on_valid(tmp_path, monkeypatch):
    """CLI 入口：合法配置退出码 0。"""
    import sys
    import scripts.validate_config as vc
    p = _write_yaml(tmp_path, "default_exchange: okx\ndefault_timeframe: 5m\nweb_port: 8080\n")
    monkeypatch.setattr(vc, "CONFIG", p)
    monkeypatch.setattr(sys, "argv", ["validate_config.py"])  # 避免 argparse 读 pytest 参数
    assert vc.main() == 0


def test_evolve_schema_derived_from_registry():
    """evolve 段 schema 必须与注册表一致（消除第二份真源）。"""
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location(
        "vc2", ROOT / "scripts" / "validate_config.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vc2"] = mod
    spec.loader.exec_module(mod)
    from config.ai_params import PARAMS
    derived = mod.build_evolve_schema()
    assert set(derived) == set(PARAMS), "派生 schema 的键必须等于注册表键"
    for name, (typ, rules) in derived.items():
        meta = PARAMS[name]
        if "min" in meta:
            assert rules.get("min") == meta["min"]
        if "max" in meta:
            assert rules.get("max") == meta["max"]
    # 手写段必须仍覆盖非 evolve 键
    assert "web_port" in mod.SCHEMA and "default_timeframe" in mod.SCHEMA


def test_show_schema_prints_json(tmp_path, monkeypatch, capsys):
    import scripts.validate_config as vc
    monkeypatch.setattr(vc, "CONFIG", tmp_path / "config.yaml")
    # 直接验证 show-schema 输出可 JSON 解析
    schema = {k: [t.__name__, r] for k, (t, r) in vc.SCHEMA.items()}
    assert json.loads(json.dumps(schema))  # 可序列化
    assert "default_timeframe" in vc.SCHEMA


# ---- Task 4b：注册表派生 schema 的约束覆盖回归（防"再次静默丢约束"）----
#
# N 的来源：`git show ac50bd3:scripts/validate_config.py` 的 evolve 段是手写的 55 项，
# 其中 41 项带规则（38 个 min / 13 个 max / 2 个 allowed / 1 个 enum）。Task 4 改成从
# 注册表派生时，注册表只有 9 个参数声明了边界、派生逻辑也没翻译枚举 → 37 组约束被静默
# 丢掉（净变化 −37/+9，校验强度下降）。Task 4b 把 37 组并回注册表：
#   · _LIMITS 36 组（34 数值 + strategy_backbone/strategy_reward_mode 两个 choices）
#   · engine_timeframe 的 choices 1 组（随其核心元数据放 _CORE）
# 另有 4 项的边界注册表本来就有（engine_rolling_window / factor_episodes /
# factor_interval / strategy_episodes），加注册表原有的 5 组数值边界
# （engine_rollback_threshold / factor_train_time_budget / factor_cost_per_turn /
#   risk_vol_penalty / risk_oos_min_bars）与 factor_fitness_mode 的 choices →
# 派生 schema 覆盖 47 个参数的数值/枚举约束（数值 43 + 枚举 4）。
# 2026-10 遗留清理追加 8 组约束：5 个"引擎有 _check 边界而注册表未声明"的
# 参数补齐 + 3 个原"死设置"字段（engine_stall_rounds / engine_rounds_keep /
# engine_stop_training_grace）的 min → 覆盖 55 个参数（数值 51 + 枚举 4）。
MERGED_LIMIT_GROUPS = 45        # _LIMITS 44 组 + engine_timeframe.choices 1 组（放 _CORE）
PREEXISTING_LIMIT_GROUPS = 10   # 注册表原有：9 组 min/max + factor_fitness_mode.choices
MIN_CONSTRAINED_PARAMS = MERGED_LIMIT_GROUPS + PREEXISTING_LIMIT_GROUPS   # 55
MIN_NUMERIC_PARAMS = 51         # 55 减去 4 个枚举参数
MIN_ENUM_PARAMS = 4             # factor_fitness_mode + engine_timeframe + 2 个旧 allowed


def test_derived_evolve_schema_keeps_merged_constraints():
    """派生 schema 必须覆盖 ≥47 条数值/枚举约束（并入后基线，只允许更严）。

    Task 4 的教训：派生逻辑漏翻一个字段、或注册表边界被误删，校验强度就会静默下降
    且没有任何测试变红。此测试把覆盖数钉死（含数值/枚举分项）；"引擎与旧 schema 冲突"
    的 6 个决策值由 test_engine_bounds_win_over_wider_legacy_rules 逐条锁定。
    """
    from config.ai_params import PARAMS
    from scripts.validate_config import build_evolve_schema
    derived = build_evolve_schema()
    assert set(derived) == set(PARAMS)
    constrained = {k: r for k, (t, r) in derived.items() if r}
    numeric = [k for k, r in constrained.items() if "min" in r or "max" in r]
    enums = [k for k, r in constrained.items() if "enum" in r]
    assert len(constrained) >= MIN_CONSTRAINED_PARAMS, (
        f"派生 schema 只覆盖 {len(constrained)} 条约束（基线 {MIN_CONSTRAINED_PARAMS}）"
        f"——是否又漏翻了注册表的 min/max/choices？")
    assert len(numeric) >= MIN_NUMERIC_PARAMS, f"数值约束 {len(numeric)} < {MIN_NUMERIC_PARAMS}"
    assert len(enums) >= MIN_ENUM_PARAMS, f"枚举约束 {len(enums)} < {MIN_ENUM_PARAMS}"
    # 枚举必须由注册表 choices 翻译而来（不是本文件手写第二份）
    assert set(enums) >= {"engine_timeframe", "strategy_backbone", "strategy_reward_mode"}


def test_engine_bounds_win_over_wider_legacy_rules():
    """旧手写规则比引擎宽 → 以引擎 _check 为准（6 条冲突的锁定值）。

    这些值都是 ac50bd3 手写 schema 与 drl/evolve_engine.py::apply_config 本来就矛盾的
    地方（详见 task-4b-report.md），照搬会让注册表宽于引擎 → 整批保存被事务性丢弃。
    """
    from config.ai_params import PARAMS
    from tests.test_ai_params_registry import _engine_check_bounds
    engine = _engine_check_bounds()
    cases = {                      # 参数: (字段, 采用值, 引擎 _check 出处)
        "engine_rolling_window": ("min", 1000, "conv=max(1000,…) + min_v=1000"),
        "obs_walkforward_bars": ("min", 2000, "min_v=2000"),
        "obs_gap01_bars": ("min", 2000, "min_v=2000"),
        "obs_longwindow_30d_bars": ("min", 1000, "min_v=1000"),
        "obs_longwindow_90d_bars": ("min", 1000, "min_v=1000"),
        "strategy_min_trade_zone": ("max", 0.5, "max_v=0.5"),
    }
    for name, (side, value, src) in cases.items():
        assert PARAMS[name][side] == value, f"{name}.{side} 应取引擎值 {value}（{src}）"
        assert engine[name][side] == value, f"{name}.{side} 引擎边界变了（{src}）"


def test_registry_limit_blocks_are_consistent():
    """并入的边界块自身一致：不与 _CORE 重复；engine_timeframe 白名单 == 引擎白名单。"""
    from backtest.data_loader import _BINANCE_TF
    from config.ai_params import _CORE, _LIMITS, PARAMS
    assert not (set(_CORE) & set(_LIMITS)), (
        f"同一参数在两处声明边界（_LIMITS 会静默覆盖 _CORE）: {sorted(set(_CORE) & set(_LIMITS))}")
    assert len(_LIMITS) == MERGED_LIMIT_GROUPS - 1, (
        f"_LIMITS 应为 36 条（37 组里 engine_timeframe 的 choices 放 _CORE），实为 {len(_LIMITS)}")
    # 引擎唯一白名单 + 空串（settings 默认值 = 跟随 default_timeframe，面板可选）
    assert set(PARAMS["engine_timeframe"]["choices"]) == set(_BINANCE_TF) | {""}, (
        "engine_timeframe 允许值必须等于 backtest/data_loader.py::_BINANCE_TF ∪ {''}")


def test_registry_bounds_enforced_end_to_end(tmp_path):
    """越界值必须被拦下；边界内 + 默认/面板合法值必须放行（防过度收紧）。"""
    from scripts.validate_config import validate
    p = _write_yaml(tmp_path, "factor_episodes: 99999\n")
    errs = validate(p)
    assert any("factor_episodes" in e and "超过最大值" in e for e in errs), errs
    p = _write_yaml(tmp_path, "factor_episodes: 500\nengine_timeframe: 30m\n"
                              "strategy_min_trade_zone: 0.5\nstrategy_backbone: gru\n"
                              "obs_walkforward_bars: 2000\n")
    assert validate(p) == [], f"边界内的合法值不该报错: {validate(p)}"
    # 枚举首次真正生效（旧 schema 的 allowed 规则键，_check_value 从未解释 → 死规则）
    p = _write_yaml(tmp_path, "strategy_backbone: rnn\n")
    assert any("strategy_backbone" in e for e in validate(p)), "strategy_backbone 枚举未生效"
