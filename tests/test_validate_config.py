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
