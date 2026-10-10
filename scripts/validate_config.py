"""配置 schema 校验：启动前/CI 检查 config/config.yaml（不侵入 settings.py）。

目的：配置写错时**快速失败**而不是跑起来才发现（如 default_timeframe 写成
"1H"、proxy_url 填了不可解析地址、数值写成字符串）。

用法：
  python scripts/validate_config.py                  # 校验，0=通过 1=有问题
  python scripts/validate_config.py --strict         # 未知键也报错（默认仅警告）
  python scripts/validate_config.py --show-schema    # 打印内置 schema

设计：独立于 config/settings.py（该文件可能被并行工作流编辑）。schema 分两段：
非注册表键（交易所/网络/AI 间隔/风控开关…）在此手写；注册表参数
（factor_/strategy_/engine_/risk_/obs_ 五组）由 build_evolve_schema() 从
config/ai_params.py::PARAMS 派生——参数名/类型/范围/枚举只保留注册表一份真源。
校验点：类型 / 数值范围 / 枚举 / 常见格式。
"""
import argparse
import json
import sys
from pathlib import Path

import yaml  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "config.yaml"

# ---- 内置 schema：字段 -> (期望类型, 校验规则 dict) ----
# 规则: min/max 数值范围；enum 允许值；pattern 正则（字符串）
# 注册表参数的 enum 不在此手写——由注册表的 choices 经 build_evolve_schema() 翻译。
# 本 dict 只放**非注册表键**；注册表键（五组前缀）在下方 SCHEMA.update() 处合并，
# 不要在此重复手写——重复即为第二份真源（改名后会把新名键误判为"未知键"）。
SCHEMA: dict[str, tuple[type, dict]] = {
    "default_exchange": (str, {"enum": ["binance", "okx", "bybit", "bitget"]}),
    "default_symbol": (str, {"pattern": r"^[A-Z0-9]+/[A-Z0-9]+$"}),
    "default_timeframe": (str, {"enum": ["1m", "5m", "15m", "1h", "4h", "1d"]}),
    "default_strategy": (str, {}),
    "default_start_cash": (float, {"min": 1.0}),
    "paper_slippage": (float, {"min": 0.0, "max": 0.1}),
    "trade_on_open": (bool, {}),
    "trading_auto_start": (bool, {}),
    "protective_stop_enabled": (bool, {}),
    "protective_stop_default_pct": (float, {"min": 0.0, "max": 0.5}),
    "protective_stop_buffer_pct": (float, {"min": 0.0, "max": 0.1}),
    "max_stale_seconds": (int, {"min": 0}),
    "ai_market_analysis_interval": (int, {"min": 1}),
    "ai_optimize_interval": (int, {"min": 1}),
    "ai_review_interval": (int, {"min": 1}),
    "ai_optimize_validate": (bool, {}),
    "ai_optimize_validation_bars": (int, {"min": 100}),
    "proxy_url": (str, {}),
    "web_host": (str, {}),
    "web_port": (int, {"min": 1, "max": 65535}),
    "log_level": (str, {"enum": ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]}),
    "signal_math_ev_gate": (bool, {}),
    "signal_math_ev_min": (float, {}),
}


def build_evolve_schema() -> dict[str, tuple[type, dict]]:
    """从注册表派生 evolve 段 schema（注册表是参数元数据的唯一真源）。

    注册表键（factor_/strategy_/engine_/risk_/obs_ 五组）的类型由
    config/ai_params.py::PARAMS 的 ``type`` 决定、范围由其 ``min``/``max`` 决定、
    枚举由其 ``choices`` 决定（本文件认 ``enum``，故此处翻译），本文件不再手写第二份
    ——历史上正是这份副本在改名后把 4 个新名键误判为"未知键"。

    注意（Task 4b）：Task 4 派生时只翻了 min/max，而注册表当时也只有 9 个参数带边界，
    手写的另外 37 组约束就此丢失（校验强度静默下降）。现已并回注册表，并由
    tests/test_validate_config.py 的约束覆盖数断言锁死，防止再次静默丢约束。
    """
    sys.path.insert(0, str(ROOT))     # 直接运行本脚本时 sys.path[0] 是 scripts/
    from config.ai_params import PARAMS
    type_map = {"int": int, "float": float, "bool": bool, "str": str, "list": list}
    out: dict[str, tuple[type, dict]] = {}
    for name, meta in PARAMS.items():
        rules: dict = {}
        if "min" in meta:
            rules["min"] = meta["min"]
        if "max" in meta:
            rules["max"] = meta["max"]
        if meta.get("choices"):
            rules["enum"] = list(meta["choices"])   # 注册表惯例 choices → 本校验器的 enum
        out[name] = (type_map.get(meta.get("type", "str"), str), rules)
    return out


SCHEMA.update(build_evolve_schema())


def _check_value(field: str, value, expected: type, rules: dict) -> list[str]:
    """校验单个值，返回错误列表。"""
    errs = []
    if value is None:
        return errs  # 缺省/空值由 settings 默认兜底，不强制
    # 类型：bool 是 int 子类，须先判 bool
    if expected is bool:
        if not isinstance(value, bool):
            errs.append(f"{field}: 期望 bool，实际 {type(value).__name__} ({value!r})")
            return errs
    elif expected is int:
        if isinstance(value, bool) or not isinstance(value, int):
            errs.append(f"{field}: 期望 int，实际 {type(value).__name__} ({value!r})")
            return errs
    elif not isinstance(value, expected):
        errs.append(f"{field}: 期望 {expected.__name__}，实际 {type(value).__name__} ({value!r})")
        return errs
    # 数值范围
    if "min" in rules and isinstance(value, (int, float)) and value < rules["min"]:
        errs.append(f"{field}: 低于最小值 {rules['min']}（实际 {value}）")
    if "max" in rules and isinstance(value, (int, float)) and value > rules["max"]:
        errs.append(f"{field}: 超过最大值 {rules['max']}（实际 {value}）")
    # 枚举：一般精确匹配（default_timeframe 的 "1H" 必须拒绝——防笔误）；
    # 仅 factor_fitness_mode 例外——引擎 _fitness_mode_conv 做 strip().lower()，
    # 校验器须与之一致（否则 "NET" 被误拒而引擎接受）。
    if "enum" in rules and isinstance(value, str):
        if field == "factor_fitness_mode":
            _ok = str(value).strip().lower() in [c.lower() for c in rules["enum"]]
        else:
            _ok = value in rules["enum"]
        if not _ok:
            errs.append(f"{field}: 不在允许值 {rules['enum']}（实际 {value!r}）")
    # 正则
    if "pattern" in rules and isinstance(value, str):
        import re
        if not re.match(rules["pattern"], value):
            errs.append(f"{field}: 格式不符 {rules['pattern']}（实际 {value!r}）")
    return errs


def validate(cfg_path: Path, strict: bool = False) -> list[str]:
    """校验 config.yaml，返回错误列表（空=通过）。"""
    if not cfg_path.exists():
        return [f"配置文件不存在: {cfg_path}"]
    try:
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except Exception as e:  # noqa: BLE001
        return [f"config.yaml 解析失败: {e}"]
    if not isinstance(data, dict):
        return ["config.yaml 顶层应为映射（dict）"]

    errs = []
    for field, (expected, rules) in SCHEMA.items():
        if field in data:
            errs += _check_value(field, data[field], expected, rules)
    # 未知键：strict 报错，否则警告（提示但不阻断，向前兼容新增键）
    # 例外：evolve_* 是**旧参数名**（阶段二已全层改名）——Settings 的 extra="ignore"
    # 会让它们静默失效、退回代码默认值，属"配置写了但不生效"的高危情形，必须明确报错。
    unknown = [k for k in data if k not in SCHEMA]
    for k in unknown:
        if k.startswith("evolve_"):
            errs.append(
                f"{k}: 旧参数名（阶段二已改名）。该键会被 Settings 静默忽略并退回默认值，"
                f"请运行 python scripts/migrate_param_names.py 迁移")
            continue
        msg = f"{k}: 未知键（不在内置 schema，请确认拼写）"
        errs.append(msg) if strict else print(f"[WARN] {msg}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="未知键也报错（默认仅警告）")
    ap.add_argument("--show-schema", action="store_true", help="打印内置 schema")
    args = ap.parse_args()
    if args.show_schema:
        print(json.dumps({k: [t.__name__, r] for k, (t, r) in SCHEMA.items()},
                         ensure_ascii=False, indent=1))
        return 0
    errs = validate(CONFIG, strict=args.strict)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}")
        print(f"配置校验失败：{len(errs)} 处问题（{CONFIG}）")
        return 1
    print(f"[OK] 配置校验通过（{CONFIG}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
