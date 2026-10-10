"""配置 schema 校验：启动前/CI 检查 config/config.yaml（不侵入 settings.py）。

目的：配置写错时**快速失败**而不是跑起来才发现（如 default_timeframe 写成
"1H"、proxy_url 填了不可解析地址、数值写成字符串）。

用法：
  python scripts/validate_config.py                  # 校验，0=通过 1=有问题
  python scripts/validate_config.py --strict         # 未知键也报错（默认仅警告）
  python scripts/validate_config.py --show-schema    # 打印内置 schema

设计：独立于 config/settings.py（该文件可能被并行工作流编辑），schema 在此
内置。校验点：类型 / 数值范围 / 枚举 / 常见格式。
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
    "engine_enabled": (bool, {}),
    "engine_rolling_window": (int, {"min": 100}),
    "factor_interval": (int, {"min": 1}),
    "strategy_interval": (int, {"min": 1}),
    "strategy_episodes": (int, {"min": 1}),
    "strategy_n_episodes": (int, {"min": 1}),
    "strategy_collect_workers": (int, {"min": 0, "max": 64}),
    "strategy_curriculum": (bool, {}),
    "strategy_curriculum_start": (float, {"min": 0.0, "max": 1.0}),
    "strategy_backbone": (str, {"allowed": ["mlp", "gru"]}),
    "strategy_gru_hidden": (int, {"min": 4, "max": 256}),
    "strategy_ppo_epochs": (int, {"min": 1}),
    # ---- 2026-10 根本性逻辑错误修复新增键 ----
    "strategy_reward_mode": (str, {"allowed": ["absolute", "excess"]}),
    "strategy_benchmark_position": (float, {"min": 0.0, "max": 1.0}),
    "strategy_risk_coef": (float, {"min": 0.0, "max": 1000.0}),
    "strategy_decision_interval": (int, {"min": 1, "max": 1440}),
    "strategy_history_bars": (int, {"min": 0}),
    "strategy_episode_window": (int, {"min": 0}),
    "strategy_deploy_requires_benchmark": (bool, {}),
    "strategy_deploy_min_oos_turnover": (float, {"min": 0.0}),
    "strategy_deploy_min_positive_fraction": (float, {"min": 0.0, "max": 1.0}),
    "strategy_fitness_excess": (bool, {}),
    "strategy_short_enabled": (bool, {}),
    "strategy_seed": (int, {"min": 0}),
    "strategy_seeds": (int, {"min": 1, "max": 8}),
    "factor_episodes": (int, {"min": 1}),
    "obs_gap01_folds": (int, {"min": 1, "max": 10}),
    "obs_gap01_bars": (int, {"min": 100}),
    "obs_gap01_cost_multiplier": (float, {"min": 1.0}),
    "obs_gap01_min_trades": (int, {"min": 1}),
    "obs_gap01_fail_reset_after": (int, {"min": 1}),
    "obs_gap01_stable_pass_required": (int, {"min": 1}),
    "obs_walkforward_folds": (int, {"min": 1}),
    "obs_walkforward_bars": (int, {"min": 100}),
    "obs_walkforward_min_trades": (int, {"min": 1}),
    # ---- 2026-09-21~24 本会话新增键 ----
    "obs_longwindow_enabled": (bool, {}),
    "obs_longwindow_30d_bars": (int, {"min": 100}),
    "obs_longwindow_90d_bars": (int, {"min": 100}),
    "obs_longwindow_every_n": (int, {"min": 1}),
    "strategy_deploy_requires_longwindow": (bool, {}),
    "strategy_deploy_longwindow_90d": (bool, {}),
    "strategy_min_trade_zone": (float, {"min": 0.0, "max": 1.0}),
    "strategy_state_window": (int, {"min": 1, "max": 16}),
    "strategy_replay_capacity": (int, {"min": 0}),
    "strategy_replay_mix_ratio": (float, {"min": 0.0, "max": 1.0}),
    "strategy_multi_symbol": (bool, {}),
    "strategy_multi_mix_ratio": (float, {"min": 0.0, "max": 1.0}),
    "signal_math_ev_gate": (bool, {}),
    "signal_math_ev_min": (float, {}),
    # ---- 既有键补录（消除 WARN）----
    "engine_symbols": (list, {}),
    "engine_timeframe": (str, {"enum": ["1m", "5m", "15m", "1h", "4h", "1d"]}),
    "engine_max_versions": (int, {"min": 1}),
    "obs_gap01_enabled": (bool, {}),
    "engine_rollback_threshold": (float, {}),
    "strategy_hidden": (list, {}),
    "strategy_reset_after_rejects": (int, {"min": 1}),
    "obs_walkforward_enabled": (bool, {}),
}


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
    # 枚举
    if "enum" in rules and value not in rules["enum"]:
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
