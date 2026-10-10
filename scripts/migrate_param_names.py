"""一次性迁移：把 config/config.yaml 的旧参数键改为新名（行级替换，保住注释）。

用法：
  python scripts/migrate_param_names.py --dry-run   # 预览
  python scripts/migrate_param_names.py             # 执行（自动备份）

设计：只替换**行首键名**，不动值、不动注释内文本；幂等；无对应新名的旧键保留并报告。
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "config.yaml"

# 旧短名 -> 新名（71 项；与 spec docs/superpowers/specs/2026-10-10-param-rename-design.md 对照表一致）
SHORT_MAP: dict[str, str] = {
    # factor
    "factor_miner_cost_per_turn": "factor_cost_per_turn",
    "factor_miner_episodes": "factor_episodes",
    "factor_miner_fitness_mode": "factor_fitness_mode",
    "factor_miner_interval": "factor_interval",
    "factor_miner_net_fitness_scale": "factor_net_fitness_scale",
    "factor_miner_reset_after_rejects": "factor_reset_after_rejects",
    "factor_summary_bars": "factor_summary_bars",
    "train_time_budget": "factor_train_time_budget",
    # strategy
    "strategy_drl_curriculum": "strategy_curriculum",
    "strategy_drl_curriculum_start": "strategy_curriculum_start",
    "strategy_drl_enabled": "strategy_enabled",
    "strategy_drl_episodes": "strategy_episodes",
    "strategy_drl_interval": "strategy_interval",
    "strategy_drl_min_trade_zone": "strategy_min_trade_zone",
    "strategy_drl_multi_mix_ratio": "strategy_multi_mix_ratio",
    "strategy_drl_multi_symbol": "strategy_multi_symbol",
    "strategy_drl_n_episodes": "strategy_n_episodes",
    "strategy_drl_population": "strategy_population",
    "strategy_drl_ppo_epochs": "strategy_ppo_epochs",
    "strategy_drl_replay_capacity": "strategy_replay_capacity",
    "strategy_drl_replay_mix_ratio": "strategy_replay_mix_ratio",
    "strategy_drl_reset_after_rejects": "strategy_reset_after_rejects",
    "strategy_drl_short_enabled": "strategy_short_enabled",
    # engine
    "anchor_max_fitness": "engine_anchor_max_fitness",
    "enabled": "engine_enabled",
    "max_versions": "engine_max_versions",
    "min_new_bars": "engine_min_new_bars",
    "min_train_gap_sec": "engine_min_train_gap_sec",
    "reject_downshift_after": "engine_reject_downshift_after",
    "rollback_threshold": "engine_rollback_threshold",
    "rolling_window": "engine_rolling_window",
    "symbols": "engine_symbols",
    "timeframe": "engine_timeframe",
    "train_on_demo": "engine_train_on_demo",
    # risk
    "cross_symbol_oos": "risk_cross_symbol_oos",
    "oos_min_bars": "risk_oos_min_bars",
    "vol_penalty": "risk_vol_penalty",
    # obs（walk-forward / GAP-01 / 长窗）
    "gap01_bars": "obs_gap01_bars",
    "gap01_cost_multiplier": "obs_gap01_cost_multiplier",
    "gap01_fail_reset_after": "obs_gap01_fail_reset_after",
    "gap01_folds": "obs_gap01_folds",
    "gap01_min_trades": "obs_gap01_min_trades",
    "gap01_obs": "obs_gap01_enabled",
    "gap01_stable_pass_required": "obs_gap01_stable_pass_required",
    "strategy_drl_longwindow_30d_bars": "obs_longwindow_30d_bars",
    "strategy_drl_longwindow_90d_bars": "obs_longwindow_90d_bars",
    "strategy_drl_longwindow_every_n": "obs_longwindow_every_n",
    "strategy_drl_longwindow_obs": "obs_longwindow_enabled",
    "strategy_drl_walkforward_bars": "obs_walkforward_bars",
    "strategy_drl_walkforward_folds": "obs_walkforward_folds",
    "strategy_drl_walkforward_obs": "obs_walkforward_enabled",
    "walkforward_min_trades": "obs_walkforward_min_trades",
    # strategy 内部（原面板 advanced 组）
    "strategy_drl_backbone": "strategy_backbone",
    "strategy_drl_benchmark_position": "strategy_benchmark_position",
    "strategy_drl_collect_workers": "strategy_collect_workers",
    "strategy_drl_decision_interval": "strategy_decision_interval",
    "strategy_drl_deploy_longwindow_90d": "strategy_deploy_longwindow_90d",
    "strategy_drl_deploy_min_oos_turnover": "strategy_deploy_min_oos_turnover",
    "strategy_drl_deploy_min_positive_fraction": "strategy_deploy_min_positive_fraction",
    "strategy_drl_deploy_requires_benchmark": "strategy_deploy_requires_benchmark",
    "strategy_drl_deploy_requires_longwindow": "strategy_deploy_requires_longwindow",
    "strategy_drl_episode_window": "strategy_episode_window",
    "strategy_drl_fitness_excess": "strategy_fitness_excess",
    "strategy_drl_gru_hidden": "strategy_gru_hidden",
    "strategy_drl_hidden": "strategy_hidden",
    "strategy_drl_history_bars": "strategy_history_bars",
    "strategy_drl_reward_mode": "strategy_reward_mode",
    "strategy_drl_risk_coef": "strategy_risk_coef",
    "strategy_drl_seed": "strategy_seed",
    "strategy_drl_seeds": "strategy_seeds",
    "strategy_drl_state_window": "strategy_state_window",
}

# 字段名映射：evolve_<旧短名> -> 新名
RENAME_MAP: dict[str, str] = {f"evolve_{k}": v for k, v in SHORT_MAP.items()}

# 只匹配"行首键名"：允许前导空白，键后有冒号
_KEY_RE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)")


def migrate_text(text: str) -> tuple[str, list[str], list[str]]:
    """行级替换键名。返回 (新文本, 已改旧键, 无对应新名的旧键)。

    - 只改行首键名，值/注释内文本不动
    - 幂等：已迁移的行不再匹配旧名
    """
    changed: list[str] = []
    unknown: list[str] = []
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        m = _KEY_RE.match(line)
        if not m:
            out_lines.append(line)
            continue
        indent, key, colon = m.groups()
        new = RENAME_MAP.get(key)
        if new is None:
            if key.startswith("evolve_"):
                unknown.append(key)
            out_lines.append(line)
            continue
        changed.append(key)
        out_lines.append(f"{indent}{new}{colon}{line[m.end():]}")
    return "".join(out_lines), changed, unknown


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default=str(CONFIG))
    args = ap.parse_args()
    path = Path(args.config)
    if not path.exists():
        print(f"未找到配置文件: {path}", file=sys.stderr)
        return 2
    text = path.read_text(encoding="utf-8")
    new_text, changed, unknown = migrate_text(text)
    print(f"将改键 {len(changed)} 个；无对应新名的旧键 {len(unknown)} 个")
    for k in changed:
        print(f"  {k} -> {RENAME_MAP[k]}")
    for k in unknown:
        print(f"  [保留] {k}（无对应新名，请人工确认）")
    if unknown:
        print("警告：存在无法自动迁移的旧键，迁移后这些键会被 Settings 忽略。", file=sys.stderr)
    if args.dry_run:
        return 0
    if not changed and not unknown:
        print("已是新名，无需迁移。")
        return 0
    backup = path.with_suffix(path.suffix + f".bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(path, backup)
    path.write_text(new_text, encoding="utf-8")
    print(f"已迁移并备份到 {backup.name}")
    return 1 if unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
