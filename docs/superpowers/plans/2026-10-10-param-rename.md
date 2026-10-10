# AI 参数全层重命名 + 配置迁移 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 71 个 `evolve_*` 参数改名为按系统分组的 `factor_/strategy_/engine_/risk_/obs_*`（一名到底：settings 字段 = `config.yaml` 键 = API 键 = 注册表键），并安全迁移现有配置。

**Architecture:** 改名必须**原子完成**（字段名与 159 处 `getattr` 字符串同时改，否则运行时静默回退内联兜底值）。配置迁移用**行级替换**保住注释，配三道漏迁检测（启动告警 / 面板提示 / 校验器报错）。改名**不触碰**身份指纹语义键、`train_cfg` 键、DB 表名、模块名——这些与参数名无关且改动后果严重。

**Tech Stack:** Python 3.13 / pydantic-settings / FastAPI + TestClient / Vue 3（单文件 in-DOM 模板）/ pytest + ruff。

## Global Constraints

- **命名对照表是本计划唯一依据**（71 项，见 Task 1 的 `_SHORT_MAP`）；spec 见 `docs/superpowers/specs/2026-10-10-param-rename-design.md`。
- **禁止全仓库 find-replace**。实测 10 个旧短名是通用英文词，在非参数语境大量出现：`timeframe`(221 处/72 文件)、`enabled`(75/32)、`vol_penalty`(32/14)、`oos_min_bars`(24/12)、`symbols`(22/11)、`reject_downshift_after`(2/1)、`factor_miner_interval`/`strategy_drl_interval`/`strategy_drl_replay_capacity`/`strategy_drl_replay_mix_ratio`(各 1)。其余 61 个短名仅在 evolve 语境出现。
- **绝不改动的残留**（改名红线）：
  - **身份指纹语义键**：`drl/evolve_engine.py::_strategy_drl_identity_config` 里的 `"episodes"`/`"vol_penalty"`/`"oos_min_bars"`/`"backbone"`/`"reward_mode"`/`"risk_coef"`/`"state_window"` 等——改了会让**全部锚点/模型失效**
  - **`train_cfg` 键**：`drl/agent.py`、`drl/evolve_engine.py` 中训练配置字典的键
  - **DB 表名/列名/索引**：`evolve_rounds`、`audit_json`、`lineage`、`ix_evolve_rounds_*`（`core/database.py`、`core/migrations.py`）
  - **模块名 / logger 名 / 文件名**：`drl/evolve_engine.py`、`drl/evolve_observations.py`、`drl/evolve_rules.py`、`logging.getLogger("drl.evolve_observations")`
  - **历史文档与记忆**：`docs/` 下旧计划与报告（~101 处）、`.workbuddy/memory/`
- **每个任务结束仓库必须绿**（本改名天生是原子的，不能留下"半改名"状态）。
- **值不变**是硬门槛：迁移前后各 dump 一次 71 个参数的生效值，逐项相等。
- **提交纪律**：只 `git add` 本任务文件；`git commit --no-verify`（工作区有并行会话，避免 pre-commit hook 竞态）；**不 push**。
- **环境**：Windows，无 bash；Python 用 `.\.venv\Scripts\python.exe`；命令用 PowerShell 语法。
- 文件以换行结尾（ruff W292）。

## 文件结构

| 文件 | 职责 | 动作 |
|---|---|---|
| `scripts/migrate_param_names.py` | 一次性把 `config.yaml` 旧键改新键（行级、幂等、备份） | 新建 |
| `scripts/dump_param_values.py` | dump 71 个参数的生效值（按新名），供迁移前后比对 | 新建 |
| `tests/fixtures/param_values_baseline.json` | 迁移**前**的生效值快照（回归基准） | 新建 |
| `tests/test_param_rename_migration.py` | 迁移脚本 + dump 脚本的测试 | 新建 |
| `tests/test_param_rename_lock.py` | 零残留锁（字段名锁 + 短名锁 + AST 契约） | 新建 |
| `tests/test_param_values_unchanged.py` | 生效值与 baseline 逐项相等 | 新建 |
| `config/settings.py` | 71 字段改名（注释/默认值/顺序不变） | 改 |
| `config/ai_params.py` | 注册表键改新名；删 `settings_field()` | 改 |
| `drl/evolve_engine.py` | 159 处 `getattr` 字符串 + `config_keys()` 键 | 改（最大） |
| `drl/evolve_observations.py` | 23 处 `getattr` 字符串 | 改 |
| `drl/{model_zoo,gap01,evolve_rules,agent}.py` | 零散引用（各 1~3 处） | 改 |
| `web/api/evolve.py` | 白名单派生（键随注册表）+ 漏迁告警字段 | 改 |
| `web/static/index.html` | `evolveConfig.symbols/timeframe` → 新名 + 保存载荷键 | 改 |
| `scripts/validate_config.py` | evolve 段改从注册表派生 + 旧键报错 | 改 |
| `config/config.yaml` | 55 个键迁移（用脚本，行级） | 改（脚本生成） |

---

### Task 1: 迁移与快照工具

**Files:**
- Create: `scripts/migrate_param_names.py`
- Create: `scripts/dump_param_values.py`
- Create: `tests/test_param_rename_migration.py`
- Create: `tests/fixtures/param_values_baseline.json`（脚本产出，提交）

**Interfaces:**
- Produces: `scripts/migrate_param_names.py::SHORT_MAP: dict[str, str]`（旧短名→新名，71 项）、`RENAME_MAP: dict[str,str]`（`evolve_*`→新名，由 SHORT_MAP 派生）、`migrate_text(text: str) -> tuple[str, list[str], list[str]]`（返回 新文本/已改旧键/未知旧键）；`scripts/dump_param_values.py::dump() -> dict[str, object]`（新名→生效值）

- [ ] **Step 1: 写失败测试**

创建 `tests/test_param_rename_migration.py`：

```python
"""迁移脚本契约：行级替换、注释保留、幂等、备份、未知旧键不猜。

本文件按设计**使用旧键字面量**作夹具——它测的就是"旧键 → 新名"的替换行为，
夹具写成旧名才直观、可读、且能抓住映射表自身的笔误（new→old 反查会把
映射表里的错值一并带入夹具，测不出错）。字段名锁
`tests/test_param_rename_lock.py` 已把本文件列入 `EXEMPT_TEST_FILES`。
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_short_map_covers_71_and_new_names_are_prefixed():
    """映射必须 71 项，且新名全部落在 5 个前缀内、无重复。"""
    m = _load("migrate_param_names", "scripts/migrate_param_names.py")
    assert len(m.SHORT_MAP) == 71
    news = list(m.SHORT_MAP.values())
    assert len(set(news)) == 71
    for new in news:
        assert new.startswith(("factor_", "strategy_", "engine_", "risk_", "obs_")), new
    assert all(k.startswith("evolve_") for k in m.RENAME_MAP)
    assert len(m.RENAME_MAP) == 71


def test_migrate_text_rewrites_keys_and_keeps_comments():
    """行级替换：键改名、注释与顺序原样保留。"""
    m = _load("migrate_param_names", "scripts/migrate_param_names.py")
    src = (
        "# 持续进化配置\n"
        "evolve_enabled: true          # 总开关\n"
        "evolve_symbols: [BTC/USDT]    # 标的池\n"
        "evolve_vol_penalty: 40.0\n"
        "unrelated_key: 1\n"
    )
    out, changed, unknown = m.migrate_text(src)
    assert "engine_enabled: true          # 总开关\n" in out
    assert "engine_symbols: [BTC/USDT]    # 标的池\n" in out
    assert "risk_vol_penalty: 40.0\n" in out
    assert "# 持续进化配置\n" in out
    assert "unrelated_key: 1\n" in out
    assert sorted(changed) == ["evolve_enabled", "evolve_symbols", "evolve_vol_penalty"]
    assert unknown == []


def test_migrate_text_is_idempotent():
    """跑两次结果相同（第二次无改动）。"""
    m = _load("migrate_param_names", "scripts/migrate_param_names.py")
    src = "evolve_enabled: true\nevolve_oos_min_bars: 250\n"
    once, _, _ = m.migrate_text(src)
    twice, changed, _ = m.migrate_text(once)
    assert once == twice
    assert changed == []


def test_migrate_text_reports_unknown_evolve_keys_without_guessing():
    """没有对应新名的 evolve_* 键：原样保留 + 报告，不删不猜。"""
    m = _load("migrate_param_names", "scripts/migrate_param_names.py")
    src = "evolve_enabled: true\nevolve_this_key_does_not_exist: 7\n"
    out, changed, unknown = m.migrate_text(src)
    assert "evolve_this_key_does_not_exist: 7\n" in out
    assert unknown == ["evolve_this_key_does_not_exist"]
    assert changed == ["evolve_enabled"]


def test_migrate_does_not_touch_non_key_positions():
    """值里出现的旧名不受影响（只改行首键名）。"""
    m = _load("migrate_param_names", "scripts/migrate_param_names.py")
    src = 'evolve_timeframe: "15m"   # evolve_symbols 字样在注释里\n'
    out, _, _ = m.migrate_text(src)
    assert out.startswith("engine_timeframe: ")
    assert "evolve_symbols 字样在注释里" in out, "注释内文本不得被改写"


def test_dump_param_values_covers_71_new_names():
    """快照脚本按新名 dump 71 项。"""
    d = _load("dump_param_values", "scripts/dump_param_values.py")
    values = d.dump()
    assert len(values) == 71
    assert "engine_symbols" in values and "factor_episodes" in values
    assert not any(k.startswith("evolve_") for k in values)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_migration.py -q -p no:randomly`
Expected: FAIL — 两个脚本文件不存在（`FileNotFoundError`）

- [ ] **Step 3: 写迁移脚本**

创建 `scripts/migrate_param_names.py`（映射逐字照抄，这是全计划的唯一依据）：

```python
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
```

- [ ] **Step 4: 写快照脚本**

创建 `scripts/dump_param_values.py`：

```python
"""dump 71 个参数的生效值（按新名），供重命名前后比对。

必须用 getattr(settings, <新名>) 读取——这正是"实际生效值"（含 config.yaml 覆盖）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.migrate_param_names import SHORT_MAP  # noqa: E402

FIELDS = sorted(SHORT_MAP.values())


def dump() -> dict[str, object]:
    """新名 -> 生效值（JSON 可序列化）。"""
    from config.settings import settings
    out: dict[str, object] = {}
    for name in FIELDS:
        value = getattr(settings, name)
        if isinstance(value, (list, tuple)):
            value = list(value)
        out[name] = value
    return out


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    data = dump()
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
        print(f"已写入 {target}（{len(data)} 项）")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: 跑测试确认通过**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_migration.py -q -p no:randomly`
Expected: PASS（6 passed）

注：`test_dump_param_values_covers_71_new_names` 此刻会失败在 `getattr(settings, "engine_symbols")` 不存在——**这是预期的**：新字段要到 Task 2 才存在。因此本步骤只要求前 5 个测试通过，第 6 个用 `-k "not dump"` 暂时跳过，Task 2 完成后必须全绿：

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_migration.py -q -p no:randomly -k "not dump"`
Expected: PASS（5 passed, 1 deselected）

- [ ] **Step 6: 在**改名之前**捕获生效值基线（关键！必须在 Task 2 之前做）**

Run（用旧字段名 dump，按新名做键）：
```powershell
.\.venv\Scripts\python.exe -c "import json,sys; sys.path.insert(0,'.'); from config.settings import settings; from scripts.migrate_param_names import SHORT_MAP; data={new: (list(getattr(settings, 'evolve_'+old)) if isinstance(getattr(settings, 'evolve_'+old), (list,tuple)) else getattr(settings, 'evolve_'+old)) for old,new in SHORT_MAP.items()}; open('tests/fixtures/param_values_baseline.json','w',encoding='utf-8').write(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)+'\n'); print('基线项数:', len(data))"
```
Expected: `基线项数: 71`

创建 `tests/test_param_values_unchanged.py`（Task 2 完成后必须通过）：

```python
"""重命名的硬门槛：71 个参数的生效值与改名前的基线逐项相等。

这是"没有任何一处 getattr 漏改"的证据——漏改会静默回退内联兜底值，导致值变化。
"""
import json
from pathlib import Path

BASELINE = Path(__file__).resolve().parent / "fixtures" / "param_values_baseline.json"


def test_effective_values_unchanged_after_rename():
    from config.settings import settings
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert len(baseline) == 71, "基线应含 71 项"
    diffs = {}
    for name, expected in baseline.items():
        actual = getattr(settings, name)
        if isinstance(actual, (list, tuple)):
            actual = list(actual)
        if actual != expected:
            diffs[name] = {"before": expected, "after": actual}
    assert not diffs, f"生效值发生变化（说明有 getattr 漏改或默认值漂移）: {diffs}"
```

- [ ] **Step 7: lint + 提交**

```bash
.\.venv\Scripts\python.exe -m ruff check scripts/migrate_param_names.py scripts/dump_param_values.py tests/test_param_rename_migration.py tests/test_param_values_unchanged.py
git add scripts/migrate_param_names.py scripts/dump_param_values.py tests/test_param_rename_migration.py tests/test_param_values_unchanged.py tests/fixtures/param_values_baseline.json
git commit --no-verify -m "feat: 参数改名迁移与快照工具 + 改名前进度基线（71 项生效值）"
```

---

### Task 2: 原子改名（运行时代码 + 注册表 + 前端 + 测试）

**Files:**
- Modify: `config/settings.py`（71 字段改名）
- Modify: `config/ai_params.py`（注册表键改名；删 `settings_field()`；`_infer_type` 读新字段名）
- Modify: `drl/evolve_engine.py`（224 处旧字段名 + `config_keys()` 短名键）
- Modify: `drl/evolve_observations.py`（23 处）
- Modify: `drl/model_zoo.py`(3) / `drl/gap01.py`(1) / `drl/evolve_rules.py`(1) / `drl/agent.py`(1)
- Modify: `web/api/evolve.py`、`web/static/index.html`
- Modify: 25 个测试文件（旧字段名 115 处 + 短名参数面）
- Test: `tests/test_param_rename_lock.py`（新建）

**Interfaces:**
- Consumes: Task 1 的 `SHORT_MAP`/`RENAME_MAP`（只作对照，不在运行时代码里引用）
- Produces: settings 新字段名（= 注册表键 = yaml 键 = API 键）；`config/ai_params.py` 不再有 `settings_field()`

- [ ] **Step 1: 写失败测试（零残留锁 + AST 契约）**

创建 `tests/test_param_rename_lock.py`：

```python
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_lock.py -q -p no:randomly`
Expected: FAIL — `test_no_old_field_names_anywhere` 报大量残留

- [ ] **Step 3: 改 `config/settings.py`（71 字段）**

逐个字段改名，**只改名字**：默认值、类型、行内注释、字段顺序、字段间注释块全部保持原样。用 Task 1 的 `RENAME_MAP` 逐项对照。示例（其余 70 项同理）：

```python
# 改前                                              → 改后（只换名字，其余逐字保留）
#   evolve_strategy_drl_enabled: bool = False       → strategy_enabled: bool = False
#   evolve_strategy_drl_interval: int = 60          → strategy_interval: int = 60      # 策略 DRL 训练间隔：60s（连续训练）
#   evolve_rolling_window: int = 5000               → engine_rolling_window: int = 5000             # 滚动窗口K线数
```

注意 `settings.py` 顶部 docstring 若提到 `evolve_` 字样（如"yaml 键名与字段同名"），一并更新措辞但不要改语义。

- [ ] **Step 4: 改 `config/ai_params.py`**

1. `_TABLE` 与 `_CORE` 的键全部换成新名（用 `RENAME_MAP` 的值）。
2. **删除** `settings_field()` 函数及其所有调用点。
3. `_infer_type()` 内改为直接读新名：

```python
def _infer_type(short: str) -> str:
    """从 pydantic 字段注解推断 UI 控件类型（键名即字段名）。"""
    from config.settings import Settings
    field = Settings.model_fields.get(short)
    ann = str(getattr(field, "annotation", "str"))
    if "list" in ann:
        return "list"
    if "bool" in ann:
        return "bool"
    if "int" in ann:
        return "int"
    if "float" in ann:
        return "float"
    return "str"
```

4. 模块 docstring 里"键名 = config API 短名（settings 字段去掉 evolve_ 前缀）"改为"键名即 settings 字段名（一名到底）"。

- [ ] **Step 5: 改 `drl/evolve_engine.py`（224 处字段名 + `config_keys()` 短名）**

1. 全部 `getattr(settings, "evolve_xxx", fb)` → `getattr(settings, "新名", fb)`（字符串替换，224 处；**兜底值本任务不动**，Task 5 专门处理）。
2. `config_keys()` 返回字典的键改为新名（值来源不变）。
3. **不要动** `_strategy_drl_identity_config` 里的语义键（`"episodes"`/`"vol_penalty"`/`"oos_min_bars"`/`"backbone"`/`"reward_mode"`/`"risk_coef"`/`"state_window"`/`"multi_symbol"`/`"fitness_excess"`/`"decision_interval"`/`"episode_window"` 等）——它们是身份指纹，改了会让全部锚点失效。
4. `apply_config` 内对短名的处理（白名单校验、`changes` 的键）随新名更新；持久化逻辑不变（键名自动跟随字段名）。

- [ ] **Step 6: 改 `drl/evolve_observations.py` 与其余运行时代码**

`drl/evolve_observations.py` 23 处、`drl/model_zoo.py` 3 处、`drl/gap01.py` 1 处、`drl/evolve_rules.py` 1 处、`drl/agent.py` 1 处——均为 `getattr(settings, "evolve_xxx", fb)` 形态，按 `RENAME_MAP` 改字符串即可；`drl/agent.py` 里的 `train_cfg` 键（`"vol_penalty"`/`"oos_min_bars"` 等）**不要动**。

- [ ] **Step 7: 改 `web/api/evolve.py` 与前端**

1. `web/api/evolve.py`：`_CONFIG_KEYS` 派生自注册表（键名自动跟随）；`_NON_REGISTRY_KEYS` 保持 `confirm_shrink` + 5 个 `exchange_*`；若代码里有硬编码的参数短名字符串（11 处），按新名改。
2. `web/static/index.html`：`evolveConfig.symbols` → `evolveConfig.engine_symbols`（L3576、L3578）、`evolveConfig.timeframe` → `evolveConfig.engine_timeframe`（L3589）；`saveEvolveConfig`/`saveAiParams` 载荷里的 `symbols:`/`timeframe:` 键 → `engine_symbols:`/`engine_timeframe:`；`evolveConfig` 初始种子对象的键同样改（`engine_symbols`/`engine_timeframe`/`strategy_episodes`/`risk_vol_penalty`/`engine_min_new_bars` 等）。

- [ ] **Step 8: 改测试文件（25 个）**

按 `RENAME_MAP` 改测试里的：
- `getattr(settings, "evolve_xxx")` / `monkeypatch.setattr(settings, "evolve_xxx", ...)`
- `apply_config({"xxx": ...})` 的短名键与断言
- `Settings(model_config=...)` 之类的字段引用
**注意**：测试里 `train_cfg` 键（`"vol_penalty"`/`"oos_min_bars"`/`"episodes"`）与身份指纹断言**不要动**——它们与参数名无关。判断方法：若该字面量出现在 `_strategy_drl_identity_config` 相关断言或 `train_cfg` 字典里，保留。

- [ ] **Step 9: 迁移 `config.yaml`（必须与改名同一步，否则 yaml 覆盖被静默忽略）**

改名后字段名变了而 yaml 键还是旧名 → `extra="ignore"` 会让**所有 yaml 覆盖失效**（值退回代码默认），第 10 步的"值不变"门禁必然失败。故迁移与改名必须同属一个原子步骤：

Run:
```powershell
.\.venv\Scripts\python.exe scripts\migrate_param_names.py --dry-run
.\.venv\Scripts\python.exe scripts\migrate_param_names.py
.\.venv\Scripts\python.exe scripts\validate_config.py
```
Expected: dry-run 报 55 键待改；执行后备份生成、yaml 键全为新名、校验器退出码 0（若报未知旧键，人工确认后再继续）。

- [ ] **Step 10: 跑新锁测试与值不变测试**

Run:
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_lock.py tests\test_param_values_unchanged.py tests\test_param_rename_migration.py -q -p no:randomly
```
Expected: 全 PASS（含 Task 1 被 deselect 的 dump 测试）。**`test_param_values_unchanged` 必须绿**——它是"没有任何一处 getattr 漏改、且 yaml 覆盖仍生效"的合并证据。

- [ ] **Step 11: 全量回归**

Run: `.\.venv\Scripts\python.exe -m pytest -q -p no:randomly > .optim\_t2.txt 2>&1; Get-Content .optim\_t2.txt -Tail 5`
Expected: 失败数 **不超过** 既有基线 2 个（`tests/test_optimizations_p0p1p2.py` 的 `_OOSStub` 过期，属并行会话遗留，与本计划无关）。**不得出现新的失败**。

Run: `.\.venv\Scripts\python.exe scripts\check_js.py`
Expected: 退出码 0

- [ ] **Step 12: lint + 提交（一次提交，避免半改名状态）**

```bash
.\.venv\Scripts\python.exe -m ruff check config/settings.py config/ai_params.py drl/evolve_engine.py drl/evolve_observations.py web/api/evolve.py
git add config/settings.py config/ai_params.py config/config.yaml drl/evolve_engine.py drl/evolve_observations.py drl/model_zoo.py drl/gap01.py drl/evolve_rules.py drl/agent.py web/api/evolve.py web/static/index.html tests/
git commit --no-verify -m "refactor: 71 参数全层改名（一名到底）+ config.yaml 同步迁移"
```

---

### Task 3: `config.yaml` 迁移 + 漏迁三道告警

**Files:**
- Modify: `config/config.yaml`（跑迁移脚本）
- Modify: `config/settings.py`（漏迁检测）
- Modify: `web/api/evolve.py`（`/config` 返回告警字段）
- Modify: `web/static/index.html`（面板顶部显示告警）
- Modify: `scripts/validate_config.py`（旧键明确报错）
- Test: `tests/test_param_rename_migration.py`（追加漏迁用例）

**Interfaces:**
- Produces: `config/settings.py::detect_legacy_param_keys() -> list[str]`（返回 yaml 里残留的旧键）；`GET /api/evolve/config` 响应新增 `"legacy_keys": [...]`

- [ ] **Step 1: 追加失败测试**

```python
def test_detect_legacy_param_keys(tmp_path, monkeypatch):
    """漏迁检测：yaml 里有旧键时必须报出来。"""
    from config import settings as cs
    cfg = tmp_path / "config.yaml"
    cfg.write_text("engine_enabled: true\nevolve_symbols: [BTC/USDT]\n", encoding="utf-8")
    monkeypatch.setattr(cs, "_YAML_PATH_FOR_DETECT", cfg, raising=False)
    keys = cs.detect_legacy_param_keys(cfg)
    assert keys == ["evolve_symbols"]


def test_detect_legacy_param_keys_clean(tmp_path):
    """已迁移的 yaml 必须返回空。"""
    from config import settings as cs
    cfg = tmp_path / "config.yaml"
    cfg.write_text("engine_enabled: true\nengine_symbols: [BTC/USDT]\n", encoding="utf-8")
    assert cs.detect_legacy_param_keys(cfg) == []
```

- [ ] **Step 2: 跑测试确认失败**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_migration.py -q -p no:randomly -k legacy`
Expected: FAIL — `AttributeError: module 'config.settings' has no attribute 'detect_legacy_param_keys'`

- [ ] **Step 3: 实现漏迁检测**

在 `config/settings.py` 加（放在 `_read_yaml_utf8` 或同类 yaml helper 之后）：

```python
def detect_legacy_param_keys(yaml_path: Optional[Path] = None) -> list[str]:
    """检测 config.yaml 里残留的旧参数键（evolve_*）。

    背景：Settings 的 extra="ignore" 会让旧键**静默失效**（退回代码默认值），
    这是本仓库踩过的坑。故启动与查询时都要把它喊出来。
    """
    path = Path(yaml_path) if yaml_path else (ROOT / "config" / "config.yaml")
    if not path.exists():
        return []
    try:
        raw = _read_yaml_utf8(path)
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    return sorted(k for k in raw if isinstance(k, str) and k.startswith("evolve_"))
```

并在 Settings 实例化之后加启动告警（同一模块底部或 `web/main.py` 启动处）：

```python
_legacy = detect_legacy_param_keys()
if _legacy:
    log.warning(
        "[config] config.yaml 存在 %d 个未迁移的旧参数键（将被忽略并退回默认值）：%s；"
        "请运行 python scripts/migrate_param_names.py",
        len(_legacy), ", ".join(_legacy))
```

（若 `config/settings.py` 没有 `log`，用 `logging.getLogger("config.settings")`。）

- [ ] **Step 4: API 与面板暴露告警**

`web/api/evolve.py` 的 GET `/config` 响应加字段：

```python
from config.settings import detect_legacy_param_keys
...
    return {"config": evolve.config_keys, "meta": registry(),
            "legacy_keys": detect_legacy_param_keys()}
```

前端 `fetchEvolveConfig()` 内接收并展示（在 AI 参数中心面板顶部）：

```js
        if (d && d.legacy_keys && d.legacy_keys.length) {
          aiLegacyKeys.value = d.legacy_keys;
        }
```
并在面板模板加提示块（放在「AI 参数中心」标题之后）：

```html
<div v-if="aiLegacyKeys.length" class="mac-card" style="margin-top:6px;padding:6px 9px;border:1px solid #f59e0b">
  <div style="color:#f59e0b;font-size:var(--fs-caption)">
    检测到 {{aiLegacyKeys.length}} 个未迁移的旧参数键（当前被忽略、正在用默认值）：
    {{aiLegacyKeys.join(', ')}} —— 请运行 python scripts/migrate_param_names.py
  </div>
</div>
```
（`const aiLegacyKeys = ref([])` 需与 `aiMeta` 同处声明并从 setup 导出。）注意仓库约定：视图内不得出现文本告警字符（`⚠`），故此处只用文字与颜色。

- [ ] **Step 5: 校验器对旧键明确报错**

`scripts/validate_config.py`：在未知键检查处，对 `evolve_` 前缀的键给出**明确错误**而非普通警告：

```python
        if key.startswith("evolve_"):
            errors.append(
                f"{key}: 旧参数名（阶段二已改名）。该键会被 Settings 静默忽略并退回默认值，"
                f"请运行 python scripts/migrate_param_names.py 迁移")
```

- [ ] **Step 6: 确认迁移已完成（Task 2 已执行，此处只复核）**

Run:
```powershell
.\.venv\Scripts\python.exe scripts\migrate_param_names.py --dry-run
.\.venv\Scripts\python.exe scripts\validate_config.py
```
Expected: dry-run 报"0 个待改键"（迁移在 Task 2 已完成）；校验器退出码 0。

- [ ] **Step 7: 验证迁移后配置仍生效**

Run:
```powershell
.\.venv\Scripts\python.exe scripts\dump_param_values.py > .optim\_after_migration.json
.\.venv\Scripts\python.exe -c "import json; a=json.load(open('.optim/_after_migration.json',encoding='utf-8')); b=json.load(open('tests/fixtures/param_values_baseline.json',encoding='utf-8')); d={k:(b[k],a[k]) for k in b if a.get(k)!=b[k]}; print('差异项:', d or '无')"
```
Expected: `差异项: 无`

- [ ] **Step 8: 跑测试 + 提交**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_migration.py tests\test_param_values_unchanged.py tests\test_validate_config.py -q -p no:randomly`
Expected: PASS

```bash
git add config/config.yaml config/settings.py web/api/evolve.py web/static/index.html scripts/validate_config.py tests/test_param_rename_migration.py
git commit --no-verify -m "feat: config.yaml 迁移到新键名 + 漏迁三道告警（启动/面板/校验器）"
```

---

### Task 4: `validate_config.py` 的 evolve 段改从注册表派生

**Files:**
- Modify: `scripts/validate_config.py`
- Test: `tests/test_validate_config.py`（追加）

**Interfaces:**
- Consumes: `config/ai_params.py::PARAMS`（含 `type`/`min`/`max`）
- Produces: `scripts/validate_config.py::build_evolve_schema() -> dict[str, tuple[type, dict]]`（从注册表派生）

- [ ] **Step 1: 追加失败测试**

```python
def test_evolve_schema_derived_from_registry():
    """evolve 段 schema 必须与注册表一致（消除第二份真源）。"""
    import importlib.util, sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("vc2", ROOT / "scripts" / "validate_config.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["vc2"] = mod; spec.loader.exec_module(mod)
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_validate_config.py -q -p no:randomly -k derived`
Expected: FAIL — 无 `build_evolve_schema`

- [ ] **Step 3: 实现派生化**

`scripts/validate_config.py`：

```python
def build_evolve_schema() -> dict[str, tuple[type, dict]]:
    """从注册表派生 evolve 段 schema（注册表是参数元数据的唯一真源）。"""
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(ROOT))
    from config.ai_params import PARAMS
    type_map = {"int": int, "float": float, "bool": bool, "str": str, "list": list}
    out: dict[str, tuple[type, dict]] = {}
    for name, meta in PARAMS.items():
        rules: dict = {}
        if "min" in meta:
            rules["min"] = meta["min"]
        if "max" in meta:
            rules["max"] = meta["max"]
        out[name] = (type_map.get(meta.get("type", "str"), str), rules)
    return out
```

然后把原 `SCHEMA` 里所有 `evolve_*` 项删掉，并在模块加载时合并：

```python
SCHEMA: dict[str, tuple[type, dict]] = { ...非 evolve 段保持手写... }
SCHEMA.update(build_evolve_schema())
```

- [ ] **Step 4: 跑测试确认通过 + 提交**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_validate_config.py -q -p no:randomly`
Expected: PASS

```bash
.\.venv\Scripts\python.exe scripts\validate_config.py
git add scripts/validate_config.py tests/test_validate_config.py
git commit --no-verify -m "refactor: validate_config 的 evolve 段从注册表派生（消除第二份真源）"
```

---

### Task 5: 35 处内联兜底值对齐真实默认 + 加锁

**Files:**
- Modify: `drl/evolve_engine.py`、`drl/evolve_observations.py`（35 处兜底值）
- Test: `tests/test_param_rename_lock.py`（追加兜底锁）

**Interfaces:**
- Produces: 不变式「所有 `getattr(settings, <字段>, <字面量>)` 的兜底 == 该字段默认值」

- [ ] **Step 1: 追加失败测试**

```python
def test_getattr_inline_fallbacks_match_field_defaults():
    """兜底值必须等于字段默认值——否则漏改调用点会静默取错值（如 strategy_enabled 兜底 True）。"""
    from config.settings import Settings
    bad = []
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
```

- [ ] **Step 2: 跑测试确认失败**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_lock.py -q -p no:randomly -k fallback`
Expected: FAIL — 报出 35 处不一致（如 `strategy_enabled` 兜底 `True` vs 默认 `False`）

- [ ] **Step 3: 逐处对齐（35 处）**

把每处 `getattr(settings, "<新名>", <旧兜底>)` 的兜底改成该字段的真实默认值。spec 中列出的重点（新名）：

| 字段 | 旧兜底 | 改为 |
|---|---|---|
| `strategy_episodes` | `8` | `128` |
| `strategy_enabled` | `True` | `False` |
| `risk_vol_penalty` | `20.0` | `40.0` |
| `obs_gap01_bars` | `6000` | `15000` |
| `obs_gap01_folds` | `2` | `4` |
| `factor_train_time_budget` | `0.0` | `300.0` |
| `strategy_decision_interval` | `1` | `8` |
| `strategy_episode_window` | `0` | `3000` |
| `strategy_history_bars` | `0` | `30000` |
| `strategy_replay_capacity` | `0` | `128` |
| `strategy_reset_after_rejects` | `0` | `3` |
| `obs_gap01_fail_reset_after` | `0` | `3` |
| `factor_reset_after_rejects` | `0` | `5` |
| `strategy_deploy_requires_longwindow` | `False` | `True` |
| `strategy_deploy_min_positive_fraction` | `0.0` | `0.6666666666666666` |

以测试报出的 `文件:行号` 为准逐处修改；六处**非字面量兜底**（表达式）不在范围。

- [ ] **Step 4: 跑测试确认通过 + 全量回归**

Run:
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_lock.py -q -p no:randomly
.\.venv\Scripts\python.exe -m pytest -q -p no:randomly > .optim\_t5.txt 2>&1; Get-Content .optim\_t5.txt -Tail 4
```
Expected: 锁测试 PASS；全量失败数仍为基线 2 个（无新增）

- [ ] **Step 5: 提交**

```bash
git add drl/evolve_engine.py drl/evolve_observations.py tests/test_param_rename_lock.py
git commit --no-verify -m "fix: 35 处 getattr 内联兜底值对齐真实默认（消除静默取错值陷阱）+ 加锁"
```

---

### Task 6: 文档留档 + 终验

**Files:**
- Modify: `docs/开发流程与工具链探索报告.md`（追加 round22f）
- Modify: `docs/superpowers/specs/2026-10-10-param-rename-design.md`（状态行）

- [ ] **Step 1: 追加 round22f 小节**

```markdown
## 22f. AI 参数全层重命名（2026-10-10 · 阶段二）

| 项 | 状态 | 变更 |
|---|---|---|
| 命名 | ✅ | 71 参数改为 `factor_/strategy_/engine_/risk_/obs_*` 5 组前缀，去 `evolve_`/`_drl`/`miner` 冗余词；**一名到底**（settings 字段 = config.yaml 键 = API 键 = 注册表键），删除 `settings_field()` 翻译层 |
| 配置迁移 | ✅ | 新增 `scripts/migrate_param_names.py`（行级替换保住注释、幂等、自动备份）+ 漏迁三道告警（启动日志 / 面板提示 / 校验器报错） |
| 真源收敛 | ✅ | `scripts/validate_config.py` 的 evolve 段改从注册表派生，消除第二份 71 参数 schema |
| 隐性陷阱 | ✅ | 修复 35 处 `getattr(settings, X, 兜底)` 的兜底值≠默认值问题（如 `strategy_enabled` 兜底 `True` vs 默认 `False`——漏改会让已关闭的策略DRL 静默复活），并加 AST 锁 |
| 未改动 | — | 身份指纹语义键、`train_cfg` 键、DB 表名（`evolve_rounds`）、模块/logger 名、历史文档 |

**知识库索引（新增，round22f）**：改名三红线——① **区分两套名字**：字段名（`evolve_x`）与 API 短名（`x`）是两个命名空间，前者可全仓库断言、后者只能锁"参数面"；② **通用词短名禁止盲替换**（`timeframe`/`enabled`/`symbols` 等 10 个词在无关语境大量出现）；③ **指纹键不可动**：`_strategy_drl_identity_config` 的语义键与字段名无关，改它会让全部锚点失效。另：`extra="ignore"` 使漏迁配置**静默失效**，故迁移必须配告警。
```

- [ ] **Step 2: spec 状态行更新**

`docs/superpowers/specs/2026-10-10-param-rename-design.md` 第 4 行 `状态：已批准（用户逐节确认）` → `状态：已实施（见 docs/superpowers/plans/2026-10-10-param-rename.md）`

- [ ] **Step 3: 终验**

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_param_rename_lock.py tests\test_param_values_unchanged.py tests\test_param_rename_migration.py tests\test_ai_params_registry.py tests\test_ai_params_api.py tests\test_ai_params_ui_contract.py tests\test_validate_config.py -q -p no:randomly
.\.venv\Scripts\python.exe -m ruff check config/ drl/ web/api/ scripts/ tests/
.\.venv\Scripts\python.exe scripts\check_js.py
.\.venv\Scripts\python.exe scripts\validate_config.py
.\.venv\Scripts\python.exe scripts\migrate_param_names.py --dry-run
```
Expected: 测试全 PASS；ruff 干净；check_js 退出码 0；校验器通过；迁移 dry-run 报"0 个"待改键

- [ ] **Step 4: 提交**

```bash
git add "docs/开发流程与工具链探索报告.md" docs/superpowers/specs/2026-10-10-param-rename-design.md
git commit --no-verify -m "docs: 参数重命名 round22f 留档 + spec 状态更新"
```

---

## 自审记录

**Spec 覆盖检查：**
- 命名方案 + 71 项对照表（spec §命名方案）→ Task 1 `SHORT_MAP`（71 项逐字）+ Task 2 全面应用 ✅
- 一名到底 / 删除 `settings_field()`（spec §架构）→ Task 2 Step 4 + 锁测试 `test_no_settings_field_accessor_left` ✅
- `validate_config` 派生化（spec §架构）→ Task 4 ✅
- 迁移脚本（行级/幂等/备份/未知键不猜）（spec §迁移机制）→ Task 1 Step 3 + 测试 4 例 ✅
- 漏迁三道告警（spec §迁移机制）→ Task 3 Step 3/4/5 ✅
- 验证六层（spec §验证策略）→ ①值不变 Task 1 Step 6 + Task 2 Step 9；②字段名锁 + 短名锁 Task 2 Step 1；③AST 契约 Task 2 Step 1；④注册表契约 Task 2 Step 1；⑤迁移脚本测试 Task 1；⑥回归 Task 2 Step 10 / Task 6 Step 3 ✅
- 35 处兜底对齐 + 锁（spec §顺带修复）→ Task 5 ✅
- 范围边界（不改指纹键/DB/模块名/历史文档）（spec §范围边界）→ Global Constraints + Task 2 Step 5/6/8 的显式禁令 + 锁测试豁免清单 ✅

**占位符扫描：** 无 TBD/TODO；71 项映射为完整字面量；每步含可执行命令与预期结果。

**类型一致性：** `SHORT_MAP`（旧短名→新名）在 Task 1 定义，Task 2 的锁测试与 Task 3 的检测共用；`RENAME_MAP`（`evolve_*`→新名）由 `SHORT_MAP` 派生；`detect_legacy_param_keys(yaml_path=None)` 在 Task 3 定义并用于 API；`build_evolve_schema()` 在 Task 4 定义并被其测试引用。
