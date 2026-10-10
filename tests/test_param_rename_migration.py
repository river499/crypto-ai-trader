"""迁移脚本契约：行级替换、注释保留、幂等、备份、未知旧键不猜。

注意：本文件**不写旧字段名字面量**——旧键一律由 RENAME_MAP 反查构造。
`tests/test_param_rename_lock.py` 的字段名锁要求全仓库（含测试）零残留，
而这里测的正是"旧键 → 新名"的替换行为，两者只能这样共存（映射是唯一真源）。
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


_MIG = _load("migrate_param_names", "scripts/migrate_param_names.py")
# 新名 -> 旧字段名（反查唯一映射；不新增第二份真源）
_OLD_OF: dict[str, str] = {new: old for old, new in _MIG.RENAME_MAP.items()}


def old_of(new_name: str) -> str:
    """取某个新名对应的旧字段名（供构造"改前"配置文本）。"""
    return _OLD_OF[new_name]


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
    old_enabled = old_of("engine_enabled")
    old_symbols = old_of("engine_symbols")
    old_vol = old_of("risk_vol_penalty")
    src = (
        "# 持续进化配置\n"
        f"{old_enabled}: true          # 总开关\n"
        f"{old_symbols}: [BTC/USDT]    # 标的池\n"
        f"{old_vol}: 40.0\n"
        "unrelated_key: 1\n"
    )
    out, changed, unknown = m.migrate_text(src)
    assert "engine_enabled: true          # 总开关\n" in out
    assert "engine_symbols: [BTC/USDT]    # 标的池\n" in out
    assert "risk_vol_penalty: 40.0\n" in out
    assert "# 持续进化配置\n" in out
    assert "unrelated_key: 1\n" in out
    assert sorted(changed) == sorted([old_enabled, old_symbols, old_vol])
    assert unknown == []


def test_migrate_text_is_idempotent():
    """跑两次结果相同（第二次无改动）。"""
    m = _load("migrate_param_names", "scripts/migrate_param_names.py")
    src = f"{old_of('engine_enabled')}: true\n{old_of('risk_oos_min_bars')}: 250\n"
    once, _, _ = m.migrate_text(src)
    twice, changed, _ = m.migrate_text(once)
    assert once == twice
    assert changed == []


def test_migrate_text_reports_unknown_evolve_keys_without_guessing():
    """没有对应新名的 evolve_* 键：原样保留 + 报告，不删不猜。"""
    m = _load("migrate_param_names", "scripts/migrate_param_names.py")
    unknown_key = "evolve_" + "this_key_does_not_exist"
    old_enabled = old_of("engine_enabled")
    src = f"{old_enabled}: true\n{unknown_key}: 7\n"
    out, changed, unknown = m.migrate_text(src)
    assert f"{unknown_key}: 7\n" in out
    assert unknown == [unknown_key]
    assert changed == [old_enabled]


def test_migrate_does_not_touch_non_key_positions():
    """值里出现的旧名不受影响（只改行首键名）。"""
    m = _load("migrate_param_names", "scripts/migrate_param_names.py")
    old_symbols = old_of("engine_symbols")
    src = f'{old_of("engine_timeframe")}: "15m"   # {old_symbols} 字样在注释里\n'
    out, _, _ = m.migrate_text(src)
    assert out.startswith("engine_timeframe: ")
    assert f"{old_symbols} 字样在注释里" in out, "注释内文本不得被改写"


def test_dump_param_values_covers_71_new_names():
    """快照脚本按新名 dump 71 项。"""
    d = _load("dump_param_values", "scripts/dump_param_values.py")
    values = d.dump()
    assert len(values) == 71
    assert "engine_symbols" in values and "factor_episodes" in values
    assert not any(k.startswith("evolve_") for k in values)
