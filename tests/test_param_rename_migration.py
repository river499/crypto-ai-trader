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


# ---- 漏迁三道告警（启动 / API+面板 / 校验器）之一：检测函数 ----

def test_detect_legacy_param_keys(tmp_path):
    """漏迁检测：yaml 里有旧键时必须报出来（extra="ignore" 会静默失效，必须喊）。"""
    from config import settings as cs
    cfg = tmp_path / "config.yaml"
    cfg.write_text("engine_enabled: true\nevolve_symbols: [BTC/USDT]\n", encoding="utf-8")
    keys = cs.detect_legacy_param_keys(cfg)
    assert keys == ["evolve_symbols"]


def test_detect_legacy_param_keys_clean(tmp_path):
    """已迁移的 yaml 必须返回空。"""
    from config import settings as cs
    cfg = tmp_path / "config.yaml"
    cfg.write_text("engine_enabled: true\nengine_symbols: [BTC/USDT]\n", encoding="utf-8")
    assert cs.detect_legacy_param_keys(cfg) == []


def test_detect_legacy_param_keys_reports_all_sorted_and_survives_bad_input(tmp_path):
    """多个旧键按名排序返回；文件缺失/坏 yaml 返回空表（检测器自身不得拦住启动）。"""
    from config import settings as cs
    cfg = tmp_path / "config.yaml"
    cfg.write_text("evolve_timeframe: 1h\nevolve_symbols: [BTC/USDT]\nengine_enabled: true\n",
                   encoding="utf-8")
    assert cs.detect_legacy_param_keys(cfg) == ["evolve_symbols", "evolve_timeframe"]
    assert cs.detect_legacy_param_keys(tmp_path / "missing.yaml") == []
    bad = tmp_path / "bad.yaml"
    bad.write_text("evolve_symbols: [BTC/USDT\n  bad: : indent", encoding="utf-8")
    assert cs.detect_legacy_param_keys(bad) == []


def test_real_config_has_no_legacy_keys():
    """生产 config/config.yaml 零旧键（Task 2 迁移完成的回归锁，替代人工 dry-run）。"""
    from config.settings import detect_legacy_param_keys
    assert detect_legacy_param_keys() == [], "config.yaml 又出现 evolve_* 旧键，请跑迁移脚本"


# ---- 漏迁三道告警之二：API 暴露 + 面板顶部提示（接线三点） ----

class _StubEvolve:
    """最小 EvolveEngine 桩：GET /config 只需 config_keys。"""

    config_keys: dict = {}


class _StubEngine:
    evolve = _StubEvolve()


def test_evolve_config_api_reports_legacy_keys(monkeypatch):
    """GET /api/evolve/config 必须把残留旧键带出来（面板据此亮警告）。"""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import web.api.evolve as ev

    monkeypatch.setattr(ev, "detect_legacy_param_keys", lambda *a, **k: ["evolve_symbols"])
    app = FastAPI()
    app.include_router(ev.router)
    app.state.engine = _StubEngine()
    r = TestClient(app).get("/api/evolve/config")
    assert r.status_code == 200, r.text
    assert r.json()["legacy_keys"] == ["evolve_symbols"], "面板拿不到漏迁告警"


def test_legacy_warning_wired_in_remaining_surfaces():
    """漏迁旧键告警的现有接线面（2026-10-11 AI 参数面板整体下线后）。

    仍在的两处（正向断言，缺一不可）：
      · 启动告警：settings 导入时 detect_legacy_param_keys() 命中即 log.warning
      · API 面：GET /api/evolve/config 返回 legacy_keys（见 test_evolve_config_api_reports_legacy_keys）
    已退休的 UI 面（反向断言，防复活）：
      · 面板提示块（v-if="aiLegacyKeys.length"）与面板本体
    JS 侧数据管线（ref / fetchEvolveConfig 赋值 / setup 导出）保留：面板若回归，数据源即刻可用。
    """
    fe = (ROOT / "web/static/index.html").read_text(encoding="utf-8")
    assert "const aiLegacyKeys = ref([])" in fe, "缺 ref 声明"
    start = fe.find("async function fetchEvolveConfig")
    assert start != -1
    body = fe[start:fe.find("\n    async function ", start + 10)]
    assert "aiLegacyKeys.value = " in body and "d.legacy_keys" in body, "fetchEvolveConfig 未赋值"
    assert "aiMeta, aiGroupOpen, aiLegacyKeys," in fe, "setup 未导出 aiLegacyKeys"
    # UI 面已随面板下线：提示块与面板本体都不得复活
    assert 'v-if="aiLegacyKeys.length"' not in fe, "面板提示块已下线，不得复活"
    assert "aiLegacyKeys.join" not in fe, "面板提示块已下线，不得复活"
    assert "AI 参数中心" not in fe, "AI 参数面板已下线"
    # 启动告警是仍生效的真源，必须接线
    st = (ROOT / "config/settings.py").read_text(encoding="utf-8")
    assert "_legacy_keys = detect_legacy_param_keys()" in st, "启动漏迁告警未接线"
    assert "if _legacy_keys:" in st, "启动漏迁告警缺命中分支"
