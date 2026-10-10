"""AI 参数中心 UI 契约：分组渲染/折叠/推荐值/依赖提示/保存/导出。"""
from pathlib import Path

HTML = Path("web/static/index.html").read_text(encoding="utf-8")


def test_panel_rendered_from_registry_meta():
    """面板由 meta.groups 驱动（不是 71 个硬编码输入框）。"""
    assert "AI 参数中心" in HTML
    assert 'v-for="g in aiMeta.groups"' in HTML
    assert 'v-for="p in g.params"' in HTML


def test_group_collapse_and_recommended_markers():
    """折叠态 + 推荐值 ★ + 依赖提示 ⚠ 均存在。"""
    assert "aiGroupOpen[g.key]" in HTML
    assert "p.recommended" in HTML
    assert "p.depends" in HTML
    assert "仅配置文件" in HTML


def test_meta_loaded_from_config_api():
    """fetchEvolveConfig 消费 meta 并初始化折叠态（高级组默认折叠）。"""
    start = HTML.find("async function fetchEvolveConfig()")
    assert start != -1
    body = HTML[start:start + 900]
    assert "d.meta" in body and "aiMeta.groups" in body
    assert "g.collapsed" in body


def test_save_function_and_exports():
    """saveAiParams 提交全部可热改参数；符号从 setup 导出。"""
    assert "async function saveAiParams()" in HTML
    save_start = HTML.find("async function saveAiParams()")
    save_body = HTML[save_start:save_start + 1200]
    assert "confirm_shrink" in save_body, "保存需带降池确认位"
    assert "p.editable" in save_body
    ret = HTML[HTML.find("return {view, settingsTab"):]
    for name in ("aiMeta", "aiGroupOpen", "saveAiParams"):
        assert name in ret, name + " 未从 setup 导出"
