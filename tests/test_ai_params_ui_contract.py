"""AI 参数中心 UI 契约：分组渲染/折叠/推荐值/说明/依赖提示/增量保存/导出。

⚠️ 断言必须锁"真实标记"：早期版本写 `assert "p.recommended" in HTML`，而该子串
其实来自 `p.recommended_note`——真正的 ★ 绑定（当时绑的是 `p.core`）从未被断言，
于是"推荐值从未渲染"这个缺陷一路通过了测试（终审 CRITICAL）。此处改为断言渲染
本体，删掉推荐 UI 就会失败。
"""
from pathlib import Path

HTML = Path("web/static/index.html").read_text(encoding="utf-8")


def _extract_div(html: str, start: int) -> str:
    """从 start（`<div` 处）按深度计数取出完整 div 片段（与 scripts/check_js.py 同法）。"""
    i, depth = start, 0
    while i < len(html):
        if html.startswith("<div", i):
            depth += 1
            i += 4
        elif html.startswith("</div>", i):
            depth -= 1
            i += 6
            if depth == 0:
                return html[start:i]
        else:
            i += 1
    raise AssertionError("片段内 <div> 未闭合")


def _param_row() -> str:
    """「AI 参数中心」里 `v-for="p in g.params"` 的单个参数行（含其全部子元素）。

    行外渲染引用 `p.*` 会抛 TypeError 白屏（eb21a45 修的正是这个），
    所以新标记必须断言在行**内**。
    """
    start = HTML.find('<div v-for="p in g.params"')
    assert start != -1, "找不到参数行模板"
    return _extract_div(HTML, start)


def test_panel_rendered_from_registry_meta():
    """面板由 meta.groups 驱动（不是 71 个硬编码输入框）。"""
    assert "AI 参数中心" in HTML
    assert 'v-for="g in aiMeta.groups"' in HTML
    assert 'v-for="p in g.params"' in HTML


def test_group_collapse_and_recommended_markers():
    """折叠态 + 推荐值 ★（绑 recommended，不绑 core）+ 依赖提示 ⚠ 均存在。"""
    assert "aiGroupOpen[g.key]" in HTML
    assert "p.depends" in HTML
    assert "仅配置文件" in HTML
    row = _param_row()
    assert 'v-if="p.recommended != null"' in row, "★/推荐行须以推荐值是否存在判定"
    assert 'title="已实测推荐值">★</span>' in row, "★ 必须绑已实测推荐值（图例语义）"
    assert ">核心</span>" in row, "核心参数需保留独立标记"
    assert 'title="核心参数">★</span>' not in row, "★ 不得再绑 core（图例说 ★=已实测推荐值）"


def test_recommended_value_rendered_and_click_to_fill():
    """推荐值本体 + 一键采用：渲染在参数行内，且真能填回 evolveConfig。"""
    row = _param_row()
    assert "推荐 <b" in row, "推荐值本体未渲染"
    assert "p.recommended === false" in row, "推荐值需处理 false（如 strategy_drl_enabled）"
    assert '@click="useRecommended(p)"' in row, "缺一键采用按钮"
    assert 'v-if="p.editable"' in row, "采用按钮只对可热改参数显示"
    start = HTML.find("function useRecommended(p)")
    assert start != -1, "缺 useRecommended 函数"
    assert "evolveConfig[p.key] = p.recommended" in HTML[start:start + 400], "采用未写回配置"


def test_param_desc_rendered_as_visible_caption():
    """`desc`（71 个全有）必须渲染成可见正文，不再只藏在 label 的 title 里。"""
    row = _param_row()
    assert "{{p.desc}}" in row, "desc 未作为正文渲染"
    assert 'title="p.desc"' in row, "hover tooltip 可保留"
    assert "p.recommended_note" in row, "推荐依据说明仍须展示"


def test_meta_loaded_from_config_api():
    """fetchEvolveConfig 消费 meta 并初始化折叠态（高级组默认折叠）。"""
    start = HTML.find("async function fetchEvolveConfig()")
    assert start != -1
    body = HTML[start:start + 900]
    assert "d.meta" in body and "aiMeta.groups" in body
    assert "g.collapsed" in body


def test_save_ai_params_is_incremental_and_exports():
    """saveAiParams 只提交与后端真值不同的键；无改动时不提交空操作。"""
    start = HTML.find("async function saveAiParams()")
    assert start != -1
    body = HTML[start:HTML.find("function useRecommended(p)", start)]
    assert "confirm_shrink" in body, "保存需带降池确认位"
    assert "p.editable" in body
    assert "aiConfigSnapshot" in body, "缺后端真值快照（增量提交的比对基线）"
    assert "JSON.stringify(v) === JSON.stringify(aiConfigSnapshot[p.key])" in body, "未按值比对"
    assert "changed.push(p.key)" in body, "未记录改动键"
    assert "AI 参数无改动" in body, "无改动时应明确提示而不是提交空操作"
    assert "Object.keys(d.applied).length" not in body, (
        "不得再以 applied 条数报生效数：apply_config 会持久化每个提交键，1 项改动也报 ~41 项")
    ret = HTML[HTML.find("return {view, settingsTab"):]
    for name in ("aiMeta", "aiGroupOpen", "saveAiParams", "useRecommended"):
        assert name in ret, name + " 未从 setup 导出"
