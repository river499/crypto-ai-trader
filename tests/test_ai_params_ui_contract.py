"""AI 参数面板下线后的 UI 契约（2026-10-11）。

用户裁定：**配置参数不再让用户配（软件强制）**——持续进化页精简为
「品种/周期选择 + 训练轮次曲线 + 只读运行状态」。原「AI 参数中心」面板
（分组折叠 / ★已实测推荐值 / 一键采用 / 增量保存 / 漏迁告警）已整体从 UI 移除。

因此本文件由"面板必须存在"翻转为**反向契约 + 唯一配置通路**：
  ① 面板标记（markup）不得复活——本页不再暴露任何参数编辑面；
  ② 「标的池 + 周期」这条剩下的唯一配置通路必须仍然可用且只提交这两个字段。

注：`saveAiParams` / `useRecommended` 等 JS 按用户要求保留（页面不再调用），
故这里只断言**模板引用**消失，不断言函数体删没删——JS 残留不是本契约的失败条件。
"""
from pathlib import Path

HTML = Path("web/static/index.html").read_text(encoding="utf-8")

VIEW_START = "<!-- ========== 持续进化引擎 =========="
VIEW_END = "<!-- ========== 历史战绩 =========="


def _evolve_view() -> str:
    start = HTML.find(VIEW_START)
    assert start != -1, "持续进化视图模板起点丢失"
    end = HTML.find(VIEW_END, start)
    assert end != -1, "持续进化视图模板终点丢失"
    return HTML[start:end]


def _setup_return() -> str:
    anchor = HTML.find("return {view, settingsTab")
    assert anchor != -1, "setup return 锚点丢失（组件结构被改动？）"
    return HTML[anchor:]


def _save_evolve_config_body() -> str:
    start = HTML.find("async function saveEvolveConfig()")
    assert start != -1, "saveEvolveConfig 丢失"
    end = HTML.find("// 保存 AI 参数（面板已下线", start)
    assert end > start, "saveEvolveConfig 片段终点锚点丢失"
    return HTML[start:end]


def test_ai_params_panel_markup_removed():
    """面板本体标记整体退场：分组 v-for / 参数行 / 保存按钮 / 折叠 / 推荐值 / 依赖提示。"""
    for token in ("AI 参数中心", 'v-for="g in aiMeta.groups"', 'v-for="p in g.params"',
                  '@click="saveAiParams()"', '@click="useRecommended(p)"',
                  'title="已实测推荐值"', "{{p.desc}}", "{{p.depends}}",
                  "仅配置文件", "保存 AI 参数（热更新）"):
        assert token not in HTML, token + " 不得复活（AI 参数面板已下线）"


def test_evolve_view_exposes_no_param_editing():
    """视图内不得再出现任何参数编辑面（面板 ref / 分组折叠 / 漏迁告警 / 旧参数键）。"""
    v = _evolve_view()
    for token in ("aiMeta", "aiGroupOpen", "aiLegacyKeys", "saveAiParams", "useRecommended",
                  "evolveConfig.factor_", "evolveConfig.strategy_", "evolveConfig.risk_",
                  "evolveConfig.engine_rolling_window", "evolveConfig.engine_rollback_threshold"):
        assert token not in v, token + " 不得回到持续进化页"


def test_group_collapse_and_recommended_markers_gone():
    """折叠/★/依赖提示的具体接线也一并消失（防只删外壳留内脏）。"""
    for token in ('@click.stop="aiGroupOpen[g.key]=!aiGroupOpen[g.key]"',
                  ':aria-expanded="aiGroupOpen[g.key]',
                  'v-if="p.recommended != null"', 'v-if="p.editable"',
                  ">核心</span>", "p.recommended_note"):
        assert token not in HTML, token + " 不得复活"


def test_symbols_and_timeframe_still_configurable():
    """唯一保留的配置通路：标的池多选 + 训练周期 + 保存。"""
    v = _evolve_view()
    assert "{{evolveSymbolsLabel}}" in v, "标的池下拉丢失"
    assert "formDrop==='evolveSymbols'" in v
    assert "toggleEvolveSymbol(s)" in v and "addEvolveSymbolManual()" in v
    assert 'v-model="evolveConfig.engine_timeframe"' in v, "训练周期选择丢失"
    assert '@click="saveEvolveConfig()"' in v, "保存按钮丢失"


def test_save_payload_only_symbols_and_timeframe():
    """保存只提交 标的池 + 周期（+ 降池确认位），不得夹带其它参数键。"""
    body = _save_evolve_config_body()
    assert "engine_symbols" in body and "engine_timeframe" in body
    assert "confirm_shrink" in body, "主动保存须带降池确认位（后端对收缩要求确认）"
    assert "POST" in body and "'/evolve/config'" in body
    assert "changes[" not in body, "不得再逐键拼装参数（面板已下线）"


def test_form_filled_from_backend_truth():
    """表单仍从后端真值回填：页面显示的品种/周期必须来自 /evolve/config。"""
    start = HTML.find("async function fetchEvolveConfig()")
    assert start != -1, "fetchEvolveConfig 丢失"
    body = HTML[start:HTML.find("async function saveEvolveConfig()", start)]
    assert "Object.assign(evolveConfig, d.config)" in body, "表单未回填后端真值"


def test_setup_export_covers_remaining_controls():
    ret = _setup_return()
    for name in ("evolveConfig", "fetchEvolveConfig", "saveEvolveConfig",
                 "evolveSymbolOptions", "evolveSymbolManual", "evolveSymbolsLabel",
                 "toggleEvolveSymbol", "addEvolveSymbolManual", "evolveTfOptions",
                 "evolveRunState"):
        assert name in ret, name + " 未从 setup 导出（模板绑定会静默失效）"
