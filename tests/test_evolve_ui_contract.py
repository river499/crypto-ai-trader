"""持续进化页精简契约（2026-10-11）。

用户裁定：**彻底放弃 DRL 策略训练，全力投入 DRL 因子挖掘**；配置参数不再由用户配置
（软件强制）。本页只剩三样——训练标的/周期选择、训练轮次曲线、只读运行状态标识。

本文件覆盖两面，缺一不可：
  ① 正面：曲线窗口 / 曲线渲染 / 品种-周期选择 / 只读状态 必须存在且接线正确；
  ② 反面：被删掉的区块（KPI 磁贴、模型状态卡、手动 DRL 实验台、配置分区、版本弹层、
     侧边栏二级菜单、策略训练触发入口）**不得复活**——这是本次精简的核心诉求。

模式与 tests/test_backtest_ui_contract.py 同款：读 index.html 断言结构。
"""
from pathlib import Path


HTML = Path("web/static/index.html").read_text(encoding="utf-8")

VIEW_START = "<!-- ========== 持续进化引擎 =========="
VIEW_END = "<!-- ========== 历史战绩 =========="


def _setup_return() -> str:
    """setup() 的 return 对象片段（新增响应式量必须出现在这里才能进模板）。"""
    anchor = HTML.find("return {view, settingsTab")
    assert anchor != -1, "setup return 锚点丢失（组件结构被改动？）"
    return HTML[anchor:]


def _evolve_view() -> str:
    """持续进化视图模板（到「历史战绩」注释为止）。"""
    start = HTML.find(VIEW_START)
    assert start != -1, "持续进化视图模板起点丢失"
    end = HTML.find(VIEW_END, start)
    assert end != -1, "持续进化视图模板终点丢失"
    return HTML[start:end]


def _evolve_head() -> str:
    """页头（状态标识所在块）：从 page-head 到唯一编辑区窗口之前。"""
    v = _evolve_view()
    start = v.find('class="page-head evolve-page-head"')
    assert start != -1, "持续进化页头丢失"
    end = v.find('<div class="mac-window evolve-config-bar">', start)
    assert end != -1, "品种/周期窗口丢失"
    return v[start:end]


def _sidebar() -> str:
    start = HTML.find('<div class="sb-body">')
    assert start != -1, "侧边栏模板丢失"
    end = HTML.find('<div class="sb-foot">', start)
    assert end != -1, "侧边栏 foot 丢失"
    return HTML[start:end]


# ────────────────────────────── ① 保留项 ──────────────────────────────

def test_curve_window_present():
    """训练轮次曲线窗口整块保留（画布挂载点 + 空态 + 统计 + 图例）。"""
    v = _evolve_view()
    assert '<div class="mac-window evolve-main-curve">' in v
    assert 'id="evolveCurveChart"' in v
    assert "evolveCurveHasData" in v
    assert 'class="evolve-curve-stats"' in v and "{{evolveCurveStat}}" in v
    assert 'class="evolve-curve-foot"' in v
    assert "evolve-legend-dot" in v


def test_curve_render_function_wired():
    """曲线渲染函数存在且绑到同一画布 id（防"窗口还在、代码没了"）。"""
    start = HTML.find("function renderEvolveCurve")
    assert start != -1, "renderEvolveCurve 丢失"
    body = HTML[start:HTML.find("function setEvolveRange", start)]
    assert "document.getElementById('evolveCurveChart')" in body, "渲染函数未绑画布 id"
    assert "initChart('evolveCurveChart'" in body, "渲染函数未初始化画布实例"
    assert "evolveVisual(evolveCurveModel.value)" in body, "渲染函数未取轮次数据"


def test_curve_fixed_to_factor_miner():
    """曲线固定因子挖掘：默认模型 = factor_miner，模板里没有模型/谱系切换 seg。"""
    assert "const evolveCurveModel = ref('factor_miner')" in HTML
    v = _evolve_view()
    for token in ("setEvolveCurveModel", "evolveCurveModel===", "evolveLineageOpen", "谱系"):
        assert token not in v, token + " 不得出现在视图（曲线切换 seg 已删）"


def test_red_dot_track_is_main_grid():
    """红点语义（拦截/回退）仍画在主图事件轨上——曲线保留项的核心可读性。"""
    start = HTML.find("function renderEvolveCurve")
    body = HTML[start:HTML.find("function setEvolveRange", start)]
    assert "{type:'scatter', name:'拦截/回退', yAxisIndex:1" in body


def test_curve_legend_is_factor_only():
    """图例只描述因子曲线：挑战者是策略 DRL 谱系概念，已随策略训练一并退场。"""
    v = _evolve_view()
    assert "挑战者" not in v, "挑战者图例/统计不得复活（策略 DRL 概念）"
    assert "fitness（每轮训练目标）" in v and "拦截 / 回退轮次" in v


def test_symbol_selector_present_and_exported():
    """品种多选下拉（原训练标的池）保留，且 setup 导出齐全。"""
    v = _evolve_view()
    assert "{{evolveSymbolsLabel}}" in v
    assert "formDrop==='evolveSymbols'" in v
    assert "toggleEvolveSymbol(s)" in v
    assert "evolveSymbolOptions" in v
    assert "addEvolveSymbolManual()" in v
    assert "normSymbols(evolveConfig.engine_symbols)" in v
    ret = _setup_return()
    for name in ("evolveSymbolOptions", "evolveSymbolManual", "evolveSymbolsLabel",
                 "toggleEvolveSymbol", "addEvolveSymbolManual", "normSymbols"):
        assert name in ret, name + " 未从 setup 导出"


def test_timeframe_selector_present():
    v = _evolve_view()
    assert 'v-model="evolveConfig.engine_timeframe"' in v
    assert ':options="evolveTfOptions"' in v
    assert "evolveTfOptions" in _setup_return()


def test_save_config_button_and_payload():
    """保存入口只提交「标的池 + 周期」（其余参数由软件强制，页面不再可配）。"""
    v = _evolve_view()
    assert "@click=\"saveEvolveConfig()\"" in v, "保存按钮丢失"
    start = HTML.find("async function saveEvolveConfig()")
    assert start != -1, "saveEvolveConfig 丢失"
    end = HTML.find("// 保存 AI 参数（面板已下线", start)
    assert end > start, "saveEvolveConfig 片段终点锚点丢失"
    body = HTML[start:end]
    assert "engine_symbols" in body and "engine_timeframe" in body
    assert "confirm_shrink" in body, "缺降池确认位"
    assert "'/evolve/config'" in body and "POST" in body
    assert "changes[" not in body, "只允许提交标的池+周期，不得夹带其它参数键"


def test_readonly_status_present():
    """页头只读状态标识：运行中 / 已暂停 / 已停用，依据 running/paused/engine_enabled。"""
    v = _evolve_view()
    assert 'class="evolve-run-state"' in v
    assert "evolveRunState.label" in v and "evolveRunState.tone" in v
    start = HTML.find("const evolveRunState = computed")
    assert start != -1, "evolveRunState computed 丢失"
    body = HTML[start:start + 700]
    for token in ("'运行中'", "'已暂停'", "'已停用'",
                  "evolveStatus.running", "evolveStatus.paused", "evolveStatus.engine_enabled"):
        assert token in body, "状态判定缺 " + token
    assert "evolveRunState" in _setup_return(), "evolveRunState 未从 setup 导出"


def test_head_has_no_action_buttons():
    """页头除状态标识外不得有任何按钮（暂停/恢复/启用/导出/刷新/配置触发全删）。"""
    head = _evolve_head()
    assert "<button" not in head, "页头不得再有按钮"
    for call in ("evolvePause()", "evolveResume()", "evolveEnable()", "fetchEvolveStatus()",
                 "evolveDisable()", "toggleEvolvePanel", "toggleEvolveTopMenu"):
        assert call not in head, call + " 不得出现在页头"


def test_page_head_status_css():
    """状态标识有样式（三态各有色），断点保留一项防回归。"""
    assert ".evolve-run-state.on-running" in HTML
    assert ".evolve-run-state.on-paused" in HTML
    assert ".evolve-run-state.on-off" in HTML
    assert "@media (max-width:700px){" in HTML
    assert ".evolve-page-head .page-actions{flex:none;flex-wrap:wrap;justify-content:flex-end}" in HTML


def test_curve_canvas_texture():
    # 用户验收反馈：图表画布按方案稿 v4 补紫渐变底+虚线描边
    assert "linear-gradient(180deg,rgba(125,59,237,.05)" in HTML
    assert "border:1px dashed var(--border);border-radius:var(--r-md)" in HTML


def test_chart_height_260():
    v = _evolve_view()
    assert v.count("height:260px") >= 2
    assert "height:220px" not in v


def test_dual_column_layout_retired():
    for cls in (".evolve-layout", ".evolve-main-column", ".evolve-side-column"):
        assert cls not in HTML, cls + " 不得复活"


def test_evolve_view_has_no_emoji():
    v = _evolve_view()
    # 约束 4：文件内不落 emoji 字面量——用码点表构造等价的禁用字符表
    blocked = "".join(map(chr, (0x1F4C8, 0x1F9EA, 0x1F9E0, 0x1F916, 0x1F9EC, 0x23F8, 0x26A1, 0x231A, 0x1F680, 0x1F3AF, 0x1F527)))
    assert not any(ch in v for ch in blocked)


def test_no_text_warning_glyph_in_view():
    # 仓库约定：视图内不得出现文本告警字符（用文字 + 颜色）
    assert "⚠" not in _evolve_view()


# ────────────────────────────── ② 反向断言（防复活） ──────────────────────────────

def test_kpi_tiles_removed_everywhere():
    """KPI 磁贴（markup + CSS + 数据层）整块退场。"""
    for token in ("evolve-kpi", "kpiTileClick", "evolveKpiTiles", "evolveKpiLoops",
                  "evolveAccentModel"):
        assert token not in HTML, token + " 不得复活"


def test_deleted_windows_and_sections_removed():
    """模型状态卡 / 手动 DRL 实验台 / 配置分区（含 AI 参数中心）/ 版本弹层：全部退场。"""
    v = _evolve_view()
    for token in ("evolve-main-models", "evolve-lab", "evolve-sections"):
        assert token not in HTML, token + " 不得复活"
    for token in ("AI 参数中心", "立即策略训练", "立即因子挖掘", "手动 DRL 实验台",
                  "模型状态", "手动触发训练", "回退基线", "保存 AI 参数"):
        assert token not in v, token + " 不得回到持续进化页"


def test_versions_overlay_removed_everywhere():
    for token in ("evolveVersionsOpen", "evolveVersionTitle", "evolveVersions",
                  "showEvolveVersions", "evolveRollback", "closeEvolveVersions"):
        assert token not in HTML, token + " 不得复活"


def test_secondary_nav_and_panel_sections_removed_everywhere():
    for token in ("evolveNavOpen", "EVOLVE_NAV_CHILDREN", "toggleEvolveNav", "goEvolveSection",
                  "evolvePanelSection", "evolvePanelSectionTitle", "openEvolveSection"):
        assert token not in HTML, token + " 不得复活（二级菜单/浮层分区已撤销）"


def test_anchor_and_trigger_markup_removed():
    v = _evolve_view()
    for token in ("evolveAnchorIssues", "resetEvolveAnchor", "evolve-pop-anchor",
                  "triggerFactorMiner", "triggerStrategyDrl", "drlMode", "drlPanelOpen",
                  "deployEvolveFactor", "goEvolveComboBacktest"):
        assert token not in v, token + " 不得回到持续进化页"


def test_sidebar_evolve_is_plain_nav_item():
    """侧边栏「持续进化」是普通导航项：无二级菜单、无父项特判。"""
    sb = _sidebar()
    assert '<button v-for="it in g.items" :key="it.key" class="sb-item"' in sb
    assert '@click="switchView(it.key)"' in sb
    assert "it.key==='evolve'" not in sb, "不得再对 evolve 做导航特判"
    assert "sb-item-sub" not in HTML, "二级子项样式/标记不得残留"
    assert "template v-for=\"it in g.items\"" not in sb, "导航项不得再包一层 template"


def test_runtime_panel_present_readonly_and_data_backed():
    """右栏「运行情况」（2026-10-11 用户要求：配置卡右侧留白改显示运行情况）。

    ① 两栏布局存在（左=唯一可编辑处，右=运行情况 + 软件强制参数）；
    ② 运行情况是**只读**的（列内不得出现按钮/输入/下拉控件）；
    ③ 字段必须取自 /api/evolve/status 的真实键，不得凭空造字段（曾有过前科风险）；
    ④ 挂秒级时钟，下一轮倒计时才会动。
    """
    v = _evolve_view()
    assert 'class="mac-body evolve-config-grid"' in v
    assert "训练配置与运行情况" in v
    assert '<div class="mac-label">运行情况</div>' in v
    assert "训练参数（软件强制 · 只读）" in v
    assert "evolveRuntimeRows" in v and "evolveForcedRows" in v
    ret = _setup_return()
    assert "evolveRuntimeRows, evolveForcedRows," in ret, "新增响应式量未导出到模板"

    start = v.find('<div class="mac-label">运行情况</div>')
    assert start != -1
    blk = v[start:v.find("训练轮次曲线", start)]
    for bad in ("<button", "<input", "<mac-select"):
        assert bad not in blk, f"运行情况必须只读，列内出现了 {bad}"

    js = HTML[HTML.find("const evolveRuntimeRows = computed"):HTML.find("const evolveForcedRows")]
    for key in ("factor_miner", "supervisor", "current_symbol", "reject_streak", "next_run",
                "last_success", "stalled", "heartbeat_age", "loops_alive", "combo"):
        assert key in js, f"运行情况引用了不存在的字段: {key}"
    assert "void clock.value" in js, "未挂秒级时钟：下一轮倒计时不会刷新"

    js2 = HTML[HTML.find("const evolveForcedRows = computed"):]
    js2 = js2[:js2.find("});")]
    for key in ("factor_interval", "engine_rolling_window", "engine_rollback_threshold",
                "stall_rounds"):
        assert key in js2, f"软件强制参数引用了不存在的字段: {key}"
    # 训练标的/周期是左侧可编辑项，不得混进"软件强制"清单（语义自相矛盾）
    for key in ("engine_symbols", "engine_timeframe"):
        assert key not in js2, f"{key} 是可编辑项，不得列为软件强制"


def test_curve_range_shortcut_has_active_state():
    """曲线范围快捷按钮（全部/最近120/最近50）必须有选中态。

    2026-10-11 修复：原三个按钮没有任何 :class 绑定，点了看不出当前档位；
    且高亮必须跟随**真实视窗**——用户手动缩放后不得继续谎报"最近 N"。
    """
    v = _evolve_view()
    for expr in ('{active: evolveRangeWin===null}', '{active: evolveRangeWin===120}',
                 '{active: evolveRangeWin===50}'):
        assert expr in v, f"范围按钮缺选中态绑定: {expr}"
    assert "evolveRangeWin" in _setup_return(), "evolveRangeWin 未导出到模板"
    assert "evolveRangeWin.value = win ? win : null;" in HTML, "setEvolveRange 未记录所选档位"
    assert "if (_w !== Math.min(total, evolveRangeWin.value)) evolveRangeWin.value = null;" in HTML, \
        "手动缩放后未清除档位高亮（会谎报当前范围）"


def test_curve_tooltip_fields_are_honest():
    """曲线浮窗字段诚实化（2026-10-11）：不得再把占位 0 当真实数据显示。

    背景：`decay` / `position_ratio` / `oos_ret` 三列在 factor_miner 行曾是占位 0
    （前两者已由引擎改为实测值，oos_ret 尚未接线），旧浮窗直接打印数字 ⇒ 用户看到
    "衰减=0 仓位=0"这种与事实相反的读数。

    · factor 行 decay：−9.0 哨兵（不可判定）与 0.0 占位（无法与真实零落差区分）都显示「—」；
      真实值带符号（负 = 样本外不比验证段差），标签用「IC落差」
    · 策略行同列是 [0,1] 比例 ⇒ 标签保留「衰减」（同列两种量纲，标签必须分开）
    · factor 行 oos_ret / position_ratio 的 0 亦为历史占位 ⇒ 显示「—」
    """
    assert "const isFactor = evolveCurveModel.value === 'factor_miner';" in HTML
    assert "if (d === -9.0 || d === 0) return '—';" in HTML, "哨兵/占位未拦成「—」"
    assert "const _decayLabel = isFactor ? 'IC落差' : '衰减';" in HTML, "同列两种量纲的标签未分开"
    assert "const _oosTxt = (isFactor && (!r.oos_ret || r.oos_ret === -9.0)) ? '—' : num(r.oos_ret);" in HTML, \
        "oos_ret 的哨兵(-9.0)/占位(0.0)未拦成「—」"
    assert "const _posTxt = (isFactor && !r.position_ratio) ? '—' : num(r.position_ratio);" in HTML
    # 旧写法（直接打印三个可能为占位的数字）不得复活
    assert "OOS=${num(r.oos_ret)} 衰减=${num(r.decay)} 仓位=${num(r.position_ratio)}" not in HTML, \
        "旧的占位直显写法复活了"
