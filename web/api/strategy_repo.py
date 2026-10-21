"""策略仓库 API：内置模板浏览 + 全策略管理中心（版本号/删除/改名/应用）。

所有在本软件生成的策略（内置 / AI 设计 / AI 迭代 / DRL 训练 / 仓库模板）
都能在这里看到、改名或删除。内置策略受保护不可删除。
"""
import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from strategies.repository import get_by_key, list_repository
from strategies.pine_utils import PINE_TEMPLATE_EXECUTORS, resolve_pine
from strategies import (dynamic_names, get_dynamic, get_strategy, list_strategies,
                        register_dynamic, remove_dynamic, rename_dynamic,
                        retarget_lineage)
from web.deps import get_db, get_engine

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/strategy-repo", tags=["strategy-repo"])


class ApplyIn(BaseModel):
    key: str


class RenameIn(BaseModel):
    old_name: str
    new_name: str


class SaveParamsIn(BaseModel):
    name: str
    params: dict


class DeleteIn(BaseModel):
    name: str


class ImportPineIn(BaseModel):
    """从 TradingView 导入 Pine Script 参数（与前端 buildPine 导出的格式互逆）。"""
    pine_code: str
    name: str = ""            # 可选自定义策略名；缺省取 shorttitle 或 pine_import
    ai_check: bool = False    # 可选：调用户配置的 AI 做参数合理性审查（只警告不阻塞）


# Pine 变量名 → price_action 参数（与前端 buildPine 生成的 input.* 一一对应，
# 见 strategies/pine_utils.py）

@router.post("/import-pine")
async def import_pine(body: ImportPineIn, db=Depends(get_db), engine=Depends(get_engine)):
    """📥 从 TradingView Pine Script 导入策略参数（与工坊导出的 Pine 闭环）。

    流程：本地 regex 解析 input.* → price_action schema 校验/clamp → 注册动态策略并落库。
    ai_check=True 时调用用户配置的 AI 做合理性审查（返回 warnings，不阻塞导入）。
    """
    from strategies.pine_utils import parse_pine_params, pine_shorttitle
    code = (body.pine_code or "").strip()
    if not code:
        raise HTTPException(status_code=400, detail="Pine 代码不能为空")
    params = parse_pine_params(code)
    if not params:
        raise HTTPException(status_code=400, detail="未从 Pine 代码中识别出任何参数；"
                            "请粘贴本软件导出格式的 Pine（含 input.* 参数行）")
    # schema 校验与 clamp（复用执行器 update_params，与 AI 设计策略同一条防线）
    from strategies.price_action import PriceActionStrategy
    stub = PriceActionStrategy()
    applied = stub.update_params(params)
    if not applied:
        raise HTTPException(status_code=400, detail="参数校验失败")

    name = _sanitize_name(body.name or pine_shorttitle(code) or "pine_import")
    if not name or name.isspace():
        name = "pine_import"
    # R3-12 修复：护栏必须覆盖**全部**内置策略。此前硬编码 ("dual_ma","grid","price_action")
    # —— 漏掉 factor_signal / rl_adaptive / meta_controller，于是用这些名字导入 Pine 会
    # 直接顶掉内置策略（`get_strategy` 动态版优先），而列表里内置项随之消失。
    # 名单改为从注册表取，今后新增执行器不会再漏。
    from strategies import _REGISTRY
    if name in _REGISTRY:
        name = "pine_" + name
    # 保留用户导入的原始代码（缺成交标记时补齐）：此前只回填参数不存代码，
    # 前端于是套通用模板显示——图上的买卖点不是用户那份策略的
    from strategies.pine_utils import ensure_trade_markers
    spec = {
        "name": name, "title": "Pine 导入策略",
        "description": f"从 TradingView Pine Script 导入（{len(applied)} 个参数）",
        "logic": "参数来自 TradingView 调优后的 Pine 代码回填",
        # R3：**显式**声明执行器。此前不带 executor，于是落到 `register_dynamic` 的兜底
        # 启发式「名字以 rl_ 开头 ⇒ rl_adaptive」——用户在前端把名字填成 `rl_xxx`
        # （或 Pine 的 shorttitle 就叫这个）时，导入的 price_action 参数会被换一套 schema：
        # 实测取回实例 executor='rl_adaptive'、params 变成 rl_adaptive 的出厂值
        # （model_path=''、buy_zone…），**导入的参数全部丢失**，用户导入的策略根本不在
        # 跑它自己的逻辑，而是在跑一个未训练的空 RL 策略。
        # 这里解析与 clamp 用的都是 price_action schema，意图明确，必须钉死。
        "executor": "price_action",
        "params": applied, "risk_tips": [], "created_by": "pine_import",
        "pine_code": ensure_trade_markers(code),
        # 审计 B7：Pine 导入的参数来自 TradingView（未经本系统回测/留出段验证），
        # 此前注册恒为 active、且可作 AI 迭代父代 ⇒ 未验证参数被 AI 迭代"繁殖"。
        # 显式打 validation_degraded 标记 → register_dynamic 判为 draft（未证明），
        # AI 不接管其参数更新、不可作迭代起点；用户可查看后手动启用。
        "validation_degraded": True,
    }
    # R3：**用返回值判定成败**。此前忽略 `register_dynamic` 的返回：漏斗拒收时端点仍报
    # ok=True 并照写数据库 ⇒ 注册表里没有、DB 里有一条 ⇒ 重启时 restore 再次被拒
    # （用户拿到的是"导入成功"的假象 + 一条永远用不上的死记录）。
    if not register_dynamic(name, spec):
        raise HTTPException(status_code=400, detail=(
            f"策略注册被拒（{name}）：执行器或参数结构非法，未写入策略库；"
            "请确认粘贴的是本软件导出的 Pine（含 input.* 参数行）"))
    from core.database import AiStrategy
    from sqlalchemy import select as _select
    import json as _json
    async with db.session() as s:
        existing = (await s.execute(
            _select(AiStrategy).where(AiStrategy.name == name)
        )).scalar_one_or_none()
        if existing:
            existing.spec_json = _json.dumps(spec, ensure_ascii=False)
        else:
            s.add(AiStrategy(name=name, spec_json=_json.dumps(spec, ensure_ascii=False)))
        await s.commit()
    log.info("[strategy-repo] Pine 导入成功: %s (params=%s)", name, applied)

    warnings: list[str] = []
    if body.ai_check:
        try:
            from ai.prompts import validate_pine_messages
            # R3：feature 必须与提示词的输出契约（{"ok","warnings"}）匹配。此前传
            # "market_analysis"（那个校验器要求 regime/bias/confidence/summary）⇒
            # **按构造必然校验失败**，用户永远只看到"AI 校验未完成（不影响导入）"。
            result = await engine.ai_client.chat_json_validated(
                validate_pine_messages(code[:4000], applied), feature="pine_review")
            if isinstance(result, dict):
                warnings = [str(w) for w in (result.get("warnings") or [])][:6]
        except Exception as e:  # noqa: BLE001
            warnings = [f"AI 校验未完成（不影响导入）: {e}"]
    return {"ok": True, "strategy": spec, "parsed_params": applied, "warnings": warnings}


def _sanitize_name(name: str) -> str:
    """策略名规范化：**委托给 `ai.strategy_designer.sanitize_name`**（单一事实源）。

    R3：此前这里是第二份实现，且与设计通道行为不一致（空输入这里 `""`、那边 `"ai_strategy"`）。
    现在共用同一份正则/截断，空名兜底值显式传 `""` —— 保留本模块自己的
    `if not new: raise 400("新名称不能为空")` 守卫语义（传 `"ai_strategy"` 会把空名静默改名）。
    """
    from ai.strategy_designer import sanitize_name
    return sanitize_name(name, fallback="")


@router.get("")
async def repo_list():
    """返回内置策略仓库模板（含分类与参数）。"""
    return {"categories": [
        {"key": "trend", "label": "趋势跟踪", "icon": "📈"},
        {"key": "breakout", "label": "突破交易", "icon": "⚡"},
        {"key": "mean_reversion", "label": "均值回归", "icon": "🎯"},
        {"key": "grid", "label": "网格震荡", "icon": "🔲"},
    ], "strategies": list_repository()}


@router.get("/all")
async def repo_all(db=Depends(get_db)):
    """全策略列表：内置 + 动态（含版本号/来源/类型），供「全部策略」页与统一策略选择器使用。

    恢复动态策略与 Web 启动、引擎启动共用 dynamic_store.restore_from_db，
    保证任何页面看到的策略集合一致（曾只有本端点恢复 → 页面访问顺序决定可用性）。
    """
    from strategies.dynamic_store import restore_from_db
    await restore_from_db(db)

    # 内置策略必须展示：前端「内置」筛选 chip、kind==='builtin' 徽标、统一选择器的
    # 子策略候选（dual_ma/price_action/factor_signal/grid）都依赖它们出现在列表里
    builtin = [{
        "key": s["name"], "name": s["name"], "title": _guess_title(s["name"]),
        "description": s.get("description", ""), "category": _guess_category(s["name"]),
        "default_params": s.get("default_params", {}), "param_schema": s.get("param_schema", {}),
        "source": "内置", "kind": "builtin", "executor": s["name"],
        "version": "", "iter_no": None, "based_on": "",
        "overfit": None, "blocked_by_overfit": False,
        # L2：内置策略恒为 active（草稿只可能出现在 AI 产物上），补齐字段让前端
        # 不必对两类条目做分支判断
        "status": "active", "draft": False, "draft_reason": "",
        "overfit_inconclusive": False,
        "can_edit": False,
        "has_pine": s["name"] in PINE_TEMPLATE_EXECUTORS,
        "pine_note": "" if s["name"] in PINE_TEMPLATE_EXECUTORS
                     else f"内置策略 {s['name']} 无等价 Pine 模板",
    } for s in list_strategies() if s.get("builtin")]
    dynamic = []
    for s in list_strategies():
        if s.get("builtin"):
            continue
        created_by = s.get("created_by", "")
        if created_by == "repository":
            kind, source = "模板", "仓库模板"
        elif created_by == "evolve_engine":
            # 持续进化引擎训练产物（rl_evolve；历史库中还有 meta_controller 行，
            # 该管线训练已于 2026-09-28 移除，既有策略仍照常展示）：此前落入
            # "AI设计" 兜底桶，前端「进化」徽标与筛选永远不亮
            kind, source = "进化", "持续进化"
        elif created_by == "drl_train":
            kind, source = "RL", "DRL训练"
        elif created_by == "ai_iteration":
            kind, source = "迭代", "AI迭代"
        else:
            kind, source = "AI", "AI设计"
        iter_no = s.get("iter_no")
        # 完整 spec（含 pine_code / pine_note）只在注册表里，list_strategies 是精简视图
        full = get_dynamic(s["name"]) or {}
        executor = s.get("executor", "price_action")
        dynamic.append({
            "key": s["name"], "name": s["name"],
            "title": s.get("title") or _guess_title(s["name"]),
            "description": s.get("description", ""),
            "category": _guess_category(s["name"]),
            "default_params": s.get("default_params", {}),
            "param_schema": s.get("param_schema", {}),
            "source": source, "kind": kind,
            "executor": executor,
            "version": s.get("version") or "", "iter_no": iter_no,
            "based_on": s.get("based_on", ""),
            "overfit": s.get("overfit"), "blocked_by_overfit": s.get("blocked_by_overfit", False),
            # L2：草稿（未证明）标记——过拟合未过 / 样本外证据不足的产物。
            # 前端据此分区显示与二次确认；后端已禁止它当迭代父代、也不让 AI 接管调参。
            "status": s.get("status", "active"), "draft": bool(s.get("draft")),
            "draft_reason": s.get("draft_reason", ""),
            "overfit_inconclusive": s.get("overfit_inconclusive", False),
            # 2026-10 谱系隔离：持续进化产物现按谱系名（DRL_<品种>_<周期>_<指纹>）注册，
            # 旧名 rl_evolve 保留兼容（历史注册行仍需亮"进化"徽标）
            "is_evolve": (kind == "进化" or s["name"] == "rl_evolve"
                          or str(s["name"]).startswith("DRL_")),
            "can_edit": True,
            # 代码本体不内嵌：一份 DRL 权重脚本约 44KB，几十条列表会撑爆响应，
            # 前端按 has_pine 决定走 GET /pine/{name}，按 pine_note 显示原因
            "has_pine": bool(full.get("pine_code")) or executor in PINE_TEMPLATE_EXECUTORS,
            # R3：**不再**因为"有代码"就把 note 抹掉。写入侧现在如实描述（无代码/无模板给
            # 原因；非模板执行器上的 AI 手写代码给"与引擎行为无对应保证"的免责说明），
            # 抹掉它会让这些提醒永远到不了前端（用户会把那段代码当成策略真实逻辑）。
            "pine_note": full.get("pine_note", ""),
            # 仅软件内运行（无 Pine）：级联因子模型无法导出 Pine，前端据此显示徽标
            "internal_only": bool(s.get("internal_only") or full.get("pine_note")) and not full.get("pine_code"),
        })
    return {"strategies": builtin + dynamic, "count": len(builtin) + len(dynamic)}


@router.get("/pine/{name}")
async def repo_pine(name: str, db=Depends(get_db)):
    """单个策略的真实 Pine 代码（贴到图表必须给出买卖点，见 strategies/pine_utils）。

    曾经前端只有列表数据，于是对任何策略都套 price_action 模板生成代码：
    进化/RL 策略显示的买卖点与其真实逻辑毫无关系。
    """
    from strategies.dynamic_store import restore_from_db
    await restore_from_db(db)
    spec = get_dynamic(name)
    if spec is None:
        builtin = next((s for s in list_strategies()
                        if s.get("builtin") and s["name"] == name), None)
        if builtin is None:
            raise HTTPException(status_code=404, detail=f"策略 {name} 不存在")
        spec = {"name": name, "executor": name,
                "params": builtin.get("default_params") or {}}
    code, note = resolve_pine(spec)
    return {"name": name, "pine_code": code, "pine_note": note}


@router.get("/{key}")
async def repo_get(key: str):
    t = get_by_key(key)
    if not t:
        raise HTTPException(status_code=404, detail=f"策略模板 {key} 不存在")
    return t


@router.post("/apply")
async def repo_apply(body: ApplyIn, engine=Depends(get_engine)):
    """应用策略模板为当前策略（引擎运行中则热切换）。"""
    t = get_by_key(body.key)
    if not t:
        raise HTTPException(status_code=404, detail=f"策略模板 {body.key} 不存在")
    try:
        from strategies import get_strategy
        try:
            get_strategy(t["name"])  # 验证存在
            await engine.select_strategy(t["name"])
        except ValueError:
            from strategies.repository import register_repository_strategies
            register_repository_strategies()
            await engine.select_strategy(t["name"])
        return {"ok": True, "strategy": t["name"], "params": t["default_params"]}
    except Exception as e:  # noqa: BLE001
        log.exception("[strategy-repo] 应用策略失败")
        raise HTTPException(status_code=400, detail=f"应用策略失败: {e}")


@router.post("/params")
async def save_params(body: SaveParamsIn, db=Depends(get_db), engine=Depends(get_engine)):
    """保存动态策略参数：schema 校验 → 写回注册表 spec → 落库 → 当前策略热应用。

    曾因缺少本端点，「统一策略」构建的 sub_strategies/mode 只能热更新当前实例，
    重启或重选策略后即丢失（前端甚至退化到把参数拼好后直接丢弃）。
    """
    name = body.name.strip()
    spec = get_dynamic(name)
    if spec is None:
        raise HTTPException(status_code=400,
                            detail=f"策略 {name} 不是动态策略；内置策略请在实盘页热更新参数")
    if not isinstance(body.params, dict) or not body.params:
        raise HTTPException(status_code=400, detail="params 不能为空")

    # 与 Pine 导入同一防线：交给执行器实例按 param_schema 校验类型/范围/枚举
    try:
        stub = get_strategy(name)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    unknown = [k for k in body.params if k not in stub.param_schema]
    if len(unknown) == len(body.params):
        raise HTTPException(status_code=400,
                            detail=f"没有参数在 {name} 的 schema 内，可用参数: {sorted(stub.param_schema)}")
    validated = stub.update_params(body.params)

    merged = dict(spec.get("params") or {})
    merged.update({k: validated[k] for k in validated})
    new_spec = dict(spec)
    new_spec["params"] = merged
    # R3（第 51 批）：**用返回值判定**。此前忽略 register_dynamic 的返回：漏斗拒收时注册表
    # 仍是旧参数，而下面的 DB 写入照旧落库 ⇒ 注册表与 DB 分叉，接口还报"保存成功"。
    if not register_dynamic(name, new_spec):
        raise HTTPException(status_code=400, detail=(
            f"参数保存被拒（{name}）：执行器或参数结构非法，注册表与数据库均未改动"))

    import json as _json
    from core.database import AiStrategy
    from sqlalchemy import select
    async with db.session() as s:
        row = (await s.execute(
            select(AiStrategy).where(AiStrategy.name == name))).scalar_one_or_none()
        if row:
            row.spec_json = _json.dumps(new_spec, ensure_ascii=False)
        else:
            s.add(AiStrategy(name=name, spec_json=_json.dumps(new_spec, ensure_ascii=False)))
        await s.commit()

    live = engine.strategy.name == name
    if live:
        await engine.apply_strategy_params(name, merged)
    log.info("[strategy-repo] 参数已保存: %s (%s)%s", name, merged, "，已热应用" if live else "")
    return {"ok": True, "name": name, "params": merged, "applied_live": live,
            "ignored_params": unknown}


@router.post("/rename")
async def repo_rename(body: RenameIn, db=Depends(get_db), engine=Depends(get_engine)):
    """重命名动态策略（内置策略不可改名）。"""
    old, new = body.old_name.strip(), _sanitize_name(body.new_name)
    if not old or old not in dynamic_names():
        raise HTTPException(status_code=404, detail=f"策略 {old} 不存在或为内置策略")
    if not new:
        raise HTTPException(status_code=400, detail="新名称不能为空")
    try:
        rename_dynamic(old, new)
    except ValueError as e:                      # 新名被占用等
        raise HTTPException(status_code=400, detail=f"改名失败: {e}")
    # 血缘一并改写（注册表侧）：改名不该把迭代链打断
    retargeted = retarget_lineage(old, new)
    # 同步到 DB：**逐条**改写引用，且失败时**回滚注册表**——
    # R3（第 46 批）修两处：
    #  ① 此前 spec_json 解析异常被 `except: pass` 吞掉，注册表已改名而 DB 未改，接口却返回
    #     ok=True ⇒ 列表里出现"注册表没有的旧记录"，且**重启后 restore 读 DB 又把旧名建回来**
    #     （用户看到的现象：改名在重启后神秘回退）。
    #  ② 子代的 `based_on` 不跟着改 ⇒ 改个名就把血缘打断（子代再迭代报"基线已不在策略库"）。
    from core.database import AiStrategy
    from sqlalchemy import select
    import json as _json
    try:
        async with db.session() as s:
            rows = (await s.execute(select(AiStrategy))).scalars().all()
            for row in rows:
                try:
                    spec = _json.loads(row.spec_json or "{}")
                except Exception:                # noqa: BLE001
                    continue                     # 坏记录：不改它（恢复层会逐条报告）
                if row.name == old:
                    spec["name"] = new
                    row.spec_json = _json.dumps(spec, ensure_ascii=False)
                    row.name = new
                elif spec.get("based_on") == old:
                    spec["based_on"] = new
                    row.spec_json = _json.dumps(spec, ensure_ascii=False)
            await s.commit()
    except Exception as e:                       # noqa: BLE001
        try:
            rename_dynamic(new, old)             # 回滚注册表，保持两处一致
            retarget_lineage(new, old)
        except Exception:                        # noqa: BLE001
            log.error("[strategy-repo] 改名回滚失败：注册表为 %s 而 DB 仍是 %s", new, old)
        log.exception("[strategy-repo] 改名落库失败（已回滚注册表）")
        raise HTTPException(status_code=500, detail=f"改名未落库，已回滚: {e}")
    # 若当前正用该策略，引擎热切换
    if engine.strategy.name == old:
        await engine.select_strategy(new)
    return {"ok": True, "old": old, "new": new, "lineage_retargeted": retargeted}


@router.post("/delete")
async def repo_delete(body: DeleteIn, db=Depends(get_db), engine=Depends(get_engine)):
    """删除动态策略（内置策略不可删除；当前正在使用的不可删除）。

    2026-10 谱系隔离（用户验收）：删除的是持续进化训练策略（谱系名 DRL_...）时
    **连同该谱系的训练文件一起删除**——用户口径："如果训练策略已经被用户删除则
    再次创建新的训练文件"。若只删策略注册而留下模型文件，下一轮同配置训练会继续
    读旧 best/flat 续训，用户以为已删除、实际仍沿用旧训练成果，与口径不符；
    文件删净后，下一轮训练按同名谱系从零重建（版本从 v1 起）。
    """
    name = body.name.strip()
    if not name or name not in dynamic_names():
        raise HTTPException(status_code=404, detail=f"策略 {name} 不存在或为内置策略")
    if engine.strategy.name == name:
        raise HTTPException(status_code=400, detail="当前正在使用该策略，请先切换到其他策略再删除")
    # 谱系策略：校验 + 训练中保护（删除会 rmtree 模型目录，训练写盘时删除是竞态）
    spec = get_dynamic(name) or {}
    evo = getattr(engine, "evolve", None)
    is_evolve_lineage = str(name).startswith("DRL_") and spec.get("created_by") == "evolve_engine"
    if is_evolve_lineage and evo is not None:
        try:
            if (evo._strategy_drl_status.get("lineage_name") == name
                    and evo._strategy_drl_status.get("active")):
                raise HTTPException(status_code=409, detail="该谱系正在训练中，请稍后再删除")
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001
            pass
    try:
        # R4-C（子代理扫描 → 主代理复证）：**先落库、后删注册表**。
        # 此前 remove_dynamic 先执行、DB 删除失败只报 400 不回滚 ⇒ DB 行残留 +
        # 注册表已删 ⇒ 重启后 dynamic_store.restore_from_db 从残留行复活（"删除回退"）。
        # DB 是持久真相源：先删它，失败时注册表未动（用户可重试），成功后再删注册表。
        from core.database import AiStrategy
        from sqlalchemy import delete
        async with db.session() as s:
            await s.execute(delete(AiStrategy).where(AiStrategy.name == name))
            await s.commit()
        remove_dynamic(name)
        if is_evolve_lineage and evo is not None:
            # 训练文件（谱系全家桶）：best/meta/versions/base/archive + flat。
            # 注意 zoo._model_dir() 会 mkdir，存在性判断必须用 models_dir 直连。
            import shutil
            zoo = getattr(evo, "zoo", None)
            if zoo is not None:
                model_dir = zoo.models_dir / name
                if model_dir.exists():
                    await asyncio.to_thread(shutil.rmtree, model_dir, True)
                flat = zoo._flat_path(name)
                if flat.exists():
                    await asyncio.to_thread(flat.unlink)
                log.info("[strategy-repo] 谱系策略 %s 已删除（含训练文件，下轮训练将重建）", name)
        return {"ok": True, "deleted": name}
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        log.exception("[strategy-repo] 删除失败")
        raise HTTPException(status_code=400, detail=f"删除失败: {e}")


def _guess_category(name: str) -> str:
    from strategies.repository import get_by_key
    t = get_by_key(name)
    if t:
        return t["category"]
    if name.startswith(("rl_",)):
        return "drl"
    if "break" in name or "momentum" in name:
        return "trend"
    if "mean" in name or "revers" in name or "rsi" in name:
        return "mean_reversion"
    return "ai"


def _guess_title(name: str) -> str:
    return {"rl_adaptive": "RL自适应", "dual_ma": "双均线", "grid": "网格",
            "price_action": "关键位突破"}.get(name, name[:16])
