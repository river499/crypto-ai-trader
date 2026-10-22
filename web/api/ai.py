"""AI 设置 / 测试 / 即时解读 / 策略工坊（设计+全自动优化）。Key 加密存储，绝不明文返回。"""
import asyncio
import json
import time
import logging
import threading
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ai.client import AICallError, AINotConfigured
from core.database import Database
from core.security import mask
from web.deps import get_db, get_engine

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/ai", tags=["ai"])

# 后台 AI 任务进度缓存: {task_id: {stage, stage_label, pct, message, done, error, result}}
_AI_TASKS: dict[int, dict] = {}
_AI_TASKS_LOCK = threading.Lock()

# P2-3：AI 类后台任务（自动优化/策略迭代共用）并发上限，超限 429
_AI_SEM = threading.Semaphore(2)

# ---- 2026-10 行情解读延迟治理 ----
# 实测链路耗时：数据抓取 0.3~1.2s（隧道抖动时可到 10s+）、持仓上下文冷缓存会请求交易所
# （隧道超时可到 20s+）、LLM 单次调用 5.7s（agnes-2.5-flash）。无护栏时最坏可累积到分钟级。
_ANALYZE_SNAPSHOT_TIMEOUT = 6.0      # 快照抓取上限（超时降级/报错，不无限等待）
# R3（F8）：**设计通道的总时长护栏**。此前完全没有上限 —— 客户端 httpx timeout(90s) × 重试
# 与多轮回炉（密度/过拟合/无法判定各有重试额度）叠加，实测一次设计最坏 ≈6.1 分钟才 502，
# 理论上界 3.67h；期间前端只能干等（fetch 无 AbortController），用户观感就是"点了按钮卡住"。
# 给整条流程一个总上限，超时**明确报 504 + 可读原因**，而不是无限期悬挂。
# 与 _ANALYZE_SNAPSHOT_TIMEOUT 同样设计成模块级常量：测试可 monkeypatch 成 0.1s。
# 2026-10 放宽 300 → 900s（用户决策：保留推理型模型 deepseek-v4-flash 做重任务）。
# 实测该模型单次真实提示词调用 45~50s、且推理会吃掉大半输出预算，走到"重试/回炉"
# 路径时 300s 必被撞穿（表现为前端静默停止）。15 分钟是"能跑完多轮回炉"的上限，
# 仍远小于理论最坏值，且超时照旧 504 + 可读原因。
_DESIGN_TIMEOUT = 900.0              # 15 分钟（正常设计 30~90s；推理模型 + 多轮回炉在其内）
_ANALYZE_FETCH_TIMEOUT = 8.0         # 指定品种/周期时的K线抓取上限
_ANALYZE_CONTEXT_TIMEOUT = 2.5       # 持仓/近期交易上下文上限（超时降级为无持仓）
# 2026-10 放宽 45 → 150s：同上，推理型模型单次解读实测 45~50s，45s 必然误杀。
_ANALYZE_LLM_TIMEOUT = 150.0         # 单次 LLM 解读上限
_ANALYZE_CACHE_TTL = 90.0            # 同一根K线内的解读结果复用时长（重复点击秒回）
_ANALYZE_CACHE: dict[tuple, tuple[float, dict]] = {}   # key → (ts, result)
_ANALYZE_CACHE_LOCK = threading.Lock()


def _ai_next_task_id() -> int:
    with _AI_TASKS_LOCK:
        return max(list(_AI_TASKS.keys()) + [0]) + 1


def _run_on_loop(engine, coro_factory, timeout=30.0):
    """把引擎/DB 协程调度回主循环执行（后台线程调用；阻塞等待结果）。

    worker 线程新建事件循环直接 await 引擎 DB 方法（_recent_performance 等
    内部 db.session()）会跨 loop 复用主循环绑定的连接池 → 间歇性 RuntimeError；
    统一经 run_coroutine_threadsafe 调度回主循环（参照 apply_strategy_params
    的示范模式，见 auto_optimize worker）。
    """
    if engine is None or engine._loop is None:
        raise RuntimeError("主循环引用不可用")
    fut = asyncio.run_coroutine_threadsafe(coro_factory(), engine._loop)
    return fut.result(timeout=timeout)


def _ai_progress(task_id: int, stage: str, stage_label: str, pct: int, message: str = "") -> None:
    """更新后台 AI 任务进度。"""
    with _AI_TASKS_LOCK:
        _AI_TASKS[task_id] = {
            **_AI_TASKS.get(task_id, {}),
            "stage": stage, "stage_label": stage_label, "pct": pct,
            "message": message, "done": False, "running": True,
        }


def _ai_finish(task_id: int, result=None, error: str = "") -> None:
    from .tasks_cache import mark_done, prune_task_cache
    with _AI_TASKS_LOCK:
        _AI_TASKS[task_id] = mark_done({
            **_AI_TASKS.get(task_id, {}),
            "done": True, "running": False, "pct": 100,
            "result": result, "error": error,
        })
    # 防内存膨胀：完成后清理过期任务（保留最近 200 个、12 小时内的）
    prune_task_cache(_AI_TASKS, _AI_TASKS_LOCK)


def _grid_candidates(center: dict, schema: Optional[dict] = None) -> tuple[list[dict], int, int]:
    """以 `center` 为中心的 ±20% 局部候选（数值参数三档，布尔/字符串不变）。

    R3：此前**不看 schema 的 min/max**，越界候选会被 `update_params` 悄悄钳制
    （如 `volume_confirm` min=0.5 → 0.4 变 0.5、`rsi_ob` min=60 → 48.8 变 60）⇒
    两个后果：① **报的 ≠ 测的**（`best["params"]` 是越界原值，回测实际用的是钳制值）；
    ② 钳制后出现**重复候选**，同一组参数被回测多次（白烧算力）。

    返回 (去重后的候选, 发生过钳制的候选数, 因重复被丢弃的候选数)。
    """
    schema = schema or {}
    grids: list[tuple[str, list[tuple]]] = []
    for k, v in center.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            step = max(abs(v) * 0.2, 1e-9)
            spec = schema.get(k) if isinstance(schema.get(k), dict) else {}
            lo, hi = spec.get("min"), spec.get("max")
            cands = []
            for x in (v - step, v, v + step):
                y = x
                if lo is not None and y < lo:
                    y = lo
                if hi is not None and y > hi:
                    y = hi
                cands.append((y, y != x))
            grids.append((k, cands))
        else:
            grids.append((k, [(v, False)]))

    combos: list[tuple[dict, bool]] = [({}, False)]
    for k, cands in grids:
        combos = [(dict(c, **{k: x}), cl or was) for c, cl in combos for x, was in cands]

    seen: set[tuple] = set()
    uniq: list[dict] = []
    clamped = dupes = 0
    for c, was_clamped in combos:
        key = tuple(sorted((kk, str(vv)) for kk, vv in c.items()))
        if key in seen:
            dupes += 1
            continue
        seen.add(key)
        uniq.append(c)
        if was_clamped:
            clamped += 1
    return uniq, clamped, dupes


async def _run_nearby_grid_scan(engine, center: dict) -> Optional[dict]:
    """以 AI 建议参数为中心做 ±20% 局部网格扫描。

    直接复用 backtest.fast_engine.run_backtest_fast + 本地 df（与 grid-scan 端点同构，
    避开 HTTP 往返）。尊重 _BT_SEM 并发上限（2 个），超限时跳过并 log.warning。
    """
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    from web.api.backtest import _BT_SEM

    # 检查并发上限：超限时跳过（不阻塞 AI 优化流程）
    if not _BT_SEM.acquire(blocking=False):
        log.warning("[grid-scan] 跳过网格扫描：回测并发已满")
        return None
    try:
        snap = await engine._current_snapshot()
        if not snap or len(snap.get("closes", [])) < 60:
            return None
        import pandas as pd
        df = pd.DataFrame(snap["candles"],
                          columns=["ts", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        df = df.set_index("timestamp")[["open", "high", "low", "close", "volume"]].astype(float)

        # 参数候选：数值 ±20%，**按 schema 的 min/max 钳制并去重**（修复"报的≠测的"与重复回测）
        try:
            from strategies import get_strategy as _get_strategy
            _sch = _get_strategy(engine.strategy.name).param_schema
        except Exception:                     # noqa: BLE001
            _sch = {}
        combos, clamped, dupes = _grid_candidates(center, _sch)
        if clamped or dupes:
            log.info("[grid-scan] 候选按 schema 钳制 %d 个、因重复丢弃 %d 个", clamped, dupes)

        def _bt_one(params: dict) -> dict:
            cfg = BacktestConfig(symbol=engine.symbol, timeframe=engine.timeframe,
                                 strategy_name=engine.strategy.name,
                                 strategy_params=params)
            r = run_backtest_fast(df, cfg)
            m = r["metrics"]
            return {"params": params, "total_return": m["total_return"],
                    "sharpe": m["sharpe"],
                    "max_drawdown": m["max_drawdown"]}

        # 并行回测：run_backtest_fast 线程安全（get_strategy 每次新建实例 + df.copy，
        # 无共享可变状态），pandas/numpy 计算多释放 GIL；并发 4 与 _BT_SEM=2 总量协调
        _SCAN_CONCURRENCY = 4
        _scan_sem = asyncio.Semaphore(_SCAN_CONCURRENCY)

        async def _run_one(params: dict):
            async with _scan_sem:
                return await asyncio.to_thread(_bt_one, params)

        raw = await asyncio.gather(*[_run_one(c) for c in combos],
                                   return_exceptions=True)
        results = [r for r in raw if isinstance(r, dict)]

        results.sort(key=lambda x: -(x["total_return"] * 10 + x["sharpe"] * 2
                                      - x["max_drawdown"] * 5))
        best = results[0] if results else None
        log.info("[grid-scan] 以 AI 建议为中心扫描完成: %d 组", len(results))
        return {"ok": True, "scanned": len(results), "results": results[:5], "best": best,
                "clamped": clamped, "deduped": dupes}
    finally:
        _BT_SEM.release()


class AISettingsIn(BaseModel):
    provider: str = "openai"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    # 温度/token 已不再支持：参数一律交给供应商/模型默认值（2026-10 去除预设参数限制）。


@router.get("/settings")
async def get_ai_settings(db: Database = Depends(get_db)):
    key = await db.kv_get_secret("ai_api_key") or ""
    from ai.client import AI_FEATURES
    return {
        "provider": await db.kv_get("ai_provider") or "openai",
        "base_url": await db.kv_get("ai_base_url") or "",
        "model": await db.kv_get("ai_model") or "",
        "api_key_masked": mask(key),
        "has_api_key": bool(key),
        # 2026-10：temperature/max_tokens 预设已去除（参数交给供应商默认值），
        # 这里只返回**功能清单 + 中文标签**，供「按功能路由」渲染。
        "features": AI_FEATURES,
    }


@router.put("/settings")
async def save_ai_settings(body: AISettingsIn, db: Database = Depends(get_db), engine=Depends(get_engine)):
    # 空串=清空该字段（允许用户重置 base_url/api_key 换回默认 provider）：
    # 曾用 if body.x: 跳过空值，导致配置一旦设置就无法清空
    await db.kv_set("ai_provider", body.provider or "openai")
    await db.kv_set("ai_base_url", body.base_url)
    await db.kv_set("ai_model", body.model)
    if body.api_key is not None:
        if body.api_key.strip():
            await db.kv_set("ai_api_key", body.api_key.strip(), is_secret=True)
        else:
            await db.kv_set("ai_api_key", "", is_secret=True)  # 清空密钥
    # invalidate_cache 是同步方法，不能 await
    engine.ai_client.invalidate_cache()
    return {"ok": True, "message": "AI 配置已保存（密钥已加密存储；温度/token 由供应商默认值决定）"}


class AITestIn(BaseModel):
    """测试连接的临时配置（不落库）：留空则用已保存配置测试。"""
    provider: str = ""
    base_url: str = ""
    model: str = ""
    api_key: str = ""


@router.post("/test")
async def test_ai(body: Optional[AITestIn] = None, db: Database = Depends(get_db),
                  engine=Depends(get_engine)):
    try:
        override = body.model_dump() if body else {}
        reply = await engine.ai_client.test_connection(override=override or None)
        return {"ok": True, "message": f"连接成功，模型回复: {reply[:100]}"}
    except AINotConfigured as e:
        raise HTTPException(status_code=400, detail=str(e))
    except AICallError as e:
        raise HTTPException(status_code=502, detail=str(e))


class AIModelsIn(BaseModel):
    provider: str = ""
    base_url: str = ""
    api_key: str = ""


@router.post("/models")
async def fetch_ai_models(body: AIModelsIn, engine=Depends(get_engine)):
    """拉取可用模型列表（Cherry Studio 式：填 Key+地址一键获取）。

    用表单临时值请求 {base_url}/models，不保存、不落日志、不回显 Key。
    """
    try:
        models = await engine.ai_client.list_models(body.base_url, body.api_key)
        return {"ok": True, "models": models}
    except AINotConfigured as e:
        raise HTTPException(status_code=400, detail=str(e))
    except AICallError as e:
        raise HTTPException(status_code=502, detail=str(e))


def _math_analysis(snap: dict) -> dict:
    """数学行情分析（复用 ai/math_analysis.py，避免双份实现）。"""
    from ai.math_analysis import math_analysis
    return math_analysis(snap)


# ============ 多模型档案（provider/端点/密钥/模型 组合） ============
# 见 ai/profile.py：档案表 KV `ai_models` + 每档案密钥 `ai_key_<id>`（加密）+
# 当前档案 `ai_active_model` + 回退顺序 `ai_fallback_models` + 按功能路由 `ai_model_map`。
# 旧扁平配置 = 内置档案 `default`：未建任何档案时行为与改造前完全一致。

class AIProfileIn(BaseModel):
    id: str = ""
    name: str = ""
    provider: str = "openai"
    base_url: str = ""
    model: str = ""
    api_key: str = ""          # 空串 = 不修改已存密钥（新建时表示回落全局 Key）
    enabled: bool = True
    note: str = ""


class AIFallbackIn(BaseModel):
    ids: list[str] = []


class AIRoutingIn(BaseModel):
    map: dict[str, str] = {}


class AICompareIn(BaseModel):
    prompt: str = ""
    feature: str = ""
    profile_ids: list[str] = []


def _ai_features() -> list[str]:
    """可路由的 AI 功能清单（ai.client.AI_FEATURES 为准）。"""
    from ai.client import AI_FEATURES
    return list(AI_FEATURES)


async def _profiles_payload(db: Database, engine) -> dict:
    """注册表视图：档案（掩码密钥）+ 当前/回退/路由 + 功能清单 + 调用统计。"""
    from ai import profile as P
    flat = {
        "provider": await db.kv_get("ai_provider") or "openai",
        "base_url": await db.kv_get("ai_base_url") or "",
        "model": await db.kv_get("ai_model") or "",
    }
    reg = await P.load_registry(db, flat)
    routing = await db.kv_json_get("ai_model_map", {})
    if not isinstance(routing, dict):
        routing = {}
    stats = engine.ai_client.stats() if engine is not None and engine.ai_client else {}
    out = []
    for p in reg["profiles"]:
        has_key = False
        if p["id"] == P.DEFAULT_ID:
            has_key = bool(await db.kv_get_secret("ai_api_key"))
        else:
            has_key = bool(await db.kv_get_secret(P.key_name(p["id"])))
        item = P.redact(p, has_key)
        item["effective_base_url"] = p.get("base_url") or (
            flat.get("base_url") if p["id"] == P.DEFAULT_ID else "")
        item["stats"] = stats.get(p["id"], {})
        item["fallback_index"] = (reg["fallbacks"].index(p["id"]) + 1
                                  if p["id"] in reg["fallbacks"] else 0)
        out.append(item)
    return {
        "profiles": out,
        "active": reg["active"],
        "fallbacks": reg["fallbacks"],
        "routing": routing,
        "features": _ai_features(),
        "providers": ["openai", "deepseek", "custom"],
        "global_key_masked": mask(await db.kv_get_secret("ai_api_key") or ""),
    }


@router.get("/profiles")
async def list_ai_profiles(db: Database = Depends(get_db), engine=Depends(get_engine)):
    """列出全部模型档案（密钥只回存在性，绝不回明文）。"""
    return await _profiles_payload(db, engine)


@router.post("/profiles")
async def upsert_ai_profile(body: AIProfileIn, db: Database = Depends(get_db),
                            engine=Depends(get_engine)):
    """新增/更新模型档案；`api_key` 非空才覆盖已存密钥（空串=保持不变）。"""
    from ai import profile as P
    try:
        prof = await P.upsert(db, body.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if (body.api_key or "").strip():
        await P.set_key(db, prof["id"], body.api_key)
    engine.ai_client.invalidate_cache()
    return {"ok": True, "profile": P.redact(prof, bool((body.api_key or "").strip())),
            "message": f"档案「{prof['name']}」已保存"}


@router.delete("/profiles/{pid}")
async def delete_ai_profile(pid: str, db: Database = Depends(get_db),
                            engine=Depends(get_engine)):
    """删除档案（连带密钥、回退顺序、指向它的按功能路由）。内置 default 不可删。"""
    from ai import profile as P
    try:
        ok = await P.delete(db, str(pid or "").strip().lower())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not ok:
        raise HTTPException(status_code=404, detail="档案不存在")
    engine.ai_client.invalidate_cache()
    return {"ok": True, "message": "档案已删除（密钥与相关路由一并清理）"}


@router.post("/profiles/{pid}/activate")
async def activate_ai_profile(pid: str, db: Database = Depends(get_db),
                              engine=Depends(get_engine)):
    """把某档案设为**当前档案**（其 provider/端点/密钥/模型生效）。"""
    from ai import profile as P
    flat = {"provider": await db.kv_get("ai_provider") or "openai",
            "base_url": await db.kv_get("ai_base_url") or "",
            "model": await db.kv_get("ai_model") or ""}
    reg = await P.load_registry(db, flat)
    pid = str(pid or "").strip().lower()
    if pid not in reg["by_id"]:
        raise HTTPException(status_code=404, detail="档案不存在")
    await P.set_active(db, pid)
    engine.ai_client.invalidate_cache()
    return {"ok": True, "active": pid,
            "message": f"当前模型档案已切换为「{reg['by_id'][pid]['name']}」"}


@router.post("/profiles/{pid}/test")
async def test_ai_profile(pid: str, engine=Depends(get_engine)):
    """用指定档案测试连接（不发正式请求、不落库）。"""
    try:
        reply = await engine.ai_client.test_profile(str(pid or "").strip().lower())
        return {"ok": True, "message": f"连接成功，模型回复: {reply[:100]}"}
    except AINotConfigured as e:
        raise HTTPException(status_code=400, detail=str(e))
    except AICallError as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.post("/profiles/{pid}/models")
async def fetch_ai_profile_models(pid: str, engine=Depends(get_engine)):
    """用该档案的端点+密钥拉取可用模型列表。"""
    try:
        models = await engine.ai_client.models_for_profile(str(pid or "").strip().lower())
        return {"ok": True, "models": models}
    except AINotConfigured as e:
        raise HTTPException(status_code=400, detail=str(e))
    except AICallError as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.put("/fallbacks")
async def set_ai_fallbacks(body: AIFallbackIn, db: Database = Depends(get_db),
                           engine=Depends(get_engine)):
    """设置**回退顺序**：主档案失败（无密钥/4xx/5xx/网络）时按序自动切换。"""
    from ai import profile as P
    flat = {"provider": await db.kv_get("ai_provider") or "openai",
            "base_url": await db.kv_get("ai_base_url") or "",
            "model": await db.kv_get("ai_model") or ""}
    reg = await P.load_registry(db, flat)
    ids = await P.set_fallbacks(db, body.ids, reg)
    engine.ai_client.invalidate_cache()
    return {"ok": True, "fallbacks": ids,
            "message": f"回退顺序已保存（{len(ids)} 个备用档案）" if ids else "已关闭自动回退"}


@router.put("/routing")
async def set_ai_routing(body: AIRoutingIn, db: Database = Depends(get_db),
                         engine=Depends(get_engine)):
    """按功能路由模型：值可为 `<档案id>`、`<档案id>:<模型名>` 或纯 `<模型名>`（旧行为）。"""
    from ai import profile as P
    flat = {"provider": await db.kv_get("ai_provider") or "openai",
            "base_url": await db.kv_get("ai_base_url") or "",
            "model": await db.kv_get("ai_model") or ""}
    reg = await P.load_registry(db, flat)
    clean = P.sanitize_routing(body.map, set(_ai_features()), set(reg["by_id"]))
    # 纯模型名路由继续保留（兼容旧 ai_model_map 语义）
    await db.kv_json_set("ai_model_map", clean)
    engine.ai_client.invalidate_cache()
    return {"ok": True, "routing": clean,
            "message": f"已保存 {len(clean)} 条功能路由" if clean else "已清空功能路由（全部跟随当前档案）"}


@router.post("/compare")
async def compare_ai_profiles(body: AICompareIn, engine=Depends(get_engine)):
    """**同题多模型对比**：多个档案并发回答同一提示词，返回延迟与输出。

    用于选择"哪个模型适合干这件事"（因子挖掘/策略设计/复盘…）；
    不传 profile_ids 时对比「当前档案 + 回退档案」。
    """
    prompt = (body.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="请输入对比用的提示词")
    if len(prompt) > 4000:
        raise HTTPException(status_code=400, detail="提示词过长（上限 4000 字）")
    feature = (body.feature or "").strip() or None
    if feature and feature not in _ai_features():
        raise HTTPException(status_code=400, detail=f"未知功能：{feature}")
    results = await engine.ai_client.compare(
        [{"role": "user", "content": prompt}], body.profile_ids, feature=feature)
    ok = [r for r in results if r.get("ok")]
    return {"ok": True, "results": results,
            "n_ok": len(ok), "n_total": len(results),
            "fastest": (min(ok, key=lambda r: r["ms"])["profile_name"] if ok else ""),
            "message": (f"{len(ok)}/{len(results)} 个档案返回成功"
                        + (f"，最快：{min(ok, key=lambda r: r['ms'])['profile_name']}" if ok else ""))}


def _analyze_cache_key(snap: dict) -> tuple:
    """缓存键：品种 + 周期 + 最后一根K线的开盘时间（K线未变则解读依据相同）。

    2026-10：纳入大周期关键位的时间戳 —— 大周期 K 线独立于当前周期跳动，
    若漏掉它，当前周期同一根K线内大周期收了新根也会命中旧缓存（解读不含新大周期位）。
    """
    candles = snap.get("candles") or []
    last_open = int(candles[-1][0]) if candles else 0
    htf_ts = int((snap.get("htf") or {}).get("last_ts") or 0)
    return (str(snap.get("symbol")), str(snap.get("timeframe")), last_open, htf_ts)


def _cache_get(key: tuple) -> Optional[dict]:
    with _ANALYZE_CACHE_LOCK:
        item = _ANALYZE_CACHE.get(key)
    if not item:
        return None
    ts, result = item
    age = time.time() - ts
    if age > _ANALYZE_CACHE_TTL:
        return None
    out = json.loads(json.dumps(result, ensure_ascii=False, default=str))   # 深拷贝，防外部改缓存
    perf = dict(out.get("_perf") or {})
    perf.update({"cached": True, "cache_age_sec": round(age, 1)})
    out["_perf"] = perf
    return out


def _cache_put(key: tuple, result: dict) -> None:
    with _ANALYZE_CACHE_LOCK:
        _ANALYZE_CACHE[key] = (time.time(), json.loads(json.dumps(result, ensure_ascii=False, default=str)))
        if len(_ANALYZE_CACHE) > 32:      # 简单容量控制：丢最旧的
            oldest = min(_ANALYZE_CACHE, key=lambda k: _ANALYZE_CACHE[k][0])
            _ANALYZE_CACHE.pop(oldest, None)


def _mark_degraded(perf: Optional[dict], flags: list) -> None:
    """把降级标记并入 `_perf.degraded`（去重保序）——降级路径必须可观测。"""
    if not isinstance(perf, dict):
        return
    cur = perf.get("degraded")
    cur = list(cur) if isinstance(cur, list) else []
    for f in flags:
        if f not in cur:
            cur.append(f)
    perf["degraded"] = cur


# 周期 → 秒（用于判定"快照是否陈旧"）
_TF_SECONDS = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600,
               "2h": 7200, "4h": 14400, "6h": 21600, "12h": 43200, "1d": 86400, "1w": 604800}


async def _refresh_if_stale(engine, snap: dict, age_sec: Optional[float]) -> tuple[dict, bool]:
    """快照陈旧（滞后超过 ~2.5 根K线）时拉取最新K线再解读。

    实测动因：引擎快照优先取 WebSocket hub，若 WS 断开/未启动，解读会基于**过期K线**
    给出结论（用户感知为"AI 解读滞后"）。此处按周期自适应阈值自动刷新，失败则沿用原快照。
    """
    tf = str(snap.get("timeframe") or "")
    limit = max(300.0, 2.5 * float(_TF_SECONDS.get(tf, 3600)))
    if age_sec is None or age_sec <= limit:
        return snap, False
    try:
        ohlcv = await _with_timeout(
            engine._fetch_vision_ohlcv(limit=150, symbol=snap.get("symbol"), timeframe=tf),
            _ANALYZE_FETCH_TIMEOUT, "陈旧快照刷新")
    except Exception as e:  # noqa: BLE001
        log.warning("[ai] 陈旧快照刷新失败(%s)，沿用原快照（age=%.0fs）", type(e).__name__, age_sec)
        return snap, False
    if not ohlcv:
        return snap, False
    from indicators.technical import compute_latest
    ohlcv = [list(c) for c in ohlcv]
    fresh = dict(snap)
    fresh["candles"] = ohlcv
    fresh["closes"] = [c[4] for c in ohlcv]
    fresh["indicators"] = compute_latest(ohlcv)
    return fresh, True


async def _with_timeout(coro, timeout: float, what: str):
    """带超时执行；超时抛 asyncio.TimeoutError（由调用方决定降级/报错）。"""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        log.warning("[ai] %s 超时（>%.1fs）", what, timeout)
        raise


async def _attach_htf_sr(engine, snap: dict) -> None:
    """给快照附加**大一级周期**的支撑/阻力（2026-10：AI 行情分析看大周期关键位）。

    实现已下沉到 `ai.market_sr.attach_htf_sr`（自审核 P2-1/P2-2/P2-3）：
    - 手动 /ai/analyze 与引擎自动定时分析**共用**同一实现；
    - 结果按 (symbol, 周期, 大周期) 做 TTL 缓存，重复点击不再每次发网络；
    - 优先 Binance .vision，失败回退到引擎实际交易所；
    - 失败/数据不足静默降级，不阻断分析；已是最大周期跳过。
    这里保留薄封装，便于既有测试与调用方（analyze_now）不变。
    """
    from ai.market_sr import attach_htf_sr
    await attach_htf_sr(engine, snap, timeout=_ANALYZE_FETCH_TIMEOUT)


async def _record_ai_analysis(engine, snap: dict, result: dict) -> None:
    """把 AI 结论喂给消费端（2026-10-22）。

    为什么不能只依赖事件总线：`EventBus` 是"队列 + run() 循环"模型，
    **引擎未启动时没有消费者**——而"先看 AI 解读、再决定是否启动引擎"是正常用法，
    此时结论会静默丢失（实测 samples 恒为 0）。这里直接喂，引擎运行时总线那条路
    也在跑，靠 `AILinkage` 的签名去重保证不双计。
    任何异常都自吞：留痕失败不得影响解读本身。
    """
    try:
        link = getattr(engine, "ai_linkage", None)
        if link is not None and isinstance(result, dict):
            await link.record(snap, result, source="api")
    except Exception:  # noqa: BLE001
        log.debug("[ai] 记录分析结论失败（忽略）", exc_info=True)


@router.post("/analyze")
async def analyze_now(payload: dict = {}, engine=Depends(get_engine)):
    """AI 行情解读：可选指定品种/周期，默认引擎当前品种/周期。

    payload 可选:
    - symbol: 解读品种（如 BTC/USDT），默认引擎当前品种
    - timeframe: 解读周期（如 1h），默认引擎当前周期

    延迟治理（2026-10）：分段超时 + 同K线结果缓存 + `_perf` 耗时明细 + 上下文超时降级。
    """
    import time as _time
    t0 = _time.perf_counter()
    payload = payload or {}
    symbol = payload.get("symbol") or ""
    timeframe = payload.get("timeframe") or ""

    t_snap = _time.perf_counter()
    try:
        snap = await _with_timeout(engine._current_snapshot(), _ANALYZE_SNAPSHOT_TIMEOUT, "快照抓取")
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504,
                            detail=f"行情快照超时（>{_ANALYZE_SNAPSHOT_TIMEOUT:.0f}s）：检查网络/交易所连通性")
    if not snap:
        raise HTTPException(status_code=400, detail="暂无行情数据，请先启动引擎")
    snapshot_ms = (_time.perf_counter() - t_snap) * 1000.0

    # 指定了品种或周期且与引擎当前不一致时，拉取对应K线构造快照（与 design_strategy 同口径）
    if (symbol or timeframe) and (symbol != engine.symbol or timeframe != engine.timeframe):
        use_symbol = symbol or engine.symbol
        use_tf = timeframe or engine.timeframe
        try:
            ohlcv = await _with_timeout(
                engine._fetch_vision_ohlcv(limit=150, symbol=use_symbol, timeframe=use_tf),
                _ANALYZE_FETCH_TIMEOUT, "行情抓取")
        except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
            # 2026-10-19 P1 修复：指定品种拉取失败**不得静默回退**到引擎当前品种——
            # 那样用户请求 BTC 却拿到 ETH 的解读，标的与结论不符（误导下单）。
            # 明确报错，让调用方知道"这次没解读成"。
            raise HTTPException(
                status_code=502,
                detail=f"指定品种 {use_symbol}/{use_tf} 行情拉取失败（{type(e).__name__}）："
                       "为避免用其它品种的行情给出解读，本次已取消；请检查行情源/网络后重试")
        if not ohlcv:
            raise HTTPException(
                status_code=502,
                detail=f"指定品种 {use_symbol}/{use_tf} 无行情数据：请确认品种/周期有效后重试")
        from indicators.technical import compute_latest
        ohlcv = [list(c) for c in ohlcv]
        snap = {"symbol": use_symbol, "timeframe": use_tf, "candles": ohlcv,
                "closes": [c[4] for c in ohlcv], "indicators": compute_latest(ohlcv)}

    # 数据新鲜度（供 UI/排查：解读依据的最后一根K线开盘时间与滞后秒数）
    candles = snap.get("candles") or []
    data_time = int(candles[-1][0]) if candles else 0
    data_age_sec = round(max(0.0, _time.time() - data_time / 1000.0), 1) if data_time else None

    # 陈旧自动刷新（用户感知的"解读滞后"根因之一：hub 快照可能是旧K线）
    snap, refreshed = await _refresh_if_stale(engine, snap, data_age_sec)
    if refreshed:
        candles = snap.get("candles") or []
        data_time = int(candles[-1][0]) if candles else 0
        data_age_sec = round(max(0.0, _time.time() - data_time / 1000.0), 1) if data_time else None

    # 2026-10：附加大一级周期关键位（当前周期 sr 已在快照 indicators 里；
    # 大周期独立另拉，失败降级不阻断分析；htf 时间戳进缓存键防陈旧命中）
    await _attach_htf_sr(engine, snap)

    # ---- 阶段四可观测：大周期关键位时间戳/数据源 + 当前周期数据源粗口径 ----
    # 数据源口径（诚实但粗略）：
    #   "engine" = 引擎快照（hub WebSocket，或其内部 .vision/ccxt 兜底）；
    #   "vision" = 本端点直接经 Binance .vision 拉取（指定品种/周期 或 陈旧刷新）。
    if (symbol or timeframe) and (symbol != engine.symbol or timeframe != engine.timeframe):
        snap_source = "vision"
    elif refreshed:
        snap_source = "vision(refresh)"
    else:
        snap_source = "engine"
    htf_info = None
    _htf = snap.get("htf") or {}
    if _htf and _htf.get("last_ts"):
        _htf_age = round(max(0.0, _time.time() - int(_htf["last_ts"]) / 1000.0), 1)
        htf_info = {"timeframe": _htf.get("timeframe"), "bars": _htf.get("bars"),
                    "last_ts": int(_htf["last_ts"]), "age_sec": _htf_age,
                    "source": _htf.get("source") or "unknown"}
    # 当前已是最大周期（无更高一级）时，缺少 htf 属正常，不算降级
    try:
        from backtest.data_loader import higher_timeframe as _hf
        _htf_expected = _hf(str(snap.get("timeframe") or "")) != str(snap.get("timeframe") or "")
    except Exception:  # noqa: BLE001
        _htf_expected = True
    degraded = []
    if refreshed:
        degraded.append("stale_refreshed")
    if not htf_info and _htf_expected:
        degraded.append("htf_unavailable")

    key = _analyze_cache_key(snap)
    cached = _cache_get(key)
    if cached:
        cached.setdefault("_perf", {}).update(
            {"elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 1),
             "snapshot_ms": round(snapshot_ms, 1), "data_time": data_time,
             "data_age_sec": data_age_sec, "refreshed": refreshed,
             "data_source": snap_source, "htf": htf_info})
        _mark_degraded(cached.get("_perf"), degraded)
        log.info("[ai] 解读命中缓存（%s %s）", key[0], key[1])
        await _record_ai_analysis(engine, snap, cached)
        return {"ok": True, "result": cached}

    # 上下文（持仓/近期交易）：短超时 + 失败降级，绝不因交易所抖动拖死解读
    t_ctx = _time.perf_counter()
    ctx_ok = True
    try:
        pos, recent = await _with_timeout(engine._analysis_context(snap),
                                          _ANALYZE_CONTEXT_TIMEOUT, "持仓上下文")
    except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
        log.warning("[ai] 持仓上下文不可用(%s)，按无持仓解读", type(e).__name__)
        pos, recent = 0.0, []
        ctx_ok = False
    context_ms = (_time.perf_counter() - t_ctx) * 1000.0
    if not ctx_ok:
        degraded.append("context_unavailable")

    try:
        t_llm = _time.perf_counter()
        try:
            result = await asyncio.wait_for(
                engine.analyst.analyze(snap, position=pos, recent_trades=recent),
                timeout=_ANALYZE_LLM_TIMEOUT)
        except asyncio.TimeoutError:
            # 阶段四降级说明：本次无 AI 结论返回（504 契约不变），但程序数学结论
            # _math 与耗时 _perf 仍可通过单独调用 math_analysis 得到，此处明示降级路径
            raise HTTPException(
                status_code=504,
                detail=f"AI 解读超时（>{_ANALYZE_LLM_TIMEOUT:.0f}s）：模型服务响应过慢，"
                       "本次未产生 AI 结论（可稍后重试或更换模型；程序数学结论仍可作降级参考）")
        llm_ms = (_time.perf_counter() - t_llm) * 1000.0
        # 附加程序化数学结论：趋势判定 + 支撑/阻力 + 入场建议 + 期望/胜率（不依赖 AI 猜测）
        math_out = _math_analysis(snap)
        if not math_out:
            degraded.append("math_unavailable")
        result["_math"] = math_out
        result["_perf"] = {
            "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 1),
            "snapshot_ms": round(snapshot_ms, 1),
            "context_ms": round(context_ms, 1),
            "llm_ms": round(llm_ms, 1),
            "data_time": data_time,
            "data_age_sec": data_age_sec,
            "data_source": snap_source,
            "htf": htf_info,
            "degraded": list(degraded),
            "refreshed": refreshed,
            "cached": False,
        }
        _cache_put(key, result)
        await _record_ai_analysis(engine, snap, result)
        return {"ok": True, "result": result}
    except AINotConfigured as e:
        raise HTTPException(status_code=400, detail=str(e))
    except AICallError as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.post("/design-strategy")
async def design_strategy(payload: dict = {}, engine=Depends(get_engine)):
    """🧠 AI 设计策略：基于关键位+价格行为生成可执行策略。

    payload 可选:
    - symbol: 指定设计品种（如 BTC/USDT），默认引擎当前品种
    - timeframe: 指定周期（如 1h），默认引擎当前周期
    - strategy_type: 策略类型偏好（trend/breakout/mean_reversion/grid/custom）
    - custom_requirement: 用户自定义设计要求（自由打字）
    """
    symbol = (payload or {}).get("symbol") or ""
    timeframe = (payload or {}).get("timeframe") or ""
    strategy_type = (payload or {}).get("strategy_type") or ""
    custom_requirement = (payload or {}).get("custom_requirement") or ""
    # R3：自定义要求会在 prompt 里被截断到 `_CUSTOM_REQ_MAX`（见 ai/prompts.py）。
    # 这里如实告知调用方，别让用户以为"我写的全都生效了"。
    _req_truncated = False
    if isinstance(custom_requirement, str):
        from ai.prompts import _CUSTOM_REQ_MAX
        if len(custom_requirement.strip()) > _CUSTOM_REQ_MAX:
            _req_truncated = True
            log.warning("[ai] 自定义设计要求过长（%d 字 > %d），提示词将只取前 %d 字",
                        len(custom_requirement.strip()), _CUSTOM_REQ_MAX, _CUSTOM_REQ_MAX)
    # R3：未识别的 `strategy_type` 此前被**静默**当作"AI 自选/price_action" ——
    # 用户拼错一个字（`breakoutt`）或只是大小写不同（`TREND`）就会换一个设计方向，
    # 而界面上没有任何提示（实测两者都会走到 price_action）。现在：空串与 `custom`
    # （文档里的"自定义"＝AI 自选执行器）照旧放行，其余未识别取值 400 并给出合法清单。
    if strategy_type:
        from ai.strategy_designer import DESIGN_STRATEGY_TYPES
        if strategy_type.strip().lower() not in DESIGN_STRATEGY_TYPES:
            _valid = sorted(DESIGN_STRATEGY_TYPES - {"custom"})
            raise HTTPException(status_code=400, detail=(
                f"未识别的 strategy_type={strategy_type!r}；合法取值：{_valid}，"
                f"或 custom（由 AI 自选执行器）、留空（同 custom）"))
        strategy_type = strategy_type.strip().lower()
    # R3（F9）：设计通道此前**不受 `_AI_SEM` 约束** —— 点 5 次按钮就是 5 路并发的真实 AI 调用
    # （设计一次会烧掉整轮 prompt + 多轮回炉），既烧额度也压垮本机模型连接。
    # 与 auto_optimize / iterate_strategy 用同一份额度：满了直接 429，而不是继续排队发请求。
    if not _AI_SEM.acquire(blocking=False):
        raise HTTPException(status_code=429,
                            detail="AI 任务繁忙：最多 2 个并发任务，请稍后再试")
    try:
        try:
            # R3（F8）：整条设计流程套总时长护栏（见 _DESIGN_TIMEOUT 注释）
            spec = await _with_timeout(
                engine.design_strategy(
                    symbol=symbol, timeframe=timeframe,
                    strategy_type=strategy_type, custom_requirement=custom_requirement),
                _DESIGN_TIMEOUT, "AI 设计策略")
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=f"AI 设计超时（>{_DESIGN_TIMEOUT:.0f}s）：模型响应过慢或网络异常；"
                       "可重试、简化设计要求，或检查 AI 配置")
        except AINotConfigured as e:
            raise HTTPException(status_code=400, detail=str(e))
        except AICallError as e:
            raise HTTPException(status_code=502, detail=str(e))
        except RuntimeError as e:
            raise HTTPException(status_code=400, detail=str(e))
    finally:
        _AI_SEM.release()
    # R3（F11 修复）：`ok` 必须反映**是否真的注册成功**。
    # 此前无条件 `ok: True` —— 密度门拦下、**未注册**时也报成功，前端虽靠
    # `blocked_*` 自己纠偏（且它压根不读 ok），但任何其它消费方（脚本 / curl /
    # 测试）都会把"未注册、不可应用"当成设计成功。
    from strategies import get_dynamic
    name = spec.get("name") or ""
    registered = bool(name) and get_dynamic(name) is not None
    detail = ""
    if not registered:
        sd = spec.get("signal_density") or {}
        detail = (f"未注册：近 {sd.get('candles')} 根K线仅成交 {sd.get('trades')} 笔，"
                  f"低于门槛 {sd.get('min_trades')} 笔"
                  if spec.get("blocked_by_signal_density")
                  else "未注册：未通过注册前检查")
    # R3：如实告知"自定义要求被截断"（提示词里只取了前 `_CUSTOM_REQ_MAX` 字），
    # 免得用户以为"我写的全都生效了"（字段是**新增**的，老前端忽略即可）。
    return {"ok": registered, "registered": registered, "detail": detail,
            "strategy": spec, "custom_requirement_truncated": _req_truncated}


# ============ AI 后台任务公共基础设施 ============
# auto_optimize / iterate_strategy 的线程/EventLoop/并发控制/清理逻辑完全一致，
# 提取为公共函数：每个路由只需定义自己的 async _run() 协程，
# 由 _run_ai_task_background 统一管理 worker 线程、事件循环、信号量释放与 httpx 资源清理。


def _run_ai_task_background(task_id: int, engine, run_coro,
                            sem: threading.Semaphore) -> bool:
    """启动后台 AI 任务 worker 线程。返回 True 表示启动成功。

    封装了线程创建、事件循环、信号量释放、client 连接清理等全部基础设施。
    run_coro: 无参数 callable，返回 coroutine object（路由专属的业务逻辑）。
    失败时自动释放 sem。
    """
    def _worker():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(run_coro())
        finally:
            sem.release()
            try:
                loop.run_until_complete(engine.ai_client.close_loop(loop))
            except Exception:  # noqa: BLE001
                pass
            loop.close()

    try:
        threading.Thread(target=_worker, daemon=True).start()
        return True
    except Exception:
        sem.release()
        raise


@router.post("/auto-optimize")
async def auto_optimize(payload: dict = {}, engine=Depends(get_engine)):
    """⚡ AI 全自动优化：后台执行，实时进度推送（阶段：取数→分析→优化→校验→应用）。"""
    if not _AI_SEM.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="AI 任务繁忙：最多 2 个并发任务，请稍后再试")
    focus = payload.get("focus", "价格行为与关键位")
    task_id = _ai_next_task_id()

    async def _run():
        try:
            _ai_progress(task_id, "snapshot", "获取行情快照", 5)
            snap = await engine._current_snapshot()
            if not snap:
                raise RuntimeError("无法获取行情快照，请先启动引擎或稍后重试")
            _ai_progress(task_id, "perf", "分析近期表现", 15,
                         f"当前策略 {engine.strategy.name}")
            try:
                perf = _run_on_loop(engine, lambda: engine._recent_performance())
            except TimeoutError:
                log.warning("[ai] 读取近期表现超时（主循环繁忙），降级继续")
                perf = None
            try:
                backtests = _run_on_loop(engine, lambda: engine._recent_backtests(3))
            except TimeoutError:
                log.warning("[ai] 读取近期回测超时（主循环繁忙），降级继续")
                backtests = []
            _ai_progress(task_id, "ai", "AI 正在分析价格行为与优化参数", 40,
                         "AI 思考中（依据 S/R、量能、近期盈亏）…")
            result = await engine.optimizer.optimize_price_action(
                engine.strategy, perf, snap, focus, backtests, apply=False)
            if result is None:
                raise RuntimeError("AI 优化失败（未配置 AI 或调用出错）")
            if result.get("skipped"):
                # R3（第 48 批）：来源护栏命中 —— 如实结束任务，别让界面显示"优化完成"
                raise RuntimeError(
                    "该策略的参数由**用户导入/手工调优**（如从 TradingView 导入的 Pine），"
                    "AI 不自动改写；如需 AI 改进，请用「迭代」——它会产出**新版本**并过验证门，"
                    "不会覆盖你这一份")
            if result.get("params") and engine._loop is not None:
                # R3（P0-2 修复）：**必须走带门的热更新** `validate_and_apply_ai_params`。
                # 此前这里（以及下面的网格回写）直接调 `apply_strategy_params` ——
                # 实测 `_validate_param_update` 调用 **0 次**，而那道门里同时写着
                # "回测验证不通过不应用"与"草稿（未证明）策略拦截"
                # （engine/trading_engine.py:1602 / :1613）⇒ 绕过它等于把 AI 原始参数、
                # 甚至连 `blocked_by_overfit` 的草稿策略参数都直接写进实盘。
                try:
                    fut = asyncio.run_coroutine_threadsafe(
                        engine.validate_and_apply_ai_params(engine.strategy.name,
                                                            result["params"]),
                        engine._loop)
                    gate_ok, gate_info = fut.result(timeout=30.0)
                except TimeoutError:
                    gate_ok, gate_info = False, {"reason": "验证超时（主循环繁忙），未应用",
                                                 "applied": False}
                    log.warning("[ai] AI 参数验证门超时，未应用")
                result["apply_gate"] = gate_info
                if not gate_ok:
                    log.warning("[ai] AI 参数未通过验证门，未应用: %s", gate_info.get("reason"))
            else:
                log.warning("[ai] 无主循环引用，参数未应用（仅记录）: %s", result.get("params"))
            _ai_progress(task_id, "validate", "校验输出并热更新", 75,
                         "参数已验证并热更新" if result.get("apply_gate", {}).get("applied")
                         else f"参数未应用：{(result.get('apply_gate') or {}).get('reason', '未获得参数')}")
            result["market_features"] = {
                "sr": snap.get("indicators", {}).get("sr"),
                "pa": snap.get("indicators", {}).get("pa"),
            }
            grid_center = result.get("grid_center") or {}
            if grid_center and engine.bus is not None:
                _ai_progress(task_id, "grid", "局部网格扫描（以 AI 建议为中心）", 70,
                             "参数范围 ±20%…")
                grid_result = await _run_nearby_grid_scan(engine, grid_center)
                if grid_result and grid_result.get("best"):
                    best = grid_result["best"]["params"]
                    if best and engine._loop is not None:
                        # R3（P0-2 修复）：网格最优参数同样**必须过验证门**再写盘。
                        # 它是"同一段快照上的样本内 argmax"，此前直接覆盖实盘参数——
                        # 等于用样本内最优覆盖掉 AI 的建议，且没有任何样本外/稳健性检查。
                        try:
                            fut = asyncio.run_coroutine_threadsafe(
                                engine.validate_and_apply_ai_params(engine.strategy.name, best),
                                engine._loop)
                            grid_ok, grid_info = fut.result(timeout=30.0)
                        except TimeoutError:
                            grid_ok, grid_info = False, {"reason": "验证超时，未应用",
                                                         "applied": False}
                        if not grid_ok:
                            log.warning("[grid-scan] 最优参数未通过验证门，未应用: %s",
                                        grid_info.get("reason"))
                        else:
                            log.info("[grid-scan] 应用最优参数: %s", best)
                    else:
                        grid_ok, grid_info = False, {"reason": "无参数或无主循环引用"}
                    result["grid_scan"] = {"scanned": grid_result.get("scanned"),
                                           "best": best, "applied": bool(grid_ok),
                                           "gate": grid_info}
            _ai_finish(task_id, result=result)
        except Exception as e:  # noqa: BLE001
            log.exception("[ai] 自动优化失败")
            _ai_finish(task_id, error=str(e))

    _run_ai_task_background(task_id, engine, _run, _AI_SEM)
    return {"ok": True, "task_id": task_id}


@router.get("/task/{task_id}")
async def ai_task_progress(task_id: int):
    """读取后台 AI 任务（优化/迭代）实时进度。"""
    with _AI_TASKS_LOCK:
        p = _AI_TASKS.get(int(task_id))
    if p is None:
        return {"found": False}
    return {"found": True, **p}


@router.post("/iterate-strategy")
async def iterate_strategy(payload: dict = {}, engine=Depends(get_engine)):
    """🧬 AI 重新思考迭代策略：后台执行，实时进度推送（阶段：取数→分析→反思→校验→注册）。

    payload: {"strategy_name": "dual_ma" | "price_action" | ...}
    """
    if not _AI_SEM.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="AI 任务繁忙：最多 2 个并发任务，请稍后再试")
    strategy_name = (payload or {}).get("strategy_name", "")
    task_id = _ai_next_task_id()

    async def _run():
        try:
            _ai_progress(task_id, "snapshot", "获取行情快照", 5)
            target = engine.strategy
            if strategy_name:
                from strategies import get_strategy
                target = get_strategy(strategy_name)
            # L2：草稿（未证明）不能作为迭代链的父代。在"过拟合未过 / 证据不足"的
            # 策略上继续迭代，会把它的问题特征继承并放大（低交易 → 更少交易、
            # 过拟合 → 换一批参数继续过拟合），这也是"劣质策略继续繁殖"的主路径。
            from strategies import is_draft
            if is_draft(target.name):
                raise RuntimeError(
                    f"策略 {target.name} 是草稿（未证明：过拟合未过或样本外证据不足），"
                    "不能作为迭代起点。请改选已通过验证的策略迭代，"
                    "或先针对它重新设计一版能过门的策略。")
            _ai_progress(task_id, "perf", "分析近期表现与前代迭代", 15,
                         f"目标策略 {target.name}")
            snap = await engine._current_snapshot()
            if not snap:
                raise RuntimeError("无法获取行情快照，请先启动引擎或稍后重试")
            guard_candles = await engine._fetch_history_ohlcv(engine.GUARD_CANDLES) \
                or snap.get("candles", [])
            snap = {**snap, "candles": guard_candles}
            # K 线被替换为守卫数据后，指标/S/R/PA 必须按同源重算——否则 prompt 里
            # "最近K线明细"来自 guard 数据、而 RSI/S/R 仍是旧快照算的，两端对不上
            try:
                from indicators.technical import compute_latest
                snap["indicators"] = compute_latest([list(c) for c in guard_candles])
            except Exception as e:  # noqa: BLE001
                log.warning("[ai] 替换守卫K线后重算指标失败（沿用快照指标）: %s",
                            type(e).__name__, exc_info=True)
            try:
                perf = _run_on_loop(engine, lambda: engine._recent_performance())
            except TimeoutError:
                log.warning("[ai] 读取近期表现超时（主循环繁忙），降级继续")
                perf = None
            try:
                backtests = _run_on_loop(engine, lambda: engine._recent_backtests(3))
            except TimeoutError:
                log.warning("[ai] 读取近期回测超时（主循环繁忙），降级继续")
                backtests = []
            try:
                previous = _run_on_loop(engine, lambda: engine._previous_iterations(target.name))
            except TimeoutError:
                log.warning("[ai] 读取历史迭代超时（主循环繁忙），降级继续")
                previous = []
            _ai_progress(task_id, "ai", "AI 批判性反思中", 45,
                         "审视失效点 + 对照前代改进效果…")

            def _to_validation_df(candles):
                """candles=[[ts,o,h,l,c,v],...] → 验证门 DataFrame；不足 200 根返回 None。"""
                if not candles or len(candles) < 200:
                    return None
                try:
                    import pandas as pd
                    df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume"])
                    df["timestamp"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
                    return df.set_index("timestamp")[["open", "high", "low", "close", "volume"]].astype(float)
                except Exception:  # noqa: BLE001
                    return None

            validation_df = None
            validation_df_alt = None
            alt_candles = None
            alt_tf = None
            try:
                candles = guard_candles or snap.get("candles", [])
                validation_df = _to_validation_df(candles)
                # 备选验证窗口：主窗口（通常为引擎当前周期/近 3000 根）内若 0 成交
                # （如 grid_pct 超出窗口波动导致网格永不触发），自动换更大周期/更长
                # 历史重验同一版参数，避免"窗口恰好横盘→全 0 指标→误判绩效下降"。
                sym = snap.get("symbol") or engine.symbol or "BTC/USDT"
                tf = snap.get("timeframe") or engine.timeframe or "1h"
                alt_candles = None
                if tf == "5m":
                    alt_candles = await engine._fetch_history_ohlcv(
                        engine.GUARD_CANDLES, symbol=sym, timeframe="1h")
                    alt_tf = "1h"
                else:
                    alt_candles = await engine._fetch_history_ohlcv(
                        engine.GUARD_CANDLES * 2, symbol=sym, timeframe=tf)
                    alt_tf = tf
                if alt_candles and len(alt_candles) >= 200:
                    validation_df_alt = _to_validation_df(alt_candles)
            except Exception as e:  # noqa: BLE001
                log.warning("[ai] 构造验证窗口失败（降级为不验证）: %s",
                            type(e).__name__, exc_info=True)
            result = await engine.iteration.iterate(
                target, perf, snap, backtests, previous,
                validation_df=validation_df,
                validation_symbol=snap.get("symbol", "BTC/USDT"),
                validation_timeframe=snap.get("timeframe", "1h"),
                validation_df_alt=validation_df_alt,
                validation_alt_symbol=snap.get("symbol", "BTC/USDT"),
                validation_alt_timeframe=alt_tf if alt_candles else None,
                require_improve=True,
                goal=(payload or {}).get("goal", ""))
            if result is None:
                raise RuntimeError("AI 迭代失败（未配置 AI 或调用出错）")
            _ai_progress(task_id, "validate", "校验输出并注册", 80,
                         "参数已过量化规则校验与回测验证")
            result["market_features"] = {
                "sr": snap.get("indicators", {}).get("sr"),
                "pa": snap.get("indicators", {}).get("pa"),
            }
            _ai_finish(task_id, result=result)
        except Exception as e:  # noqa: BLE001
            log.exception("[ai] 策略迭代失败")
            _ai_finish(task_id, error=str(e))

    _run_ai_task_background(task_id, engine, _run, _AI_SEM)
    return {"ok": True, "task_id": task_id}


@router.get("/strategies")
async def list_ai_strategies(db: Database = Depends(get_db)):
    """列出所有 AI 设计并保存过的策略。"""
    from core.database import AiStrategy
    from sqlalchemy import select
    from strategies.pine_utils import resolve_pine
    async with db.session() as s:
        rows = (await s.execute(select(AiStrategy).order_by(AiStrategy.id.desc()).limit(50))).scalars().all()
        out = []
        for r in rows:
            name = getattr(r, "name", "?")
            try:
                spec = json.loads(r.spec_json or "{}")
                if not isinstance(spec, dict):
                    raise ValueError(f"spec 不是 JSON 对象（{type(spec).__name__}）")
                # 老记录可能存的是图上零标记的代码，也可能压根没存：resolve_pine 一次
                # 完成「补标记 / 按执行器模板生成 / 给出不给代码的原因」，
                # 前端据此显示买卖点代码或原因，而不是一个空白面板
                code, note = resolve_pine(spec)
                spec["pine_code"] = code
                if note:
                    spec["pine_note"] = note
                created = r.created_at.isoformat() if getattr(r, "created_at", None) else ""
            except Exception as e:  # noqa: BLE001
                # R3-16（本轮修复）：此前这里是**裸 json.loads**，一条 spec_json 损坏
                # 就让整个 AI 策略页 500（实测 JSONDecodeError）。
                # 现在把这条记录**带标记列出**：用户能看到它、也知道原因，
                # 而不是整页打不开（也不是让它凭空消失）。
                log.warning("[ai] AI 策略记录 %s（id=%s）无法解析，已标记为损坏: %s",
                            name, getattr(r, "id", "?"), e)
                spec = {"broken": True, "broken_reason": f"{type(e).__name__}: {e}"}
                created = ""
            out.append({"id": r.id, "name": name,
                        "created_at": created, "spec": spec})
        return out


@router.get("/analyses")
async def list_analyses(limit: int = 20, db: Database = Depends(get_db)):
    from core.database import Analysis
    from sqlalchemy import select
    async with db.session() as s:
        rows = (await s.execute(select(Analysis).order_by(Analysis.ts.desc()).limit(limit))).scalars().all()
        return [{"id": a.id, "ts": a.ts.isoformat(), "symbol": a.symbol, "content": a.content} for a in rows]


@router.get("/auto-analysis-toggle")
async def get_auto_analysis_toggle(db: Database = Depends(get_db)):
    """自动行情分析开关状态。"""
    return {"enabled": (await db.kv_get("ai_auto_analysis_enabled", "1")) != "0"}


@router.put("/auto-analysis-toggle")
async def set_auto_analysis_toggle(payload: dict, db: Database = Depends(get_db)):
    """切换自动行情分析开关。"""
    enabled = bool(payload.get("enabled", True))
    await db.kv_set("ai_auto_analysis_enabled", "1" if enabled else "0")
    return {"ok": True, "enabled": enabled}


@router.get("/optimization-logs")
async def list_optimization_logs(limit: int = 50, db: Database = Depends(get_db)):
    from core.database import OptimizationLog
    from sqlalchemy import select
    async with db.session() as s:
        rows = (await s.execute(select(OptimizationLog).order_by(OptimizationLog.ts.desc()).limit(limit))).scalars().all()
        return [{"id": r.id, "ts": r.ts.isoformat(), "kind": r.kind, "summary": r.summary,
                 "suggestion": r.suggestion, "params": r.params_json} for r in rows]
