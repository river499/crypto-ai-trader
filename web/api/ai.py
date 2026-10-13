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
_ANALYZE_FETCH_TIMEOUT = 8.0         # 指定品种/周期时的K线抓取上限
_ANALYZE_CONTEXT_TIMEOUT = 2.5       # 持仓/近期交易上下文上限（超时降级为无持仓）
_ANALYZE_LLM_TIMEOUT = 45.0          # 单次 LLM 解读上限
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

        # 参数候选：数值参数 ±20%；布尔/字符串不变
        keys, combos = list(center.keys()), [[]]
        for k in keys:
            v = center[k]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                step = max(abs(v) * 0.2, 1e-9)
                cands = [v - step, v, v + step]
            else:
                cands = [v]
            combos = [c + [x] for c in combos for x in cands]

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

        raw = await asyncio.gather(*[_run_one(dict(zip(keys, combo))) for combo in combos],
                                   return_exceptions=True)
        results = [r for r in raw if isinstance(r, dict)]

        results.sort(key=lambda x: -(x["total_return"] * 10 + x["sharpe"] * 2
                                      - x["max_drawdown"] * 5))
        best = results[0] if results else None
        log.info("[grid-scan] 以 AI 建议为中心扫描完成: %d 组", len(results))
        return {"ok": True, "scanned": len(results), "results": results[:5], "best": best}
    finally:
        _BT_SEM.release()


class AISettingsIn(BaseModel):
    provider: str = "openai"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    # 温度/token 已由代码层按功能预设（client.AI_FEATURE_PARAMS），不再让用户手调。
    # 保留字段以兼容旧前端，但已不使用。


@router.get("/settings")
async def get_ai_settings(db: Database = Depends(get_db)):
    key = await db.kv_get_secret("ai_api_key") or ""
    from ai.client import AI_FEATURE_PARAMS
    return {
        "provider": await db.kv_get("ai_provider") or "openai",
        "base_url": await db.kv_get("ai_base_url") or "",
        "model": await db.kv_get("ai_model") or "",
        "api_key_masked": mask(key),
        "has_api_key": bool(key),
        # 温度/token 由代码层按功能预设，返回供前端展示说明
        "feature_params": AI_FEATURE_PARAMS,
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
    return {"ok": True, "message": "AI 配置已保存（密钥已加密存储，温度/token 已按功能自动预设）"}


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
    """可路由的 AI 功能清单（AI_FEATURE_PARAMS 为准）。"""
    from ai.client import AI_FEATURE_PARAMS
    return list(AI_FEATURE_PARAMS)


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
    """缓存键：品种 + 周期 + 最后一根K线的开盘时间（K线未变则解读依据相同）。"""
    candles = snap.get("candles") or []
    last_open = int(candles[-1][0]) if candles else 0
    return (str(snap.get("symbol")), str(snap.get("timeframe")), last_open)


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
            ohlcv = None
            log.warning("[ai] 指定品种 %s/%s 拉取失败(%s)，回退引擎当前快照",
                        use_symbol, use_tf, type(e).__name__)
        if ohlcv:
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

    key = _analyze_cache_key(snap)
    cached = _cache_get(key)
    if cached:
        cached.setdefault("_perf", {}).update(
            {"elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 1),
             "snapshot_ms": round(snapshot_ms, 1), "data_time": data_time,
             "data_age_sec": data_age_sec, "refreshed": refreshed})
        log.info("[ai] 解读命中缓存（%s %s）", key[0], key[1])
        return {"ok": True, "result": cached}

    # 上下文（持仓/近期交易）：短超时 + 失败降级，绝不因交易所抖动拖死解读
    t_ctx = _time.perf_counter()
    try:
        pos, recent = await _with_timeout(engine._analysis_context(snap),
                                          _ANALYZE_CONTEXT_TIMEOUT, "持仓上下文")
    except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
        log.warning("[ai] 持仓上下文不可用(%s)，按无持仓解读", type(e).__name__)
        pos, recent = 0.0, []
    context_ms = (_time.perf_counter() - t_ctx) * 1000.0

    try:
        t_llm = _time.perf_counter()
        try:
            result = await asyncio.wait_for(
                engine.analyst.analyze(snap, position=pos, recent_trades=recent),
                timeout=_ANALYZE_LLM_TIMEOUT)
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=f"AI 解读超时（>{_ANALYZE_LLM_TIMEOUT:.0f}s）：模型服务响应过慢，可稍后重试或更换模型")
        llm_ms = (_time.perf_counter() - t_llm) * 1000.0
        # 附加程序化数学结论：趋势判定 + 支撑/阻力 + 入场建议 + 期望/胜率（不依赖 AI 猜测）
        result["_math"] = _math_analysis(snap)
        result["_perf"] = {
            "elapsed_ms": round((_time.perf_counter() - t0) * 1000.0, 1),
            "snapshot_ms": round(snapshot_ms, 1),
            "context_ms": round(context_ms, 1),
            "llm_ms": round(llm_ms, 1),
            "data_time": data_time,
            "data_age_sec": data_age_sec,
            "refreshed": refreshed,
            "cached": False,
        }
        _cache_put(key, result)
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
    try:
        spec = await engine.design_strategy(
            symbol=symbol, timeframe=timeframe,
            strategy_type=strategy_type, custom_requirement=custom_requirement)
        return {"ok": True, "strategy": spec}
    except AINotConfigured as e:
        raise HTTPException(status_code=400, detail=str(e))
    except AICallError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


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
            if result.get("params") and engine._loop is not None:
                fut = asyncio.run_coroutine_threadsafe(
                    engine.apply_strategy_params(engine.strategy.name, result["params"]),
                    engine._loop)
                fut.result(timeout=10.0)
            else:
                log.warning("[ai] 无主循环引用，参数未应用（仅记录）: %s", result.get("params"))
            _ai_progress(task_id, "validate", "校验输出并热更新", 75,
                         "参数已过量化规则校验")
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
                        fut = asyncio.run_coroutine_threadsafe(
                            engine.apply_strategy_params(engine.strategy.name, best),
                            engine._loop)
                        fut.result(timeout=10.0)
                        log.info("[grid-scan] 应用最优参数: %s", best)
                    result["grid_scan"] = {"scanned": grid_result.get("scanned"),
                                           "best": best, "applied": bool(best)}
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
            except Exception:  # noqa: BLE001
                log.warning("[ai] 替换守卫K线后重算指标失败（沿用快照指标）: %s", exc_info=True)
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
            except Exception:  # noqa: BLE001
                log.warning("[ai] 构造验证窗口失败（降级为不验证）: %s", exc_info=True)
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
            spec = json.loads(r.spec_json or "{}")
            # 老记录可能存的是图上零标记的代码，也可能压根没存：resolve_pine 一次
            # 完成「补标记 / 按执行器模板生成 / 给出不给代码的原因」，
            # 前端据此显示买卖点代码或原因，而不是一个空白面板
            code, note = resolve_pine(spec)
            spec["pine_code"] = code
            if note:
                spec["pine_note"] = note
            out.append({"id": r.id, "name": r.name,
                        "created_at": r.created_at.isoformat(), "spec": spec})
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
