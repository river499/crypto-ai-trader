"""AI 客户端：统一封装 chat/completions 兼容接口（OpenAI / DeepSeek / 自定义）。

设计要点：
- 配置来自数据库 KV（加密存储），可用 Web 界面修改
- **多模型档案**（ai/profile.py）：可保存多套 provider/端点/密钥/模型，按功能路由 + 失败回退
- 指数退避重试（429/5xx/网络错误/空响应）
- 滑动窗口速率限制
- 密钥绝不落日志
- 深度思考支持：DeepSeek 等推理模型返回 reasoning_content，content 为空时自动扩容重试
- JSON 模式：chat_json 用 response_format 强制输出合法 JSON
"""
import asyncio
import json
import logging
import random
import time
import weakref
from typing import Any, Optional

import httpx

from core.database import Database

from .profile import (
    KV_ACTIVE as PROFILE_KV_ACTIVE,
    KV_FALLBACK as PROFILE_KV_FALLBACK,
    KV_PROFILES as PROFILE_KV_PROFILES,
    build_registry,
    call_chain,
    profile_key,
)

log = logging.getLogger(__name__)

# 常见 OpenAI 兼容接口的默认路径
_PROVIDER_PATHS = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
}

# ⚠️ 2026-10 用户决策：**不再由代码注入 temperature / max_tokens**（原"按功能预设"
# 表、JSON 模式自动扩容、按模型上限 clamp 全部移除）。理由：预设值会与模型特性打架 ——
# 实测推理型模型（deepseek-v4-flash）在 4096 预算下把全部预算烧在 reasoning 上、正文为空，
# 而 strategy_design 预设 12000 又被 clamp 到 8000，"限制"既没起到保护作用、还掩盖了真实
# 病因。现在参数一律交给供应商/模型默认值，代码只保留**必要且可解释**的两项注入：
#   · response_format —— JSON 模式（结构化输出必需，不属于"参数预设"）
#   · reasoning_effort —— 仅在该档案被判定"想太多"（空正文）后逐级降低（见 _post_one）
# 因此 _JSON_MAX_TOKENS / _MODEL_MAX_TOKEN_CAPS / _max_token_cap_for_model 一并删除。


def _supports_json_schema(model: str) -> bool:
    """该模型是否支持 response_format=json_schema（P1 结构化输出）。

    DeepSeek 等明确不支持 json_schema 的模型直接禁用；OpenAI/o 系列与未知
    模型默认放行（即使报 400 也会由调用方自动回退 json_object，成本可忽略）。
    """
    if model.startswith("deepseek"):
        return False
    return True

# ============ AI 功能清单（不再携带 temperature / max_tokens 预设） ============
# 原 AI_FEATURE_PARAMS 表同时承担两个职责：① 功能键清单（默认 model_map、界面路由行）
# ② 每功能的 temperature/max_tokens 预设。本次按用户决策**去掉 ②**，只保留功能清单，
# 并顺带给出中文标签（界面「按功能路由」用它显示，不再需要单独维护一份映射）。
AI_FEATURES: dict[str, str] = {
    "market_analysis": "行情解读",
    "param_optimize": "参数优化",
    "strategy_design": "策略设计",
    "strategy_iterate": "策略迭代",
    "trade_review": "交易复盘",
    "factor_mine": "因子挖掘",
    "pine_review": "Pine 审查",
}

# 注：原 REASONING_MODEL_PREFIXES / _is_reasoning_model（据模型名跳过 temperature）随
# "不再注入 temperature"一并删除——temperature 已经不发送，无需再判断模型是否接受它。
# 推理型模型的处理改为**按实测行为**：出现"只出推理、正文为空"时逐级降 reasoning_effort
# （不依赖模型名，未知变体同样能自救）。

# P4：校验失败重试时注入的"合规示例输出"（few-shot）。
# 仅作格式/字段参考，数值必须来自实际输入（反幻觉规则仍生效）；用于复杂
# schema 时显著提高一次修正通过率，降低重试次数与 token/延迟浪费。
_FEWSHOT_EXAMPLES: dict[str, str] = {
    "market_analysis": (
        '{"regime":"震荡","bias":"neutral","confidence":0.35,'
        '"summary":"价格在区间内震荡，量能萎缩，暂无方向性机会。",'
        '"warnings":[],"signals":["上下影线交替，无明显突破"],'
        '"trade_plan":null,"evidence":[{"name":"rsi","value":52.1}]}'
    ),
    "param_optimize": (
        '{"params":{"fast_period":12,"slow_period":30},"reason":"近期趋势延续性增强，适当缩短快线以更快捕捉拐点",'
        '"focus":"价格行为与关键位"}'
    ),
    "strategy_design": (
        '{"name":"ai_breakout","title":"突破追涨策略","description":"回踩关键位后突破入场",'
        '"logic":"price>resistance 且 volume>均量1.5倍时买入，跌破支撑止损",'
        '"executor":"price_action",'
        '"params":{"size_pct":0.2,"stop_loss_pct":0.02,"take_profit_pct":0.05},'
        '"risk_tips":["震荡市假突破多，需配合量能确认"],"pine_code":""}'
    ),
    "strategy_iterate": (
        '{"name":"dual_ma_v1","title":"双均线改进版","description":"在双均线上加量能过滤",'
        '"logic":"金叉且量比>1.2才入场，死叉或量比<0.8离场",'
        '"params":{"fast_period":10,"slow_period":30,"size_pct":0.3},'
        '"risk_tips":["横盘期频繁交叉",""],"critique":"原策略在震荡市反复止损",'
        '"improvements":["加入量能过滤","提高死叉离场阈值"],"summary":"减少震荡市噪声交易"}'
    ),
    "trade_review": (
        '{"score":65,"strengths":["盈利单止损执行到位"],"problems":["逆势加仓导致回撤"],'
        '"action_items":["只在趋势确认后入场","单日止损上限2%"],"summary":"整体合格，主要问题在仓位管理"}'
    ),
    "factor_mine": (
        '{"factors":[{"name":"momentum_3d","title":"三日动量","category":"momentum",'
        '"expression":"close/close.shift(3)-1","logic":"捕捉短中期动量延续"}]}'
    ),
    "pine_review": (
        '{"ok":false,"warnings":["信号未用 barstate.isconfirmed 确认，实时K线未收盘时信号可能反复"]}'
    ),
}


def _synth_params(sch: dict, defaults: dict) -> dict:
    """按 schema 合成一组**合法且在语义上不极端**的参数值（优先出厂默认值）。

    R3：下界对不少执行器是没有意义的极端值（factor_signal 的 buy/sell 下界是 -100，
    实测该组合 81 笔 / -10.03%），AI 照着"合规示例"抄会学到一组坏参数，故优先用默认值。
    """
    params: dict = {}
    for k, spec in list(sch.items())[:4]:
        if k in defaults:
            params[k] = defaults[k]
            continue
        t = spec.get("type")
        if t in ("float", "int"):
            lo, hi = spec.get("min"), spec.get("max")
            params[k] = (lo if isinstance(lo, (int, float))
                         else (hi if isinstance(hi, (int, float)) else 0))
        elif t == "str":
            choices = spec.get("choices") or []
            params[k] = choices[0] if choices else "x"
        elif t == "bool":
            params[k] = True
    return params


def _fewshot_for(feature: str, ctx: Optional[dict]) -> Optional[str]:
    """按功能返回合规示例；design/iterate 按**当前 schema** 动态生成参数键 ——
    静态示例固定用某一种执行器的参数键，AI 在别的执行器/别的父代策略上照抄会直接
    参数越界，白烧一轮校验重试。"""
    example = _FEWSHOT_EXAMPLES.get(feature)
    if not example or not ctx:
        return example
    # R3：`strategy_iterate` 与 `strategy_design` 同病同治。迭代的静态示例用的是
    # dual_ma 键（fast_period/slow_period），却被交给"任意父代策略"的迭代：
    # 迭代 price_action / grid / factor_signal 时照抄 ⇒ 自家校验器直接判
    # "参数 fast_period 不在策略 schema 中"（实测），而重试文案还会把它当"合规示例"回喂。
    if feature == "strategy_iterate":
        sch = ctx.get("param_schema") or {}
        if not sch:
            return example
        # `base_params` = 父代**当前**参数（由 ai/iteration.py 传入）。迭代场景拿它当
        # 示例基准最合理：既合法、又不是 schema 下界那种极端值（第 9 批实测 factor_signal
        # 的 buy/sell 下界 -100 会让示例"教出"一组坏参数）。
        base = ctx.get("base_params") or {}
        if not isinstance(base, dict):
            base = {}
        return json.dumps({
            "name": "ai_iter_example", "title": "示例策略（改进）", "description": "示例描述",
            "logic": "示例：改进后的入场出场逻辑",
            "params": _synth_params(sch, base),
            "risk_tips": [], "critique": "示例：原策略在震荡区间频繁被止损",
            "improvements": ["示例改进点"], "summary": "示例：提高响应速度",
        }, ensure_ascii=False)
    if feature == "param_optimize":
        # R4-F（子代理扫描 → 主代理复证）：此前 param_optimize 返回**静态 dual_ma 示例**
        # （fast_period/slow_period 键），grid/price_action/factor_signal 等 schema 不含这些键
        # ⇒ 校验重试把它当"合规示例"回喂，AI 照抄必然再失败，3 次重试额度白烧（优化最终 None）。
        # 与 strategy_iterate 同病同治：按**当前 schema** + 当前参数合成合法示例。
        sch = ctx.get("param_schema") or {}
        if not sch:
            return example
        base = ctx.get("base_params") or {}
        if not isinstance(base, dict):
            base = {}
        return json.dumps({
            "params": _synth_params(sch, base),
            "reason": "示例：在可调范围内微调参数，保持风险参数合理",
        }, ensure_ascii=False)
    if feature != "strategy_design":
        return example
    allowed = ctx.get("allowed_executors") or []
    schemas = ctx.get("executor_schemas") or {}
    # R3 修复：**只要有可用目录就合成 schema 合法的示例**。
    # 此前只在 `len(allowed) == 1` 时合成，多执行器场景直接返回静态示例 —— 而静态示例
    # 当时没有 `executor` 字段，**它自己就过不了校验**
    # （实测：`executor 必须是 ['price_action','dual_ma','factor_signal','grid'] 之一，实际 None`）。
    # 后果：AI 第一次校验失败后，重试文案要求它"参考一个合规输出示例"，而那个示例违规
    # ⇒ 重试必然再失败，整个重试额度被白烧掉（每次多执行器设计都命中）。
    # 多执行器时取目录第一个作为**字段参考**：重试文案已声明"数值请勿照抄"，
    # 且设计提示词明确要求 AI 按行情从目录中自选执行器。
    pick = allowed[0] if allowed else ""
    sch = schemas.get(pick) or {}
    if pick and sch:
        # R3：优先用**出厂默认值**，取不到才退回机械取 schema 下界。
        defaults = (ctx.get("executor_defaults") or {}).get(pick) or {}
        params = _synth_params(sch, defaults)
        return json.dumps({
            "name": "ai_example", "title": "示例策略", "description": "示例描述",
            "logic": "示例入场出场逻辑", "executor": pick, "params": params,
            "risk_tips": ["示例风控提示"], "pine_code": "",
        }, ensure_ascii=False)
    return example


def _compact_output(data: dict) -> str:
    """校验重试回灌时压缩大字段：AI 设计/迭代输出含整段 Pine 代码，
    全量回灌一次重试 token 成本接近翻倍（P4-D5 只解决了 max_tokens 预配）。
    Pine 无需重发——校验重试只关心 params/logic/结构，修正后参数才是执行依据。"""
    out = dict(data)
    pc = out.get("pine_code")
    if isinstance(pc, str) and len(pc) > 1500:
        out["pine_code"] = (pc[:1500]
                            + "\n// …（重试回灌已截断 Pine；请沿用修正后的参数，无需重发整段代码）")
    return json.dumps(out, ensure_ascii=False)


class AINotConfigured(Exception):
    """AI 尚未配置（缺少 API Key 等）。"""


class AICallError(Exception):
    """AI 调用失败（网络 / 状态码 / 解析错误）。"""


class _EmptyContentError(Exception):
    """AI 只输出了 reasoning 没有 content（推理模型 max_tokens 不足）。"""


def _looks_like_empty_content_error(e: Exception) -> bool:
    """错误是否属于"模型只输出推理 / 无正文"这一族。

    用于 `chat_json` 判断要不要回退普通模式重试（见该方法注释）：这类失败是
    JSON 模式在部分兼容端点上的已知形态，换普通模式往往能拿到完整正文；
    而鉴权/4xx/网络类错误不应触发回退（重试一次只是白等）。
    """
    s = str(e)
    return "正文为空" in s or "无正文输出" in s


class _SlidingWindowLimiter:
    """滑动窗口限速器：窗口内最多 n 次、两次间隔至少 min_interval 秒。

    优化：使用 asyncio.Event 替代忙等待轮询，释放事件循环 CPU。
    """

    def __init__(self, rpm: int = 30, min_interval: float = 2.0) -> None:
        self.max_per_window = max(1, int(rpm))
        self.min_interval = min_interval
        self._times: list[float] = []
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.time()
            window = 60.0
            self._times = [t for t in self._times if now - t < window]
            if self.min_interval > 0 and self._times:
                wait = self._times[-1] + self.min_interval - now
                if wait > 0:
                    await asyncio.sleep(wait)
                    now = time.time()
                    self._times = [t for t in self._times if now - t < window]
            while len(self._times) >= self.max_per_window:
                # 等待 Event 被 set（窗口中最旧条目过期后由 set() 唤醒），
                # 带超时兜底避免信号丢失
                self._wake.clear()
                self._lock.release()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=1.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
                finally:
                    await self._lock.acquire()
                now = time.time()
                self._times = [t for t in self._times if now - t < window]
            self._times.append(time.time())
            # 通知因窗口满而等待的其它协程：最旧条目可能已过期
            self._wake.set()


class AIClient:
    """OpenAI chat/completions 兼容客户端。

    配置优先级：数据库 KV（Web 界面保存）> .env 默认值。
    """

    def __init__(self, db: Database, defaults: Optional[dict] = None) -> None:
        self._db = db
        self._default = defaults or {}
        self._cache: dict[str, str] = {}
        self._cache_at = 0.0
        # 进程内记忆：哪些「档案|模型」在 response_format=json_object 下会只出推理、
        # 正文为空（实测 laneai.dev 的 deepseek-v4-flash）。命中后 chat_json 直接走
        # 普通模式，省掉一轮注定失败的长等待（每轮 45~90s，会把端点护栏撞穿）。
        self._json_mode_broken: set[str] = set()
        # 进程内记忆：哪些「档案|模型」需要压低推理开销（reasoning_effort）。
        # 实测 deepseek-v4-flash 基线 reasoning 能吃 13k token、单次 89s，正文为空；
        # 带 reasoning_effort=low 后 18s 出正文、=none 后 8.9s 出正文。空正文一次就
        # 升级一档：None → low → none（见 _post_one 的 _EmptyContentError 分支）。
        self._reasoning_effort: dict[str, str] = {}
        # 注：不再用 asyncio.Lock 保护配置缓存——后台 worker 线程（独立事件循环）
        # 与主循环共用本实例，asyncio.Lock 跨循环 acquire 会抛异常（见 _load_config）
        # P4-D4：限速器同 _http_clients 按事件循环缓存。_SlidingWindowLimiter 内部用
        # asyncio.Lock/Event，绑定创建时的循环；主循环与后台 AI worker（独立事件循环）
        # 共用本 AIClient 时，跨循环 acquire 会抛 "bound to a different event loop"，
        # AI 调用间歇性崩溃。按 loop 各建一份限速器即可消除（限速统计按 loop 隔离，
        # 对整体限速影响可忽略）。
        self._limiters: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _SlidingWindowLimiter] = weakref.WeakKeyDictionary()
        self._limiter_rpm = int(self._default.get("ai_rate_limit_rpm", 30))
        self._limiter_min_interval = float(self._default.get("ai_rate_limit_min_interval", 2.0))
        # 长生命周期 HTTP 连接（按事件循环缓存）：连接复用避免每次请求 TCP+TLS 握手。
        # 后台线程（AI 任务）与主循环共用同一 AIClient，httpx client 绑定创建时的
        # 事件循环，故按 loop 分开缓存；close() 在进程退出时统一关闭。
        # P1-4 修复：键用 loop 对象本身且为弱引用键字典（曾用 id(loop) 永不淘汰，
        # 旧 loop 被 GC 后新 loop 可复用同一 id → 取到绑定已关闭循环的 client，
        # 且每个后台任务泄漏一个 client）。loop 死亡即被 WeakKeyDictionary 自动
        # 淘汰；worker 退出时另有 close_loop(loop) 显式关闭并移除（见下）。
        # 已实测：本环境 httpx.AsyncClient 不持有 loop 强引用，弱引用键可正常回收。
        self._http_clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = weakref.WeakKeyDictionary()
        # 多模型档案的调用统计（内存）：{profile_id: {calls, errors, last_ms, ...}}
        self._stats: dict[str, dict] = {}

    def _limiter_for_loop(self) -> _SlidingWindowLimiter:
        """获取当前事件循环的限速器（按 loop 惰性创建，P4-D4）。"""
        loop = asyncio.get_running_loop()
        lim = self._limiters.get(loop)
        if lim is None:
            lim = _SlidingWindowLimiter(rpm=self._limiter_rpm,
                                        min_interval=self._limiter_min_interval)
            self._limiters[loop] = lim
        return lim

    async def close(self) -> None:
        """关闭全部 HTTP 连接（进程退出时调用）。"""
        # 遍历 keys 快照 + pop：弱引用键在迭代期间被 GC 淘汰时，
        # 直接遍历 values() 会抛 RuntimeError（字典迭代中尺寸变化）
        for loop in list(self._http_clients.keys()):
            c = self._http_clients.pop(loop, None)
            if c is not None:
                try:
                    await c.aclose()
                except Exception:  # noqa: BLE001
                    pass

    async def close_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """关闭并移除绑定指定事件循环的 HTTP 客户端（后台 worker 退出前调用）。

        幂等：条目不存在时静默返回。供 B/D 模块的 worker finally 使用——
        每个后台任务新建独立事件循环，任务结束必须显式释放该 loop 的 client，
        否则连接池随条目残留（即使 WeakKeyDictionary 会在 loop 死亡后回收，
        显式关闭可立即释放 TCP 连接而非等 GC）。
        """
        c = self._http_clients.pop(loop, None)
        if c is not None:
            try:
                await c.aclose()
            except Exception:  # noqa: BLE001
                pass

    def invalidate_cache(self) -> None:
        """配置变更后清空缓存。"""
        self._cache.clear()
        self._cache_at = 0.0

    def _client_for_loop(self) -> httpx.AsyncClient:
        """获取当前事件循环的 HTTP 客户端（惰性创建，连接复用）。"""
        loop = asyncio.get_running_loop()
        c = self._http_clients.get(loop)
        # 弱引用键字典按 loop 身份匹配；c.is_closed 兜底重建（close() 后复用路径）
        if c is None or c.is_closed:
            c = httpx.AsyncClient(timeout=httpx.Timeout(90.0))
            self._http_clients[loop] = c
        return c

    async def _load_config(self) -> dict:
        """读取 AI 配置：优先数据库 KV，其次 .env 默认。

        无锁实现：曾用 asyncio.Lock，后台 AI worker 线程（独立事件循环）与主循环
        共用本实例 → 锁绑定第一个循环，其它循环 acquire 抛
        "bound to a different event loop"，AI 调用间歇性/永久失败。
        KV 读取幂等，并发重复读无害；GIL 下 dict 赋值原子。
        """
        now = time.time()
        if self._cache and now - self._cache_at < 30:
            return dict(self._cache)
        # 并行读取全部配置项（曾 5 次顺序 kv_get）；temperature/max_tokens 已废弃不再读取
        (provider, base_url, api_key, model, model_map,
         profiles, active_model, fallbacks) = await asyncio.gather(
            self._db.kv_get("ai_provider"), self._db.kv_get("ai_base_url"),
            self._db.kv_get_secret("ai_api_key"), self._db.kv_get("ai_model"),
            self._db.kv_json_get("ai_model_map"),
            # 多模型档案（ai/profile.py）：档案表 / 当前档案 / 回退顺序
            self._db.kv_json_get(PROFILE_KV_PROFILES, []),
            self._db.kv_get(PROFILE_KV_ACTIVE),
            self._db.kv_json_get(PROFILE_KV_FALLBACK, []),
        )
        provider = provider or self._default.get("ai_provider", "openai")
        base_url = base_url or self._default.get("ai_base_url", "")
        api_key = api_key or self._default.get("ai_api_key", "")
        model = model or self._default.get("ai_model", "gpt-4o-mini")
        # 2026-10：不再读取/保存 temperature、max_tokens（KV ai_temperature/ai_max_tokens
        # 已废弃，参数一律交给供应商默认值；见文件顶部 AI_FEATURES 注释）
        # P5：按功能路由模型（feature -> 模型名）。KV `ai_model_map` 优先，settings 兜底。
        model_map = (model_map if isinstance(model_map, dict) and model_map
                     else (self._default.get("ai_model_map") or {}))
        # P4-D3：默认 model_map 分流——用户未配置时，若主模型是强模型（gpt-4o/o1/
        # deepseek-reasoner 等），轻任务（复盘/校验/市场解读/参数优化）自动落到便宜
        # 快模型，避免"高成本模型跑低成本任务"的浪费；重任务（策略设计/迭代/因子
        # 挖掘）保持用主模型。用户显式配置 ai_model_map 时完全以其为准。
        if not model_map:
            mm = {feat: model for feat in AI_FEATURES}
            _strong = (model.startswith(("gpt-4o", "o1", "o3", "deepseek-reasoner", "deepseek-r1"))
                       and "mini" not in model and "flash" not in model)
            if _strong:
                cheap = "gpt-4o-mini"
                # 审计 B4：键从 "validate_pine" 改为实际 feature 名 "pine_review"
                # （strategy_repo.py::import_pine 用 feature="pine_review" 调用），
                # 否则默认分流永不命中该轻任务。
                for _light in ("trade_review", "pine_review", "market_analysis", "param_optimize"):
                    mm[_light] = cheap
                log.info("[ai] 主模型 %s 为强模型，轻任务默认分流到 %s（可在 AI 配置页覆盖）", model, cheap)
            model_map = mm
        self._cache = {
            "provider": provider, "base_url": base_url, "api_key": api_key,
            "model": model,
            "model_map": dict(model_map or {}),
            # 多模型档案：注册表原始值（解析在 _call_configs 里做，便于单测）
            "profiles": profiles if isinstance(profiles, list) else [],
            "active": active_model,
            "fallbacks": fallbacks if isinstance(fallbacks, list) else [],
        }
        self._cache_at = now
        return dict(self._cache)

    async def _call_configs(self, cfg: dict, feature: Optional[str],
                            profile_id: Optional[str] = None) -> list[dict]:
        """解析本次调用的**档案链**（主档案 + 回退），并把各档案的 API Key 取好。

        档案未单独存 Key 时回落到全局 `ai_api_key`（见 ai/profile.profile_key）。
        `profile_id` 非空时**强制**只用该档案（多模型投票/集成挖掘用），跳过按功能路由。
        """
        registry = build_registry(cfg, cfg.get("profiles"), cfg.get("active"),
                                  cfg.get("fallbacks"))
        if profile_id:
            pid = str(profile_id or "").strip().lower()
            p = registry["by_id"].get(pid)
            if p is None:
                raise AINotConfigured(f"模型档案 {pid} 不存在（多模型挖掘请先在「AI 服务」页创建档案）")
            chain = [{
                "profile_id": p["id"], "profile_name": p.get("name") or p["id"],
                "provider": p.get("provider") or "openai",
                "base_url": p.get("base_url") or "",
                "model": p.get("model") or cfg.get("model") or "",
            }]
        else:
            chain = call_chain(registry, feature, cfg.get("model_map"), cfg, failover=True)
        for c in chain:
            c["api_key"] = await profile_key(self._db, c["profile_id"], cfg.get("api_key") or "")
        return chain

    def _note_stat(self, call: dict, ok: bool, ms: float = 0.0, err: str = "") -> None:
        """按档案记录调用统计（内存，供前端「模型档案」面板显示健康度）。"""
        st = self._stats.setdefault(call.get("profile_id") or "?", {
            "calls": 0, "errors": 0, "last_ms": None, "last_ok_at": None,
            "last_error": "", "last_model": ""})
        st["calls"] += 1
        st["last_ms"] = round(ms, 1)
        st["last_model"] = call.get("model") or ""
        if ok:
            st["last_ok_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            st["last_error"] = ""
        else:
            st["errors"] += 1
            st["last_error"] = str(err)[:200]

    def stats(self) -> dict:
        """档案调用统计快照。"""
        return {k: dict(v) for k, v in self._stats.items()}

    async def test_profile(self, pid: str) -> str:
        """用指定档案测试连接（Key 缺失时回落全局 Key）。"""
        cfg = await self._load_config()
        registry = build_registry(cfg, cfg.get("profiles"), cfg.get("active"),
                                  cfg.get("fallbacks"))
        p = registry["by_id"].get(str(pid or "").strip().lower())
        if p is None:
            raise AINotConfigured(f"模型档案 {pid} 不存在")
        call = {
            "profile_id": p["id"], "profile_name": p.get("name") or p["id"],
            "provider": p.get("provider") or "openai",
            "base_url": p.get("base_url") or "",
            "model": p.get("model") or cfg.get("model") or "",
            "api_key": await profile_key(self._db, p["id"], cfg.get("api_key") or ""),
        }
        if not call["api_key"]:
            raise AINotConfigured(f"档案「{call['profile_name']}」未配置 API Key")
        if not call["model"]:
            raise AINotConfigured(f"档案「{call['profile_name']}」未填写模型名")
        content, _ = await self._post_one(
            call, [{"role": "user", "content": "ping"}])
        return content[:100]

    async def models_for_profile(self, pid: str) -> list[str]:
        """用指定档案的端点+Key 拉取模型列表。"""
        cfg = await self._load_config()
        registry = build_registry(cfg, cfg.get("profiles"), cfg.get("active"),
                                  cfg.get("fallbacks"))
        p = registry["by_id"].get(str(pid or "").strip().lower())
        if p is None:
            raise AINotConfigured(f"模型档案 {pid} 不存在")
        key = await profile_key(self._db, p["id"], cfg.get("api_key") or "")
        return await self.list_models(p.get("base_url") or "", key)

    async def compare(self, messages: list[dict], profile_ids: list[str],
                      feature: Optional[str] = None) -> list[dict]:
        """**同题多模型对比**：并发让多个档案回答同一提示词，返回各自延迟与输出。

        用于挑选"哪个模型适合干这件事"（因子挖掘/策略设计等），也是多模型投票的前置能力。
        单个档案失败不影响其它档案（返回其在 error 字段里的原因）。
        """
        cfg = await self._load_config()
        registry = build_registry(cfg, cfg.get("profiles"), cfg.get("active"),
                                  cfg.get("fallbacks"))

        async def _one(pid: str) -> dict:
            p = registry["by_id"].get(str(pid or "").strip().lower())
            if p is None:
                return {"profile_id": pid, "ok": False, "error": "档案不存在"}
            call = {
                "profile_id": p["id"], "profile_name": p.get("name") or p["id"],
                "provider": p.get("provider") or "openai",
                "base_url": p.get("base_url") or "",
                "model": p.get("model") or cfg.get("model") or "",
                "api_key": await profile_key(self._db, p["id"], cfg.get("api_key") or ""),
            }
            t0 = time.perf_counter()
            try:
                content, _ = await self._post_one(call, messages, feature=feature)
                ms = (time.perf_counter() - t0) * 1000.0
                self._note_stat(call, ok=True, ms=ms)
                return {"profile_id": p["id"], "profile_name": call["profile_name"],
                        "model": call["model"], "ok": True, "ms": round(ms, 1),
                        "content": content}
            except (AINotConfigured, AICallError) as e:
                ms = (time.perf_counter() - t0) * 1000.0
                self._note_stat(call, ok=False, ms=ms, err=str(e))
                return {"profile_id": p["id"], "profile_name": call["profile_name"],
                        "model": call["model"], "ok": False, "ms": round(ms, 1),
                        "error": str(e)[:300]}

        picks = [str(x).strip().lower() for x in (profile_ids or []) if str(x).strip()]
        if not picks:
            picks = [registry["active"]] + list(registry.get("fallbacks", []))
        picks = list(dict.fromkeys(picks))[:6]          # 上限 6 个，避免烧额度
        return list(await asyncio.gather(*[_one(p) for p in picks]))

    async def _resolve_url(self, cfg: dict) -> str:
        base = (cfg["base_url"] or _PROVIDER_PATHS.get(cfg["provider"], "")).rstrip("/")
        if not base:
            raise AINotConfigured("未配置 AI Base URL")
        return base + "/chat/completions"

    async def _post(self, messages: list[dict], json_mode: bool = False,
                    feature: Optional[str] = None,
                    profile_id: Optional[str] = None,
                    empty_retry: bool = True) -> tuple[str, str]:
        """发送请求（**多模型档案链**：主档案 → 回退档案），返回 (content, reasoning_content)。

        档案解析见 ai/profile.py：
          - 当前档案（KV `ai_active_model`）决定 provider/base_url/key/model
          - 按功能路由（KV `ai_model_map`）可整体换档案、或换档案+模型、或只换模型名（旧行为）
          - 主档案**配置级失败**（无 Key / 4xx / 5xx / 网络）→ 自动切到回退档案并留痕
        - profile_id：**强制指定**某档案（多模型投票/集成用），跳过按功能路由
        """
        cfg = await self._load_config()
        chain = await self._call_configs(cfg, feature, profile_id=profile_id)
        last_err: Optional[Exception] = None
        for i, call in enumerate(chain):
            if not call.get("api_key"):
                last_err = AINotConfigured(
                    f"档案「{call.get('profile_name')}」未配置 API Key（请在「AI 与 API」页设置）")
                if i < len(chain) - 1:
                    log.warning("[ai] %s：%s → 尝试回退档案 %s",
                                feature or "chat", last_err, chain[i + 1].get("profile_name"))
                    continue
                raise last_err
            t0 = time.perf_counter()
            try:
                out = await self._post_one(call, messages, json_mode,
                                           feature, empty_retry=empty_retry)
                self._note_stat(call, ok=True, ms=(time.perf_counter() - t0) * 1000.0)
                if i:
                    log.info("[ai] %s 已回退到档案「%s」(%s) 完成",
                             feature or "chat", call.get("profile_name"), call.get("model"))
                return out
            except (AINotConfigured, AICallError) as e:
                self._note_stat(call, ok=False, ms=(time.perf_counter() - t0) * 1000.0, err=str(e))
                last_err = e
                if i < len(chain) - 1:
                    log.warning("[ai] 档案「%s」(%s) 调用失败：%s → 回退到「%s」",
                                call.get("profile_name"), call.get("model"), e,
                                chain[i + 1].get("profile_name"))
                    continue
                raise
        raise last_err or AICallError("AI 调用失败（无可用模型档案）")

    async def _post_one(self, cfg: dict, messages: list[dict], json_mode: bool = False,
                        feature: Optional[str] = None,
                        empty_retry: bool = True) -> tuple[str, str]:
        """用**已解析好的单个档案配置**发送请求（回退链的单次尝试）。

        - json_mode=True 时注入 response_format（json_object / json_schema）
        - **不注入 temperature / max_tokens**（2026-10 用户决策：预设参数限制已去除，
          输出长度与随机性交给供应商/模型的默认值；feature 仅用于选 JSON schema 与日志）
        - 空正文（推理占满输出预算）时：逐级降低 reasoning_effort 重试，用尽后给出
          可操作的报错（见下方 _EmptyContentError 分支）
        """
        if not cfg["api_key"]:
            raise AINotConfigured("未配置 AI API Key（请在「AI 与 API」页设置）")
        url = await self._resolve_url(cfg)

        headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}
        _rkey = f"{cfg.get('profile_id') or ''}|{cfg.get('model') or ''}"
        # ⚠️ 请求体只带 model + messages（+ 下面按需的 response_format / reasoning_effort）：
        # temperature、max_tokens **一律不发送**，由供应商/模型默认值决定。历史上这里用
        # "按功能预设 + JSON 自动扩容 + 模型上限 clamp"三件套，实测反而把推理型模型逼到
        # "预算烧在思考上、正文为空"，还掩盖了真实病因（见文件顶部注释）。
        base_body: dict[str, Any] = {
            "model": cfg["model"],
            "messages": messages,
        }
        # 该档案若被判定"想太多"（曾出现只出推理、正文为空），自动压低推理开销。
        # 实测 deepseek-v4-flash：基线 89s/推理 13k token/正文易空；reasoning_effort=low
        # 18s 出正文、=none 8.9s 出正文。这是"用户想用推理型模型"与"端点时长护栏"之间
        # 唯一可行的折中，且学一次就记住（_reasoning_effort）。
        _effort = self._reasoning_effort.get(_rkey)
        if _effort:
            base_body["reasoning_effort"] = _effort
        # ⚠️ 必须在 if json_mode 之外初始化：下方非 200 分支用 `status_code == 400 and
        # schema_active` 判断，而 json_mode=False（普通模式，含 chat_json 的普通模式回退）
        # 时该变量此前未定义 → 普通模式一旦收到 400 就抛 UnboundLocalError（原始异常逃逸，
        # 前端只能看到"未知错误"）。由 test_ai_json_fallback 的 400 用例锁定。
        schema_active = False
        if json_mode:
            # P1：若启用 ai_use_json_schema 且该功能有 JSON Schema 且模型支持，
            # 用 response_format=json_schema 做机器级字段约束；否则 json_object。
            # 不支持/报 400 时自动回退 json_object（见下方 schema_active 分支）。
            from .schemas import schema_for
            sch = schema_for(feature or "") if feature else None
            if (bool(self._default.get("ai_use_json_schema", False))
                    and sch is not None and _supports_json_schema(cfg["model"])):
                schema_active = True
                base_body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": feature or "output", "strict": False, "schema": sch},
                }
            else:
                base_body["response_format"] = {"type": "json_object"}
            if not _contains_json_instruction(messages):
                messages = [dict(m) for m in messages]
                messages[-1]["content"] = messages[-1]["content"] + "\n\n（必须输出严格 JSON，不要输出任何多余文字）"

        retries = int(self._default.get("ai_max_retries", 3))
        last_err: Optional[Exception] = None
        # 长生命周期连接复用（避免每次请求 TCP+TLS 握手）
        client = self._client_for_loop()
        _who = f"「{cfg.get('profile_name') or cfg.get('profile_id')}」({cfg.get('model')})"
        for attempt in range(retries + 1):
            await self._limiter_for_loop().acquire()
            if isinstance(last_err, _EmptyContentError):
                # 已学到"少想一点"→ 本次重试就带上（base_body 在循环外构建，需补写）
                _lvl0 = self._reasoning_effort.get(_rkey)
                _effort_changed = bool(_lvl0) and base_body.get("reasoning_effort") != _lvl0
                if _effort_changed:
                    base_body["reasoning_effort"] = _lvl0
                if not empty_retry:
                    # 上层（chat_json）会改用**普通模式**再试一次。对"JSON 模式空正文"的
                    # 兼容端点，这条路比"同模式再等 90s"更快命中：实测 36s(空) + 45s
                    # (普通模式拿到完整正文) ≈ 81s，否则会把端点时长护栏撞穿
                    # （用户侧表现就是"没有报错就自动停止"）。
                    raise AICallError(f"模型{_who} 只输出推理、正文为空"
                                      "（交由上层回退普通模式重试）")
                if not _effort_changed:
                    # 手段已用尽（low / none 都试过，或该端点不接受 reasoning_effort）：
                    # 不再是"扩预算"的问题 —— max_tokens 已完全交给供应商默认，
                    # 代码无从再放宽。给出可操作结论而不是继续空转。
                    _hint = ("已尝试降低推理开销(reasoning_effort)仍空正文，" if _lvl0 else "")
                    raise AICallError(
                        f"模型{_who} 只输出推理、正文为空 —— {_hint}"
                        "推理型模型把输出预算烧在思考上，不适合本功能的严格 JSON 输出。"
                        "请在「设置 → AI 服务」为本功能换一个非推理模型"
                        "（档案的「按功能路由」可只换模型名，不必换档案）")
            # 请求体快照（reasoning_effort 的本次改动已在上面写回 base_body）
            body = dict(base_body)
            try:
                resp = await client.post(url, headers=headers, json=body)
                if resp.status_code == 200:
                    data = resp.json()
                    message = (data.get("choices") or [{}])[0].get("message") or {}
                    content = (message.get("content") or "").strip()
                    reasoning = (message.get("reasoning_content") or "").strip()
                    if not content:
                        # 推理模型常见：只输出了思考没有正文
                        raise _EmptyContentError("AI 只输出了推理没有内容")
                    return content, reasoning
                detail = resp.text[:400] or resp.reason_phrase
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {detail}")
                    # 指数退避 + 抖动（封顶 30s：attempt 过大时 2**attempt 溢出）
                    wait = min(2 ** attempt, 30.0) + random.uniform(0, 0.5)
                    if resp.status_code == 429:
                        # 429 优先遵循服务端 Retry-After
                        ra = resp.headers.get("Retry-After")
                        if ra and ra.strip().isdigit():
                            wait = min(float(ra.strip()), 30.0)
                    log.warning("[ai] 临时错误(第%d/%d次) %s，%.1fs 后重试", attempt + 1, retries, last_err, wait)
                    await asyncio.sleep(wait)
                    continue
                # P1：json_schema 被服务端拒绝（400，多因模型不支持）→ 回退 json_object 重试
                if resp.status_code == 400 and schema_active:
                    schema_active = False
                    base_body["response_format"] = {"type": "json_object"}
                    log.warning("[ai] 模型不支持 json_schema(400)，回退 json_object 重试: %.200s", detail)
                    continue
                # 端点不认 reasoning_effort（400）→ 摘掉该字段并忘掉这档设置，避免每次都撞
                if resp.status_code == 400 and "reasoning_effort" in base_body:
                    base_body.pop("reasoning_effort", None)
                    self._reasoning_effort.pop(_rkey, None)
                    log.warning("[ai] 端点不支持 reasoning_effort(400)，已移除该字段重试: %.200s", detail)
                    continue
                raise AICallError(f"AI 接口返回 {resp.status_code}，具体原因: {detail}")
            except _EmptyContentError as e:
                last_err = e
                # 学一档"少想一点"：None → low → none。这是治本手段——扩 max_tokens 只能
                # 等它想完（89s/13k token），压低推理后 18s / 8.9s 就出正文。
                _lvl = self._reasoning_effort.get(_rkey)
                _nlvl = "low" if _lvl is None else ("none" if _lvl == "low" else None)
                if _nlvl:
                    self._reasoning_effort[_rkey] = _nlvl
                    log.warning("[ai] %s 只出推理/正文为空 → 自动降低推理开销 reasoning_effort=%s 重试",
                                _who, _nlvl)
                if json_mode:
                    # 记下"该档案 JSON 模式只出推理、正文为空"，后续调用直接走普通模式
                    _key = f"{cfg.get('profile_id') or ''}|{cfg.get('model') or ''}"
                    if _key not in self._json_mode_broken:
                        self._json_mode_broken.add(_key)
                        log.warning("[ai] 记下该档案 JSON 模式不可用（只出推理/正文为空）：%s"
                                    " —— 后续调用直接走普通模式", _key)
                if attempt < retries:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                raise AICallError(f"模型{_who} 调用 {retries + 1} 次后仍无正文输出"
                                  "（推理型模型常见：思考吃满输出预算）")
            except httpx.TransportError as e:
                last_err = e
                wait = min(2 ** attempt, 30.0) + random.uniform(0, 0.5)
                log.warning("[ai] 网络错误(第%d/%d次) %s，%.1fs 后重试", attempt + 1, retries, e, wait)
                await asyncio.sleep(wait)
        raise AICallError(f"模型{_who} 调用重试 {retries} 次后仍失败: {last_err}")

    async def chat(self, messages: list[dict], feature: Optional[str] = None) -> str:
        """普通对话，返回文本。"""
        content, _ = await self._post(messages, feature=feature)
        return content

    async def _json_mode_usable(self, feature: Optional[str],
                                profile_id: Optional[str]) -> bool:
        """本次调用的主档案能否用 JSON 模式（依据进程内记忆 `_json_mode_broken`）。

        只解析调用链的**首个**档案：它是要实际发请求的那个，也是记忆里登记的那个。
        解析失败（DB/KV 异常）一律按"可用"处理——记忆只是优化，不能影响主流程。
        """
        if not self._json_mode_broken:
            return True
        try:
            cfg = await self._load_config()
            chain = await self._call_configs(cfg, feature, profile_id=profile_id)
        except Exception:  # noqa: BLE001
            return True
        if not chain:
            return True
        key = f"{chain[0].get('profile_id') or ''}|{chain[0].get('model') or ''}"
        return key not in self._json_mode_broken

    async def chat_json(self, messages: list[dict], feature: Optional[str] = None,
                        profile_id: Optional[str] = None) -> dict:
        """要求 AI 输出 JSON，稳健解析 + 强制 JSON 模式 + 截断补全重试。

        feature: 功能名（决定用哪份 JSON schema 与日志标签；不再影响请求参数）
        profile_id: 强制指定档案（多模型投票/集成用）。

        ⚠️ 2026-10：**JSON 模式的两种失败形态都会回退到普通模式重试一次**。
        实测某兼容端点（laneai.dev 的 deepseek-v4-flash，推理型）在
        `response_format=json_object` 下要么只回 19 字符就截断、要么干脆空正文
        （reasoning 占满预算），而**同一提示词**普通模式能回完整 JSON 文本 ——
        问题在该端点的 json_object 实现，不在模型本身。此前只在"解析失败"时补全
        且仍用 JSON 模式，等于重复同一种失败（每轮白烧 45~90s，用户侧表现为
        "没有报错就自动停止"）。
        """
        # 已知该档案的 JSON 模式只出推理/正文为空 → 直接普通模式，省掉一轮注定失败的长等待
        if not await self._json_mode_usable(feature, profile_id):
            log.info("[ai] 该档案已知 JSON 模式不可用，直接用普通模式（feature=%s）", feature)
            content, _ = await self._post(messages, json_mode=False, feature=feature,
                                          profile_id=profile_id)
        else:
            try:
                # empty_retry=False：JSON 模式若空正文，立刻交给下面的普通模式回退，
                # 不要先做一次注定白等 90s 的同模式重试（见本方法 docstring）。
                content, _ = await self._post(messages, json_mode=True, feature=feature,
                                              profile_id=profile_id,
                                              empty_retry=False)
            except AICallError as e:
                if not _looks_like_empty_content_error(e):
                    raise
                log.warning("[ai] JSON 模式无正文（%s），回退普通模式重试一次", str(e)[:120])
                content, _ = await self._post(messages, json_mode=False, feature=feature,
                                              profile_id=profile_id)
        data = self._parse_json(content)
        if data is not None:
            return data
        # JSON 不完整（可能是 reasoning 占用预算导致 content 截断）：追加"补全"重试一次。
        # 只回灌截断尾部（最长 1000 字符）而非全文——截断内容本身就是占满预算的
        # reasoning 噪声，全文回灌成本翻倍且加重 429 场景。
        # ⚠️ 2026-10 修复（用户报"行情解读/设计策略没有报错就自动停止"）：补全改用
        # **普通模式**（json_mode=False）。实测某兼容端点（laneai.dev 的 deepseek-v4-flash，
        # 推理型）在 response_format=json_object 下只回 19 字符就截断，而**同一提示词**
        # 普通模式能回 1219 字符的完整 JSON 文本 —— 即问题出在该端点的 json_object 实现，
        # 不是模型不会输出 JSON。继续用 JSON 模式补全只会重复同一种截断（白烧 45s+）。
        log.warning("[ai] JSON 解析失败，改用普通模式补全重试: %.120s...", content)
        repair = [dict(m) for m in messages]
        repair.append({"role": "assistant", "content": content[-1000:]})
        repair.append({"role": "user", "content": (
            "你上面的输出被截断了，不是完整 JSON。请重新**完整**输出一个合法 JSON 对象"
            "（不要只补片段、不要任何解释文字）。"
        )})
        try:
            content2, _ = await self._post(repair, json_mode=False, feature=feature)
        except AICallError:
            raise AICallError(f"AI 返回无法解析为 JSON: {content[:200]}")
        data = self._parse_json(content2)
        if data is None:
            raise AICallError(f"AI 返回无法解析为 JSON（补全后仍失败）: {content2[:200]}")
        return data

    async def chat_with_reasoning(self, messages: list[dict], feature: Optional[str] = None) -> dict:
        """返回 {content, reasoning}，供需要展示/利用深度思考的功能使用。"""
        content, reasoning = await self._post(messages, feature=feature)
        return {"content": content, "reasoning": reasoning}

    async def chat_json_validated(self, messages: list[dict], feature: str,
                                  ctx: Optional[dict] = None,
                                  max_repairs: int = 2,
                                  profile_id: Optional[str] = None) -> dict:
        """校验式 JSON 调用：AI 输出必须通过量化规则校验，否则喂回错误要求修正。

        这是"防幻觉 + 每代正向提升"的核心机制：
        - 第 1 次调用 → 校验 → 失败则把具体错误喂回 AI 要求修正
        - 有界重试 max_repairs 次；仍失败抛 AICallError（宁可失败也不接受脏输出）
        ctx: 校验上下文（param_schema / summary / 市场快照等）
        profile_id: 强制指定档案（多模型投票/集成挖掘用）。
        """
        from .validator import ValidationError, feedback_message, validate_ai_output
        attempt = 0
        msgs = [dict(m) for m in messages]
        while attempt <= max_repairs:
            data = await self.chat_json(msgs, feature=feature, profile_id=profile_id)
            try:
                validate_ai_output(feature, data, ctx or {})
                return data  # 校验通过
            except ValidationError:
                if attempt >= max_repairs:
                    raise AICallError(f"[{feature}] AI 输出 {max_repairs + 1} 次未通过量化校验，已拒绝")
                fb = feedback_message(feature, data, ctx or {})
                log.warning("[ai] %s 校验失败(第%d次)，反馈修正: %.100s",
                            feature, attempt + 1, fb.replace("\n", " "))
                msgs = [dict(m) for m in messages]
                # 修正消息必须把 AI 输出序列化为字符串（assistant content 只接受 str，
                # 传 dict 会被 OpenAI 兼容接口 400 拒绝 → 修复重试机制整体失效）
                msgs.append({"role": "assistant",
                             "content": _compact_output(data)})
                # P4：注入合规示例（few-shot），提升复杂 schema 的一次修正通过率
                example = _fewshot_for(feature, ctx or {})
                retry_prompt = fb + "\n请严格按修正要求重新输出完整 JSON。"
                if example:
                    retry_prompt = (
                        "参考一个合规输出示例（仅作格式/字段参考，数值请勿照抄）：\n"
                        f"{example}\n\n" + retry_prompt)
                msgs.append({"role": "user", "content": retry_prompt})
                attempt += 1
        raise AICallError(f"[{feature}] 校验重试超限")

    @staticmethod
    def _parse_json(text: str) -> Optional[dict]:
        t = text.strip()
        # 提取 ```json ... ``` 代码块（大小写不敏感）
        if "```" in t:
            for block in t.split("```"):
                block = block.strip()
                if block.lower().startswith("json"):
                    block = block[4:].strip()
                try:
                    return json.loads(block)
                except json.JSONDecodeError:
                    continue
        # 直接解析
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            pass
        # 尝试从第一个 { 到最后一个 }
        start, end = t.find("{"), t.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(t[start:end + 1])
            except json.JSONDecodeError:
                return None
        return None

    async def list_models(self, base_url: str, api_key: str) -> list[str]:
        """拉取 OpenAI 兼容 /models 端点返回的可用模型列表（Cherry Studio 式配置）。

        base_url/api_key 为表单临时值：不保存、不落日志、不回显。
        失败抛 AICallError（带友好提示）；不支持 models 端点的服务可保留手动输入。
        """
        base = (base_url or "").strip().rstrip("/")
        if not base:
            raise AINotConfigured("请先填写 API 地址（Base URL）")
        if not api_key:
            raise AINotConfigured("请先填写 API Key")
        headers = {"Authorization": f"Bearer {api_key}"}
        client = self._client_for_loop()
        try:
            r = await client.get(base + "/models", headers=headers,
                                 timeout=httpx.Timeout(20.0))
            if r.status_code == 401:
                raise AICallError("API Key 无效（401）：请检查密钥后重试")
            if r.status_code == 404:
                raise AICallError("该服务不支持 /models 端点（404），请手动输入模型名")
            r.raise_for_status()
            data = r.json()
            models = sorted({m.get("id", "") for m in (data.get("data") or []) if m.get("id")})
            if not models:
                raise AICallError("该服务返回的模型列表为空")
            return models
        except AICallError:
            raise
        except httpx.HTTPStatusError as e:
            raise AICallError(f"模型列表拉取失败: HTTP {e.response.status_code}")
        except httpx.HTTPError as e:
            raise AICallError(f"模型列表拉取失败（网络不可达或地址错误）: {e}")

    async def test_connection(self, override: Optional[dict] = None) -> str:
        """测试连接：发送一句简单问候，返回模型回复文本。

        override: 可选临时配置（{provider, base_url, model, api_key}）——
        用于"表单值未保存先测试"场景，不落库、不改缓存。
        """
        if override and (override.get("api_key") or override.get("base_url") or override.get("model")):
            # 临时覆盖：直接用传入值测试（跳过 _load_config 的 KV 读取）
            temp = dict(self._default)
            temp.update({k: v for k, v in override.items() if v})
            cfg = {
                "provider": temp.get("provider", "openai"),
                "base_url": temp.get("base_url", "") or temp.get("ai_base_url", ""),
                "api_key": temp.get("api_key", "") or temp.get("ai_api_key", ""),
                "model": temp.get("model", "gpt-4o-mini"),
            }
            if not cfg["api_key"]:
                raise AINotConfigured("未提供 API Key（请填写后测试，或先保存配置）")
            url = await self._resolve_url(cfg)
            headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}
            # 不注入 temperature / max_tokens（同 _post_one：参数交给供应商默认值）
            body = {"model": cfg["model"], "messages": [
                {"role": "system", "content": "你是一个简短的连接测试助手。"},
                {"role": "user", "content": "请只回复两个字：正常"},
            ]}
            client = self._client_for_loop()
            try:
                resp = await client.post(url, headers=headers, json=body)
            except httpx.TransportError as e:
                raise AICallError(f"网络错误: {e}")
            if resp.status_code != 200:
                raise AICallError(f"AI 接口返回 {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            return content.strip() or "（空回复，但连接正常）"
        reply = await self.chat([
            {"role": "system", "content": "你是一个简短的连接测试助手。"},
            {"role": "user", "content": "请只回复两个字：正常"},
        ])
        return reply.strip()


def _contains_json_instruction(messages: list[dict]) -> bool:
    """检查提示词是否已要求 JSON 输出（避免重复注入指令）。

    使用更精确的匹配：```json 代码块标记、JSON 格式关键词、respond in JSON 等。
    """
    keywords = ["```json", "```JSON", "json format", "JSON format",
                "respond in json", "respond in JSON",
                "输出 json", "输出 JSON", "返回 json", "返回 JSON"]
    for m in messages:
        content = m.get("content") or ""
        for kw in keywords:
            if kw in content:
                return True
    return False
