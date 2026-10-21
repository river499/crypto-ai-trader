"""多模型档案（provider + endpoint + key + model 组合）：注册表、解析、按功能路由、失败回退。

背景：此前只有**一套**全局 AI 配置（KV `ai_provider/ai_base_url/ai_api_key/ai_model`），
`ai_model_map` 只能在同一端点上换模型名——无法同时保存"DeepSeek 生产 / 本地 Ollama 兜底 /
便宜快模型跑轻任务"这类组合，也无法在某个供应商挂掉时自动切换。

本模块提供（全部**纯 KV**，不新增数据表）：

- 档案表 `ai_models`：`[{id,name,provider,base_url,model,enabled,note}]`（**不含密钥**）
- 每个档案的密钥独立加密存储：`ai_key_<id>`（Fernet，见 Database.kv_set(is_secret=True)）
- 当前档案 `ai_active_model`；回退顺序 `ai_fallback_models`（JSON list of id）
- 按功能路由 `ai_model_map`：支持三种取值（向后兼容）
    * `"gpt-4o-mini"`            → 只换模型名（旧行为，同一档案）
    * `"<档案id>"`               → 该功能整体走这个档案
    * `"<档案id>:<模型名>"`       → 走该档案但换模型名
- 旧扁平配置 = 内置档案 `default`（id 保留字），未建任何档案时一切照旧。

密钥策略：档案未存密钥时**回落到全局 `ai_api_key`**（一个 Key 用的多家兼容端点也能直接建档案）；
接口只回 `has_key`/掩码，绝不回明文。
"""
import logging
import re
from typing import Any, Optional

log = logging.getLogger(__name__)

KV_PROFILES = "ai_models"
KV_ACTIVE = "ai_active_model"
KV_FALLBACK = "ai_fallback_models"
KEY_PREFIX = "ai_key_"
DEFAULT_ID = "default"          # 旧扁平配置对应的内置档案 id（不可删除）
MAX_PROFILES = 20
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def key_name(pid: str) -> str:
    """档案密钥的 KV 键名（Fernet 加密存储）。"""
    return f"{KEY_PREFIX}{pid}"


def slugify(name: str) -> str:
    """由名称生成合法档案 id（中文名 → 拼音不可得，退化为 model1/2/… 由调用方兜底）。"""
    s = re.sub(r"[^a-z0-9_-]+", "-", str(name or "").strip().lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)[:32]
    return s if _ID_RE.match(s or "") else ""


def unique_id(base: str, taken: set[str]) -> str:
    """生成不冲突的档案 id。"""
    cand = base if _ID_RE.match(base or "") else "model"
    if cand not in taken:
        return cand
    for i in range(2, MAX_PROFILES + 2):
        c = f"{cand}{i}"
        if c not in taken:
            return c
    return f"{cand}-{len(taken) + 1}"


def normalize_profile(raw: Any, taken: Optional[set] = None,
                      previous: Optional[dict] = None) -> dict:
    """把请求体规范化成一条档案记录（不含密钥）。

    - id：显式给出且合法则用；否则由名称生成；再不行由 taken 兜底
    - 空字符串 = 清空该字段（与 /api/ai/settings 同口径，否则配置一旦设置无法清空）
    """
    raw = raw if isinstance(raw, dict) else {}
    prev = previous or {}
    taken = set(taken or set())
    pid = str(raw.get("id") or prev.get("id") or "").strip().lower()
    # 审计 B1：保留字 id "default"（内置默认档案）写入侧必须拒绝 —— 此前只查
    # _ID_RE 正则（"default" 匹配），存进 KV 后 build_registry 因 `pid in seen`
    # 静默丢弃 ⇒ 档案永久"不存在"却占用 MAX_PROFILES 名额。显式拒绝并让 HTTP 层
    # 转成 400，而不是静默改 id 掩盖用户的错误。
    if pid == DEFAULT_ID:
        raise ValueError(f"档案 id {DEFAULT_ID!r} 是内置默认档案保留字，不可用于自定义档案")
    if pid and not _ID_RE.match(pid):
        pid = ""
    if not pid:
        pid = unique_id(slugify(raw.get("name") or prev.get("name") or ""), taken)
    out = {
        "id": pid,
        "name": str(raw.get("name") or prev.get("name") or pid).strip()[:40],
        "provider": str(raw.get("provider") or prev.get("provider") or "openai").strip()[:24],
        "base_url": str(raw.get("base_url", prev.get("base_url", "")) or "").strip()[:300],
        "model": str(raw.get("model", prev.get("model", "")) or "").strip()[:120],
        "enabled": bool(raw.get("enabled", prev.get("enabled", True))),
        "note": str(raw.get("note", prev.get("note", "")) or "").strip()[:120],
    }
    return out


def redact(profile: dict, has_key: bool) -> dict:
    """对外展示用档案（只给密钥存在性，不给密钥本身）。"""
    return {**profile, "has_key": bool(has_key),
            "is_default": profile.get("id") == DEFAULT_ID}


def parse_target(value: str) -> tuple[Optional[str], Optional[str]]:
    """**机械**解析 `"pid:model"` → (pid, model)、`"x"` → (None, x)。

    注意：裸串（无冒号）到底是档案 id 还是模型名**只有查注册表才知道**，
    故路由解析一律用 `resolve_target`；本函数仅用于 `pid:model` 形式的拆分。
    """
    v = str(value or "").strip()
    if not v:
        return None, None
    if ":" in v:
        pid, _, model = v.partition(":")
        return (pid.strip() or None), (model.strip() or None)
    return None, v


def resolve_target(value: str, by_id: dict) -> tuple[Optional[str], Optional[str]]:
    """**注册表感知**的路由解析（顺序即优先级）：

    1. 整体命中档案 id          → 该档案（沿用其模型）
    2. `"<档案id>:<模型名>"`     → 该档案 + 指定模型
    3. 其它（旧 `ai_model_map`）→ 只当模型名，档案不变
    """
    v = str(value or "").strip()
    if not v:
        return None, None
    if v in (by_id or {}):
        return v, None
    if ":" in v:
        pid, _, model = v.partition(":")
        return (pid.strip() or None), (model.strip() or None)
    return None, v


def route_references(value: str, pid: str) -> bool:
    """路由取值是否指向档案 `pid`（含 `pid:model` 形式）。"""
    v = str(value or "").strip()
    return v == pid or v.startswith(f"{pid}:")


# 模型名通常含数字/连字符/点（gpt-4o、deepseek-chat、qwen2.5:7b）；
# 纯字母串更像用户把档案 id 打错了（如 ghost），做路由校验时按笔误拦下。
_MODELNAME_RE = re.compile(r"[0-9.\-]")


def legacy_profile(flat: dict) -> dict:
    """旧扁平配置 → 内置 default 档案（保持零配置用户行为不变）。"""
    return {
        "id": DEFAULT_ID,
        "name": flat.get("name") or "默认配置",
        "provider": flat.get("provider") or "openai",
        "base_url": flat.get("base_url") or "",
        "model": flat.get("model") or "",
        "enabled": True,
        "note": "内置档案：沿用已保存的扁平配置（provider/base_url/model + 全局 Key）；"
                "界面不再单独编辑它——换模型/端点请新建档案并设为当前",
    }


def build_registry(flat: dict, stored: Any, active: Any, fallbacks: Any) -> dict:
    """把 KV 原始值拼成注册表视图：{profiles, active, fallbacks, by_id}。

    始终包含内置 `default`（其内容来自旧扁平配置）；`active` 缺省/指向不存在档案 →
    回落到 `default`（用户没建档案时行为与改造前完全一致）。
    """
    items = stored if isinstance(stored, list) else []
    profiles: list[dict] = [legacy_profile(flat)]
    seen = {DEFAULT_ID}
    for it in items:
        if not isinstance(it, dict):
            continue
        pid = str(it.get("id") or "").strip().lower()
        if not pid or pid in seen or not _ID_RE.match(pid):
            continue
        seen.add(pid)
        profiles.append({
            "id": pid,
            "name": str(it.get("name") or pid)[:40],
            "provider": str(it.get("provider") or "openai")[:24],
            "base_url": str(it.get("base_url") or "")[:300],
            "model": str(it.get("model") or "")[:120],
            "enabled": bool(it.get("enabled", True)),
            "note": str(it.get("note") or "")[:120],
        })
    by_id = {p["id"]: p for p in profiles}
    act = str(active or "").strip().lower()
    if act not in by_id:
        act = DEFAULT_ID
    fb = [str(x).strip().lower() for x in (fallbacks if isinstance(fallbacks, list) else [])]
    fb = [x for x in dict.fromkeys(fb) if x in by_id and x != act]
    return {"profiles": profiles, "active": act, "fallbacks": fb, "by_id": by_id}


def resolve_call(registry: dict, feature: Optional[str], routing: Any,
                 flat: dict) -> dict:
    """解析一次调用的完整配置：{profile_id, profile_name, provider, base_url, model, ...}。

    feature 有路由且路由指向 `default` 之外的档案时整体切换；指向 `default` 或未知档案时
    只当作模型名处理（与旧 `ai_model_map` 行为一致）。
    """
    active: dict = registry["by_id"][registry["active"]]
    # 审计 B1：`enabled=False` 此前只对 fallback 链生效（call_chain），active 档案
    # 与按功能路由目标不检查 ⇒ 用户"禁用"的档案仍被当作主调用档案。现：
    #   · active 档案 disabled → 回退到内置 default（注册表一定存在，见 build_registry）
    #   · 路由目标 disabled → 整条路由忽略（回落 active/default，模型名部分也不采纳）
    if not active.get("enabled", True):
        active = registry["by_id"][DEFAULT_ID]
    target = active
    model = active.get("model") or flat.get("model") or ""
    route = ""
    if feature and isinstance(routing, dict):
        route = str(routing.get(feature) or "").strip()
    if route:
        pid, routed_model = resolve_target(route, registry["by_id"])
        if pid is None:
            # 旧行为：只换模型名（同当前档案）
            if routed_model:
                model = routed_model
        elif pid in registry["by_id"]:
            if not registry["by_id"][pid].get("enabled", True):
                # 路由目标被禁用：整条路由忽略（不采用其模型名），回落当前档案
                log.warning("[ai] 功能 %s 的路由目标 %s 已被禁用，本次回落当前档案 %s",
                            feature, pid, target["id"])
            else:
                target = registry["by_id"][pid]
                model = routed_model or target.get("model") or model
        else:
            log.warning("[ai] 功能 %s 的路由目标 %s 不存在，回落到当前档案 %s",
                        feature, route, target["id"])
            if routed_model:
                model = routed_model
    return {
        "profile_id": target["id"],
        "profile_name": target.get("name") or target["id"],
        "provider": target.get("provider") or flat.get("provider") or "openai",
        "base_url": target.get("base_url") or (flat.get("base_url") if target["id"] == DEFAULT_ID else "") or "",
        "model": model,
    }


def call_chain(registry: dict, feature: Optional[str], routing: Any,
               flat: dict, failover: bool = True) -> list[dict]:
    """本次调用的档案链：主档案 → 回退档案（去重，跳过 enabled=False）。

    回退只对**档案级**故障有意义（连接失败/4xx/5xx/无密钥）；同档案内的模型名路由不产生
    额外档案。链路为空（全部停用）时返回主档案一条，让错误如实抛出。
    """
    primary = resolve_call(registry, feature, routing, flat)
    chain = [primary]
    if not failover:
        return chain
    for pid in registry.get("fallbacks", []):
        if pid in (c["profile_id"] for c in chain):
            continue
        p = registry["by_id"].get(pid)
        if not p or not p.get("enabled", True):
            continue
        chain.append({
            "profile_id": p["id"], "profile_name": p.get("name") or p["id"],
            "provider": p.get("provider") or "openai",
            "base_url": p.get("base_url") or "",
            "model": p.get("model") or "",
        })
    return chain


async def load_registry(db, flat: dict) -> dict:
    """从 KV 读注册表（DB 不可用/异常时退化为"只有 default"）。"""
    try:
        stored, active, fallbacks = await _gather3(
            db.kv_json_get(KV_PROFILES, []), db.kv_get(KV_ACTIVE),
            db.kv_json_get(KV_FALLBACK, []))
    except Exception:  # noqa: BLE001
        log.warning("[ai] 读取多模型档案失败，回落到单档案模式", exc_info=True)
        stored, active, fallbacks = [], None, []
    return build_registry(flat, stored, active, fallbacks)


async def _gather3(a, b, c):
    import asyncio
    return await asyncio.gather(a, b, c)


async def stored_list(db) -> list[dict]:
    """KV 里的档案原始列表（不含内置 default）。"""
    raw = await db.kv_json_get(KV_PROFILES, [])
    items = [it for it in (raw if isinstance(raw, list) else []) if isinstance(it, dict)]
    return items[:MAX_PROFILES]


async def upsert(db, payload: dict) -> dict:
    """新增/更新一条档案（不含密钥）；密钥由调用方用 `set_key` 单独写入。"""
    items = await stored_list(db)
    taken = {str(it.get("id")) for it in items}
    pid = str((payload or {}).get("id") or "").strip().lower()
    prev = next((it for it in items if str(it.get("id")) == pid), None)
    if prev is None and len(items) >= MAX_PROFILES - 1:
        raise ValueError(f"模型档案数量上限 {MAX_PROFILES - 1}（不含内置默认档案）")
    if prev is None:
        taken.discard(pid)
    prof = normalize_profile(payload, taken=taken, previous=prev)
    if prev is None:
        items.append(prof)
    else:
        items = [prof if str(it.get("id")) == prev["id"] else it for it in items]
        if prev["id"] != prof["id"]:                    # id 变更：连带迁移回退顺序
            fbs = [x for x in (await db.kv_json_get(KV_FALLBACK, []) or [])]
            await db.kv_json_set(KV_FALLBACK,
                                 [prof["id"] if x == prev["id"] else x for x in fbs])
    await db.kv_json_set(KV_PROFILES, items)
    return prof


async def set_key(db, pid: str, api_key: str) -> bool:
    """写入/清空档案密钥（空串=清空，回落到全局 Key）。返回是否已存密钥。"""
    await db.kv_set(key_name(pid), (api_key or "").strip(), is_secret=True)
    return bool((api_key or "").strip())


async def profile_key(db, pid: str, flat_key: str) -> str:
    """档案密钥：优先档案自己的，未存则回落全局 Key（一个 Key 用多家兼容端点）。"""
    if pid == DEFAULT_ID:
        return flat_key or ""
    try:
        k = await db.kv_get_secret(key_name(pid))
    except Exception:  # noqa: BLE001
        k = None
    return k or flat_key or ""


async def delete(db, pid: str) -> bool:
    """删除档案（内置 default 不可删）；同时清理密钥、回退顺序，并在需要时切回 default。"""
    if pid == DEFAULT_ID:
        raise ValueError("内置默认档案不可删除")
    items = await stored_list(db)
    kept = [it for it in items if str(it.get("id")) != pid]
    if len(kept) == len(items):
        return False
    await db.kv_json_set(KV_PROFILES, kept)
    await db.kv_set(key_name(pid), "", is_secret=True)
    fbs = [x for x in (await db.kv_json_get(KV_FALLBACK, []) or []) if x != pid]
    await db.kv_json_set(KV_FALLBACK, fbs)
    if str(await db.kv_get(KV_ACTIVE) or "") == pid:
        await db.kv_set(KV_ACTIVE, DEFAULT_ID)
    # 按功能路由里指向该档案的项一并清理（否则路由悬空、每次调用都告警回落）
    routes = await db.kv_json_get("ai_model_map", {})
    if isinstance(routes, dict) and routes:
        kept_routes = {k: v for k, v in routes.items()
                       if not route_references(str(v), pid)}
        if len(kept_routes) != len(routes):
            await db.kv_json_set("ai_model_map", kept_routes)
    return True


async def set_active(db, pid: str) -> None:
    await db.kv_set(KV_ACTIVE, pid or DEFAULT_ID)


async def set_fallbacks(db, ids: list[str], registry: Optional[dict] = None) -> list[str]:
    """设置回退顺序（按给定顺序，去重、剔除当前档案与停用档案）。"""
    act = (registry or {}).get("active")
    by_id = (registry or {}).get("by_id") or {}
    out: list[str] = []
    for x in ids or []:
        pid = str(x or "").strip().lower()
        if not pid or pid == act or pid in out:
            continue
        if by_id and pid not in by_id:
            continue
        if by_id and not by_id[pid].get("enabled", True):
            continue
        out.append(pid)
    await db.kv_json_set(KV_FALLBACK, out)
    return out


def sanitize_routing(routes: Any, known_features: set[str],
                     profile_ids: set[str]) -> dict:
    """校验按功能路由：只保留已知功能键，值必须是 档案 / 档案:模型 / 模型名。

    - 指向**不存在档案**的裸串且不像模型名（纯字母，如把 id 打错的 "ghost"）→ 丢弃并告警
    - 纯模型名（含数字/连字符，如 gpt-4o / deepseek-chat）→ 保留（兼容旧 `ai_model_map`）
    """
    by_id = {p: True for p in profile_ids}
    out: dict[str, str] = {}
    for k, v in (routes if isinstance(routes, dict) else {}).items():
        feat = str(k or "").strip()
        if feat not in known_features:
            continue
        val = str(v or "").strip()
        if not val:
            continue
        pid, _model = resolve_target(val, by_id)
        if pid is not None and pid not in profile_ids:
            log.warning("[ai] 忽略功能 %s 的路由 %s（档案不存在）", feat, val)
            continue
        if pid is None and not _MODELNAME_RE.search(val):
            log.warning("[ai] 忽略功能 %s 的路由 %s（既不是已知档案，也不像模型名）", feat, val)
            continue
        out[feat] = val[:160]
    return out
