"""多模型档案测试：注册表解析 / 按功能路由 / 失败回退 / 密钥隔离 / 对比 / 旧配置兼容。

纯逻辑（ai/profile.py）+ 客户端链解析（ai/client.py）+ API 端点（web/api/ai.py）。
用内存假 DB 与假引擎，直接调用端点函数（与 tests/test_factor_lab_api.py 同风格）。
"""
import asyncio

import pytest
from fastapi import HTTPException

from ai import profile as P
from ai.client import AICallError, AIClient, AINotConfigured
from web.api import ai as A


class _FakeDB:
    """内存 KV：支持明文/密文（密文只做前缀标记，够验"不明文回显"）。"""

    def __init__(self, initial: dict | None = None):
        self.store = dict(initial or {})
        self.secrets: dict[str, str] = {}

    async def kv_get(self, key, default=None):
        return self.store.get(key, default if default is not None else None)

    async def kv_set(self, key, value, is_secret=False):
        if is_secret:
            self.secrets[key] = value
            self.store.pop(key, None)
        else:
            self.store[key] = value
            self.secrets.pop(key, None)

    async def kv_json_get(self, key, default=None):
        import json
        raw = self.store.get(key)
        if raw is None:
            return default
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return default

    async def kv_json_set(self, key, obj):
        import json
        self.store[key] = json.dumps(obj, ensure_ascii=False)

    async def kv_get_secret(self, key, default=None):
        return self.secrets.get(key, default)


class _FakeClient:
    """假 AIClient：只实现端点用到的部分。"""

    def __init__(self, compare_result=None):
        self.invalidated = 0
        self.compare_result = compare_result or []
        self.compare_calls = []

    def invalidate_cache(self):
        self.invalidated += 1

    def stats(self):
        return {"p1": {"calls": 3, "errors": 1, "last_ms": 120.5,
                       "last_ok_at": "2026-10-01 00:00:00", "last_error": "", "last_model": "m"}}

    async def test_profile(self, pid):
        if pid == "nope":
            raise AINotConfigured("档案不存在")
        return "pong"

    async def models_for_profile(self, pid):
        return ["gpt-4o-mini", "gpt-4o"]

    async def compare(self, messages, profile_ids, feature=None):
        self.compare_calls.append({"messages": messages, "ids": profile_ids, "feature": feature})
        return self.compare_result or [
            {"profile_id": "p1", "profile_name": "生产", "model": "m1", "ok": True,
             "ms": 100.0, "content": "A"},
            {"profile_id": "p2", "profile_name": "兜底", "model": "m2", "ok": False,
             "ms": 50.0, "error": "HTTP 401"},
        ]


class _FakeEngine:
    def __init__(self, client=None):
        self.ai_client = client or _FakeClient()


def _db_with(profiles=None, active=None, fallbacks=None, routing=None, global_key="sk-global"):
    db = _FakeDB()
    if profiles is not None:
        asyncio.run(db.kv_json_set(P.KV_PROFILES, profiles))
    if active:
        asyncio.run(db.kv_set(P.KV_ACTIVE, active))
    if fallbacks is not None:
        asyncio.run(db.kv_json_set(P.KV_FALLBACK, fallbacks))
    if routing is not None:
        asyncio.run(db.kv_json_set("ai_model_map", routing))
    if global_key:
        asyncio.run(db.kv_set("ai_api_key", global_key, is_secret=True))
    return db


FLAT = {"provider": "openai", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"}

P1 = {"id": "prod", "name": "生产 DeepSeek", "provider": "deepseek",
      "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat", "enabled": True}
P2 = {"id": "local", "name": "本地兜底", "provider": "custom",
      "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:7b", "enabled": True}
P3 = {"id": "off", "name": "停用档案", "provider": "custom",
      "base_url": "http://x/v1", "model": "m", "enabled": False}


# ---------- 纯逻辑：注册表 ----------

def test_registry_always_has_default_profile():
    reg = P.build_registry(FLAT, [], None, [])
    assert reg["active"] == P.DEFAULT_ID
    assert [p["id"] for p in reg["profiles"]] == [P.DEFAULT_ID]
    assert reg["by_id"][P.DEFAULT_ID]["model"] == "gpt-4o-mini"


def test_registry_skips_bad_rows_and_unknown_active():
    reg = P.build_registry(FLAT, [P1, {"id": "BAD ID"}, {"name": "no-id"},
                                  {"id": "default", "name": "伪造"}], "ghost", ["prod", "ghost"])
    ids = [p["id"] for p in reg["profiles"]]
    assert ids == [P.DEFAULT_ID, "prod"]              # 非法 id / 重复 default 被剔除
    assert reg["active"] == P.DEFAULT_ID              # 指向不存在档案 → 回落 default
    assert reg["fallbacks"] == ["prod"]               # 不存在的回退项被剔除


def test_parse_target_three_forms():
    # 机械拆分（裸串的归属只有查注册表才知道 → resolve_target）
    assert P.parse_target("gpt-4o-mini") == (None, "gpt-4o-mini")
    assert P.parse_target("prod:deepseek-reasoner") == ("prod", "deepseek-reasoner")
    assert P.parse_target("") == (None, None)
    by_id = {"default": {}, "prod": {}, "local": {}}
    assert P.resolve_target("prod", by_id) == ("prod", None)               # 裸串命中档案 id
    assert P.resolve_target("local:qwen2.5:32b", by_id) == ("local", "qwen2.5:32b")
    assert P.resolve_target("gpt-4o", by_id) == (None, "gpt-4o")           # 旧行为：模型名
    assert P.resolve_target("ghost", by_id) == (None, "ghost")             # 未知裸串 → 模型名
    assert P.route_references("prod:deepseek-reasoner", "prod") is True
    assert P.route_references("prod", "prod") is True
    assert P.route_references("gpt-4o", "prod") is False


def test_normalize_profile_validation_and_id_generation():
    taken = {"prod"}
    a = P.normalize_profile({"name": "My Model", "model": "m"}, taken=taken)
    assert a["id"] == "my-model" and a["enabled"] is True
    b = P.normalize_profile({"name": "My Model", "model": "m"},
                            taken=taken | {"my-model"})
    assert b["id"] == "my-model2"                     # 冲突加后缀
    c = P.normalize_profile({"id": "UPPER", "name": "x"})
    assert c["id"] == "upper"
    d = P.normalize_profile({"id": "prod", "base_url": ""}, previous=P1)
    assert d["base_url"] == "" and d["model"] == "deepseek-chat"   # 空串=清空；未给字段保持


# ---------- 纯逻辑：路由与回退链 ----------

def test_resolve_call_routing_forms():
    reg = P.build_registry(FLAT, [P1, P2], "prod", [])
    # 无路由 → 当前档案
    c0 = P.resolve_call(reg, "factor_mine", {}, FLAT)
    assert (c0["profile_id"], c0["model"]) == ("prod", "deepseek-chat")
    # 纯模型名 → 同档案换模型（旧 ai_model_map 行为）
    c1 = P.resolve_call(reg, "factor_mine", {"factor_mine": "deepseek-reasoner"}, FLAT)
    assert (c1["profile_id"], c1["model"]) == ("prod", "deepseek-reasoner")
    # 档案 id → 整体切换
    c2 = P.resolve_call(reg, "trade_review", {"trade_review": "local"}, FLAT)
    assert (c2["profile_id"], c2["model"]) == ("local", "qwen2.5:7b")
    # 档案:模型 → 切档案 + 换模型
    c3 = P.resolve_call(reg, "trade_review", {"trade_review": "local:qwen2.5:32b"}, FLAT)
    assert (c3["profile_id"], c3["model"]) == ("local", "qwen2.5:32b")
    # 未知档案 → 回落当前档案（并保留模型名覆盖）
    c4 = P.resolve_call(reg, "trade_review", {"trade_review": "ghost:x"}, FLAT)
    assert (c4["profile_id"], c4["model"]) == ("prod", "x")


def test_call_chain_order_dedupe_and_disabled():
    reg = P.build_registry(FLAT, [P1, P2, P3], "prod", ["local", "off", "prod"])
    chain = P.call_chain(reg, None, {}, FLAT)
    assert [c["profile_id"] for c in chain] == ["prod", "local"]   # 去重 + 跳过停用
    assert P.call_chain(reg, None, {}, FLAT, failover=False)[0]["profile_id"] == "prod"
    # 路由把某功能指向 local 时，链首是 local，回退里不再重复 local
    reg2 = P.build_registry(FLAT, [P1, P2], "prod", ["local"])
    chain2 = P.call_chain(reg2, "trade_review", {"trade_review": "local"}, FLAT)
    assert [c["profile_id"] for c in chain2] == ["local"]


def test_sanitize_routing_drops_unknown():
    """纯字母裸串（打错的档案 id）拦下；含数字/连字符的模型名保留（旧行为）。"""
    clean = P.sanitize_routing({"factor_mine": "prod", "nope": "prod",
                                "trade_review": "ghost", "market_analysis": "",
                                "strategy_design": "gpt-4o",
                                "param_optimize": "local:qwen2.5:7b"},
                               {"factor_mine", "trade_review", "market_analysis",
                                "strategy_design", "param_optimize"},
                               {"default", "prod", "local"})
    assert clean == {"factor_mine": "prod", "strategy_design": "gpt-4o",
                     "param_optimize": "local:qwen2.5:7b"}


# ---------- 存储层：密钥隔离 / 删除清理 ----------

def test_profile_key_isolation_and_global_fallback():
    db = _db_with([P1, P2], active="prod")
    assert asyncio.run(P.profile_key(db, "prod", "sk-global")) == "sk-global"    # 未存 → 回落全局
    asyncio.run(P.set_key(db, "prod", "sk-prod"))
    assert asyncio.run(P.profile_key(db, "prod", "sk-global")) == "sk-prod"      # 档案自己的优先
    assert asyncio.run(P.profile_key(db, "local", "sk-global")) == "sk-global"   # 别的档案不受影响
    assert asyncio.run(P.profile_key(db, P.DEFAULT_ID, "sk-global")) == "sk-global"
    asyncio.run(P.set_key(db, "prod", ""))                                       # 清空 → 再回落
    assert asyncio.run(P.profile_key(db, "prod", "sk-global")) == "sk-global"


def test_upsert_delete_cleans_fallbacks_routing_and_active():
    db = _db_with([P1, P2], active="prod", fallbacks=["local"],
                  routing={"factor_mine": "local", "trade_review": "gpt-4o"})
    asyncio.run(P.set_key(db, "local", "sk-local"))
    assert asyncio.run(P.delete(db, "local")) is True
    assert db.secrets.get(P.key_name("local")) == ""                     # 密钥一并清空
    assert asyncio.run(db.kv_json_get(P.KV_FALLBACK)) == []              # 回退顺序清理
    routes = asyncio.run(db.kv_json_get("ai_model_map"))
    assert routes == {"trade_review": "gpt-4o"}                          # 悬空路由清理、纯模型名保留
    assert asyncio.run(db.kv_get(P.KV_ACTIVE)) == "prod"
    # 删除当前档案 → 切回 default
    asyncio.run(P.set_active(db, "prod"))
    asyncio.run(P.delete(db, "prod"))
    assert asyncio.run(db.kv_get(P.KV_ACTIVE)) == P.DEFAULT_ID
    with pytest.raises(ValueError):
        asyncio.run(P.delete(db, P.DEFAULT_ID))
    assert asyncio.run(P.delete(db, "ghost")) is False


def test_upsert_creates_and_updates_in_place():
    db = _db_with([])
    prof = asyncio.run(P.upsert(db, {"name": "生产", "provider": "deepseek",
                                     "base_url": "https://api.deepseek.com/v1",
                                     "model": "deepseek-chat"}))
    assert prof["id"] and prof["name"] == "生产"
    again = asyncio.run(P.upsert(db, {**prof, "model": "deepseek-reasoner"}))
    items = asyncio.run(P.stored_list(db))
    assert len(items) == 1 and items[0]["model"] == "deepseek-reasoner"
    assert again["id"] == prof["id"]


# ---------- 客户端：档案链 + 回退 ----------

def _client(db, **defaults):
    d = {"ai_max_retries": 0, "ai_rate_limit_rpm": 600, "ai_rate_limit_min_interval": 0.0}
    d.update(defaults)
    return AIClient(db, d)


def test_call_configs_legacy_single_profile_and_model_routing():
    """回归：没建档案时行为与改造前一致（单档案 + 纯模型名路由）。"""
    db = _db_with(None, routing={"factor_mine": "gpt-4o"})
    c = _client(db)
    cfg = asyncio.run(c._load_config())
    chain = asyncio.run(c._call_configs(cfg, "factor_mine"))
    assert len(chain) == 1
    assert chain[0]["profile_id"] == P.DEFAULT_ID
    assert chain[0]["model"] == "gpt-4o"                     # 旧行为：只换模型名
    assert chain[0]["api_key"] == "sk-global"                # 全局 Key
    plain = asyncio.run(c._call_configs(cfg, "trade_review"))
    assert plain[0]["model"] == "gpt-4o-mini"                # 无路由 → 主模型


def test_call_configs_chain_uses_profile_keys_and_fallbacks():
    db = _db_with([P1, P2], active="prod", fallbacks=["local"],
                  routing={"trade_review": "local"})
    asyncio.run(db.kv_set(P.key_name("prod"), "sk-prod", is_secret=True))
    c = _client(db)
    cfg = asyncio.run(c._load_config())
    chain = asyncio.run(c._call_configs(cfg, "factor_mine"))
    assert [x["profile_id"] for x in chain] == ["prod", "local"]
    assert chain[0]["api_key"] == "sk-prod"
    assert chain[1]["api_key"] == "sk-global"                # 未存密钥 → 回落全局
    assert chain[1]["base_url"] == P2["base_url"]
    routed = asyncio.run(c._call_configs(cfg, "trade_review"))
    assert routed[0]["profile_id"] == "local" and routed[0]["model"] == "qwen2.5:7b"


def test_post_fails_over_to_fallback_profile(monkeypatch):
    db = _db_with([P1, P2], active="prod", fallbacks=["local"])
    c = _client(db)
    calls = []

    async def fake_post_one(cfg, messages, json_mode=False,
                            feature=None, empty_retry=True):
        calls.append(cfg["profile_id"])
        if cfg["profile_id"] == "prod":
            raise AICallError("HTTP 500: boom")
        return "ok-from-local", ""

    monkeypatch.setattr(c, "_post_one", fake_post_one)
    out = asyncio.run(c._post([{"role": "user", "content": "hi"}], feature="factor_mine"))
    assert out[0] == "ok-from-local"
    assert calls == ["prod", "local"]                        # 主档案失败 → 回退
    st = c.stats()
    assert st["prod"]["errors"] == 1 and st["local"]["calls"] == 1
    assert "boom" in st["prod"]["last_error"]


def test_post_without_any_key_prefers_fallback_then_raises(monkeypatch):
    # 全局无 Key、档案也没有 → 无档案可用时如实抛 AINotConfigured（不静默）
    db = _db_with([P1], active="prod", global_key="")
    c = _client(db)
    with pytest.raises(AINotConfigured):
        asyncio.run(c._post([{"role": "user", "content": "hi"}]))
    # 有全局 Key 时，档案共用全局 Key（一个 Key 用多家兼容端点）
    db2 = _db_with([P1], active="prod", global_key="sk-global")
    c2 = _client(db2)
    seen = {}

    async def fake_post_one(cfg, messages, json_mode=False,
                            feature=None, empty_retry=True):
        seen.update(cfg)
        return "ok", ""

    monkeypatch.setattr(c2, "_post_one", fake_post_one)
    assert asyncio.run(c2._post([{"role": "user", "content": "hi"}]))[0] == "ok"
    assert seen["profile_id"] == "prod" and seen["api_key"] == "sk-global"
    assert seen["model"] == "deepseek-chat"


def test_compare_runs_profiles_and_keeps_failures(monkeypatch):
    db = _db_with([P1, P2], active="prod", fallbacks=["local"])
    c = _client(db)

    async def fake_post_one(cfg, messages, json_mode=False,
                            feature=None, empty_retry=True):
        if cfg["profile_id"] == "local":
            raise AICallError("HTTP 401: bad key")
        return f"answer from {cfg['profile_id']}", ""

    monkeypatch.setattr(c, "_post_one", fake_post_one)
    res = asyncio.run(c.compare([{"role": "user", "content": "q"}], ["prod", "local"]))
    by = {r["profile_id"]: r for r in res}
    assert by["prod"]["ok"] is True and by["prod"]["content"].startswith("answer")
    assert by["local"]["ok"] is False and "401" in by["local"]["error"]
    # 不传 ids → 当前档案 + 回退档案
    res2 = asyncio.run(c.compare([{"role": "user", "content": "q"}], []))
    assert [r["profile_id"] for r in res2] == ["prod", "local"]


# ---------- API 端点 ----------

def test_api_list_profiles_masks_keys():
    db = _db_with([P1, P2], active="prod", fallbacks=["local"])
    asyncio.run(db.kv_set(P.key_name("prod"), "sk-secret-value", is_secret=True))
    out = asyncio.run(A.list_ai_profiles(db=db, engine=_FakeEngine()))
    assert out["active"] == "prod" and out["fallbacks"] == ["local"]
    ids = [p["id"] for p in out["profiles"]]
    assert ids == [P.DEFAULT_ID, "prod", "local"]
    prod = next(p for p in out["profiles"] if p["id"] == "prod")
    assert prod["has_key"] is True and prod["fallback_index"] == 0
    local = next(p for p in out["profiles"] if p["id"] == "local")
    assert local["fallback_index"] == 1 and local["has_key"] is False
    assert "sk-secret-value" not in str(out)                 # 任何字段都不含明文密钥
    assert out["features"] and "factor_mine" in out["features"]
    assert "stats" in prod


def test_api_upsert_activate_and_delete_profile():
    db = _db_with([])
    engine = _FakeEngine()
    r = asyncio.run(A.upsert_ai_profile(
        A.AIProfileIn(name="生产 DeepSeek", provider="deepseek",
                      base_url="https://api.deepseek.com/v1", model="deepseek-chat",
                      api_key="sk-prod"), db=db, engine=engine))
    pid = r["profile"]["id"]
    assert r["ok"] and engine.ai_client.invalidated == 1
    assert db.secrets[P.key_name(pid)] == "sk-prod"
    # 保存不覆盖密钥（空 api_key = 不改）
    asyncio.run(A.upsert_ai_profile(A.AIProfileIn(id=pid, name="改名",
                                                  model="deepseek-reasoner"),
                                    db=db, engine=engine))
    assert db.secrets[P.key_name(pid)] == "sk-prod"
    # 激活
    act = asyncio.run(A.activate_ai_profile(pid, db=db, engine=engine))
    assert act["active"] == pid
    # 激活不存在的档案 → 404
    with pytest.raises(HTTPException) as e:
        asyncio.run(A.activate_ai_profile("ghost", db=db, engine=engine))
    assert e.value.status_code == 404
    # 删除
    d = asyncio.run(A.delete_ai_profile(pid, db=db, engine=engine))
    assert d["ok"] and asyncio.run(db.kv_get(P.KV_ACTIVE)) == P.DEFAULT_ID
    with pytest.raises(HTTPException) as e2:
        asyncio.run(A.delete_ai_profile(pid, db=db, engine=engine))
    assert e2.value.status_code == 404
    # 内置档案不可删 → 400
    with pytest.raises(HTTPException) as e3:
        asyncio.run(A.delete_ai_profile(P.DEFAULT_ID, db=db, engine=engine))
    assert e3.value.status_code == 400


def test_api_routing_and_fallbacks_endpoints():
    db = _db_with([P1, P2], active="prod")
    engine = _FakeEngine()
    r = asyncio.run(A.set_ai_routing(A.AIRoutingIn(map={
        "factor_mine": "prod:deepseek-reasoner", "trade_review": "local",
        "nope": "prod", "market_analysis": "ghost"}), db=db, engine=engine))
    assert r["routing"] == {"factor_mine": "prod:deepseek-reasoner", "trade_review": "local"}
    f = asyncio.run(A.set_ai_fallbacks(A.AIFallbackIn(ids=["local", "prod"]),
                                       db=db, engine=engine))
    assert f["fallbacks"] == ["local"]                       # 当前档案不进回退链
    empty = asyncio.run(A.set_ai_fallbacks(A.AIFallbackIn(ids=[]), db=db, engine=engine))
    assert empty["fallbacks"] == []


def test_api_profile_test_and_models():
    engine = _FakeEngine()
    ok = asyncio.run(A.test_ai_profile("prod", engine=engine))
    assert ok["ok"] and "pong" in ok["message"]
    with pytest.raises(HTTPException) as e:
        asyncio.run(A.test_ai_profile("nope", engine=engine))
    assert e.value.status_code == 400
    ms = asyncio.run(A.fetch_ai_profile_models("prod", engine=engine))
    assert ms["models"] == ["gpt-4o-mini", "gpt-4o"]


def test_api_compare_validation_and_payload():
    engine = _FakeEngine()
    with pytest.raises(HTTPException) as e:
        asyncio.run(A.compare_ai_profiles(A.AICompareIn(prompt="  "), engine=engine))
    assert e.value.status_code == 400
    with pytest.raises(HTTPException) as e2:
        asyncio.run(A.compare_ai_profiles(A.AICompareIn(prompt="hi", feature="ghost"),
                                          engine=engine))
    assert e2.value.status_code == 400
    r = asyncio.run(A.compare_ai_profiles(
        A.AICompareIn(prompt="选一个因子", feature="factor_mine",
                      profile_ids=["prod", "local"]), engine=engine))
    assert r["ok"] and r["n_ok"] == 1 and r["n_total"] == 2
    assert r["fastest"] == "生产"                             # 只统计成功的档案
    assert engine.ai_client.compare_calls[0]["feature"] == "factor_mine"
