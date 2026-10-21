"""回归：JSON 模式被端点截断时，"补全"必须改用**普通模式**重试。

实测背景（2026-10，用户报"行情解读/设计策略没有报错就自动停止"）：
某兼容端点（laneai.dev 的 deepseek-v4-flash，推理型）在
`response_format={"type":"json_object"}` 下只回 19 字符就截断：
    '{\n  "regime": "震",'
而**同一提示词**普通模式（不带 response_format）能回 1219 字符的完整 JSON 文本。
即问题在该端点的 json_object 实现，不是模型不会输出 JSON；继续用 JSON 模式补全
只会重复同一种截断。本测试锁：
  1. 首次调用仍带 response_format=json_object；
  2. 解析失败后的补全调用**不带** response_format（普通模式），并成功解析出结果。
"""
import asyncio

from ai.client import AIClient


class _Resp:
    def __init__(self, content: str = "", reasoning: str = "", status_code: int = 200,
                 text: str = ""):
        self.status_code = status_code
        self._payload = {"content": content, "reasoning_content": reasoning}
        self.text = text
        self.reason_phrase = "Bad Request"

    def json(self):
        return {"choices": [{"message": self._payload}]}


class _ScriptedHttp:
    """按次序返回脚本化响应，并记录每次请求体。"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.posts: list[dict] = []

    async def post(self, url, headers=None, json=None):  # noqa: A002 - httpx 同名参数
        self.posts.append(dict(json or {}))
        return self._responses.pop(0)


class _NoLimit:
    async def acquire(self):
        return None


def _client_with(monkeypatch, http, retries: int = 0):
    c = AIClient(object(), {"ai_max_retries": retries, "ai_rate_limit_rpm": 600,
                            "ai_rate_limit_min_interval": 0.0})
    monkeypatch.setattr(c, "_client_for_loop", lambda: http)
    monkeypatch.setattr(c, "_limiter_for_loop", lambda: _NoLimit())

    async def _cfg():
        return {}

    async def _chain(cfg, feature, profile_id=None):
        # 注：不再带 temperature/max_tokens —— 预设参数限制已去除（见 test_prompt_evals）
        return [{"profile_id": "p1", "profile_name": "测试档案", "provider": "custom",
                 "base_url": "https://example.invalid/v1", "api_key": "sk-x",
                 "model": "deepseek-v4-flash"}]

    monkeypatch.setattr(c, "_load_config", _cfg)
    monkeypatch.setattr(c, "_call_configs", _chain)
    return c


def test_truncated_json_mode_repairs_in_plain_mode(monkeypatch):
    http = _ScriptedHttp([
        # 第 1 次：JSON 模式 → 端点只回 19 字符（截断，实测形态）
        _Resp('{\n  "regime": "震",', "思考" * 100),
        # 第 2 次：普通模式 → 完整 JSON（带 ```json 围栏，解析器能抽出来）
        _Resp('```json\n{"regime": "震荡", "bias": "neutral", "confidence": 0.5, "summary": "ok"}\n```'),
    ])
    c = _client_with(monkeypatch, http)

    out = asyncio.run(c.chat_json([{"role": "user", "content": "hi"}], feature="market_analysis"))

    assert out["regime"] == "震荡" and out["confidence"] == 0.5
    assert len(http.posts) == 2, "应恰好两次调用：JSON 模式 + 普通模式补全"
    assert http.posts[0].get("response_format") == {"type": "json_object"}, "首次调用必须仍是 JSON 模式"
    assert "response_format" not in http.posts[1], "补全必须走普通模式（不带 response_format）"
    # 补全提示必须要求"完整"输出，避免模型只回片段
    assert any("完整" in (m.get("content") or "") for m in http.posts[1]["messages"])


def test_empty_content_in_json_mode_falls_back_to_plain(monkeypatch):
    """JSON 模式**直接空正文**（reasoning 占满预算）也要回退普通模式。

    实测该端点在 JSON 模式下有两种形态：空正文（36s 回空）或 19 字符截断。
    """
    http = _ScriptedHttp([
        _Resp("", "思考" * 200),                                  # JSON 模式：空正文
        _Resp('{"regime": "震荡", "bias": "neutral"}'),            # 普通模式：完整 JSON
    ])
    c = _client_with(monkeypatch, http)

    out = asyncio.run(c.chat_json([{"role": "user", "content": "hi"}], feature="market_analysis"))

    assert out["regime"] == "震荡"
    assert len(http.posts) == 2, "空正文后应回退普通模式一次，不许多次空转"
    assert http.posts[0].get("response_format") == {"type": "json_object"}
    assert "response_format" not in http.posts[1]


def test_empty_retry_false_skips_expansion(monkeypatch):
    """empty_retry=False：空正文时**立刻**抛错（只发 1 次），不做同模式扩容空转。

    这是让"普通模式回退"能在端点时长护栏内跑完的前提：JSON 模式空正文若先做
    90s 的扩容重试，150s 护栏会把整个请求杀掉，回退根本轮不到。
    """
    from ai.client import AICallError

    http = _ScriptedHttp([_Resp("", "思考" * 100)])      # 只备 1 个响应：若重试会 IndexError
    c = _client_with(monkeypatch, http, retries=3)
    cfg = {"profile_id": "p1", "profile_name": "测试档案", "provider": "custom",
           "base_url": "https://example.invalid/v1", "api_key": "sk-x",
           "model": "deepseek-v4-flash"}

    try:
        asyncio.run(c._post_one(cfg, [{"role": "user", "content": "hi"}],
                                json_mode=True, feature="market_analysis", empty_retry=False))
    except AICallError as e:
        assert "正文为空" in str(e), f"应报空正文（供上层识别并回退），实际：{e}"
    else:
        raise AssertionError("empty_retry=False 时必须直接抛错")
    assert len(http.posts) == 1, f"不得多做扩容重试，实际发出 {len(http.posts)} 次"


def test_json_mode_memory_skips_broken_profile_next_call(monkeypatch):
    """首次 JSON 模式空正文 → 记住该「档案|模型」；后续调用直接普通模式。

    这是让推理型模型能在端点时长护栏内跑完的关键：每次重付一遍 45~90s 的 JSON 模式
    长等待，会稳定撞穿护栏（实测 90s + 57s ≈ 150s）。
    """
    http = _ScriptedHttp([
        _Resp("", "思考" * 100),                                  # 第 1 次：JSON 模式空正文
        _Resp('{"regime": "震荡"}'),                              # 第 1 次的普通模式回退
        _Resp('{"regime": "震荡", "bias": "neutral"}'),            # 第 2 次调用：直接普通模式
    ])
    c = _client_with(monkeypatch, http, retries=0)

    first = asyncio.run(c.chat_json([{"role": "user", "content": "hi"}], feature="market_analysis"))
    assert first["regime"] == "震荡"
    assert len(http.posts) == 2
    assert http.posts[0].get("response_format") == {"type": "json_object"}
    assert "response_format" not in http.posts[1], "回退必须走普通模式"

    second = asyncio.run(c.chat_json([{"role": "user", "content": "hi"}], feature="market_analysis"))
    assert second["bias"] == "neutral"
    assert len(http.posts) == 3, "第二次调用不得再发 JSON 模式请求（记忆应生效）"
    assert "response_format" not in http.posts[2]


def test_empty_content_lowers_reasoning_effort(monkeypatch):
    """空正文 → 自动降推理开销（reasoning_effort=low）并**学一次记住**。

    实测（2026-10，laneai.dev 的 deepseek-v4-flash，真实行情解读提示词）：
      基线无开关 → 89.3s、推理 13134 token、正文常为空
      reasoning_effort=low  → 18.2s、推理 2186、正文 1022 字
      reasoning_effort=none →  8.9s、推理 0、正文 1770 字
    故空正文时应先"让它少想"，而不是干等它想完（扩预算）。
    """
    http = _ScriptedHttp([
        _Resp("", "思考" * 200),                                  # JSON 模式：空正文 → 学一档
        _Resp('{"regime": "震荡", "bias": "neutral"}'),            # 普通模式回退：应带 reasoning_effort
    ])
    c = _client_with(monkeypatch, http, retries=0)

    out = asyncio.run(c.chat_json([{"role": "user", "content": "hi"}], feature="market_analysis"))

    assert out["bias"] == "neutral"
    assert len(http.posts) == 2
    assert "reasoning_effort" not in http.posts[0], "首次调用不应预先带 reasoning_effort"
    assert http.posts[1].get("reasoning_effort") == "low", \
        f"空正文后应自动降一档推理，实际请求体：{ {k: v for k, v in http.posts[1].items() if k != 'messages'} }"
    # 学到的档位要留在实例上（后续调用直接带上）
    assert "p1|deepseek-v4-flash" in c._reasoning_effort


def test_unsupported_reasoning_effort_is_dropped_on_400(monkeypatch):
    """端点若不认 reasoning_effort（400）→ 摘掉该字段重试，并忘掉这档设置。"""
    http = _ScriptedHttp([
        _Resp("", "思考" * 200),                                   # 空正文 → 学 low
        _Resp('{"regime": "震荡"}'),                               # 回退成功（带 low）
        _Resp(status_code=400, text='{"error":"unknown field reasoning_effort"}'),   # 下次带 low → 400
        _Resp('{"regime": "震荡", "bias": "long"}'),                # 摘掉字段后成功
    ])
    c = _client_with(monkeypatch, http, retries=2)

    first = asyncio.run(c.chat_json([{"role": "user", "content": "hi"}], feature="market_analysis"))
    assert first["regime"] == "震荡"

    second = asyncio.run(c.chat_json([{"role": "user", "content": "hi"}], feature="market_analysis"))
    assert second["bias"] == "long"
    assert http.posts[2].get("reasoning_effort") == "low", "第二次调用应带上学到的档位"
    assert "reasoning_effort" not in http.posts[3], "400 后必须摘掉该字段重试"
    assert "p1|deepseek-v4-flash" not in c._reasoning_effort, "端点不支持时应忘掉这档设置"


def test_empty_content_retries_with_lowered_reasoning_without_presets(monkeypatch):
    """空正文后必须带上学到的 reasoning_effort 重试一次，且请求体不含任何预设参数。

    回归两件事：
    · 曾因"扩预算"的容量检查排在重试之前（strategy_design 预设 12000 被 clamp 到上限
      8192），刚学到的 reasoning_effort=low 根本发不出去 —— 实测表现是设计策略仍 502；
    · 2026-10 去除预设参数限制后，请求体不得再出现 temperature / max_tokens。
    """
    http = _ScriptedHttp([
        _Resp("", "思考" * 300),          # 空正文 → 学 low
        _Resp('{"ok": true}'),            # 带上 low 重试 → 成功
    ])
    c = _client_with(monkeypatch, http, retries=3)
    cfg = {"profile_id": "p1", "profile_name": "测试档案", "provider": "custom",
           "base_url": "https://example.invalid/v1", "api_key": "sk-x",
           "model": "deepseek-chat"}

    out = asyncio.run(c._post_one(cfg, [{"role": "user", "content": "hi"}],
                                  json_mode=True, feature="strategy_design"))

    assert out[0] == '{"ok": true}'
    assert len(http.posts) == 2, f"应重试一次，实际发出 {len(http.posts)} 次"
    assert http.posts[0].get("reasoning_effort") is None
    assert http.posts[1].get("reasoning_effort") == "low", "必须把学到的档位发出去"
    assert all("max_tokens" not in p and "temperature" not in p for p in http.posts), \
        "预设参数限制已去除：请求体不得携带 max_tokens / temperature"


def test_plain_mode_repair_failure_reports_readable_error(monkeypatch):
    """补全仍不可解析 → 抛可读错误（而不是死循环或空返回）。"""
    http = _ScriptedHttp([_Resp('{"a": '), _Resp("抱歉，我无法完成")])
    c = _client_with(monkeypatch, http)

    try:
        asyncio.run(c.chat_json([{"role": "user", "content": "hi"}], feature="market_analysis"))
    except Exception as e:  # noqa: BLE001
        assert "JSON" in str(e), f"错误信息应说明 JSON 解析失败，实际：{e}"
    else:
        raise AssertionError("补全失败时必须抛错，不得返回空结果")
    assert len(http.posts) == 2
