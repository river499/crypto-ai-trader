"""回归：推理型模型把输出预算烧在思考上时，必须**逐级降推理并快速给出可操作结论**。

实测背景（2026-10，用户报"AI 行情分析/设计策略 没有报错就自动停止"）：
路由档案用的是一个推理型模型（deepseek-v4-flash @ laneai.dev）。真实行情解读提示词
（约 3.5k 字符）下它 reasoning 占 6~13k token、正文为空或被截断到 19 字，单次 45~90s。

处置（两次决策叠加）：
1. 先修"空正文 → 扩容 max_tokens"的空转/顺序 bug，并改为**逐级降低推理开销**
   （reasoning_effort: 无 → low → none，实测 89.3s/13134 token → 18.2s/2186 → 8.9s/0）；
2. 随后按用户决策**彻底去除预设参数限制**：请求体不再带 temperature / max_tokens。

本测试锁三件事：
1. 手段用尽（low、none 都试过仍空正文）后立刻抛 AICallError，信息里带档案名/模型名
   与可操作建议——不再无限空转；
2. 推理档位按 无 → low → none 依次降级；
3. 请求体**始终不含** max_tokens / temperature（预设参数限制已去除）。
"""
import asyncio

import pytest

from ai.client import AICallError, AIClient


class _Resp:
    status_code = 200

    def json(self):
        # 推理占满预算：有 reasoning、正文为空（这正是实测到的形态）
        return {"choices": [{"message": {"content": "", "reasoning_content": "思考" * 50}}]}


class _FakeHttp:
    def __init__(self):
        self.posts: list[dict] = []

    async def post(self, url, headers=None, json=None):  # noqa: A002 - httpx 同名参数
        self.posts.append(dict(json or {}))
        return _Resp()


class _NoLimit:
    async def acquire(self):
        return None


def test_reasoning_budget_exhaustion_fails_fast(monkeypatch):
    # 重试间的退避不必真等
    async def _fast_sleep(_s):
        return None
    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

    c = AIClient(object(), {"ai_max_retries": 3})
    fake = _FakeHttp()
    monkeypatch.setattr(c, "_client_for_loop", lambda: fake)
    monkeypatch.setattr(c, "_limiter_for_loop", lambda: _NoLimit())

    cfg = {"profile_id": "p1", "profile_name": "推理模型档案", "provider": "custom",
           "base_url": "https://example.invalid/v1", "api_key": "sk-x",
           "model": "deepseek-chat"}

    with pytest.raises(AICallError) as ei:
        asyncio.run(c._post_one(cfg, [{"role": "user", "content": "hi"}],
                                json_mode=True, feature="market_analysis"))

    msg = str(ei.value)
    assert "推理型模型" in msg, f"错误信息应指出根因，实际：{msg}"
    assert "deepseek-chat" in msg and "推理模型档案" in msg, f"应点名模型与档案，实际：{msg}"
    assert "换一个非推理模型" in msg, f"应给出可操作建议，实际：{msg}"
    assert "已尝试降低推理开销" in msg, f"应说明已试过降推理，实际：{msg}"

    # 档位依次降级后才报错（low → none 用尽）
    assert [p.get("reasoning_effort") for p in fake.posts] == [None, "low", "none"], \
        f"推理档位应依次降级，实际 {[p.get('reasoning_effort') for p in fake.posts]}"
    # 每一次请求都不得携带预设参数（温度/输出长度交给供应商默认值）
    assert all("max_tokens" not in p and "temperature" not in p for p in fake.posts), \
        ("预设参数限制已去除：请求体不得再出现 max_tokens / temperature，实际 "
         f"{[{k: v for k, v in p.items() if k != 'messages'} for p in fake.posts]}")
