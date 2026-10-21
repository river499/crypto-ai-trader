"""AI 配置持久化回归（历史 bug：界面默认显示 gpt 而不是已保存的自定义模型）。

两个层面的锁：
1. **后端契约**：`/api/ai/settings` 的读取逻辑必须返回**数据库 KV 里保存的值**
   （provider/base_url/model），而不是 config.settings 的默认值
   （openai / api.openai.com / gpt-4o-mini）。
2. **前端守卫**：index.html 不得再出现"模型不在服务商列表就替换成列表第一个"的
   破坏性写法；拉模型只允许填候选，不得改写已填/已保存的模型名（见末条测试）。

直接调用端点协程（不经 ASGI/TestClient）：aiosqlite 连接与事件循环绑定，
TestClient 在别的线程跑 loop 会超时。
"""
from pathlib import Path

import pytest

from core.database import Database

REPO = Path(__file__).resolve().parent.parent


class _FakeAIClient:
    def invalidate_cache(self):
        pass


class _FakeEngine:
    ai_client = _FakeAIClient()


@pytest.mark.asyncio
async def test_ai_settings_returns_saved_kv_not_defaults(tmp_path):
    """保存自定义提供商后，读取必须回显保存值（而不是 gpt-4o-mini 默认值）。"""
    from web.api.ai import get_ai_settings

    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'ai.db'}")
    await db.init()
    try:
        await db.kv_set("ai_provider", "custom")
        await db.kv_set("ai_base_url", "https://api.agnes-ai.cn/v1")
        await db.kv_set("ai_model", "agnes-2.5-flash")
        d = await get_ai_settings(db=db)
        assert d["provider"] == "custom"
        assert d["base_url"] == "https://api.agnes-ai.cn/v1"
        assert d["model"] == "agnes-2.5-flash", \
            f"必须回显保存的自定义模型，实际 {d['model']!r}（默认 gpt-4o-mini 是历史 bug）"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_ai_settings_roundtrip_save_then_read(tmp_path):
    """保存 → 读回：自定义模型不得被默认值吞掉。"""
    from web.api.ai import AISettingsIn, get_ai_settings, save_ai_settings

    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'ai.db'}")
    await db.init()
    try:
        res = await save_ai_settings(
            body=AISettingsIn(provider="custom", base_url="https://api.agnes-ai.cn/v1",
                              model="agnes-3.0-flash", api_key="sk-test-1234567890"),
            db=db, engine=_FakeEngine())
        assert res["ok"] is True
        d = await get_ai_settings(db=db)
        assert d["model"] == "agnes-3.0-flash"
        assert d["base_url"] == "https://api.agnes-ai.cn/v1"
        assert d["has_api_key"] is True
    finally:
        await db.close()


def test_frontend_no_longer_clobbers_saved_model():
    """「拉模型」不得改写已填/已保存的模型名（历史 bug：被替换成服务商列表第一个）。

    2026-xx 界面改版：供应商/端点/模型统一由「多模型档案」维护，扁平的
    「服务接入」卡片（provider/model/base_url/Key 四件套）已移除，只保留
    「全局 API Key」作档案回落。因此本条改为锁**当前存在**的同一条不变量：
      · 全站不得出现"模型不在列表就换成列表第一项"的破坏性回填；
      · 档案表单拉模型只填候选（aiProfileModels → 下拉），不直接改 aiProfileForm.model；
      · 不得再按提供商把模型名自动回填成默认值（AI_DEFAULT_MODELS 已随卡片删除）；
      · 全局 API Key 入口必须仍在（否则档案无独立密钥时无处回落）。
    """
    html = (REPO / "web" / "static" / "index.html").read_text(encoding="utf-8")
    assert "!d.models.includes(ai.model)) ai.model = d.models[0]" not in html, \
        "破坏性回填仍在：会把已保存的自定义模型替换成服务商列表第一个"
    assert "aiProfileForm.model = d.models" not in html, \
        "拉模型不得直接改写档案表单里已填/已保存的模型名"
    assert "AI_DEFAULT_MODELS" not in html, \
        "不得再按提供商把模型名自动回填成默认值（会吃掉自定义模型名）"
    assert 'id="aiApiKey"' in html, \
        "全局 API Key 输入框缺失——档案未单独存密钥时没有回落入口"
