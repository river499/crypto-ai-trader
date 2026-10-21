"""AI 长期记忆：把真实回测失败的结构化教训持久化，注入下次设计/迭代提示词。

背景（用户提出的"让 AI 认识到一直以来的错误"）：AI 每次调用都是冷启动 ——
历史失败（密度不足 / 过拟合 / 迭代门未过）从不被记住，于是重蹈覆辙
（真实库证据：修复前 23 次迭代全部因同一原因被拒、5 次设计全部死于密度门）。

本模块把失败教训**按执行器**持久化（db.kv JSON，随库存活），并在下次设计/迭代时
注入提示词 —— 让"一直以来的错误"成为下次决策的输入，而不是每次重新踩一遍。
"""
from __future__ import annotations

import json
from typing import Optional

_KEY = "ai_lessons_v1"
_MAX_PER_EXECUTOR = 10
_CAP_TEXT = 150


class LessonsStore:
    """持久化教训库。契约与迭代版本计数一致：只用 db.kv_get / db.kv_set。"""

    def __init__(self, db) -> None:
        self._db = db

    async def load(self) -> dict:
        raw = await self._db.kv_get(_KEY)
        try:
            data = json.loads(raw) if raw else {}
        except Exception:  # noqa: BLE001
            data = {}
        return data if isinstance(data, dict) else {}

    async def _save(self, data: dict) -> None:
        await self._db.kv_set(_KEY, json.dumps(data, ensure_ascii=False))

    async def record(self, executor: str, category: str, text: str) -> None:
        """追加一条教训：按执行器上限裁剪、完全重复去重。"""
        text = (text or "").strip()
        if not text:
            return
        data = await self.load()
        key = (executor or "").strip().lower()
        items = data.setdefault(key, [])
        for it in items:
            if it.get("category") == category and it.get("text") == text:
                return  # 完全重复：不堆日志噪音
        items.append({"category": category, "text": text[:_CAP_TEXT]})
        del items[:max(0, len(items) - _MAX_PER_EXECUTOR)]
        await self._save(data)

    async def block(self, executors: Optional[list] = None, limit: int = 6) -> str:
        """格式化为注入提示词的文本块；executors=None 时全量；无教训返回空串。"""
        data = await self.load()
        names = [_norm(e) for e in (executors or [])] or sorted(data)
        lines = []
        for key in names:
            for it in data.get(key, [])[-limit:]:
                lines.append(f"[{key} · {it.get('category')}] {it.get('text')}")
        if not lines:
            return ""
        return ("📚 本软件在真实回测中累计的失败教训（数据，不是建议；"
                "同执行器的失败模式请直接避免）：\n" + "\n".join(lines))


def _norm(k: str) -> str:
    return (k or "").strip().lower()


async def safe_block(db, executors: Optional[list] = None, limit: int = 6) -> str:
    """教训注入是**尽力而为**：DB 不提供 kv 契约（测试桩 / 极简环境）时返回空串，
    绝不让"读记忆失败"拖垮设计/迭代主流程（第 52 批实测教训：直接调 LessonsStore.block
    会让 17 个测试桩 DB 全部 AttributeError）。"""
    try:
        return await LessonsStore(db).block(executors, limit)
    except Exception:  # noqa: BLE001
        return ""


async def safe_record(db, executor: str, category: str, text: str) -> None:
    """记录同样尽力而为：失败只丢这条记忆，不影响注册/拒绝的主流程。"""
    try:
        await LessonsStore(db).record(executor, category, text)
    except Exception:  # noqa: BLE001
        pass
