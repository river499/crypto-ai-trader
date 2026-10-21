"""各 AI 功能的 JSON Schema（P1 结构化输出）。

把 `ai/prompts.py` 里"自然语言描述的输出 schema"固化为机器可读的 JSON Schema，
配合 `ai/client.py` 在支持 json_schema 的模型上以 `response_format=json_schema`
下发，从根源约束字段集合与类型，显著降低解析失败/字段缺失/类型错误。

注意：
- `additionalProperties: false` 约束 AI 不得输出 schema 之外的字段。
- `required` 只列**必填**核心字段；可选字段出现在 properties 但不在 required
  （保持与现有"可选增强字段"语义一致，兼容旧模型输出）。
- 本模块只做 schema 定义；是否启用由 `settings.ai_use_json_schema` + 模型
  能力 + 400 自动回退三重控制（见 client.py），默认关闭，不破坏既有流程。
"""

MARKET_ANALYSIS = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "regime": {"type": "string", "enum": ["趋势", "震荡", "拐点", "未知"]},
        "bias": {"type": "string", "enum": ["long", "short", "neutral"]},
        "confidence": {"type": "number"},
        "summary": {"type": "string"},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "signals": {"type": "array", "items": {"type": "string"}},
        "trade_plan": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "side": {"type": "string", "enum": ["long", "short"]},
                "entry": {"type": "number"},
                "stop_loss": {"type": "number"},
                "take_profit": {"type": "number"},
                "win_rate": {"type": "number"},
            },
            "required": ["side", "entry", "stop_loss", "take_profit", "win_rate"],
        },
        "bull_strength": {"type": "number"},
        "bear_strength": {"type": "number"},
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "outlook_24h": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "scenario": {"type": "string"},
                "probability": {"type": "number"},
                "trigger": {"type": "string"},
            },
            "required": ["scenario"],
        },
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "number"},
                },
                "required": ["name", "value"],
            },
        },
    },
    "required": ["regime", "bias", "confidence", "summary"],
}

PARAM_OPTIMIZE = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "params": {"type": "object"},
        "reason": {"type": "string"},
        "focus": {"type": "string"},
    },
    # 审计 B3：required 只列校验器（ai/validator.py::_validate_strategy_params_optimize）
    # 真正要求的字段。原 required 含 focus，但校验器不要求 ⇒ json_schema 模式下模型
    # 被强制输出 focus、关闭时 AI 可省略，下游行为随开关漂移。
    "required": ["params", "reason"],
}

_STRATEGY_BASE = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string"},
        "title": {"type": "string"},
        "description": {"type": "string"},
        "logic": {"type": "string"},
        "params": {"type": "object"},
        "risk_tips": {"type": "array", "items": {"type": "string"}},
        "pine_code": {"type": "string"},
    },
    # 审计 B3：required 只列校验器（_validate_strategy：name/title/description/logic/
    # params）真正要求的字段；risk_tips 校验器不查（下游 result.get("risk_tips", [])
    # 兜底），列入 required 会让 json_schema 模式与关闭时行为漂移。
    "required": ["name", "title", "description", "logic", "params"],
}

def _design_schema() -> dict:
    """设计通道的 schema：**必须**声明 `executor`。

    `_STRATEGY_BASE` 开着 `additionalProperties: False` 而 properties 里没有 `executor`，
    但设计通道的校验器**要求** executor 在目录内（`ai/validator.py::_validate_strategy`
    的 "executor 必须是 [...] 之一"），提示词的 `_executor_block` 也明确要求 AI 填它。
    开启 `settings.ai_use_json_schema` 后这份 schema 会作为 `response_format=json_schema`
    发给模型（`ai/client.py`）⇒「schema 说别输出 executor、prompt 说要输出」自相矛盾：
    照 schema 走必被校验器拒（白烧一轮 + 占额度），照 prompt 走则违反 schema。
    故给设计通道单独的 schema（**深拷贝**，避免与 `_STRATEGY_BASE` 共享同一份 properties
    ——`dict(_STRATEGY_BASE)` 是浅拷贝，改一处会连带改另一处）。
    迭代通道**不加**：迭代的 executor 取自父代（`_dyn.get("executor") or strategy.name`），
    不由 AI 决定，也不在校验范围内。
    """
    from copy import deepcopy
    sch = deepcopy(_STRATEGY_BASE)
    sch["properties"]["executor"] = {"type": "string"}
    sch["required"] = [*sch["required"], "executor"]
    return sch


STRATEGY_DESIGN = _design_schema()

STRATEGY_ITERATE = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string"},
        "title": {"type": "string"},
        "description": {"type": "string"},
        "logic": {"type": "string"},
        "params": {"type": "object"},
        "risk_tips": {"type": "array", "items": {"type": "string"}},
        "critique": {"type": "string"},
        "improvements": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    # 审计 B3：迭代通道 required 只列校验器（_validate_strategy 通用部分）要求的字段；
    # critique/improvements/summary 校验器不查（downstream result.get 兜底），
    # 且在迭代流程里 AI 常用 summary 缺失/空数组，列 required 会造成开关行为漂移。
    "required": ["name", "title", "description", "logic", "params"],
}

TRADE_REVIEW = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "score": {"type": "number"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "problems": {"type": "array", "items": {"type": "string"}},
        "action_items": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    # 审计 B3：校验器（_validate_review）只查 score/strengths/problems/action_items，
    # summary 不要求（下游 result.get("summary", ...) 兜底）——与其它 feature 同口径。
    "required": ["score", "strengths", "problems", "action_items"],
}

FACTOR_MINE = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "factors": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "title": {"type": "string"},
                    "category": {"type": "string"},
                    "expression": {"type": "string"},
                    "logic": {"type": "string"},
                },
                "required": ["name", "title", "category", "expression", "logic"],
            },
        }
    },
    "required": ["factors"],
}

# Pine 导入前的 AI 审查（配 `ai/prompts.validate_pine_messages`）：只报告不阻塞。
# R3：上一批给这条 feature 补了**校验器**（此前错用 market_analysis，必然失败），
# 但漏了 JSON schema ⇒ 它只能拿弱约束（json_object），而其余 6 个 feature 都有
# provider 侧结构化输出。这里补齐：`warnings` 必给（无问题给空数组）。
PINE_REVIEW = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "ok": {"type": "boolean"},
        "warnings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["warnings"],
}

FEATURE_SCHEMAS: dict[str, dict] = {
    "market_analysis": MARKET_ANALYSIS,
    "param_optimize": PARAM_OPTIMIZE,
    "strategy_design": STRATEGY_DESIGN,
    "strategy_iterate": STRATEGY_ITERATE,
    "trade_review": TRADE_REVIEW,
    "factor_mine": FACTOR_MINE,
    "pine_review": PINE_REVIEW,
}


def schema_for(feature: str) -> dict | None:
    """返回某功能的 JSON Schema；无则 None。"""
    return FEATURE_SCHEMAS.get(feature)
