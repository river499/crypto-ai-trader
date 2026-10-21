"""AI 输出量化校验体系：不带感情的规则检验引擎。

每个 AI 功能的输出都要经过本引擎的量化规则校验，防止幻觉/越界/自相矛盾：

1. **结构校验**：必填字段、类型、允许的 key 集合
2. **数值范围校验**：参数必须落在 param_schema 的 min/max/choices 内
3. **逻辑一致性校验**（每功能自定义规则）：
   - 行情解读：bias=long 必须 confidence>=0.6；signals 方向必须与 bias 一致；
     summary 必须引用实际提供的市场数据（防幻觉编造价格）
   - 策略设计/迭代：止盈>止损；RSI 超买>超卖；参数必须可执行；
     逻辑描述必须引用输入中的 S/R/量能 等真实特征
   - 复盘：score 必须与实际胜率/盈亏比匹配（胜率低不能给高分）
4. **幻觉检测**：输出中不得出现输入里不存在的价格/指标数字（关键词匹配）

校验失败返回**结构化错误列表**（每项含字段与原因），可驱动 AI 有界重试：
重试时把错误反馈给 AI 要求修正，最多 N 次；仍失败则该输出作废。
"""
import logging
import math
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)


class ValidationError(Exception):
    """AI 输出未通过量化校验。携带可反馈给 AI 的具体错误信息。"""

    def __init__(self, errors: list[dict]) -> None:
        self.errors = errors
        msg = "; ".join(f"{e.get('field','?')}: {e.get('reason','')}" for e in errors[:5])
        super().__init__(f"AI 输出未通过量化校验: {msg}")


# ============ 基础工具 ============

def _is_number(v: Any) -> bool:
    # math.isfinite：json.loads 接受 NaN/Infinity 字面量 → 非有限值必须拦截
    # （NaN 是 float，若放行则范围比较恒 False，NaN 参数绕过 min/max 校验污染策略参数）
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ============ 幻觉检测（市场解读专用） ============

# 提示词允许 evidence.name 引用的指标名（与 ai/prompts.market_analysis_messages
# 的 schema 白名单同源）。**白名单内**的指标名若在快照中缺失/为未知，引用它即
# 无从核对 → 按疑似编造处理（模型在提示词里看到的是"未知"，不该引用出数值）。
# 白名单之外的名称（如推导出的支撑/阻力位）不拦截：它们可能是从 K 线结构推导的。
_EVIDENCE_KNOWN_NAMES = frozenset({
    "close", "ma_fast", "ma_slow", "macd", "macd_signal", "macd_hist",
    "rsi", "bb_upper", "bb_mid", "bb_lower", "volume", "vol_ratio",
    "atr_pct", "ma_slope", "bb_position", "bb_width",
})

# summary 中可识别的指标提及 → 对应快照键组。命中即视为"引用了该指标"；
# 若整组在快照中都缺失/非有限，说明模型断言了输入里不存在的数据（反幻觉缺口）。
# 不确定性措辞（"RSI数据不足/未知/缺失…"）不拦截——那是诚实的降级表述。
_SUMMARY_INDICATOR_ALIASES = (
    ("rsi", ("rsi",)),
    ("macd", ("macd", "macd_signal", "macd_hist")),
    ("atr", ("atr_pct",)),
    ("布林", ("bb_upper", "bb_mid", "bb_lower")),
    ("boll", ("bb_upper", "bb_mid", "bb_lower")),
    ("%b", ("bb_position",)),
    ("带宽", ("bb_width",)),
    ("bandwidth", ("bb_width",)),
    ("量比", ("vol_ratio",)),
    ("成交量", ("volume",)),
    ("均线", ("ma_fast", "ma_slow")),
    ("ma10", ("ma_fast",)),
    ("ma30", ("ma_slow",)),
    ("斜率", ("ma_slope",)),
)
_SUMMARY_UNCERTAINTY_PHRASES = ("不足", "缺失", "未知", "不可用", "无数据",
                                "未提供", "未能", "无法", "不明", "不清")


def _snap_has_finite(ind: dict, key: str) -> bool:
    v = ind.get(key)
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _summary_cites_missing_indicator(summary: str, ind: dict) -> Optional[str]:
    """summary 引用了快照中缺失/未知的指标 → 返回被引用名，否则 None。"""
    if not summary or not isinstance(summary, str):
        return None
    low = summary.lower()
    for token, keys in _SUMMARY_INDICATOR_ALIASES:
        tlow = token.lower()
        if tlow not in low:
            continue
        # 诚实的不确定性措辞跳过（如"RSI数据不足"不是断言，不构成编造）
        idx = low.find(tlow)
        tail = low[idx + len(tlow): idx + len(tlow) + 8]
        if any(p in tail for p in _SUMMARY_UNCERTAINTY_PHRASES):
            continue
        if not any(_snap_has_finite(ind, k) for k in keys):
            return token
    return None


def _require(data: dict, field: str, types: tuple, reason: str) -> list[dict]:
    if field not in data:
        return [{"field": field, "reason": f"缺少必填字段 {field}"}]
    if not isinstance(data[field], types):
        return [{"field": field, "reason": f"{field} 类型错误：期望 {types} 之一，实际 {type(data[field]).__name__}"}]
    return []


def _within_range(v: Any, spec: dict) -> Optional[str]:
    """按 param_schema 检查数值/选择范围，返回错误原因或 None。"""
    t = spec.get("type")
    lo, hi = spec.get("min"), spec.get("max")
    if t == "float" or t == "int":
        # NaN/Inf 拦截点（P1-7）：_is_number 对非有限值返回 False → 直接走
        # "应为数值"错误分支，不再进入下方 min/max 比较（NaN 比较恒 False 的漏洞）
        if not _is_number(v):
            return f"应为 {t} 数值，实际 {v!r}"
        if lo is not None and v < lo:
            return f"小于最小值 {lo}"
        if hi is not None and v > hi:
            return f"大于最大值 {hi}"
    elif t == "str":
        choices = spec.get("choices")
        if choices and str(v) not in choices:
            return f"不在可选范围内 {choices}"
    elif t == "bool":
        if not isinstance(v, bool):
            return f"应为布尔值，实际 {v!r}"
    return None


def _validate_params(params: dict, param_schema: dict) -> list[dict]:
    """校验策略参数：仅允许 schema 内的 key，且值必须在范围内。"""
    errors = []
    for k, v in (params or {}).items():
        if k not in param_schema:
            errors.append({"field": f"params.{k}", "reason": f"参数 {k} 不在策略 schema 中"})
            continue
        reason = _within_range(v, param_schema[k])
        if reason:
            errors.append({"field": f"params.{k}", "reason": reason})
    return errors


# ============ 各功能校验器 ============

def _validate_market_analysis(data: dict, snap: dict, ctx: dict = {}) -> list[dict]:
    errors = []
    errors += _require(data, "regime", (str,), "必须给出市场状态")
    errors += _require(data, "bias", (str,), "必须给出方向")
    errors += _require(data, "confidence", (int, float), "必须给出置信度")
    errors += _require(data, "summary", (str,), "必须给出解读")
    if errors:
        return errors

    regime, bias = data["regime"], data["bias"]
    ind_snap = snap.get("indicators") or {}
    # 量化规则
    if regime not in ("趋势", "震荡", "拐点", "未知"):
        errors.append({"field": "regime", "reason": f"regime 非法: {regime}"})
    if bias not in ("long", "short", "neutral"):
        errors.append({"field": "bias", "reason": f"bias 非法: {bias}"})
    conf_raw = data["confidence"]
    conf: Optional[float] = None
    if not _is_number(conf_raw):
        # bool 是 int 子类且 float(True)=1.0，_is_number 一并拦截（NaN/Inf/布尔）
        errors.append({"field": "confidence", "reason": "confidence 必须为有限数值（NaN/Infinity/布尔无效）"})
    else:
        conf = float(conf_raw)
        if not 0 <= conf <= 1:
            errors.append({"field": "confidence", "reason": "confidence 必须在 0-1"})
        elif bias == "long" and conf < 0.6:
            errors.append({"field": "confidence", "reason": "bias=long 要求 confidence>=0.6（趋势确立门槛）"})
        elif bias == "short" and conf < 0.6:
            errors.append({"field": "confidence", "reason": "bias=short 要求 confidence>=0.6"})
    if conf is None:
        # 审计 B2：confidence 非法时后续"短时反手置信度上限"分支（conf>cap）会引用
        # 未定义变量抛 NameError、被外层 except 吞掉 ⇒ 该防线静默失效。此处直接
        # 短路返回：confidence 非法本身已产生错误，本轮输出必被拒，无需再叠判据。
        return errors

    # ---- 方向一致性：程序复算方向（强确认时）与 AI bias 矛盾 → 打回 ----
    program_dir = snap.get("program_direction")
    program_score = int(snap.get("program_score") or 0)
    if program_dir in ("long", "short") and bias in ("long", "short") and program_dir != bias:
        # 仅当程序方向强确认（|score|>=3）时强制对齐；弱确认只提示不拦截
        if abs(program_score) >= 3:
            errors.append({
                "field": "bias",
                "reason": f"程序从K线结构复算方向为 {program_dir}（评分 {program_score:+d}），"
                          f"你的 bias={bias} 与之矛盾。请修正 bias，或在 summary 中明确给出结构反转证据后重试。",
            })

    # ---- summary 引用快照中不存在的指标 → 疑似编造（2026-10 阶段四补缺口） ----
    # 此前只校验 evidence 数组，summary 是自由文本、可随口引用"RSI=72/MACD金叉"，
    # 而快照里该指标其实是"未知"（增量指标缺 bb_position/bb_width/ma_slope 等）。
    # 这里把"summary 必须可追溯到输入"从提示词承诺变成可校验规则。
    _sum_missing = _summary_cites_missing_indicator(data.get("summary") or "", ind_snap)
    if _sum_missing:
        errors.append({
            "field": "summary",
            "reason": f"summary 引用了快照中不存在/未知的指标「{_sum_missing}」"
                      f"（提示词中该指标显示为「未知」），疑似编造；请删除该引用或明确写数据不足",
        })

    # ---- 决策连续性：上一轮结论短时反手 → 强制降置信度上限 ----
    prev = ctx.get("continuity") or {}
    if bias in ("long", "short"):
        from .context_engine import FLIP_CONFIDENCE_CAP, FLIP_COOLDOWN_HOURS
        prev_bias = prev.get("bias") if isinstance(prev, dict) else None
        prev_ts = prev.get("ts") if isinstance(prev, dict) else None
        if prev_bias in ("long", "short") and prev_bias != bias and prev_ts:
            from datetime import datetime, timezone
            try:
                if isinstance(prev_ts, datetime):
                    prev_dt = prev_ts
                else:
                    prev_dt = datetime.fromisoformat(str(prev_ts))
                if prev_dt.tzinfo is None:
                    prev_dt = prev_dt.replace(tzinfo=timezone.utc)
                hours = (datetime.now(timezone.utc) - prev_dt).total_seconds() / 3600.0
                if hours < FLIP_COOLDOWN_HOURS and conf > FLIP_CONFIDENCE_CAP:
                    errors.append({
                        "field": "confidence",
                        "reason": f"上一轮分析（{hours:.1f}小时前）为 {prev_bias}，本轮反手为 {bias}，"
                                  f"属短时反手（<{FLIP_COOLDOWN_HOURS:.0f}h）。置信度不得超过 "
                                  f"{FLIP_CONFIDENCE_CAP:.0%}，或保持 neutral；除非你能用结构反转证据说明。",
                    })
            except Exception:  # noqa: BLE001
                pass

    # signals 方向一致性
    signals = data.get("signals") or []
    if not isinstance(signals, list):
        errors.append({"field": "signals", "reason": "signals 必须是数组"})
    else:
        for i, s in enumerate(signals):
            if not isinstance(s, str):
                errors.append({"field": f"signals[{i}]", "reason": "signals 元素必须是字符串"})
                continue
            if bias == "long" and ("做空" in s or "卖出" in s):
                errors.append({"field": f"signals[{i}]", "reason": f"bias=long 但信号建议做空: {s[:30]}"})
            if bias == "short" and ("做多" in s or "买入" in s):
                errors.append({"field": f"signals[{i}]", "reason": f"bias=short 但信号建议做多: {s[:30]}"})

    # 幻觉检测：signals 中出现的价格数字必须与快照价格同一量级（防编造离谱价位）
    ind = ind_snap
    ref_price = None
    for k in ("close", "ma_fast", "ma_slow"):
        v = ind.get(k)
        if isinstance(v, (int, float)) and v:
            ref_price = float(v)
            break
    if ref_price and isinstance(signals, list):
        import re as _re
        for i, s in enumerate(signals):
            if not isinstance(s, str):
                continue
            # 提取信号里所有数字价格（整数/带小数）
            for num in _re.findall(r"\d{3,}(?:\.\d+)?", s):
                try:
                    v = float(num)
                except ValueError:
                    continue
                # 价格量级检测：与参考价格相差超过 50 倍视为幻觉
                if ref_price > 1 and (v > ref_price * 50 or v < ref_price / 50):
                    errors.append({
                        "field": f"signals[{i}]",
                        "reason": f"价格 {v:.0f} 与当前市场价 {ref_price:.0f} 不在同一量级，疑似编造",
                    })
                    break

    # ---- 交易者方程校验：trade_plan 三价几何 + RR≥1.0 + 胜率×回报 ----
    trade_plan = data.get("trade_plan")
    if trade_plan is not None:
        from .context_engine import validate_trade_plan
        ref = ctx.get("trade_plan_ref_price") or ref_price
        for msg in validate_trade_plan(trade_plan, bias, ref):
            errors.append({"field": "trade_plan", "reason": msg})
        # 2026-10 阶段四补缺口：bias=neutral 时 validate_trade_plan 不做 side-vs-bias
        # 一致性判定（它只在 bias 为 long/short 时比较）⇒ "中性判断 + 方向性三价方案"
        # 这种自相矛盾的输出此前可一路通过（历史样本 #71 实证）。中性判断不应携带
        # 方向性方案：要么改 bias，要么省略 trade_plan。
        if (bias == "neutral" and isinstance(trade_plan, dict)
                and trade_plan.get("side") in ("long", "short")):
            errors.append({
                "field": "trade_plan",
                "reason": f"bias=neutral 却给出方向性方案（side={trade_plan.get('side')}）："
                          f"中性判断不应携带具体入场方案；请把 bias 改为 {trade_plan.get('side')}，"
                          f"或省略 trade_plan",
            })

    # ---- 证据结构化（可选，P2）：引用的指标值必须与快照一致 ----
    # 把"反幻觉"从自由文本启发式升级为可验证：AI 给出 evidence 数组时，
    # 对引用快照指标名的条目核对数值（2% 相对容差）。缺失证据项不拒绝
    # （兼容旧模型），引用未知名称不拦截（可能为推导位）。
    ind = ind_snap
    evidence = data.get("evidence")
    if evidence is not None:
        if not isinstance(evidence, list):
            errors.append({"field": "evidence", "reason": "evidence 必须是数组"})
        elif evidence:
            for i, ev in enumerate(evidence[:10]):
                if not isinstance(ev, dict):
                    errors.append({"field": f"evidence[{i}]", "reason": "证据项必须是对象"})
                    continue
                name = ev.get("name")
                val = ev.get("value")
                if not isinstance(name, str) or not name:
                    errors.append({"field": f"evidence[{i}].name", "reason": "证据项缺少 name 字符串"})
                    continue
                if not _is_number(val):
                    errors.append({"field": f"evidence[{i}].value",
                                   "reason": "evidence 的 value 必须为有限数值（NaN/Infinity/布尔无效）"})
                    continue
                # 2026-10 阶段四补缺口：白名单内的指标名若快照里缺失/为未知，则
                # "value 与快照一致"根本无从核对（模型看到的是"未知"）⇒ 引用即疑似编造。
                # 白名单外名称（推导位）保持放行，与既有兼容语义一致。
                if name in _EVIDENCE_KNOWN_NAMES and not _snap_has_finite(ind, name):
                    errors.append({
                        "field": f"evidence[{i}]",
                        "reason": f"证据引用了指标 {name}，但快照中该指标为未知/缺失"
                                  f"（无法核对其数值），疑似编造；请改用快照中真实给出的指标",
                    })
                    continue
                # 仅当引用的是快照中真实存在的指标名时核对数值一致
                if isinstance(ind.get(name), (int, float)) and not isinstance(ind.get(name), bool):
                    snap_v = float(ind[name])
                    fv = float(val)
                    tol = max(abs(snap_v) * 0.02, 1e-6)  # 2% 相对容差 + 绝对下限
                    if abs(fv - snap_v) > tol:
                        errors.append({"field": f"evidence[{i}]",
                                       "reason": f"证据 {name}={fv} 与快照值 {snap_v} 不一致（偏差 {abs(fv-snap_v):.4g}），疑似编造"})

    # ---- 可选增强字段（存在即校验、缺失不拒绝——兼容旧模型/旧输出） ----
    for f in ("bull_strength", "bear_strength"):
        v = data.get(f)
        if v is not None and (not isinstance(v, (int, float)) or not 0 <= v <= 100):
            errors.append({"field": f, "reason": f"{f} 必须在 0-100"})
    rl = data.get("risk_level")
    if rl is not None and rl not in ("low", "medium", "high"):
        errors.append({"field": "risk_level", "reason": "risk_level 必须为 low/medium/high"})
    ol = data.get("outlook_24h")
    if ol is not None:
        if not isinstance(ol, dict) or not isinstance(ol.get("scenario"), str):
            errors.append({"field": "outlook_24h", "reason": "outlook_24h 需包含 scenario 字符串"})
        if isinstance(ol, dict) and "probability" in ol:
            p_raw = ol["probability"]
            if not _is_number(p_raw):
                # bool 是 int 子类且 float(True)=1.0，一并拦截（NaN/Inf/布尔）
                errors.append({"field": "outlook_24h", "reason": "outlook_24h.probability 必须为有限数值（NaN/Infinity/布尔无效）"})
            else:
                p = float(p_raw)
                if not 0 <= p <= 1:
                    errors.append({"field": "outlook_24h", "reason": "outlook_24h.probability 必须在 0-1"})
    return errors


def _validate_strategy(data: dict, param_schema: dict, feature: str,
                       ctx: Optional[dict] = None) -> list[dict]:
    errors = []
    for f in ("name", "title", "description", "logic", "params"):
        errors += _require(data, f, (str,) if f != "params" else (dict,), f"缺少 {f}")
    if errors:
        return errors
    # 执行器目录（AI 设计通道）：executor 必须在目录内，且 params 按所选执行器校验。
    # 不固定单一 schema 是因为"趋势/均值回归"想法此前只能填关键位参数，
    # 结果全被压成 price_action 一种打法。
    ctx = ctx or {}
    allowed = ctx.get("allowed_executors")
    if allowed:
        schemas = ctx.get("executor_schemas") or {}
        executor = data.get("executor")
        if len(allowed) == 1:
            # 执行器已由用户指定的策略类型固定：AI 回声写错也不改用户的选择，
            # 更不该为此烧掉一轮重试、让整次设计失败
            param_schema = schemas.get(allowed[0]) or param_schema
        elif not isinstance(executor, str) or executor not in allowed:
            errors.append({"field": "executor",
                           "reason": f"executor 必须是 {list(allowed)} 之一，实际 {executor!r}"})
        else:
            param_schema = schemas.get(executor) or param_schema
    if errors:
        return errors
    # R3：ctx 缺 `param_schema` 时**不能**继续往下走 —— `_validate_params` 对着空 schema 会把
    # 每个参数都判成"不在策略 schema 中"，把调用方漏传 ctx 伪装成 AI 的参数名错误
    # （AI 会去改参数名，永远改不好；B5：错误必须指向真实原因）。
    if not param_schema:
        return [{"field": "_ctx",
                 "reason": "缺少 param_schema 上下文：无法校验参数（通常是调用方漏传，"
                           "不是 AI 输出格式问题）"}]
    # R3 修复：`params` 是 dict 但**空**也算不合格。实测 `{"params": {}}` 此前能一路通过校验
    # ⇒ AI 可以交一个"零参数策略"（全部走执行器出厂默认）。设计通道的意义正是让它对参数
    # 做出明确选择；空参数到密度门通常直接被拒，等于白烧一次完整设计（还占额度）。
    # ⚠️ 位置在**执行器校验之后**：执行器决定用哪套 param_schema，若执行器本身就非法，
    # 该先报执行器（否则"未知执行器 + 空参数"会报成 params，掩盖真正的病因；
    # 见 tests/test_ai_design_executor.py::test_unknown_executor_is_rejected_before_registration）。
    if not data.get("params"):
        return [{"field": "params",
                 "reason": "params 不能为空：请为所选执行器显式给出各参数取值"
                           "（可参考提示词里每个参数的默认值作为基线，再按行情调整）"}]
    # R3 修复：文本字段必须**有实质内容**。`_require` 只检查"键在、且是 str"，
    # 于是 `logic=""`（甚至 `"   "`）会静默通过 —— 而 `logic` 是**唯一向用户说明
    # "这个策略到底在做什么"**的字段：空着注册成功后，用户在策略详情里看到的就是
    # 一个没有逻辑说明的策略（与 `params: {}` 同形：键在、值为空）。
    # 设计提示词第 485 行本就要求"logic 描述的必须是你所选 executor 真正会做的事"、
    # 第 515 行要求"logic 必须引用输入中的真实特征，禁止凭空编造" —— 而校验器此前
    # 对此**零兜底**（§1undecies 那个"提示词承诺 vs 校验器"问题的镜像）。
    for _field, _label in (("logic", "策略逻辑"), ("title", "标题"),
                           ("description", "描述")):
        _v = data.get(_field)
        if not isinstance(_v, str) or not _v.strip():
            errors.append({"field": _field,
                           "reason": f"{_label}不能为空或纯空白（实际 {_v!r}）："
                                     f"请写清该策略真正会执行的内容"})
    if errors:
        return errors
    # 参数范围
    errors += _validate_params(data.get("params"), param_schema)
    # 风控逻辑一致性
    p = data.get("params") or {}
    sl, tp = p.get("stop_loss_pct"), p.get("take_profit_pct")
    if sl is not None and tp is not None and tp <= sl:
        errors.append({"field": "params.take_profit_pct",
                       "reason": "止盈必须大于止损（否则无法形成正盈亏比）"})
    rsi_ob, rsi_os = p.get("rsi_ob"), p.get("rsi_os")
    if rsi_ob is not None and rsi_os is not None and rsi_ob <= rsi_os:
        errors.append({"field": "params.rsi_ob", "reason": "RSI 超买阈值必须大于超卖阈值"})
    # 名称规范性（括号明确优先级：空名 或 非"小写字母/数字/下划线"即报错）
    # 审计 B2：`c.isalnum()` 对大写字母与 CJK 均返回 True（"StrategyA"/"趋势策略"
    # 都能通过），与文案"必须为小写字母/数字/下划线"矛盾，且与下游 sanitize_name
    # 的小写化规则漂移（同名不同写）。改为与 sanitize_name 同口径：仅小写/数字/下划线。
    name = data.get("name", "")
    if not name or not all(c.islower() or c.isdigit() or c == "_" for c in name):
        errors.append({"field": "name", "reason": "策略名必须为小写字母/数字/下划线（英文小写）"})
    return errors


def _validate_review(data: dict, summary: dict) -> list[dict]:
    errors = []
    errors += _require(data, "score", (int, float), "缺少评分")
    errors += _require(data, "strengths", (list,), "缺少优点列表")
    errors += _require(data, "problems", (list,), "缺少问题列表")
    errors += _require(data, "action_items", (list,), "缺少行动项列表")
    if errors:
        return errors
    # 量化规则：评分必须与实际胜率/盈亏比匹配
    score = float(data["score"])
    win_rate = float(summary.get("win_rate") or 0)
    total_pnl = float(summary.get("total_pnl") or 0)
    if not 0 <= score <= 100:
        errors.append({"field": "score", "reason": "score 必须在 0-100"})
    # 亏损且胜率低时不能给高分（防 AI 谄媚）
    if total_pnl < 0 and win_rate < 0.4 and score > 60:
        errors.append({"field": "score", "reason":
                       f"实际亏损({total_pnl:.0f})且胜率({win_rate:.0%})低，score={score:.0f} 明显偏高（禁止谄媚打分）"})
    return errors


def _validate_factor_mine(data: dict) -> list[dict]:
    errors = []
    factors = data.get("factors")
    if not isinstance(factors, list) or not factors:
        return [{"field": "factors", "reason": "缺少候选因子数组"}]
    for i, f in enumerate(factors[:10]):
        if not isinstance(f, dict):
            errors.append({"field": f"factors[{i}]", "reason": "因子项必须是对象"})
            continue
        for k in ("name", "title", "category", "expression", "logic"):
            if not f.get(k):
                errors.append({"field": f"factors[{i}].{k}", "reason": f"缺少 {k}"})
    return errors


# ============ 引擎 ============

_VALIDATORS: dict[str, Callable] = {
    "market_analysis": lambda d, ctx: _validate_market_analysis(d, (ctx or {}).get("snap", {}), ctx or {}),
    "param_optimize": lambda d, ctx: _validate_strategy_params_optimize(d, ctx),
    # `.get` 而非 `ctx[...]`：调用方漏传 `param_schema` 时应当得到
    # "缺少 param_schema 上下文"这条**指向真因**的报错，而不是一个裸 KeyError
    # （实测裸 KeyError 会冒到端点层，现场只剩与病因无关的堆栈）。
    "strategy_design": lambda d, ctx: _validate_strategy(
        d, (ctx or {}).get("param_schema") or {}, "strategy_design", ctx or {}),
    "strategy_iterate": lambda d, ctx: _validate_strategy(
        d, (ctx or {}).get("param_schema") or {}, "strategy_iterate"),
    "trade_review": lambda d, ctx: _validate_review(d, ctx.get("summary", {})),
    "factor_mine": lambda d, ctx: _validate_factor_mine(d),
    # R3：Pine 导入的 AI 审查（此前错用 market_analysis，必然失败 —— 见该函数注释）
    "pine_review": lambda d, ctx: _validate_pine_review(d),
}


def _validate_pine_review(data: dict) -> list[dict]:
    """Pine 导入前的 AI 审查输出契约（配 `ai/prompts.validate_pine_messages`）。

    R3：这条调用此前传的是 `feature="market_analysis"` —— 那个校验器要求
    regime/bias/confidence/summary，而本提示词的输出 schema 是 `{"ok", "warnings"}`：
    **按构造必然校验失败**，于是 `import_pine(ai_check=True)` 永远只能回一句
    "AI 校验未完成（不影响导入）…"，AI 的真实警告一次也没露过面。
    这里给它一个匹配的契约（非阻塞：只要求结构合法，不判断内容对错）。
    """
    errors: list[dict] = []
    warnings = data.get("warnings")
    if warnings is None:
        errors.append({"field": "warnings",
                       "reason": "缺少 warnings 字段（无问题也要给空数组 []）"})
    elif not isinstance(warnings, list):
        errors.append({"field": "warnings",
                       "reason": f"warnings 必须是数组，实际 {type(warnings).__name__}"})
    else:
        for i, w in enumerate(warnings[:20]):
            if not isinstance(w, str) or not w.strip():
                errors.append({"field": f"warnings[{i}]", "reason": "警告必须是非空文本"})
    ok_flag = data.get("ok")
    if ok_flag is not None and not isinstance(ok_flag, bool):
        errors.append({"field": "ok",
                       "reason": f"ok 必须是布尔值，实际 {type(ok_flag).__name__}"})
    return errors


def _validate_strategy_params_optimize(data: dict, ctx: dict) -> list[dict]:
    """参数优化：只输出 params 和 reason，校验参数范围与合理性。"""
    errors = []
    params = data.get("params")
    if not isinstance(params, dict):
        return [{"field": "params", "reason": "缺少参数对象"}]
    param_schema = ctx.get("param_schema", {})
    # R3：ctx 缺 param_schema 时**必须**先报"无法校验"，否则 `_validate_params` 会对着空
    # schema 把每个参数都判成"不在策略 schema 中" —— 那是**误导性错误**：真因在调用方
    # （漏传 ctx），而 AI 会以为是参数名写错，去改参数名（B5：错误必须指向真实原因）。
    if not param_schema:
        return [{"field": "_ctx",
                 "reason": "缺少 param_schema 上下文：无法校验参数（通常是调用方漏传，"
                           "不是 AI 输出格式问题）"}]
    errors += _validate_params(params, param_schema)
    # R3：`reason` 必须是**非空白字符串**。此前用 `not data.get("reason")` 判空 ⇒
    # `"   "`/`"\t\n"`/`123`/`["x"]` 全都能过：用户会看到一条空白或非文本的"修改理由"。
    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        errors.append({"field": "reason",
                       "reason": "缺少修改理由：请用一句话说明为什么这样改"
                                 f"（必须是非空文本，实际 {reason!r}）"})
    # 参数不能为空
    if not params:
        errors.append({"field": "params", "reason": "参数为空（无把握时可以给出最小调整或明确不改）"})
    # R4-A（子代理扫描 → 主代理复证）：跨字段风险检查与 design/iterate 对齐。
    # 提示词承诺「tp 必须 > sl；rsi_ob 必须 > rsi_os」，此前本通道不查 ⇒ 倒置参数
    # 经 /auto-optimize 直接进实盘热更新（design 通道同参数会被拒，两通道不对称）。
    tp, sl = params.get("take_profit_pct"), params.get("stop_loss_pct")
    if isinstance(tp, (int, float)) and isinstance(sl, (int, float)) and tp <= sl:
        errors.append({"field": "params", "reason": "止盈必须大于止损（否则无法形成正盈亏比）"})
    ob, os_ = params.get("rsi_ob"), params.get("rsi_os")
    if isinstance(ob, (int, float)) and isinstance(os_, (int, float)) and ob <= os_:
        errors.append({"field": "params", "reason": "RSI 超买必须大于超卖（否则信号区间为空）"})
    return errors


def validate_ai_output(feature: str, data: dict, ctx: dict = {}) -> None:
    """校验 AI 输出。通过则返回；失败抛 ValidationError（携带可反馈的错误）。

    ctx 需提供校验所需的上下文，如:
    - param_schema: 策略参数 schema（strategy_design / strategy_iterate / param_optimize）
    - summary: 交易汇总（trade_review）
    - indicators 快照（market_analysis，经 snap）
    """
    validator = _VALIDATORS.get(feature)
    if validator is None:
        raise ValidationError([{"field": "_", "reason": f"未知 AI 功能: {feature}"}])
    errors = validator(data, ctx or {})
    if errors:
        raise ValidationError(errors)


def feedback_message(feature: str, data: dict, ctx: dict = {}) -> str:
    """把校验错误转成可喂回 AI 的修正指令。"""
    try:
        validate_ai_output(feature, data, ctx)
        return ""
    except ValidationError as e:
        lines = ["你的输出未通过量化规则校验，请修正后重新输出严格 JSON："]
        for err in e.errors[:6]:
            lines.append(f"- {err['field']}: {err['reason']}")
        return "\n".join(lines)
