"""策略参数动态优化：AI 依据近期表现与市场特征给出新参数，程序热更新。"""
import json
import logging
from typing import Optional

from core.database import Database, _run_on_main
from strategies.base import Strategy
from .client import AIClient, AICallError, AINotConfigured
from .prompts import price_action_optimize_messages

log = logging.getLogger(__name__)

# R3（第 48 批）：**用户导入/手工调优的策略，参数不由 AI 自动改写**。
# `pine_import` = 用户从 TradingView 导入的调优结果（`pine_code` 原样留在 spec 里）。
# 若 AI 自动优化改写 params：① 用户的调优被静默丢弃；② **展示的 Pine 与实盘参数分叉**
# （与"AI 手写 Pine 与执行器不同源"那条警示同类）；③ 用户看到"优化完成"却不知道自己的设定没了。
# 与既有先例一致：组合因子策略的 factor/mode/阈值同样不许 AI 改写（见下方 combo 保护）。
# 仍需 AI 介入时的正确路径是**迭代**：它产出**新版本**并过验证门，不覆盖用户这一份。
_AI_IMMUTABLE_SOURCES = {"pine_import"}


def _inactive_under_current_params(cond: str, cur: dict) -> bool:
    """`applies_when` 声明（如 `mode=breakout`）在当前参数下是否**不生效**。

    保守解析：只取条件的第一段、只认 `key=值[或值]` 形式，且 key 必须存在于当前参数里；
    看不懂的一律视为**生效**（宁可不剔除，也不误删 AI 的有效建议）。
    """
    import re
    if not cond or "=" not in cond:
        return False
    head = re.split(r"[；;]", cond, maxsplit=1)[0]
    key, _, vals = head.partition("=")
    key = key.strip()
    if not key or key not in cur:
        return False
    allowed = {v.strip() for v in re.split(r"\s*或\s*|\s*\|\s*", vals) if v.strip()}
    allowed = {re.sub(r"[（(].*$", "", v).strip() for v in allowed} - {""}
    if not allowed:
        return False
    return str(cur.get(key)) not in allowed


def filter_inactive_params(new_params: dict, strategy: Strategy) -> tuple[dict, list[str]]:
    """按 `param_schema` 的 `applies_when` 剔除**当前 mode/factor 下不生效**的建议参数。

    实测依据（第 31 批）：pullback 模式的 price_action 改 `breakout_pct`/`rsi_ob`
    入场数完全不变 —— 即这两条建议是**空转**。若照单全收，会写一条"优化成功"的日志，
    而策略行为一字未变（用户看到"优化过了但没区别"）。
    """
    sch = getattr(strategy, "param_schema", None) or {}
    cur = getattr(strategy, "params", None) or {}
    kept: dict = {}
    dropped: list[str] = []
    for k, v in (new_params or {}).items():
        spec = sch.get(k)
        cond = spec.get("applies_when") if isinstance(spec, dict) else None
        if cond and _inactive_under_current_params(str(cond), cur):
            dropped.append(k)
        else:
            kept[k] = v
    return kept, dropped


class ParamOptimizer:
    def __init__(self, client: AIClient, db: Database) -> None:
        self._client = client
        self._db = db

    async def optimize_price_action(self, strategy: Strategy, performance: dict, snap: dict,
                                    focus: str = "价格行为与关键位",
                                    backtests: Optional[list] = None,
                                    apply: bool = True) -> Optional[dict]:
        """全自动优化：重点针对关键位识别与价格行为确认，返回 {params, reason, focus}。

        apply=False 时只返回参数不应用（由调用方持策略锁应用——
        后台 worker 线程直接 update_params 会绕过引擎的策略锁，与 K 线处理竞态）。
        """
        # R3（第 48 批）：来源护栏 —— 用户导入/手工调优的产物**不参与 AI 自动优化**。
        try:
            from strategies import get_dynamic
            _src = (get_dynamic(getattr(strategy, "name", "")) or {}).get("created_by")
        except Exception:                    # noqa: BLE001
            _src = None
        if _src in _AI_IMMUTABLE_SOURCES:
            log.info("[ai] 策略 %s 来源 %s（用户导入/调优），跳过 AI 自动优化："
                     "不静默改写用户参数", getattr(strategy, "name", "?"), _src)
            out = {"params": dict(strategy.params), "focus": focus,
                   "reason": "该策略的参数由用户导入/手工调优，AI 不自动改写",
                   "skipped": "user_imported"}
            if not apply:
                out["grid_center"] = {}
            return out
        try:
            result = await self._client.chat_json_validated(
                price_action_optimize_messages(strategy, performance, snap, focus, backtests or []),
                feature="param_optimize",
                ctx={"param_schema": strategy.param_schema, "performance": performance, "snap": snap})
        except (AINotConfigured, AICallError) as e:
            log.warning("[ai] 价格行为优化跳过: %s", e)
            return None

        new_params = result.get("params") or {}
        # 自实验观察项解决：组合因子策略（factor=combo）的因子选择/权重/模式/阈值
        # 由持续进化引擎自动维护（每轮安检通过后自动部署覆盖）。AI 优化只允许调
        # 风控旋钮（止损/止盈/仓位等），不得改写 combo_spec/factor/mode/阈值——
        # 否则会静默丢弃进化引擎的权重产出，且与下一轮自动部署相互打架。
        if str(strategy.params.get("factor", "")) == "combo":
            for _k in ("factor", "mode", "combo_spec", "buy_threshold", "sell_threshold",
                       "expression"):
                new_params.pop(_k, None)
        # R3：再按 `applies_when` 剔除**当前 mode/factor 下不生效**的建议。
        # 实测依据（第 31 批）：pullback 模式的 price_action 改 breakout_pct/rsi_ob，
        # 入场数完全不变 ⇒ 这类建议是空转；照单全收会写出一条"优化成功"日志，
        # 而策略行为一字未变（用户看到"优化过了但没区别"）。
        new_params, _inactive = filter_inactive_params(new_params, strategy)
        if _inactive:
            log.info("[ai] 优化建议 %s 在当前 mode/factor 下不生效，已忽略", _inactive)
        if not new_params:
            log.warning("[ai] 策略 %s 的优化建议全部在当前模式下无效：未应用、未记成功日志"
                        "（忽略项 %s）", strategy.name, _inactive)
            out = {"params": dict(strategy.params), "reason": result.get("reason", ""),
                   "focus": result.get("focus", ""), "ignored": _inactive}
            if not apply:
                out["grid_center"] = {}
            return out
        # apply=True：直接热更新策略参数（旧行为）；apply=False：只返回 AI 建议参数，
        # 由调用方持策略锁应用（曾错误返回 dict(strategy.params) 旧参数快照，
        # 导致 AI 优化建议从不生效——仅写 OptimizationLog）
        applied = strategy.update_params(new_params) if apply else new_params

        async def _persist_optimize() -> None:
            from core.database import OptimizationLog
            async with self._db.session() as s:
                s.add(OptimizationLog(
                    kind="auto_optimize",
                    summary=f"策略[{strategy.name}] 全自动优化（{focus}）",
                    suggestion=json.dumps({"reason": result.get("reason", ""), "focus": result.get("focus", "")}, ensure_ascii=False),
                    params_json=json.dumps(applied, ensure_ascii=False),
                ))
                await s.commit()
        # run26 R3：session 使用经主循环调度（worker 跨 loop 连接池安全）
        await _run_on_main(self._db, _persist_optimize)
        log.info("[ai] 策略 %s 已按关键位/价格行为优化: %s", strategy.name, applied)
        out = {"params": applied, "reason": result.get("reason", ""),
               "focus": result.get("focus", ""), "ignored": _inactive}
        if not apply:
            out["grid_center"] = dict(new_params)   # AI 建议参数即网格扫描中心
        return out
