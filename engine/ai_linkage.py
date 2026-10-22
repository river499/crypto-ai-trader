"""AI 分析结论的**消费端**（2026-10-22，BACKLOG C-03）。

问题：`EventType.AI_ANALYSIS` 全仓库有 2 处 `publish`、**0 处 `subscribe`**。
AI 每轮分析完就把结论扔进事件总线，然后什么都不发生——分析结果既不落库（除了
`Analysis` 表的自由文本）、也不参与任何决策、更无法回看"AI 说的对不对"。
这是"AI 研究"最基础的一环缺失：没有留痕就没有评估。

本模块做三件事（全部只读 AI 的产出，不反向驱动下单，遵守 ADR-0004 边界）：
1. **落库**：最新结论写 KV `ai_analysis_latest`，供 API/UI 直接读，不必再花一次
   LLM 调用；
2. **对账**：把 AI 的 `regime` 与**规则口径**（`ai_trader._pick` 的同一套阈值）比对，
   追加到 `ai_attribution`（有上限的环形台账）——这是"AI vs 规则"的实证基础，
   积累到一定样本才能回答"AI 到底有没有增量"；
3. **冲突告警**：AI 高置信度但与规则判断相左时发 WARNING（不自动改仓），让人看见
   分歧而不是被静默吞掉。
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from core.bus import EventBus
from core.events import Event

log = logging.getLogger(__name__)

LATEST_KEY = "ai_analysis_latest"
ATTRIBUTION_KEY = "ai_attribution"
ATTRIBUTION_CAP = 200          # 台账上限（超出丢最旧，防 KV 无限膨胀）


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class AILinkage:
    """`AI_ANALYSIS` 的订阅者：落库 + 与规则口径对账 + 冲突告警。"""

    def __init__(self, db: Any, bus: EventBus, monitor: Any = None) -> None:
        self.db = db
        self._bus = bus
        self._monitor = monitor
        self.latest: dict = {}
        self.attribution: list[dict] = []
        self._loaded = False
        self._count = 0
        self._agree = 0
        # 2026-10-22：签名去重。同一次分析可能被"总线订阅"和"HTTP 端点直喂"两条路
        # 各记一次（引擎运行时时总线消费 + 端点也喂），不去重会把样本数翻倍、
        # 一致率失真。
        self._last_sig: tuple | None = None
        self._last_sig_ts: float = 0.0
        self._dedupe_window = 5.0

    # ---------------- 订阅入口 ----------------
    async def on_analysis(self, event: Event) -> None:
        """事件总线回调。任何异常都自吞：分析留痕不得影响交易主链路。"""
        try:
            payload = event.payload or {}
            snap = payload.get("snapshot") or {}
            result = payload.get("result") or {}
            if not isinstance(result, dict):
                return
            await self.record(snap, result)
        except Exception as e:  # noqa: BLE001
            log.debug("[ai-link] 处理 AI_ANALYSIS 失败（忽略）: %s", e)

    # ---------------- 核心 ----------------
    async def record(self, snap: dict, result: dict, source: str = "bus") -> dict:
        """记一条分析结论，返回落库的最新状态（也便于单测直接调用）。"""
        await self._ensure_loaded()
        symbol = str(snap.get("symbol") or "")
        regime = str(result.get("regime") or result.get("market_regime") or "").lower()
        bias = str(result.get("bias") or result.get("direction") or "").lower()
        conf = _f(result.get("confidence"), 0.0)
        math_ = result.get("_math") if isinstance(result.get("_math"), dict) else {}
        ev = _f((math_ or {}).get("expected_value_pct"), 0.0)
        plan = result.get("trade_plan") if isinstance(result.get("trade_plan"), dict) else None

        # 签名去重（窗口 5s）：同一结论不重复入账
        sig = (symbol, regime, bias, round(conf, 3), round(ev, 6))
        now_ts = time.time()
        if sig == self._last_sig and (now_ts - self._last_sig_ts) < self._dedupe_window:
            return {**self.latest, "deduped": True}
        self._last_sig, self._last_sig_ts = sig, now_ts

        rules_mode = self._rules_mode(snap)
        ai_mode = self._regime_to_mode(regime, bias, conf)
        # 2026-10-22：弃权（ABSTAIN）也算**不一致**，而不是"无结论"。
        # 此前 ai_mode 为 None ⇒ agree=None ⇒ 该样本被**排除在分母外**
        # ⇒ 一致率只统计"AI 敢表态"的样本，天然偏高 ⇒ 误导"AI 有无增量"的判断。
        # 只有"规则口径也拿不到"（rules_mode 为 None）才是真正的不可比。
        if rules_mode is None:
            agree = None
        elif ai_mode == self.ABSTAIN:
            agree = False
        else:
            agree = (rules_mode == ai_mode)

        self.latest = {
            "ts": int(time.time()), "symbol": symbol,
            "regime": regime or None, "bias": bias or None,
            "confidence": round(conf, 3), "expected_value_pct": round(ev, 6),
            "ai_mode": ai_mode, "rules_mode": rules_mode, "agree": agree,
            "trade_plan": plan, "source": source,
        }
        self._count += 1
        if agree:
            self._agree += 1
        self.attribution.append({"ts": self.latest["ts"], "symbol": symbol,
                                 "ai_mode": ai_mode, "rules_mode": rules_mode,
                                 "agree": agree, "conf": round(conf, 3)})
        if len(self.attribution) > ATTRIBUTION_CAP:
            self.attribution = self.attribution[-ATTRIBUTION_CAP:]

        await self._persist()
        if agree is False and conf >= 0.7:
            self._alert(rules_mode, ai_mode, conf, symbol)
        return self.latest

    # ---------------- 内部 ----------------
    def _rules_mode(self, snap: dict) -> Optional[str]:
        """规则口径的模式判断（与 ai_trader 用同一实现，避免两套阈值）。"""
        try:
            from strategies import get_strategy
            ind = snap.get("indicators") or {}
            price = _f(snap.get("price") or ind.get("close"), 0.0)
            if price <= 0:
                return None
            return str(get_strategy("ai_trader")._pick(
                {"price": price, "indicators": ind}) or "") or None
        except Exception as e:  # noqa: BLE001
            log.debug("[ai-link] 规则口径不可用: %s", e)
            return None

    #: AI 明确"弃权"（置信度不足）的标记。
    #: 此前低置信度返回 None ⇒ agree=None ⇒ 样本被**排除在分母外** ⇒
    #: 一致率只统计"AI 敢表态"的那些，天然偏高 ⇒ 误导"AI 有增量"的判断。
    #: 改为显式弃权后，弃权也计入分母（不一致），统计口径才诚实。
    ABSTAIN = "abstain"

    @classmethod
    def _regime_to_mode(cls, regime: str, bias: str, conf: float) -> Optional[str]:
        """AI 结论 → 建议模式（与 `/decide` 的映射保持一致）。

        低置信度返回 `ABSTAIN`（显式弃权）而不是 None ——
        None 会被对账逻辑当成"没有结论"从而**排除出分母**。
        """
        if conf < 0.4:
            return cls.ABSTAIN
        if regime in ("range", "震荡", "盘整", "sideways", "ranging"):
            return "light"
        if regime in ("trend", "趋势", "单边", "trending", "breakout"):
            return "trend"
        if conf >= 0.55:
            if bias in ("long", "up", "bull", "多", "看多", "short", "down", "bear", "空", "看空"):
                return "trend"
        return cls.ABSTAIN

    def _alert(self, rules_mode: Optional[str], ai_mode: Optional[str],
               conf: float, symbol: str) -> None:
        if self._monitor is None:
            return
        try:
            self._monitor.alert(
                "WARNING", "ai_conflict",
                f"{symbol or '主标的'}：AI 判 {ai_mode}（置信 {conf:.2f}）"
                f"与规则口径 {rules_mode} 冲突——不自动改模式，请人工复核",
                key=f"ai_conflict:{symbol}")
        except Exception as e:  # noqa: BLE001
            log.debug("[ai-link] 冲突告警发送失败: %s", e)

    async def _ensure_loaded(self) -> None:
        """首次使用时从 KV 载入台账（跨重启累积，否则"统计"每轮清零无意义）。"""
        if self._loaded:
            return
        self._loaded = True
        try:
            latest = await self.db.kv_json_get(LATEST_KEY, {})
            if isinstance(latest, dict):
                self.latest = latest
            rows = await self.db.kv_json_get(ATTRIBUTION_KEY, [])
            if isinstance(rows, list):
                self.attribution = [r for r in rows if isinstance(r, dict)][-ATTRIBUTION_CAP:]
            self._recount()
        except Exception as e:  # noqa: BLE001
            log.debug("[ai-link] 载入历史台账失败（从空开始）: %s", e)

    def _recount(self) -> None:
        self._count = len(self.attribution)
        self._agree = sum(1 for r in self.attribution if r.get("agree") is True)

    async def _persist(self) -> None:
        try:
            await self.db.kv_json_set(LATEST_KEY, self.latest)
            await self.db.kv_json_set(ATTRIBUTION_KEY, self.attribution[-ATTRIBUTION_CAP:])
        except Exception as e:  # noqa: BLE001
            log.debug("[ai-link] 落库失败（内存仍可用）: %s", e)

    # ---------------- 对外视图 ----------------
    def state(self) -> dict:
        """供 API/UI：最新结论 + 对账统计（一致率只在有可比样本时给出）。

        2026-10-22（item 3）：一致率此前是**裸比率**——既没有置信区间，也不知道
        "样本够不够下结论"。一个 n=3 时 100% 的一致率和 n=300 时 100% 完全是两回事，
        直接展示会误导决策。⇒ 补 **Wilson 置信区间** + **样本充分性/显著性判定**
        （`significance`），让"AI 有没有增量"这个问题有统计意义上的答案。
        """
        comparable = [r for r in self.attribution if r.get("agree") is not None]
        n = len(comparable)
        agree_n = sum(1 for r in comparable if r.get("agree") is True)
        # 零假设基线：**多数类**（AI 总是猜规则最常给的那个模式）——
        # 比"随机 50%"严格，因为 AI 与规则口径共享阈值，同源一致不等于 AI 有增量。
        base = _majority_baseline([r.get("rules_mode") for r in comparable])
        base_kind = "majority" if base != 0.5 else "random"
        stat = _agreement_stats(agree_n, n, baseline=base, baseline_kind=base_kind)
        return {
            "latest": self.latest or None,
            "samples": self._count,
            "comparable": n,
            "agreement": round(agree_n / n, 4) if n else None,
            "agreement_ci": stat["ci"],
            "agreement_verdict": stat["verdict"],
            "significance": stat,
            "attribution_tail": self.attribution[-10:],
        }

# ---------------- 一致率的统计判定（2026-10-22 item 3） ----------------
# 裸比率会误导：n=3 的 100% 与 n=300 的 100% 完全不同。这里用
# **Wilson score 区间**（小样本也稳健）+ 与"随机一致基线"比较给出判定。
#
# 基线说明：AI 的 regime→mode 映射与规则口径（ai_trader._pick）在多数行情下
# 本就会给出相同答案（两者共享趋势强度/带宽阈值）⇒ "一致"不等于"有增量"。
# 因此判定用**保守基线** 0.5（随机猜测），并且**要求样本量足够**才给结论。
MIN_COMPARABLE = 30          # 低于此样本量：不给统计结论，只提示"样本不足"
CONFIDENCE_Z = 1.96          # 95% 双侧


def _wilson_ci(successes: int, n: int, z: float = CONFIDENCE_Z) -> tuple[float, float]:
    """Wilson score 置信区间（n=0 ⇒ (0.0, 1.0)）。"""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * ((p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5)
    return (max(0.0, center - margin), min(1.0, center + margin))


def _majority_baseline(rules_modes: list) -> float:
    """**多数类基线**：若 AI 总是猜"规则最常给的那个模式"，能对上多少。

    为什么不用"随机 50%"：AI 的 regime→mode 映射与规则口径**共享趋势强度/带宽阈值**
    ⇒ 两者在多数行情下本就同源。"随机 50%" 会把"两个同源规则碰巧一致"也算成 AI 的功劳。
    多数类基线是**更严格也更公平**的零假设：AI 必须**超过"永远猜最常见模式"**才谈增量。

    样本不足（<5 条）时返回 0.5（退回随机基线，避免统计噪声）。
    """
    modes = [m for m in (rules_modes or []) if m]
    if len(modes) < 5:
        return 0.5
    counts: dict[str, int] = {}
    for m in modes:
        counts[m] = counts.get(m, 0) + 1
    return max(counts.values()) / len(modes)


def _agreement_stats(successes: int, n: int,
                     min_comparable: int = MIN_COMPARABLE,
                     baseline: float = 0.5,
                     baseline_kind: str = "random") -> dict:
    """一致率的统计判定。

    `baseline`：零假设基线（0.5 = 随机；或多数类基线）。
    `baseline_kind`：基线来源（"random" / "majority"），写进 verdict 便于追溯。

    返回：
        {"n":, "successes":, "rate":, "ci": [lo, hi],
         "baseline":, "baseline_kind":, "significant": bool|None, "verdict": str}
    """
    base_label = ("随机基线 50%" if baseline_kind == "random"
                  else f"多数类基线 {baseline * 100:.0f}%")
    if n <= 0:
        return {"n": 0, "successes": 0, "rate": None, "ci": [0.0, 1.0],
                "baseline": baseline, "baseline_kind": baseline_kind,
                "significant": None,
                "verdict": "暂无可比样本（AI 尚未给出可与规则口径比较的模式判断）"}
    lo, hi = _wilson_ci(successes, n)
    rate = successes / n
    if n < min_comparable:
        return {"n": n, "successes": successes, "rate": round(rate, 4),
                "ci": [round(lo, 4), round(hi, 4)], "baseline": baseline,
                "baseline_kind": baseline_kind, "significant": None,
                "verdict": f"样本不足（{n}/{min_comparable}）：一致率 {rate * 100:.0f}%，"
                           f"95% 区间 [{lo * 100:.0f}%, {hi * 100:.0f}%]——"
                           f"区间跨过{base_label} ⇒ 尚不能判断 AI 有无增量"}
    # 95% 区间下界是否高于基线 ⇒ 显著优于基线
    significant = lo > baseline
    if significant:
        verdict = (f"样本 {n} 条：一致率 {rate * 100:.0f}%，95% 区间 "
                   f"[{lo * 100:.0f}%, {hi * 100:.0f}%] **显著高于{base_label}**")
    elif hi < baseline:
        verdict = (f"样本 {n} 条：一致率 {rate * 100:.0f}%，95% 区间 "
                   f"[{lo * 100:.0f}%, {hi * 100:.0f}%] **显著低于{base_label}**")
    else:
        verdict = (f"样本 {n} 条：一致率 {rate * 100:.0f}%，95% 区间 "
                   f"[{lo * 100:.0f}%, {hi * 100:.0f}%] **与{base_label}无显著差异**"
                   "（⇒ AI 与规则口径的判断没有可证明的增量）")
    return {"n": n, "successes": successes, "rate": round(rate, 4),
            "ci": [round(lo, 4), round(hi, 4)], "baseline": round(baseline, 4),
            "baseline_kind": baseline_kind, "significant": significant,
            "verdict": verdict}
