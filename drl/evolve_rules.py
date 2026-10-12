"""进化引擎纯判定规则（2026-09-22，P2-④ 拆分第一步）。

从 drl/evolve_engine.py 抽出的无状态纯函数（无 self/引擎依赖）：
- _should_rollback：回退判据（P0-4）
- _should_from_scratch_reset：连续拒绝重训判据
- _oos_gate_passed：因子挖掘 OOS 安检门
- _longwindow_verdict：30/90 天长窗回放判定

evolve_engine.py 通过模块级 import 保留这些名字（外部/测试引用不变）。
"""
import math
from typing import Optional


def _should_rollback(new_fit: float, old_fit: Optional[float], threshold: float) -> bool:
    """回退判据（P0-4）：旧 fitness 为正时按比例阈值比较；旧 fitness 非正时
    “×threshold”会让阈值更宽松（方向反转），改为新值更低即回退。

    run24 修复：NaN 旧/新 fitness 必须视为不可比（NaN 与任何数比较恒 False，
    会让回退保护永久失效——NaN 锚点污染后永不回退/永不拦截）。
    """
    if old_fit is None or not math.isfinite(old_fit) or not math.isfinite(new_fit):
        return False
    if old_fit <= 0:
        return new_fit < old_fit
    return new_fit < old_fit * threshold


def _should_from_scratch_reset(reject_streak: int, threshold: int) -> bool:
    """连续拒绝达到阈值时，下一轮强制 from-scratch 重训（0=关闭）。

    对齐 factor_miner 的 factor_reset_after_rejects 先例：续训会
    困在老化基线上（"永久连拒"），周期重置可跳出局部区域重新探索。
    """
    threshold = int(threshold or 0)
    return threshold > 0 and int(reject_streak or 0) >= threshold


def _longwindow_verdict(ret_30d: Optional[float], ret_90d: Optional[float],
                        data_ok: bool) -> dict:
    """长窗回放判定（2026-09-21，§16.5 升级）：30 天与 90 天真实数据引擎撮合
    回放均正收益才算 PASS（杜绝 v44 式"近期窗口效应"冒充实盘候选）。

    数据不足 → INCONCLUSIVE；任一窗口缺失/收益 ≤0 → FAIL。
    """
    if not data_ok or ret_30d is None or ret_90d is None:
        return {"verdict": "INCONCLUSIVE",
                "reason": "长窗数据不足（30/90 天回放缺失）"}
    if float(ret_30d) > 0 and float(ret_90d) > 0:
        return {"verdict": "PASS",
                "reason": f"30d={ret_30d:+.4f} 90d={ret_90d:+.4f} 均正"}
    return {"verdict": "FAIL",
            "reason": f"30d={ret_30d:+.4f} 90d={ret_90d:+.4f} 未全正"}


def _oos_gate_passed(report: Optional[dict]) -> tuple[bool, str]:
    """因子挖掘的 OOS 安检门：判据与 /api/drl/mine-factor 注册前完全一致。

    2026-10-11（b 修复，单一真源）：方向判据（rank_ic > 0）与信号层判据
    （|rank_ic|/|icir|/换手/样本）**只在 factors.analysis.factor_publish_verdict 定义一处**，
    本函数只负责"消费门的结论 + 兜底重算"。此前这里自带一份 `rank_ic > 0`，
    与 factor_quality_gate 的 |rank_ic| 判据并存 ⇒ 同一产物两个门结论可能相反
    （实测 long300 组 9 seed 中 6 个 valid=True 但 IC 全为负）。

    兼容老报告：没有 `valid_signal_only` 时用 `valid` 当信号层结论，方向层照旧由
    rank_ic 判 —— 与旧行为逐位一致（rank_ic 缺失 = 无方向证据 ⇒ 不额外拒绝）。
    """
    rep = report or {}
    if not rep.get("enabled"):
        return False, "OOS 段样本不足，无样本外证据"
    from factors.analysis import factor_publish_verdict
    signal_ok = rep.get("valid_signal_only")
    if signal_ok is None:
        signal_ok = rep.get("valid")
    verdict = factor_publish_verdict(rep.get("rank_ic"), signal_ok=bool(signal_ok),
                                     signal_reason=str(rep.get("reason") or ""))
    if not verdict["valid"]:
        return False, verdict["reason"] or "OOS 安检未通过"
    return True, ""
