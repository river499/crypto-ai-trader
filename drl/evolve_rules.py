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

# 2026-10（策略可信度硬门③）PBO/DSR 部署后稽查的规模参数。
# 刻意**不进 settings**：settings 参数字段被注册表锁死为 79 项（ai_params 契约），
# 而这些都是纯内部调参（无 UI、无 API、不可热改）——模块常量比治理面字段更合适。
_PBO_GATE_ENABLED = True
_PBO_BARS = 800          # 参与过拟合检测的最近 K 线数上限（PBO 多候选×多折回测，CPU 较重）
_PBO_CANDIDATES = 10     # PBO 参数候选数（模块默认 32，收敛以控耗时）
_PBO_SPLITS = 4          # CSCV 分块数（默认 6；0=禁用回退邻域法）
_PBO_TIMEOUT_SEC = 180.0  # 超时视为"未测得"（不降级，只记录）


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


def _coerce_oos_ret(v) -> Optional[float]:
    """净收益守卫：None/NaN/哨兵 FACTOR_OOSRET_NA(-9.0) ⇒ 无证据（返回 None）。

    哨兵语义见 drl/factor_miner.py::FACTOR_OOSRET_NA（-9.0 = "未测得"，
    作为真实累计收益不可达）；NaN 与任何数比较恒 False，必须显式拦。
    """
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN 守卫
        return None
    try:
        from drl.factor_miner import FACTOR_OOSRET_NA
    except Exception:  # noqa: BLE001
        FACTOR_OOSRET_NA = -9.0
    if f <= FACTOR_OOSRET_NA:
        return None
    return f


def _oos_gate_passed(report: Optional[dict],
                     oos_ret: Optional[float] = None) -> tuple[bool, str]:
    """因子挖掘的 OOS 安检门：判据与 /api/drl/mine-factor 注册前完全一致。

    2026-10-11（b 修复，单一真源）：方向判据（rank_ic > 0）与信号层判据
    （|rank_ic|/|icir|/换手/样本）**只在 factors.analysis.factor_publish_verdict 定义一处**，
    本函数只负责"消费门的结论 + 兜底重算"。此前这里自带一份 `rank_ic > 0`，
    与 factor_quality_gate 的 |rank_ic| 判据并存 ⇒ 同一产物两个门结论可能相反
    （实测 long300 组 9 seed 中 6 个 valid=True 但 IC 全为负）。

    兼容老报告：没有 `valid_signal_only` 时用 `valid` 当信号层结论，方向层照旧由
    rank_ic 判 —— 与旧行为逐位一致（rank_ic 缺失 = 无方向证据 ⇒ 不额外拒绝）。

    2026-10（策略可信度硬门，取证补漏）：
    - **rank_ic 缺失必须拒绝**：`factor_publish_verdict` 里 rank_ic=None ⇒
      direction_ok=None ⇒ `valid = signal_ok and (direction_ok is not False) = True`，
      手写 `valid:true`、缺 rank_ic 的老报告可绕过 IC 门 —— 与上面"兼容"注释冲突，
      以本次收紧为准（老报告 = 证据不完整 = 不可证不部署）。
    - **样本外净收益硬门**：部署轮 #4874 `oos_ret=-0.2312`（净收益 -23%）依然通过
      部署、注册成 active 策略 —— 因为本门此前只看 IC（相关性）不看扣成本后的
      真实盈亏。IC 合格只说明"因子与未来收益有关联"，不等于策略能赚钱；
      净收益（pos=sign(combo) 隐含仓位的窗口累计收益）才是实盘能否盈利的最终判据。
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
        # 先报共享判定的原因（信息量最大）：信号层/方向层不过时，原因就是它，
        # 不要被下面的完整性检查抢走（老报告的 "ICIR 不足" 之类必须原样透出）。
        return False, verdict["reason"] or "OOS 安检未通过"
    if rep.get("rank_ic") is None:
        # 到这里说明共享判定放行了，但方向证据其实不存在 —— 这正是可伪造路径：
        # rank_ic=None ⇒ direction_ok=None ⇒ valid = signal_ok and (direction_ok is not False)
        # = True，手写 `valid:true` 的老报告因此能绕过。收紧为"不可证不部署"。
        return False, "缺失 OOS 秩IC（方向证据），不可证不部署"
    if oos_ret is None:
        oos_ret = rep.get("oos_ret")
    v = _coerce_oos_ret(oos_ret)
    if v is None:
        return False, "样本外净收益未测得（哨兵/NaN/缺失），按不可证不部署处理"
    if v <= 0.0:
        return False, (f"样本外净收益 {v:+.4f} 非正（IC 合格 ≠ 扣成本后能赚钱），"
                       "不部署到实盘")
    return True, ""


def overfit_gate_failed(pbo, dsr) -> tuple[bool, str]:
    """PBO/DSR 硬门（仅在**有证据**时判）：PBO>0.5 或 DSR<0.5 ⇒ 判为过拟合。

    2026-10：进化部署链此前完全没有 PBO/DSR（evolve_meta.backtest 恒为 null，
    audit 认定"PBO/DSR 只接进了 AI 设计路径"）。本函数是纯判定：
    - 证据缺失（pbo/dsr 为 None/非法/NaN）⇒ **不判**，返回 (False, "")——
      只有"确实测出过拟合"才降级；测不到不动状态（这是部署**后**的降级，
      误伤面必须比部署拦截小）。
    - 阈值取自 backtest/overfit.py 的同一套语义（2026-10-18 自审核 M5 修正表述）：
      PBO ≤0.25 健康 / ≤0.5 有风险 / >0.5 高危（overfit.py:506-512）；
      DSR 在 overfit.py 里的"**显著**"阈值是 0.95、"**不显著**"标记是 <0.5
      （overfit.py:526-534）——本门用 <0.5 判过拟合，即与该文件的"不显著"标记对齐，
      不是与 0.95 对齐（DSR 介于 0.5~0.95 属"未达显著但也不判失败"，本门不动状态）。
      注意：真实 combo 策略的 DSR 可能普遍偏低（[未证实]，缺分布样本），
      届时会出现"部署后很快降级"——那是"统计上不显著"的诚实结论，可人工启用。
    """
    def _num(x):
        try:
            f = float(x)
        except (TypeError, ValueError):
            return None
        return f if f == f else None   # NaN 守卫

    p = _num(pbo)
    d = _num(dsr)
    if p is None and d is None:
        return False, ""
    if p is not None and p > 0.5:
        return True, f"PBO 过拟合概率 {p:.0%} > 50%：所选参数很可能只在样本内有效"
    if d is not None and d < 0.5:
        return True, (f"缩水夏普 DSR={d:.2f} < 0.5：扣除参数搜索的运气成分后"
                      "收益与运气不可区分"
                      + (f"（PBO={p:.0%}）" if p is not None else ""))
    return False, ""
