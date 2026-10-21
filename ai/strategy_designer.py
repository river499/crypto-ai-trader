"""AI 策略设计师：在既有执行器上生成可执行策略，注册前过信号密度硬门 + 过拟合检测。

过拟合检测照常判定（通过/疑似/严重过拟合/无法判定），但"严重过拟合"不再一票
否决注册——检测结论仅作为"禁止 AI 自动接管实盘"的依据（引擎参数验证门按
verdict 拦截），策略仍注册供用户查看检测报告后手动启用（P4-D7）。
"""
import asyncio
import json
import logging
import math
import re
from typing import Optional

from sqlalchemy import select

from core.bus import EventBus
from core.database import Database, _run_on_main
from .client import AIClient
from .prompts import design_strategy_messages

log = logging.getLogger(__name__)

# AI 设计可选的执行器目录。rl_adaptive / meta_controller 需要已训练的 model_path，
# AI 现场设计不出可用权重，放进目录只会产出跑不起来的策略。
DESIGN_EXECUTORS: tuple[str, ...] = ("price_action", "dual_ma", "factor_signal", "grid")

# 用户指定策略类型 → 执行器。此前所有类型都压到 price_action：趋势/均值回归想法被
# 强行翻译成"关键位突破/回调"，再叠多层 AND 过滤，实测近 1000 根只出 7 笔信号
# （dual_ma 18 笔、factor_signal 36 笔），这是"AI 策略没有信号"的主因。
STRATEGY_TYPE_EXECUTOR: dict[str, str] = {
    "trend": "dual_ma",
    "breakout": "price_action",
    "mean_reversion": "factor_signal",
    "grid": "grid",
}

# 设计端点允许的 `strategy_type` 取值：4 个固定类型 + `custom`（= 由 AI 自选执行器，
# 与"未指定"同义）。R3：端点此前接受**任意**取值并静默按"AI 自选/price_action"处理 ——
# 用户打错一个字（`breakoutt`）或大小写不同（`TREND`）就会换一个设计方向且毫无提示。
DESIGN_STRATEGY_TYPES: frozenset[str] = frozenset(STRATEGY_TYPE_EXECUTOR) | {"custom"}

_EXECUTOR_HINT = {
    "price_action": (
        "价格行为：关键位(S/R)突破/回调，量能倍数与 RSI 超买过滤确认。"
        "⚠️ `volume_confirm` 的语义**按模式相反**（实测：同一取值在 breakout 下是放量下限、"
        "在 pullback 下是缩量上限，调大它在前者是更难开仓、在后者是**更易**开仓）："
        "breakout = `vol_ratio ≥ volume_confirm` 才入场（要放量）；"
        "pullback = `vol_ratio < volume_confirm` 才入场（要缩量，故取值越大越接近关闭该过滤）。"
        "按所选 mode 决定取值，别把两种模式的直觉混用。"
        "另：`breakout_pct` 与 `rsi_ob` **仅 breakout 模式生效** —— pullback 的入场条件只有"
        "\"价格在 support 上方 1% 内 + 缩量\"两条，这两个参数在回调模式下改多少都不会改变行为"
        "（别照抄突破模式的取值当'风控/过滤'用）。"
    ),
    "dual_ma": "双均线交叉：快线上穿慢线买入、下穿卖出，可配 ATR 止损与单笔风险预算仓位",
    "factor_signal": (
        "因子信号：动量/MACD/RSI/波动突破/布林位置等因子（支持自定义表达式与 RL 组合因子）。"
        "⚠️ buy_threshold/sell_threshold 是**与所选因子的原始数值直接比较**的阈值，"
        "必须按该因子的真实量纲取值（不同因子量级相差可达 2~3 个数量级：布林位置约 -1~1.5、"
        "RSI 振荡约 20~88，而动量/MACD 直方图可达数百上千）。照 -100~100 这种通用区间填会两头不讨好："
        "要么一笔都不成交（被密度门拒），要么反向巨亏却因为**成交极频繁**而通过密度门——"
        "密度门只数成交笔数、不看盈亏方向。"
        "方向必须与 mode 一致：trend 是 f>buy 买、f<sell 卖（需 sell ≤ buy）；"
        "reversal 是 f<buy 买、f>sell 卖（需 buy ≤ sell）；zhold 不用阈值。"
        "factor=custom 时 expression 必须能在本地求值（非法表达式会让因子恒为 0 ⇒ 恒开仓）。"
    ),
    "grid": "网格：相对基准价下跌买一档、上涨卖一档，适合区间震荡",
}


def design_executor_catalog() -> dict[str, dict]:
    """执行器 → {param_schema, defaults, description}：prompt 渲染与输出校验共用同一份事实源。

    R3 修复两点：
      · `param_schema` 改为**深拷贝**：此前直接交出类属性那个 dict 对象（实测 4/4 执行器
        都共享同一对象），任何消费方一旦写入就会污染类级 schema，影响本进程后续所有设计。
      · 新增 `defaults`：提示词此前只渲染「键(类型 范围)」，默认值只存在于策略实例的
        `params` 里 ⇒ AI 无从知道基线，只能瞎猜（例如 dual_ma 猜成 60/90），
        猜出来的组合常被密度门/验证门直接拒掉，白烧一次完整设计。
    """
    from copy import deepcopy
    from strategies import _REGISTRY
    out: dict[str, dict] = {}
    for name in DESIGN_EXECUTORS:
        cls = _REGISTRY[name]
        try:
            defaults = dict(cls().params)
        except Exception:  # noqa: BLE001  个别执行器实例化需要参数：给不出默认值就不给
            defaults = {}
        out[name] = {
            "param_schema": deepcopy(cls.param_schema),
            "defaults": defaults,
            "description": _EXECUTOR_HINT.get(name, cls.description),
        }
    return out


def resolve_design_executor(strategy_type: str, ai_choice: str = "") -> str:
    """用户指定的策略类型固定执行器；未指定/自定义时采用 AI 的选择，兜底 price_action。

    R3：取值先 `.strip().lower()` 归一 —— 此前 `"TREND"` 因为大小写不同**解析不到**，
    会静默落到"AI 自选/price_action"，即一个大小写差异就换了设计方向。
    """
    pinned = STRATEGY_TYPE_EXECUTOR.get((strategy_type or "").strip().lower())
    if pinned:
        return pinned
    return ai_choice if ai_choice in DESIGN_EXECUTORS else "price_action"


def sanitize_name(name: str, fallback: str = "ai_strategy") -> str:
    """策略名规范化（**全系统单一事实源**）。

    R3：此前有两份实现，且行为不一致 —— 这里的空输入得 `"ai_strategy"`，
    而 `web/api/strategy_repo.py::_sanitize_name` 得 `""`（改名接口靠 `if not new: 400`
    兜住空名）。"两份实现各自演化"正是 B8 要防的，现改为只有这一个正则 + 截断，
    空名兜底值由调用方通过 `fallback` **显式**给出（改名接口传 `""` 以保留它自己的 400 守卫）。
    """
    name = re.sub(r"[^a-z0-9_]", "_", (name or "").lower().strip())
    return name[:48] or fallback


# ============ L2：草稿（未证明）状态 ============
# 证据不足或检测出过拟合的产物，此前是"注册 + 打个标记"就完事——等于它们仍被当成
# 正常策略传给下一代：
#   · 会成为迭代链的父代（在它身上继续迭代，低交易/过拟合特征被继承放大）
#   · 会出现在可应用的策略列表里，和过了门的策略长得一样
# 现在改为独立状态 status="draft"（未证明）：
#   · 不进迭代链的父代选择（web/api/ai.py::iterate_strategy 直接拒绝）
#   · 不进引擎的 AI 参数热更新通道（engine/trading_engine.py::_validate_param_update）
#   · 策略列表单独输出 status/draft 供前端分区显示（strategies/__init__.py）
# 仍然注册入库：用户要能看到检测报告并手动启用（这是人工判断，不是系统背书）。
_DRAFT_STATUS = "draft"
_ACTIVE_STATUS = "active"


def draft_reason_for(spec: dict) -> str:
    """按 spec 上的检测标记推断草稿原因；返回空串表示"不是草稿"（= 过了门）。

    规则本体在 `strategies._draft_reason_from_flags`（策略注册层必须用同一条规则，
    而 strategies 是最底层模块、不能反向 import 本模块）——委托过去，避免两份规则漂移。
    """
    from strategies import _draft_reason_from_flags
    return _draft_reason_from_flags(spec)


def mark_status(spec: dict) -> dict:
    """给 spec 就地写入 status(=active/draft) 与 draft_reason，返回同一个 dict。"""
    reason = draft_reason_for(spec)
    spec["status"] = _DRAFT_STATUS if reason else _ACTIVE_STATUS
    if reason:
        spec["draft_reason"] = reason
    return spec


# ============ 注册前信号密度硬门 ============
# AI 写"层层 AND 过滤"的策略，回测漂亮却长期不出信号（实测 price_action 默认参数
# 在最近 1000 根真实K线上 0 笔成交）。这类设计此前会直接注册、进策略库并被后续优化采纳，
# 相当于把"没有策略"当成"策略"传下去。注册前先跑一次真实回测数成交笔数。
_DENSITY_CANDLES = 1000
# ---- L2（2026-09-12）：门槛从「绝对笔数」改为「归一化频率（笔/1000 根）」----
# 原判据是绝对 5 笔，与窗口长度脱钩：主窗口 1000 根 = 5 笔/1000 根（0.5%），
# 而备选长窗口 3000 根**仍只要 5 笔** → 同一条策略被稀释到 1.67 笔/1000 根照样放行。
# "交易次数很少"因此被制度化了：越长的窗口越容易蒙混过关。
#
# 实测（.optim/bughunt/probe_l2_density.py，BTC/USDT 1h 真实数据，各执行器默认参数）：
#   executor          1000根  笔/1000  |  3000根  笔/1000   频率是否稳定
#   dual_ma              18     18.0   |      53     17.7   稳定
#   factor_signal        36     36.0   |     112     37.3   稳定
#   price_action          7      7.0   |      11      3.7   不稳且极低
#   grid                  5      5.0   |      37     12.3   不稳
# 健康策略的笔/1000 跨窗口基本一致（dual_ma 18.0 vs 17.7）→ 归一化频率才是可比的尺子，
# 绝对笔数不是。阈值取 15（建议区间 15~20 的下沿）：dual_ma / factor_signal 默认参数
# 达标，price_action / grid 默认参数不达标——后者正是"回测漂亮、长期不出信号"那一类。
_DENSITY_MIN_TRADES_PER_1000 = 15
# R3-20 / UI「突破交易」（用户决策 a，第 46 批进一步放行 breakout 端）：**price_action 例外门槛**。
# 背景：UI 一等选项"突破交易"被钉死在 price_action，而它是"关键位突破/回调"型天然低频 ——
# 子智能体扫 36 组提频旋钮 × 6 个不重叠的 1000 根窗口，实测 [11,11,6,11,12,3] 笔/1000
# （中位 11、最差 3）；本机直读真实 data/klines.db 复测：**breakout 端 4.0/1000**、
# pullback 端 22~23/1000。对照：grid 最高 362、dual_ma 16~21。
# 门槛取 **4**（用户批准的 3~4 区间**上端**，也就是 breakout 实测值本身）：
#   · 旧门槛 15 下该类型 0/6 窗口可达 → 该选项必然失败（烧 3 轮大 token 后不入库）；
#   · 门槛 4 下 6 窗口中 5 个可达（仅最差的 3 那个不可达），仍保留"不是死策略"的下限；
#   · ⚠️ 代价已知：3000 根折算 **12 笔**，刚过迭代验证门的 10 笔下限 ⇒ 证据偏弱。
#     密度门的回炉反馈仍会告诉 AI 实测频率与提频旋钮，方向不变。
# **其余执行器一律仍按 15**（dual_ma/grid/factor_signal 未动，有测试锁住）。
# ⚠️ 记录历史意图：15 原本是**有意**把 price_action/grid 默认参数排除在外的
# （它们属于"回测漂亮、长期不出信号"那一类）；本次是按用户决策对该执行器做**例外**。
_DENSITY_MIN_TRADES_PER_1000_BY_EXECUTOR = {"price_action": 4}


def _density_rate_for(executor: str = "") -> int:
    """该执行器适用的**归一化密度门槛**（笔/1000 根）。未列出的执行器用全局 15。"""
    return _DENSITY_MIN_TRADES_PER_1000_BY_EXECUTOR.get(
        (executor or "").strip(), _DENSITY_MIN_TRADES_PER_1000)
# 兼容旧引用：主窗口（_DENSITY_CANDLES 根）折算出的绝对笔数
_DENSITY_MIN_TRADES = max(1, math.ceil(_DENSITY_MIN_TRADES_PER_1000 * _DENSITY_CANDLES / 1000))
_DENSITY_MAX_RETRIES = 2
# 备选长窗口：主窗口（最近 1000 根）0 成交可能是窗口恰好横盘/波动不足（如网格
# grid_pct 超出窗口波动），同参数在更长历史上重测一次，避免误杀区间类设计
# （镜像迭代验证门的 validation_df_alt 思路，取值与引擎 GUARD_CANDLES 上限一致）。
# ⚠️ 该窗口必须用**同一个归一化门槛**判定，否则又会稀释成"长窗口只要 5 笔"。
_DENSITY_ALT_CANDLES = 3000


def _min_trades_for(n_candles: int, executor: str = "") -> int:
    """窗口长度 n_candles 下，归一化密度门槛折算出的绝对笔数（向上取整）。

    `_min_trades_for(1000) == 15`、`_min_trades_for(3000) == 45`（默认门槛）：
    同一策略在长短窗口上的达标判定等价。
    `executor` 传入时用**该执行器**的门槛（如 price_action → 4/1000 根，见常量注释）。
    """
    rate = _density_rate_for(executor)
    return max(1, math.ceil(rate * max(0, n_candles) / 1000))


# 每个执行器能提高信号频率的真实旋钮（只列 param_schema 里存在的键，
# 否则又是在教 AI 调一个不影响回测的死参数）
_DENSITY_KNOBS = {
    "price_action": "调小 breakout_pct（突破确认幅度）、把 volume_confirm 往下限 0.5 调、"
                    "mode 改用 pullback、必要时放宽 rsi_ob",
    "dual_ma": "缩短 fast_period 与 slow_period（均线越短、交叉越频繁）",
    "factor_signal": "放宽 buy_threshold / sell_threshold 的绝对值、换更灵敏的因子"
                     "（mom_ma10 比 mom_ma30 出信号多）、或切换 mode（trend/reversal）",
    "grid": "把 grid_pct 调到 ≤0.005 —— 实测（ETH/BTC 1h 真实K线，2026-10-15）："
                    "grid_pct=0.005 → 81/25 笔/1000，0.001 → 242/119 笔/1000，"
                    "默认 0.02 → 仅 0~5 笔/1000（相差约 50 倍，门槛 15）。"
                    "『调小』若不给具体数字，模型会把 0.02 当『适度』继续失败",
}


def _candles_to_df(candles: list):
    """[[ts_ms, o, h, l, c, v], ...] → 回测引擎要的 OHLCV DataFrame（utc 索引）。"""
    import pandas as pd
    df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("timestamp")[["open", "high", "low", "close", "volume"]].astype(float)


def _judge_density(trades: int, n_candles: int, executor: str = "") -> dict:
    """在 n_candles 根窗口上按**归一化频率**判定信号密度。

    达标门槛 = `_min_trades_for(n_candles, executor)`（默认 1000 根 → 15 笔、3000 根 → 45 笔；
    `price_action` 按执行器例外取 4/1000 根，见常量注释）。
    同时回传 `trades_per_1000`（实测频率）与 `min_trades_per_1000`（门槛频率），
    让反馈能直接说"你的频率是多少、要求多少"，而不是给一个随窗口漂移的绝对数。
    """
    need = _min_trades_for(n_candles, executor)
    return {"trades": int(trades), "candles": int(n_candles), "min_trades": need,
            "trades_per_1000": round(trades / n_candles * 1000.0, 2) if n_candles else 0.0,
            "min_trades_per_1000": _density_rate_for(executor),
            "passed": int(trades) >= need}


def _measure_signal_density(executor: str, params: dict, candles: list,
                            symbol: str, timeframe: str) -> dict:
    """在最近 _DENSITY_CANDLES 根K线上用执行器真实回测，数成交笔数（同步、CPU 密集）。

    判定用**归一化频率**（笔/1000 根），阈值 `_DENSITY_MIN_TRADES_PER_1000`：
    绝对笔数会随窗口长度漂移，曾让"3000 根只要 5 笔"（=1.67 笔/1000 根）也能过关。

    主窗口 0/少成交时，若有更长历史（>1000 根），用同参数在备选长窗口
    （最多 _DENSITY_ALT_CANDLES 根）重测一次：窗口恰好横盘（如 grid_pct 超出
    该窗口波动导致网格永不触发）不是策略没信号，不该据此误杀区间类设计；
    ⚠️ 备选窗口用**同一个归一化门槛**判定，否则又会退化成"长窗口稀释"。
    备选窗口仍不达标才判不过；其实测频率会留在 alt_* 字段里供反馈引用。

    数据不足时 available=False：没资格据此判定，也不该因此拒绝一个正常设计。
    """
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast

    window = list(candles[-_DENSITY_CANDLES:])
    n_win = len(window)
    base = {"required_candles": _DENSITY_CANDLES, "symbol": symbol, "timeframe": timeframe,
            "min_trades_per_1000": _density_rate_for(executor), "verified": True}
    if n_win < _DENSITY_CANDLES:
        # R3 修复：**「测不了」不等于「过关」**。此前这里直接 passed=True，
        # 于是 K 线不足 1000 根（新上市标的 / 用户指定短历史）时密度门形同不存在，
        # 策略以 active 身份注册。现在照原设计放行注册，但把 verified=False 带出去，
        # 由 design() 降级为 draft（未证明）——与门 2「无法判定 ⇒ overfit_inconclusive」
        # 同一原则：没有证据就标"未证明"，而不是默认无罪。
        return {**base, "available": False, "passed": True, "verified": False, "trades": None,
                "candles": n_win, "min_trades": _min_trades_for(n_win, executor),
                "trades_per_1000": None,
                "reason": f"历史K线仅 {n_win} 根（需 {_DENSITY_CANDLES} 根），跳过信号密度检测"}
    cfg = BacktestConfig(symbol=symbol, timeframe=timeframe, strategy_name=executor,
                         strategy_params=dict(params))
    metrics = (run_backtest_fast(_candles_to_df(window), cfg) or {}).get("metrics") or {}
    trades = int(metrics.get("total_trades") or 0)
    result = {**base, **_judge_density(trades, n_win, executor), "available": True, "reason": ""}

    # 备选长窗口重测（仅主窗口未达标且有更多历史时；回测昂贵，正常达标不白跑）
    if not result["passed"] and len(candles) > _DENSITY_CANDLES:
        alt = list(candles[-_DENSITY_ALT_CANDLES:])
        if len(alt) > n_win:
            try:
                alt_metrics = (run_backtest_fast(_candles_to_df(alt), cfg)
                               or {}).get("metrics") or {}
                alt_j = _judge_density(int(alt_metrics.get("total_trades") or 0), len(alt), executor)
                if alt_j["passed"]:
                    result = {**result, **alt_j, "passed": True,
                              "reason": (f"主窗口({n_win}根)成交 {trades} 笔"
                                         f"（{result['trades_per_1000']} 笔/1000 根）不达标，"
                                         f"备选长窗口({len(alt)}根)成交 {alt_j['trades']} 笔"
                                         f"（{alt_j['trades_per_1000']} 笔/1000 根）达标")}
                else:
                    # 备选窗口也没信号：如实记录实测频率，反馈里给定量依据
                    result = {**result, "alt_candles": len(alt),
                              "alt_trades": alt_j["trades"],
                              "alt_min_trades": alt_j["min_trades"],
                              "alt_trades_per_1000": alt_j["trades_per_1000"]}
            except Exception as e:  # noqa: BLE001
                log.warning("[ai] 密度门备选长窗口重测异常（沿用主窗口判定）: %s", e)
    return result


async def _check_signal_density(executor: str, params: dict, snap: dict,
                                guard_candles: Optional[list] = None) -> dict:
    """信号密度门（异步壳）：回测放后台线程，任何异常都退化为"不拦截"。"""
    candles = guard_candles or snap.get("candles") or []
    symbol = snap.get("symbol", "BTC/USDT")
    timeframe = snap.get("timeframe", "1h")
    try:
        return await asyncio.to_thread(_measure_signal_density, executor, params,
                                       candles, symbol, timeframe)
    except Exception as e:  # noqa: BLE001
        log.warning("[ai] 信号密度检测异常（不拦截，但标记为未证明）: %s", e)
        # R3 修复：仍然不拦截（基础设施抖动不该否掉一个设计），但 verified=False
        # 让它以 draft（未证明）身份注册 —— 此前 passed=True 且无任何标记，
        # 等于"检测炸了"直接升级成"检测通过"。
        return {"available": False, "passed": True, "verified": False, "trades": None,
                "candles": len(candles), "required_candles": _DENSITY_CANDLES,
                "min_trades": _min_trades_for(len(candles), executor),
                "min_trades_per_1000": _density_rate_for(executor),
                "reason": f"检测异常：{e}"}


def _density_feedback(executor: str, params: dict, density: dict) -> str:
    """密度门不达标 → 喂回 AI 的具体修正指令（带实测频率与该执行器的真实旋钮）。

    用**归一化频率**（笔/1000 根）表述：绝对值会随窗口漂移，AI 无法据此判断
    自己离门槛还差多远（"1000 根 7 笔"和"3000 根 11 笔"哪个更差？7/1000 更差）。
    """
    need_rate = density.get("min_trades_per_1000", _DENSITY_MIN_TRADES_PER_1000)
    alt_txt = ""
    if density.get("alt_candles"):
        alt_txt = (f"；备选长窗口 {density.get('alt_candles')} 根上也只有 "
                   f"{density.get('alt_trades')} 笔 = "
                   f"{density.get('alt_trades_per_1000')} 笔/1000 根"
                   "，说明不是「窗口恰好横盘」，而是策略本身几乎不出信号")
    return (
        f"上一版在执行器 {executor} 上，"
        f"最近 {density.get('candles')} 根 {density.get('timeframe')} K线真实回测"
        f"只成交 {density.get('trades')} 笔（{density.get('trades_per_1000')} 笔/1000 根），"
        f"低于注册门槛 {need_rate} 笔/1000 根{alt_txt}，已被系统拒绝注册。\n"
        f"请针对该执行器提高信号频率：{_DENSITY_KNOBS.get(executor, '')}。\n"
        f"上一版参数（需要改动的就是这些）：{json.dumps(params, ensure_ascii=False)}\n"
        "减少 AND 叠加的过滤条件比新增条件更有效；保持逻辑与风控完整。")


# 过拟合回炉（P4-D8）：检测报告喂回 AI 重设计 ============
# 过拟合检测照常判定（verdict/score/PBO 全不动），但"严重过拟合"不再直接放行入库，
# 而是把检测指标与修正方向作为 feedback 喂回 AI 重新设计（降自由度/收敛参数/简化逻辑），
# 最多重试 _OVERFIT_MAX_RETRIES 次；重试用尽仍过拟合才注册打标（P4-D7 兜底，人工可启用）。
_OVERFIT_MAX_RETRIES = 2
# "无法判定"（真实K线上样本外交易 < _OVERFIT_MIN_OOS_TRADES 笔）也回炉一次：
# 统计证据不足不是"放行了事"的理由——让 AI 放宽过滤/降低触发门槛产生足够样本外
# 交易，使过拟合检测有据可判；重试仍不足才打标 overfit_inconclusive 放行（自动接管仍被拦）。
_OVERFIT_MIN_OOS_TRADES = 3   # 与 backtest.overfit._MIN_TRADES_FOR_VERDICT 对齐
_OVERFIT_INCONCLUSIVE_MAX_RETRIES = 1


def _overfit_feedback(executor: str, params: dict, report: dict) -> str:
    """过拟合守卫不达标 → 喂回 AI 的具体修正指令（带检测指标，指向降自由度/收敛参数）。

    区分两类失败：样本外成交偏少（avg<8 笔/折）时的负收益是成交噪声/行情不适配，
    应先提高成交频率（与信号密度门同向）；成交充足仍为负才是真参数过拟合，需收敛自由度。
    """
    flags = (report.get("flags") or [])[:3]
    flag_txt = "；".join(str(f.get("msg", "")) for f in flags) or \
        "样本内收益明显好于样本外（衰减过大），参数过度贴合历史行情"
    avg = report.get("avg_oos_trades")
    if isinstance(avg, (int, float)):
        if avg < 8:
            evidence_txt = (f"样本外平均成交仅 {avg:.1f} 笔/折——成交偏少时负收益多为"
                            "成交噪声/行情不适配，请同时放宽过滤提高每折成交频率"
                            "（与信号密度门同向），成交充足后再谈过拟合")
        else:
            evidence_txt = (f"样本外平均成交 {avg:.1f} 笔/折，成交充足仍为负收益——"
                            "参数过度贴合样本内行情，必须大幅收敛参数自由度")
    else:
        evidence_txt = "样本外成交情况未知"
    return (
        f"上一版在执行器 {executor} 上过拟合检测未通过："
        f"样本内收益 {report.get('is_ret')} vs 样本外 {report.get('oos_ret')}，"
        f"衰减 {report.get('decay')}，PBO 过拟合概率 {report.get('pbo')}，"
        f"评分 {report.get('score')}（{report.get('verdict')}）。\n"
        f"检测提示：{flag_txt}\n"
        f"{evidence_txt}。\n"
        "请针对性修正（这是过拟合检测问题，不是信号密度问题）：\n"
        "1) 大幅降低参数自由度：参数取整、取常规值，不要在 schema 允许范围内挑极端值；\n"
        "2) 收敛参数范围到常见稳健区间（周期、阈值取中间值，避免贴边）；\n"
        "3) 简化逻辑：减少 AND 叠加条件，条件越少越难拟合噪声；\n"
        "4) 以样本外稳健性优先：宁可信号少一点、收益平一点，也要样本外不衰减。\n"
        f"上一版参数（需要改动的就是这些）：{json.dumps(params, ensure_ascii=False)}")


def _inconclusive_feedback(executor: str, params: dict, report: dict) -> str:
    """过拟合守卫"无法判定"（真实K线上样本外交易不足）→ 喂回 AI 的具体修正指令。

    统计证据不足不是放行的理由：让 AI 放宽过滤/降低触发门槛，使样本外能产生
    足够交易，过拟合检测才有据可判；否则策略只能打标"未证明可用"、禁止自动接管。
    """
    from backtest.overfit import _TRADES_EVIDENCE_OK
    return (
        f"上一版在执行器 {executor} 上过拟合检测无法判定："
        f"样本外平均交易仅 {report.get('avg_oos_trades', 0)} 笔"
        f"（低于 {_TRADES_EVIDENCE_OK} 笔证据线，统计证据不足），"
        "策略只能被标为「未证明可用」、禁止自动接管实盘。\n"
        f"请放宽过滤条件或降低触发门槛，让样本外能产生足够成交："
        f"{_DENSITY_KNOBS.get(executor, '')}。\n"
        "宁可信号多一点、收益平一点，也要让检测有据可判；"
        "这是证据充分性问题，不是要求你追求高收益。\n"
        f"上一版参数（需要改动的就是这些）：{json.dumps(params, ensure_ascii=False)}")


async def _guard_ai_strategy(name: str, params: dict, snap: dict,
                             executor: str = "price_action",
                             guard_candles: Optional[list] = None,
                             prior_trials: int = 0) -> Optional[dict]:
    """AI 策略过拟合守卫：用历史数据跑前推验证 + PBO。

    - 数据源：guard_candles（引擎主动拉的足量真实K线）或快照K线。
      合成数据无法让 price_action 产生可靠交易，会导致守卫误判，
      故数据不足时返回"无法判定"而非拦截。
    - executor：AI 策略在执行器上回测（AI 策略本身尚未注册，直接用执行器类）
    - prior_trials：该策略此前已经"试过"的配置数（AI 回炉尝试次数 × 候选数、
      迭代链累积代次等）。进 DSR 的多重检验校正基数——原实现把它固定成候选数(≈9)，
      与真实搜索规模脱钩，会让 DSR 系统性偏乐观。给不出确数时给保守下限。
    返回过拟合报告 dict；无法判定时返回 None（不拦截）。
    """
    from backtest.overfit import OverfitConfig, detect_overfit

    try:
        candles = guard_candles or snap.get("candles") or []
        if len(candles) < 600:
            return {
                "verdict": "无法判定",
                "score": None,
                "data_source": "数据不足",
                "flags": [{"level": "info",
                           "msg": f"历史K线仅 {len(candles)} 根，不足 600 根，过拟合检测跳过。"
                                  "策略落地前建议先用足量历史数据跑过拟合检测。"}],
            }
        df = _candles_to_df(candles)
        timeframe = snap.get("timeframe", "1h")
        cfg = OverfitConfig(symbol=snap.get("symbol", "BTC/USDT"),
                            timeframe=timeframe, n_folds=4, fold_ratio=0.2, min_is_len=200)
        # 用执行器名回测（AI 策略尚未注册，无法用 AI 名）。
        # CSCV/PBO 计算量大（数百次回测），放后台线程避免阻塞主事件循环。
        # neighbor_params=None → 检测器内部按 param_schema 全范围生成固定网格候选。
        report = await asyncio.to_thread(detect_overfit, df, executor, params, cfg,
                                         prior_trials=prior_trials)
        avg_oos_trades = (round(sum(f.oos_trades for f in report.folds) / len(report.folds), 2)
                          if report.folds else 0.0)
        return {
            "verdict": report.verdict, "score": report.score,
            "is_ret": report.is_ret, "oos_ret": report.oos_ret,
            "decay": report.decay, "pbo": report.pbo,
            "oos_sharpe": report.oos_sharpe, "stability": report.stability,
            "flags": report.flags, "n_folds": report.n_folds,
            "avg_oos_trades": avg_oos_trades,
            "data_source": "真实K线",
        }
    except Exception as e:  # noqa: BLE001
        log.warning("[ai] 过拟合守卫跳过: %s", e)
        return None


class StrategyDesigner:
    def __init__(self, client: AIClient, db: Database, bus: EventBus) -> None:
        self._client = client
        self._db = db
        self._bus = bus

    async def _log_design_gate(self, name: str, spec: dict, density: dict) -> None:
        """未过门的设计落一条 OptimizationLog：被拒绝也要可追溯，不当作没发生过。"""
        from core.database import OptimizationLog

        async def _persist() -> None:
            async with self._db.session() as s:
                s.add(OptimizationLog(
                    kind="design_gate",
                    summary=f"[信号密度门拒绝] {name}（executor={spec.get('executor')}）"
                            f"近 {density.get('candles')} 根K线仅 {density.get('trades')} 笔"
                            f"（{density.get('trades_per_1000')} 笔/1000 根），"
                            f"门槛 "
                            f"{density.get('min_trades_per_1000', _DENSITY_MIN_TRADES_PER_1000)}"
                            f" 笔/1000 根（该窗口折算 {density.get('min_trades')} 笔），"
                            f"已重试 {_DENSITY_MAX_RETRIES} 次",
                    suggestion=_DENSITY_KNOBS.get(spec.get("executor"), ""),
                    params_json=json.dumps(spec.get("params") or {}, ensure_ascii=False)))
                await s.commit()
        try:
            # run26 R3：session 使用经主循环调度（worker 跨 loop 连接池安全）
            await _run_on_main(self._db, _persist)
        except Exception as e:  # noqa: BLE001
            log.warning("[ai] 设计门日志写入失败 %s: %s", name, e)

    async def design(self, snap: dict, recent_trades: Optional[list] = None,
                     backtests: Optional[list] = None,
                     guard_candles: Optional[list] = None,
                     strategy_type: str = "",
                     custom_requirement: str = "",
                     baseline_strategy: Optional[str] = None,
                     baseline_params: Optional[dict] = None) -> dict:
        """让 AI 基于行情快照（含 S/R 与价格行为）设计策略。返回策略规格 dict。

        backtests: 历史回测结果摘要，供 AI 参考（避免重蹈覆辙）。
        guard_candles: 用于过拟合守卫的足量历史K线（引擎传入）。
        strategy_type: 用户指定策略类型（trend/breakout/mean_reversion/grid/custom）。
        custom_requirement: 用户自定义设计要求（自由打字）。
        baseline_strategy/baseline_params: 引擎当前活动策略（名+参数），注册前
            在 guard 数据上跑一次同数据对比回测，附加 baseline_comparison，
            让用户看到"新设计 vs 当前正在跑的策略"谁更好，而不是只看孤立的门。

        注册前两道门，都带"回炉重试"（P4-D8），且两门的反馈各自累积注入
        （此前共用单个 feedback 字符串：修好密度又触发过拟合时，过拟合反馈会
        覆盖密度反馈，AI 来回震荡、烧掉全部尝试预算）：
        1) 信号密度门（**归一化频率** ≥15 笔/1000 根；主窗口不达标时用同一门槛在
           备选长窗口重测）：不达标把实测频率喂回 AI 重设计，最多 _DENSITY_MAX_RETRIES
           次；仍不达标不注册（blocked_by_signal_density）。
        2) 过拟合守卫：verdict/score 照判（检测本身不动），但"严重过拟合"不再直接
           放行或一票否决——把检测指标（IS/OOS 收益、衰减、PBO、flags）喂回 AI
           重新设计（降参数自由度、收敛范围、简化逻辑），最多 _OVERFIT_MAX_RETRIES
           次；重试用尽仍过拟合才注册并打标 blocked_by_overfit（P4-D7 兜底：用户可
           手动启用，引擎自动接管门按 verdict 拦截）。
           另：真实K线上样本外交易不足（< _OVERFIT_MIN_OOS_TRADES 笔）导致的
           "无法判定"也回炉一次（让 AI 放宽过滤产生足够样本外交易），重试仍不足
           才打标 overfit_inconclusive 放行（自动接管仍被拦）。
        L2（2026-09-12）：上述两种"未证明"的产物登录时带 status="draft"，
        不参与迭代链父代选择、不进引擎 AI 热更新通道，只在策略库里供人工审阅启用。
        """
        from strategies import register_dynamic, _REGISTRY, _DYNAMIC

        # 策略类型固定执行器；未指定/custom 时让 AI 在目录内自选（前端选项即"默认（AI 自选）"）
        pinned = STRATEGY_TYPE_EXECUTOR.get((strategy_type or "").strip())
        allowed = (pinned,) if pinned else DESIGN_EXECUTORS
        catalog = design_executor_catalog()
        ctx = {
            "param_schema": _REGISTRY[allowed[0]].param_schema,
            "allowed_executors": tuple(allowed),
            "executor_schemas": {e: catalog[e]["param_schema"] for e in allowed},
            # R3：把出厂默认值也交给 client 层——校验重试注入的 fewshot 示例此前**机械取
            # schema 下界**（例如 factor_signal 的 buy=sell=-100，实测该组合 81 笔 / -10.03%），
            # AI 照着"合规示例"抄反而学到一组坏参数。改为优先用默认值（合理基线）。
            "executor_defaults": {e: catalog[e]["defaults"] for e in allowed},
        }
        spec: dict = {}
        density: dict = {}
        feedback_parts: list[str] = []   # 密度门 + 过拟合门 + 无法判定门各自累积，互不覆盖
        density_retries = 0
        overfit_retries = 0
        inconclusive_retries = 0
        max_attempts = (_DENSITY_MAX_RETRIES + _OVERFIT_MAX_RETRIES
                        + _OVERFIT_INCONCLUSIVE_MAX_RETRIES + 1)
        for attempt in range(max_attempts):
            # R3（第 52 批）：长期记忆 —— 把累计失败教训注入本次设计（放在 user 消息末尾，
            # 离 AI 回答最近、权重最高；尽力而为：DB 无 kv 契约时 safe_block 返回空串）
            from ai.lessons import safe_block
            lessons_block = await safe_block(self._db, list(allowed))
            # R4-B：密度门门槛按**钉死的执行器**折算后注入提示词（此前恒写全局 15，
            # 而 price_action 真门槛是 4 ⇒ 提示词把 AI 引导向 4 倍过高的频率设计）
            msgs = design_strategy_messages(
                snap, recent_trades or [], backtests or [],
                strategy_type=strategy_type,
                custom_requirement=custom_requirement,
                executor_catalog={e: catalog[e] for e in allowed},
                feedback="\n\n".join(feedback_parts),
                density_min_per_1000=_density_rate_for(pinned or "") if pinned else None)
            if lessons_block:
                msgs.append({"role": "user", "content": lessons_block})
            result = await self._client.chat_json_validated(
                msgs,
                feature="strategy_design",
                ctx=ctx)
            # 重名护栏：内置名与已注册动态策略名都避让（此前只查 _REGISTRY，
            # 与 _DYNAMIC 重名时 register_dynamic 会静默覆盖既有 AI 策略）
            name = sanitize_name(result.get("name"))
            candidate = name
            clash_n = 0
            while candidate in _REGISTRY or candidate in _DYNAMIC:
                clash_n += 1
                suffix = f"_v{clash_n}"
                candidate = name[:48 - len(suffix)] + suffix
            name = candidate

            executor = resolve_design_executor(strategy_type, str(result.get("executor") or ""))
            strategy_cls = _REGISTRY[executor]
            # 按执行器 schema 校验/限制参数范围，保证可直接执行。
            # R3：复用**同一个实例**跑下面两次 update_params（Pine 回读那次也要走同一条
            # 校验），否则第二遍新建实例会把第一遍的 param_warnings 丢掉。
            _strategy_obj = strategy_cls()
            applied = _strategy_obj.update_params(result.get("params") or {})

            # 提取 AI 生成的 Pine Script v5 代码（若存在，作为"训练好的交易代码"）
            pine_code = result.get("pine_code") or ""
            pine_note = ""
            if pine_code:
                # 关键要求：贴到图表必须画出买卖点。AI 常见产出只有下单语句、零标记，
                # 这里统一兜底补成交标记块（已自带双向标记的代码原样返回）
                from strategies.pine_utils import ensure_trade_markers
                pine_code = ensure_trade_markers(pine_code)
            else:
                # R3：执行器**有等价模板**时不要声称"无图表自动交易代码" —— 读取侧
                # `pine_utils.resolve_pine` 会按模板生成（实测 price_action 能给出 3583 字符
                # 的可用代码），写入侧这句会让 spec 与读取侧自相矛盾（同一策略，
                # 库里说没有代码、详情页却显示代码）。只有"既没 AI 代码、执行器也没模板"
                # 才如实说明无法生成。
                from strategies.pine_utils import PINE_TEMPLATE_EXECUTORS
                pine_note = ("" if executor in PINE_TEMPLATE_EXECUTORS else
                             "AI 未生成 Pine 代码，且该执行器无等价模板，未生成图表代码")
            # 仅 price_action 有与执行器逐参数同源的 input 模板：此时以 Pine 为源回读参数。
            # 其他执行器没有该模板，解析出的键属于 price_action，合并会污染本次参数。
            if pine_code and executor == "price_action":
                from strategies.pine_utils import parse_pine_params
                pine_params = parse_pine_params(pine_code)
                if pine_params:
                    # ⚠️ 优先级是**契约**：price_action 有与执行器逐参数同源的 input 模板，
                    # 此时以 Pine 为源回读参数（Pine 是贴到图表上的"执行真相"，见
                    # tests/test_ai_design_executor.py::test_price_action_still_reads_params_back_from_pine
                    # 与 ::test_gate_measures_the_final_params_not_the_ai_echo——门也必须按
                    # 回读后的最终参数判定）。**不要改成 JSON 优先**。
                    # R3 修复（F4）只做两件不改变优先级的事：
                    #   ① 差异不再静默——AI 的 params 与 Pine 回读值不一致时如实记录
                    #      （提示词要求"变量名照抄"模板，AI 常连模板**默认值**一起抄回来，
                    #       于是它刚调好的参数被换掉而用户毫不知情）；
                    #   ② 提示词侧改为要求 AI 把**自己选定的值**写进 Pine 的 input 默认值，
                    #      让两个通道一致（根因修复，见 ai/prompts.py 的 pine_code 规则）。
                    explicit = set((result.get("params") or {}).keys())
                    conflicts = {k: (applied.get(k), v) for k, v in pine_params.items()
                                 if k in explicit and k in applied and applied[k] != v}
                    if conflicts:
                        _strategy_obj.param_warnings.append(
                            "Pine 代码里的 input 默认值与 params 不一致，已以 Pine 为准（图表代码即执行真相）："
                            + "；".join(f"{k}: 参数={a!r} → Pine={b!r}"
                                        for k, (a, b) in list(conflicts.items())[:6]))
                        log.warning("[ai] 策略 %s 的 Pine 与 params 有 %d 处不一致"
                                    "（以 Pine 为准，差异已记录）: %s",
                                    name, len(conflicts), conflicts)
                    applied = _strategy_obj.update_params({**applied, **pine_params})  # Pine 优先

            # Pine ↔ params 一致性预检（只报告不阻塞）：AI 手写 Pine 常漏 input 声明
            # 或套用别的执行器模板，图上买卖点与本地参数脱节——标记出来供前端提示
            pine_consistency = None
            if pine_code:
                from strategies.pine_utils import check_pine_consistency
                pine_consistency = check_pine_consistency(pine_code, executor, applied)
                if not pine_consistency["ok"] and not pine_note:
                    pine_note = ("Pine 一致性缺口："
                                 + "；".join(pine_consistency["missing"][:4])
                                 + "——图表代码可能未忠实反映全部参数")
                # R3：非模板执行器上，AI 手写的 Pine **无法**与引擎逻辑比对（结构检查只查
                # 版本声明/strategy()/仓位口径）。实测给 dual_ma 配一段 RSI 反转 Pine：
                # 结构检查 ok=True、pine_note 为空，读取侧就把这段 RSI 代码当"本策略的
                # 图表代码"展示（用户会以为那是双均线的买卖点）。迭代通道对同一情形是
                # **明确拒绝**生成代码的（"不套用其他策略模板，避免图上买卖点与真实逻辑
                # 脱节"）——两条通道口径必须一致：这里保留代码，但必须附上免责说明。
                from strategies.pine_utils import PINE_TEMPLATE_EXECUTORS
                if executor not in PINE_TEMPLATE_EXECUTORS:
                    caveat = (f"AI 手写的图表代码：执行器 {executor} 没有逐参数同源的 Pine "
                              f"模板，其买卖点与引擎实际行为没有对应保证（仅供人工参考）")
                    pine_note = f"{pine_note}；{caveat}" if pine_note else caveat

            spec = {
                "name": name,
                "title": result.get("title", "AI 设计策略"),
                "description": result.get("description", ""),
                "logic": result.get("logic", ""),
                "executor": executor,
                # R3：把"这份设计是针对哪个标的/周期做的"记进 spec（此前不记录，
                # 用户事后无从判断它是否为自己选的币设计；evolve 路径早有
                # base_symbol/base_timeframe，设计路径缺这两个字段）。
                "symbol": snap.get("symbol", ""),
                "timeframe": snap.get("timeframe", ""),
                "params": applied,
                "risk_tips": result.get("risk_tips", []),
                "created_by": "ai",
                "pine_code": pine_code,  # 完整 Pine 代码，供前端直接展示
                "pine_note": pine_note,
                "pine_consistency": pine_consistency,
                "design_attempts": attempt + 1,  # 两道门回炉了几版，界面据此说明
                # R3：把"AI 给的参数与最终生效参数不一致"如实带出去（B5 不许静默）
                # —— 未知/错拼键被忽略、越界被钳制、bool 无法解析、跨字段被纠正，
                # 都会在这里留下可展示的一行。此前这些差异全部静默消失。
                "param_warnings": list(getattr(_strategy_obj, "param_warnings", None) or []),
            }
            if spec["param_warnings"]:
                log.warning("[ai] 策略 %s 的参数与 AI 输出不一致（%d 处）：%s",
                            name, len(spec["param_warnings"]),
                            "；".join(spec["param_warnings"][:4]))
            # ---- 门 1：注册前信号密度门（不出信号的策略等于没有策略）----
            density = await _check_signal_density(executor, applied, snap,
                                                  guard_candles=guard_candles)
            spec["signal_density"] = density
            if density.get("verified") is False:
                # R3：**未能完成**密度检测（K线不足 1000 根 / 检测抛异常）≠ 通过。
                # 仍按原设计放行注册（基础设施抖动不该否掉一个设计），但降级为
                # "未证明"的 draft —— 与门 2 的「无法判定 ⇒ overfit_inconclusive」
                # 同一原则。此前这两条路径 passed=True 且不带任何标记 ⇒ active。
                spec["density_unverified"] = True
                log.warning("[ai] 策略 %s 的信号密度**未能验证**（%s）→ 以 draft（未证明）注册，"
                            "不参与迭代父代与自动接管", name, density.get("reason", "证据不足"))
            if not density.get("passed"):
                if density_retries >= _DENSITY_MAX_RETRIES:
                    spec["blocked_by_signal_density"] = True
                    await self._log_design_gate(spec.get("name", ""), spec, density)
                    # R3（第 52 批）：长期记忆 —— 把这次失败变成下次的输入
                    from ai.lessons import safe_record
                    await safe_record(
                        self._db, executor, "density",
                        f"设计因信号密度不足被拒：近 {density.get('candles')} 根仅 "
                        f"{density.get('trades_per_1000')} 笔/1000（门槛 "
                        f"{density.get('min_trades_per_1000')}）。提频旋钮："
                        f"{_DENSITY_KNOBS.get(executor, '见 param_schema')}")
                    log.warning("[ai] 策略 %s 连续 %s 版未达信号密度门槛（近 %s 根K线实测 %s 笔"
                                "= %s 笔/1000 根，需 ≥%s 笔/1000 根），拒绝注册",
                                spec.get("name", ""), _DENSITY_MAX_RETRIES + 1,
                                density.get("candles"), density.get("trades"),
                                density.get("trades_per_1000"),
                                density.get("min_trades_per_1000",
                                             _DENSITY_MIN_TRADES_PER_1000))
                    return spec
                density_retries += 1
                feedback_parts.append(_density_feedback(executor, applied, density))
                log.warning("[ai] 策略 %s 信号密度不足（近 %s 根 %s 笔 = %s 笔/1000 根），"
                            "回炉重设计（第 %s 次）",
                            name, density.get("candles"), density.get("trades"),
                            density.get("trades_per_1000"), density_retries)
                continue

            # ---- 门 2：过拟合守卫（P4-D8 回炉：检测照判，报告喂回 AI 重设计）----
            overfit_report = await _guard_ai_strategy(name, applied, snap, executor=executor,
                                                      guard_candles=guard_candles,
                                                      # 多重检验校正：本次设计已消耗的 AI 尝试数
                                                      prior_trials=attempt)
            if overfit_report:
                spec["overfit"] = overfit_report
            else:
                # R3 修复（F1）：守卫**没跑成**（`_guard_ai_strategy` 内部异常时返回 None）
                # 不等于"通过"。此前这里**没有 else 分支**：零标记 ⇒ status=active，
                # 而且 spec 上连 `overfit` 键都没有 ⇒ 前端整块检测报告不渲染，
                # 用户拿到一个"没有任何检测记录却显示可用"的策略。
                # 与门 1 的「测不了 ⇒ 未证明（draft）」对称补齐。
                # 实测：注入 detect_overfit 异常 → active；纯数据形态同样可触发
                # （末 1000 根之外某个价格非数值 → 门 1 verified+passed、门 2 炸 → active）。
                spec["overfit_unverified"] = True
                log.warning("[ai] 策略 %s 的过拟合守卫**未能完成检测**（异常/数据问题）→ "
                            "以 draft（未证明）注册，不参与迭代父代与自动接管", name)
            if overfit_report and overfit_report.get("verdict") == "疑似过拟合":
                # R3 修复（F2）：**"疑似过拟合"也必须标未证明**。此前只处理"无法判定"
                # 与"严重过拟合"，"疑似过拟合"既不拦也不打草稿 ⇒ 直接 active；
                # 而本仓库另外三处都把同一 verdict 当作"不可用"：
                #   · engine/trading_engine.py:1883 自动接管拦截（注释："若这里放行，
                #     降级就形同虚设"）
                #   · backtest/gap01_assess.py:17 `_FAIL_VERDICTS` 含"疑似过拟合"
                #   · drl/agent.py 拦截自动部署
                # 实测（真实 data/klines.db 3000 根、真实检测器）：真实数据上能注册成
                # active 的 3/3 全是"疑似过拟合"，而引擎对同一 verdict 是拒绝的。
                # 这里**刻意不加重试**（该 verdict 在真实数据上最常见，回炉会白烧预算），
                # 只降级为 draft 交人工判断。
                spec["overfit_suspected"] = True
                # R3（第 52 批）：长期记忆 —— 过拟合是当前唯一瓶颈，必须让 AI 记住姿态
                from ai.lessons import safe_record
                await safe_record(
                    self._db, executor, "overfit",
                    f"过拟合守卫判定『疑似过拟合』（{overfit_report.get('score')} 分），"
                    "被降为 draft：请降低参数自由度 / 收敛参数范围 / 简化逻辑，"
                    "而不是增加过滤后继续放大仓位")
                log.warning("[ai] 策略 %s 过拟合判定『疑似过拟合』（%s 分）→ "
                            "以 draft（未证明）注册，可人工启用", name,
                            overfit_report.get("score"))
            if overfit_report and overfit_report.get("verdict") == "无法判定":
                # 真实K线上样本外交易不足：证据不足不该判策略有罪，但也不是放行了事——
                # 回炉一次让 AI 放宽过滤产生足够样本外交易，检测才有据可判
                data_src = str(overfit_report.get("data_source") or "")
                avg_trades = float(overfit_report.get("avg_oos_trades") or 0)
                if (data_src == "真实K线" and avg_trades < _OVERFIT_MIN_OOS_TRADES
                        and inconclusive_retries < _OVERFIT_INCONCLUSIVE_MAX_RETRIES):
                    inconclusive_retries += 1
                    feedback_parts.append(_inconclusive_feedback(executor, applied, overfit_report))
                    log.warning("[ai] 策略 %s 过拟合无法判定（样本外 %s 笔不足），回炉放宽触发门槛（第 %s 次）",
                                name, avg_trades, inconclusive_retries)
                    continue
                # 仍不足/数据不足（非策略责任）→ 注册照准，但显式标出"未证明可用"：
                # 曾把"无法判定"当静默放行，AI 参数热更新据此接管实盘
                spec["overfit_inconclusive"] = True
                log.warning("[ai] 策略 %s 过拟合守卫无法判定（%s），允许注册但禁止自动接管实盘",
                            name, overfit_report.get("data_source", "证据不足"))
                break
            if overfit_report and overfit_report.get("verdict") == "严重过拟合":
                if overfit_retries < _OVERFIT_MAX_RETRIES:
                    # 回炉：把检测指标喂回 AI，让它降自由度/收敛参数/简化逻辑后重新设计
                    overfit_retries += 1
                    feedback_parts.append(_overfit_feedback(executor, applied, overfit_report))
                    log.warning("[ai] 策略 %s 过拟合未通过（%s 分），回炉重设计（过拟合第 %s/%s 次）",
                                name, overfit_report.get("score"),
                                overfit_retries, _OVERFIT_MAX_RETRIES)
                    continue
                # 重试用尽 → P4-D7 兜底：仍注册，但打标（前端警告 + 引擎自动接管门拦截）
                spec["blocked_by_overfit"] = True
                log.warning("[ai] 策略 %s 过拟合回炉 %s 次仍未通过（%s 分），注册供人工启用（自动接管被拦）",
                            name, _OVERFIT_MAX_RETRIES, overfit_report.get("score"))
            break

        # ---- 与引擎当前策略的同数据对比（让"新设计 vs 正在跑的"可比较）----
        if (baseline_strategy and baseline_params and guard_candles
                and len(guard_candles) >= 200):
            try:
                from backtest.engine import BacktestConfig
                from backtest.fast_engine import run_backtest_fast
                df = _candles_to_df(list(guard_candles))
                new_bt = (run_backtest_fast(df, BacktestConfig(
                    symbol=snap.get("symbol", "BTC/USDT"), timeframe=snap.get("timeframe", "1h"),
                    strategy_name=executor, strategy_params=applied)) or {}).get("metrics") or {}
                base_bt = (run_backtest_fast(df, BacktestConfig(
                    symbol=snap.get("symbol", "BTC/USDT"), timeframe=snap.get("timeframe", "1h"),
                    strategy_name=baseline_strategy, strategy_params=baseline_params))
                    or {}).get("metrics") or {}
                spec["baseline_comparison"] = {
                    "base": {"total_return": base_bt.get("total_return"),
                             "sharpe": base_bt.get("sharpe"),
                             "max_drawdown": base_bt.get("max_drawdown"),
                             "win_rate": base_bt.get("win_rate"),
                             "total_trades": int(base_bt.get("total_trades") or 0)},
                    "new": {"total_return": new_bt.get("total_return"),
                            "sharpe": new_bt.get("sharpe"),
                            "max_drawdown": new_bt.get("max_drawdown"),
                            "win_rate": new_bt.get("win_rate"),
                            "total_trades": int(new_bt.get("total_trades") or 0)},
                    "note": f"同数据（{len(guard_candles)} 根）对比当前引擎策略 {baseline_strategy}",
                }
            except Exception as e:  # noqa: BLE001
                log.warning("[ai] 设计基线对比回测失败（不影响注册）: %s", e)

        # L2：按门的结果定 status（draft = 未证明：过拟合未过 / 证据不足）。
        # 注册仍然发生（用户可见可手动启用），但草稿不再参与迭代链父代选择，
        # 也不再被引擎的 AI 热更新通道采用。
        mark_status(spec)
        # R3-14/15：
        #  · `on_conflict="rename"` 让"查重 + 选名 + 写入"在注册表锁内**原子**完成 ——
        #    此前重名避让是本函数里的 check-then-act（中间隔两次 await），两个并发设计
        #    会选中同一个名字 ⇒ 都注册（后者覆盖前者）+ 都插 DB ⇒
        #    `UNIQUE constraint failed` ⇒ HTTP 500，且注册表 A 版 / DB B 版。
        #  · 注册失败**不要落库**，否则留下"DB 有行、注册表没有"的反向半状态。
        registered_name = register_dynamic(name, spec, on_conflict="rename")
        if not registered_name:
            raise RuntimeError(
                f"策略 {name} 注册被拒（executor={spec.get('executor')!r} 或参数结构非法），"
                "已放弃落库以免留下不一致记录")
        if registered_name != name:
            # 名字被占用而改名：spec 与落库都必须跟着改，否则又变成"注册表叫 A、DB 叫 B"
            log.warning("[ai] 设计出的策略名 %s 已存在，本次以 %s 注册", name, registered_name)
            name = registered_name
            spec["name"] = name

        async def _persist_design() -> None:
            from core.database import AiStrategy
            from sqlalchemy.exc import IntegrityError
            payload = json.dumps(spec, ensure_ascii=False)
            try:
                async with self._db.session() as s:
                    existing = (await s.execute(
                        select(AiStrategy).where(AiStrategy.name == name))).scalar_one_or_none()
                    if existing:
                        existing.spec_json = payload
                    else:
                        s.add(AiStrategy(name=name, spec_json=payload))
                    await s.commit()
            except IntegrityError:
                # 极小概率残留竞态（多 worker / 另一进程同时插同名行）：改成更新，
                # 绝不把 UNIQUE 冲突变成用户看到的 500
                log.warning("[ai] 策略 %s 落库撞唯一约束（并发同名），改为更新既有行", name)
                async with self._db.session() as s2:
                    row = (await s2.execute(
                        select(AiStrategy).where(AiStrategy.name == name))).scalar_one_or_none()
                    if row is not None:
                        row.spec_json = payload
                        await s2.commit()
        # run26 R3：session 使用经主循环调度（worker 跨 loop 连接池安全）
        await _run_on_main(self._db, _persist_design)
        log.info("[ai] 新策略已设计并注册: %s", name)
        return spec
