"""共享撮合内核：双回测引擎（事件引擎 / 向量引擎）共用的逐K线撮合逻辑。

此前 backtest/engine.py 与 backtest/fast_engine.py 各维护一份几乎相同的
撮合循环（pending_signal → 限价单模拟 → FIFO 记账 → on_fill → 期末强制平仓），
任何撮合逻辑改动都要改两处、极易分叉。此处抽成单一事实来源，两个引擎只负责
"指标预计算方式 / 进度回调 / 是否记录买入成交"等外围差异。
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from core.contract import (
    funding_payment,
    initial_margin,
    is_liquidated,
    liquidation_price,
    MarginSpec,
)
from indicators.vectorized import snapshot_at
from strategies.base import Signal, Strategy

log = logging.getLogger(__name__)

# 限价单挂单最多尝试的K线数（超时取消）
_LIMIT_MAX_TRIES = 3

# 保证金校验的相对容差：全仓 all-in 时"初始保证金 == 可用权益"是合法边界，
# 但 qty=equity×lev/price 再乘回 price 会有末位浮点误差（10000 vs 10000.000000000002），
# 不加容差会把合法的满仓单误判为保证金不足。
_MARGIN_EPS = 1e-9

#: 合约统计键（写进回测 metrics；现货语义下全为 0，属于纯增量）
CONTRACT_METRIC_KEYS = ("liquidations", "rejected_margin", "margin_used_peak", "funding_paid")


from engine.fill_quality import (  # noqa: E402
    new_fill_counters,
    record_fill,
    record_limit_expired,
    summarize as summarize_fill_quality,
)


def _order_fee_rate(cfg, sig: Signal) -> float:
    """按订单类型选择费率：限价单（maker）用 maker_fee_rate，市价单用 taker_fee_rate。

    兼容旧配置：maker/taker 未显式设置时退回 cfg.fee_rate（单一费率口径）。
    """
    if getattr(sig, "order_type", None) == "limit":
        maker = getattr(cfg, "maker_fee_rate", None)
        fee = float(maker) if maker is not None else float(cfg.fee_rate)
    else:
        taker = getattr(cfg, "taker_fee_rate", None)
        fee = float(taker) if taker is not None else float(cfg.fee_rate)
    # P0-BUGFIX：内核层非负夹取——负费率等于凭空生钱，且 fee=-1 会让
    # 买入夹取的 cash/(fill_price*(1+fee_rate)) 分母为 0 → ZeroDivisionError。
    # API 层已用 ge=0 拦截，此处是绕过 API 直接构造 BacktestConfig 时的纵深防御。
    return max(fee, 0.0)


def _safe_slip(cfg) -> float:
    """P0-BUGFIX：内核层非负滑点夹取——负滑点会让买入成交价低于市价（凭空生钱），
    卖出成交价高于市价。API 层已用 ge=0 拦截，此处为纵深防御。"""
    return max(float(getattr(cfg, "slippage", 0.0) or 0.0), 0.0)


def _margin_spec(cfg) -> MarginSpec:
    """从回测配置解析合约口径（**唯一入口**，字段缺失/非法时退化为现货语义）。

    只做字段搬运与兜底，不在内核里复制任何保证金/强平公式——那些全在
    core/contract.py（跨模块单一真源）。
    """
    return MarginSpec(
        leverage=float(getattr(cfg, "leverage", 1.0) or 1.0),
        margin_mode=str(getattr(cfg, "margin_mode", "cross") or "cross"),
        maint_margin_rate=float(getattr(cfg, "maint_margin_rate", 0.005) or 0.005),
    )


def _contract_enabled(cfg, spec: MarginSpec) -> bool:
    """是否启用合约口径（保证金/强平）。

    现货语义（leverage==1 且 contract_short==False）必须**完全关闭**，这是向后
    兼容硬要求：任何额外校验都可能改变既有回测结果（逐位一致）。
    """
    return bool(spec.is_contract or getattr(cfg, "contract_short", False))


def _reject_margin(counters: Optional[dict]) -> None:
    if counters is not None:
        counters["rejected_margin"] = int(counters.get("rejected_margin", 0)) + 1


def _margin_allows(cfg, spec: MarginSpec, counters: Optional[dict], *,
                   cash: float, position: float, fill_price: float,
                   add_qty: float) -> bool:
    """开仓/加仓的保证金校验：初始保证金 ≤ 可用权益，且可用权益必须为正。

    仅用于**放大敞口**的方向（买开多 / 卖开空）；平仓侧永不受限（否则亏损仓位
    会被锁死无法止损）。保证金额度来自 core.contract.initial_margin，
    可用权益 = cash + position×fill_price（成交时点的账户权益）。
    """
    if not _contract_enabled(cfg, spec):
        return True
    equity = float(cash) + float(position) * float(fill_price)
    if equity <= 0:
        # 负/零可用权益一律禁止开仓（禁止"借钱补仓"把账户做成负权益）
        _reject_margin(counters)
        return False
    notional = abs(float(position) + float(add_qty)) * float(fill_price)
    required = initial_margin(notional, spec)
    if required > equity * (1.0 + _MARGIN_EPS):
        _reject_margin(counters)
        return False
    return True


def _avg_entry(lots: list[tuple[float, float, int]]) -> Optional[float]:
    """FIFO lots 的加权平均建仓价；无仓位返回 None。"""
    total_qty = sum(float(q) for q, _p, _i in lots)
    if total_qty <= 0:
        return None
    return sum(float(q) * float(p) for q, p, _i in lots) / total_qty


def stamp_contract_metrics(metrics: dict, result: dict) -> dict:
    """把共享撮合内核的合约统计写进 metrics（事件引擎/向量引擎共用，口径一致）。

    这些键是**纯增量**：现货语义（leverage==1 且 contract_short==False）下恒为 0，
    既有键名/数值一律不变（向后兼容硬要求）。
    """
    for k in CONTRACT_METRIC_KEYS:
        v = result.get(k, 0.0)
        if k in ("liquidations", "rejected_margin"):
            metrics[k] = int(v or 0)
        else:
            metrics[k] = round(float(v or 0.0), 6)
    return metrics


def _limit_fill_ratio(cfg, sig: Signal, low: float, high: float) -> tuple[float, float]:
    """限价单模拟（partial/probabilistic 模式）：返回 (fill_price, fill_ratio)。

    未触及返回 fill_ratio=0（由调用方决定是否重挂）。
    """
    lp = float(sig.limit_price)
    if sig.side == "buy":
        # 买单市价 ≤ 限价时成交：bar 内可成交区 = [low, lp]
        if low <= lp <= high:
            fill_price = lp
            fill_ratio = float(lp - low) / (high - low + 1e-12) if high > low else 1.0
        else:
            fill_price = lp
            fill_ratio = 0.0
    else:
        # 卖单市价 ≥ 限价时成交：bar 内可成交区 = [lp, high]
        if low <= lp <= high:
            fill_price = lp
            fill_ratio = float(high - lp) / (high - low + 1e-12) if high > low else 1.0
        else:
            fill_price = lp
            fill_ratio = 0.0
    # 队列惩罚（2026-10-22 item 2）：本模型假设"价格碰到限价就成交"，**没有队列**。
    # 真实交易所里你的单排在队列中，只有市场主动单穿过你的价位、吃掉前面的量
    # 之后才成交 ⇒ 真实成交率低于本模型。
    # queue_penalty ∈ [0,1]：0=关闭（保持旧行为），>0 时成交比例再乘队列因子。
    # 真实校准需 testnet 实测（engine/maker_probe.py）。
    qp = float(getattr(cfg, "queue_penalty", 0.0) or 0.0)
    if qp > 0.0 and fill_ratio > 0.0:
        # 触价深度越浅 ⇒ 你越靠队列后面 ⇒ 这次能吃到的份额越少
        depth = min(1.0, max(0.0, fill_ratio))
        queue_factor = 1.0 - qp * (1.0 - depth)
        fill_ratio = fill_ratio * max(0.0, queue_factor)
    return fill_price, fill_ratio


def _execute_fill(cfg, sig: Signal, fill_price: float, symbol: str,
                  ts: str, cash: float, position: float,
                  lots: list[tuple[float, float, int]],
                  trades: list[dict], strategy: Strategy,
                  record_buy_trade: bool, bar_volume: float = 0.0,
                  entry_i: int = -1, exit_i: int = -1,
                  stats: Optional[dict] = None,
                  ref_price: Optional[float] = None,
                  counters: Optional[dict] = None) -> tuple[bool, float, float, Optional[dict]]:
    """执行一笔成交（买入/卖出）。返回 (filled, cash, position, trade_for_progress)。

    - filled: 是否实际成交（供 on_fill 回调与进度展示）
    - trade_for_progress: 进度回调用的成交 dict（fast_engine 记录买入成交；
      engine 不记录买入，仅返回卖出成交）
    - lots: (qty, price, entry_i) 三元组，entry_i 为建仓K线序号（持仓时长统计）
    - bar_volume: 当前K线成交量；cfg.participation_rate>0 时买入数量受
      volume×participation_rate 上限约束（流动性约束，避免全量成交失真）
    - exit_i: 当前K线序号（卖出时写入，供持仓时长统计）
    - stats: 可选统计累加器（P1-6）：stats["traded_notional"] 累计成交额、
      stats["total_fees"] 累计手续费。与 record_buy_trade 无关，保证 engine
      （不记录买单）也能统计换手与成本。
    - counters: 可选合约统计累加器（2026-10）：开仓/加仓保证金不足时累加
      counters["rejected_margin"] 并拒绝该笔（现货语义下永不触发）。
    """
    filled = False
    trade_for_progress: Optional[dict] = None
    fee_rate = _order_fee_rate(cfg, sig)
    short_ok = bool(getattr(cfg, "contract_short", False))
    if sig.side == "buy":
        # ---- 买入 / 平空（contract_short 时 position<0 的 buy 是回补空头） ----
        if short_ok and position < 0:
            # 平空：买入 qty 回补，FIFO 反向摊销（空头 lots 存 (qty, price, i)）
            qty = sig.qty if sig.qty else abs(position)
            qty = min(qty, abs(position))
            cost = qty * fill_price
            fee = cost * fee_rate
            cash -= cost + fee
            position += qty
            # 空头 lots 摊销（开空时 cash 收 proceeds 存入 lots 的价差）
            remaining = qty
            cost_basis = 0.0
            first_entry_i = -1
            while remaining > 1e-12 and lots:
                lot_qty, lot_price, lot_entry_i = lots[0]
                take = min(lot_qty, remaining)
                cost_basis += take * lot_price
                if first_entry_i < 0:
                    first_entry_i = lot_entry_i
                remaining -= take
                if take >= lot_qty - 1e-12:
                    lots.pop(0)
                else:
                    lots[0] = (lot_qty - take, lot_price, lot_entry_i)
            pnl = cost_basis - qty * fill_price - fee  # 空头盈亏：卖价-买回价
            if stats is not None:
                stats["traded_notional"] += qty * fill_price
                stats["total_fees"] += fee
            filled = True
            # 平空是平仓语义（同 sell），必须记录（既有 sell 分支在 231 行 append；
            # buy 分支仅现货买入由调用方按 record_buy_trade 记录，平空不走该路径）
            trade_for_progress = {
                "ts": ts, "symbol": symbol, "side": "buy", "price": round(fill_price, 6),
                "qty": round(qty, 8), "fee": round(fee, 6), "pnl": round(pnl, 6),
                "close_short": True,  # R4-D：显式标记平空，否则指标层无法把它与普通买单区分
                "reason": sig.reason, "entry_i": first_entry_i if first_entry_i >= 0 else max(entry_i, 0),
                "exit_i": max(exit_i, 0),
                "slippage": round((fill_price - ref_price) / ref_price, 6) if ref_price else None,
            }
            trades.append(trade_for_progress)
        elif cash > 0 or (float(getattr(cfg, "leverage", 1.0) or 1.0) > 1.0 and sig.qty):
            # R4-G：杠杆模式（lev>1）且显式 qty 时允许现金负债加仓（借入买入，见下方注释）；
            # 无显式 qty 时 qty 由现金×杠杆算出，现金<=0 自然为负 ⇒ 下方 `if qty > 0` 兜底不成交。
            if sig.qty:
                qty = sig.qty
            else:
                # 2026-10 杠杆支持：leverage>1 时按现金×size_pct×leverage 计算名义
                # 仓位（研究口径，等比例放大持仓与盈亏；liquidation 建模待实盘）。
                lev = float(getattr(cfg, "leverage", 1.0) or 1.0)
                qty = cash * sig.size_pct * lev / fill_price
            # 流动性约束：成交量参与率（participation_rate=0 时不限制，保持旧行为）
            participation = getattr(cfg, "participation_rate", 0.0) or 0.0
            if participation > 0 and bar_volume > 0:
                qty = min(qty, bar_volume * participation)
            lev = float(getattr(cfg, "leverage", 1.0) or 1.0)
            if lev <= 1.0:
                # 现货（无杠杆）：买入量受现金余额约束（全额支付）
                qty = min(qty, cash / (fill_price * (1 + fee_rate)))
            # 杠杆（lev>1）：跳过现金上限＝允许现金负债（借入买入，研究口径）。
            # equity=cash+position×price 恒等于 初始现金+P&L，最终权益仍正确；
            # 保证金追缴/爆仓建模见下方强平段（2026-10 已接入 core/contract.py）。
            # 2026-10 合约保证金：买开/加多属于放大敞口，必须先校验初始保证金；
            # 不足则整笔拒绝（现金/仓位/lots 均不变），计入 rejected_margin。
            if qty > 0 and not _margin_allows(
                    cfg, _margin_spec(cfg), counters, cash=cash, position=position,
                    fill_price=fill_price, add_qty=qty):
                return False, cash, position, None
            if qty > 0:
                cost = qty * fill_price
                fee = cost * fee_rate
                cash -= cost + fee
                position += qty
                lots.append((qty, fill_price, max(entry_i, 0)))
                if stats is not None:
                    stats["traded_notional"] += qty * fill_price
                    stats["total_fees"] += fee
                filled = True
                if record_buy_trade:
                    trade_for_progress = {
                        "ts": ts, "symbol": symbol, "side": "buy",
                        "price": round(fill_price, 6), "qty": round(qty, 8),
                        "fee": round(fee, 6), "pnl": 0.0, "reason": sig.reason,
                        "entry_i": max(entry_i, 0),
                        # C-① 滑点统计：不利幅度（正=不利）：买入太贵
                        "slippage": round((fill_price - ref_price) / ref_price, 6)
                        if ref_price else None,
                    }
    elif sig.side == "sell" and (position > 0 or (short_ok and position == 0)):
        # ---- 平多 / 开空（contract_short 时 position==0 的 sell 是开空） ----
        # 2026-10-23 P0：**平仓意图**的卖单在无持仓时**不得**变成开空。
        # 此前 `qty = sig.qty if sig.qty else <按 size_pct 算仓位>` 会把
        # qty=0 的止损/止盈单变成**巨额开空**（实测：空仓止损 ⇒ 开出 166 BTC
        # 空头；逐根 K 线放大 ⇒ 权益几何爆炸）。
        # 判别：**显式给了 qty 但 <= 0** ⇒ 平仓意图（无仓可平 ⇒ 不成交）；
        # **完全没给 qty**（None，靠 size_pct 定仓）⇒ 开仓意图 ⇒ 正常开空。
        if position == 0 and sig.qty is not None and float(sig.qty) <= 0:
            return False, cash, position, None
        if position > 0:
            # 平多：卖出现有持仓（FIFO 摊销）
            qty = sig.qty if sig.qty else position
            qty = min(qty, position)
            proceeds = qty * fill_price
            fee = proceeds * fee_rate
            remaining = qty
            cost_basis = 0.0
            first_entry_i = -1
            while remaining > 1e-12 and lots:
                lot_qty, lot_price, lot_entry_i = lots[0]
                take = min(lot_qty, remaining)
                cost_basis += take * lot_price
                if first_entry_i < 0:
                    first_entry_i = lot_entry_i
                remaining -= take
                if take >= lot_qty - 1e-12:
                    lots.pop(0)
                else:
                    lots[0] = (lot_qty - take, lot_price, lot_entry_i)
            pnl = qty * fill_price - cost_basis - fee
            cash += proceeds - fee
            position -= qty
        else:
            # 开空：position==0 时卖出开空（contract_short 开关启用）
            lev = float(getattr(cfg, "leverage", 1.0) or 1.0)
            qty = sig.qty if sig.qty else (cash * sig.size_pct * lev / fill_price)
            participation = getattr(cfg, "participation_rate", 0.0) or 0.0
            if participation > 0 and bar_volume > 0:
                qty = min(qty, bar_volume * participation)
            # 2026-10 合约保证金：卖开空同样要先校验初始保证金（现货语义下跳过，
            # 保持旧行为逐位不变）；不足则整笔拒绝并计入 rejected_margin。
            if qty > 0 and not _margin_allows(
                    cfg, _margin_spec(cfg), counters, cash=cash, position=position,
                    fill_price=fill_price, add_qty=-qty):
                return False, cash, position, None
            proceeds = qty * fill_price
            fee = proceeds * fee_rate
            cash += proceeds - fee  # 卖出收现金（保证金）
            position -= qty        # 负仓位 = 空头
            lots.append((qty, fill_price, max(entry_i, 0)))  # 空头 lots
            pnl = 0.0
            # 2026-10 bug 搜查修复 R3：cost_basis 置为开空金额（=qty×开空价），
            # 否则成交记录 entry_price=cost_basis/qty=0.0——F-⑤"平均建仓价"
            # 对开空轮显示 0（平多/平空都有真实均价）。该值仅展示元数据；
            # 与 FIFO 空头 lot_price（开空价）同源，语义一致。
            cost_basis = qty * fill_price
            first_entry_i = max(entry_i, 0)
        if stats is not None:
            stats["traded_notional"] += qty * fill_price
            stats["total_fees"] += fee
        trade_for_progress = {
            "ts": ts, "symbol": symbol, "side": "sell",
            "price": round(fill_price, 6), "qty": round(qty, 8),
            "fee": round(fee, 6), "pnl": round(pnl, 6), "reason": sig.reason,
            "entry_i": first_entry_i if first_entry_i >= 0 else max(entry_i, 0),
            "exit_i": max(exit_i, 0),
            # F-⑤（2026-09-24）：成交明细增强——平均建仓价（FIFO 摊销）+ 持仓周期（根K线）
            "entry_price": round(cost_basis / qty, 6) if qty > 0 else None,
            "hold_bars": (max(exit_i, 0) - first_entry_i)
            if (first_entry_i >= 0 and max(exit_i, 0) >= first_entry_i) else None,
            # C-① 滑点统计：不利幅度（正=不利）：卖出太便宜
            "slippage": round((ref_price - fill_price) / ref_price, 6)
            if ref_price else None,
        }
        trades.append(trade_for_progress)
        filled = True
    return filled, cash, position, trade_for_progress


def run_matching_loop(
    *,
    data: pd.DataFrame,
    cfg,
    strategy: Strategy,
    closes: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    series: dict[str, Any],
    need_sr: bool,
    sr_series: Optional[list] = None,
    pa_series: Optional[list] = None,
    volumes: Optional[np.ndarray] = None,
    record_buy_trades: bool = False,
    on_progress: Optional[Callable[[int, int, dict, Optional[dict]], None]] = None,
) -> dict:
    """逐K线撮合主循环（单一事实来源）。

    参数：
        volumes: 成交量序列（可选；参与率约束 cfg.participation_rate>0 时需要）
        record_buy_trades: fast_engine 为展示进度会记录买入成交 dict（仅用于
            on_progress，不参与 metrics 计算）；engine 不记录买入，保持原行为。
        on_progress: 进度回调 on_progress(i, n, ctx, trade)（fast_engine 使用）。
    返回 {cash, position, lots, equity_curve, trades, pending_state...} 供外层收尾。
    """
    n = len(closes)
    symbol = cfg.symbol
    cash = cfg.start_cash
    position = 0.0
    lots: list[tuple[float, float, int]] = []  # [(qty, price, entry_i)]
    equity_curve: list[float] = []
    trades: list[dict] = []
    # 前视偏差防护：信号在第 i 根K线收盘后产生，必须在下一根（i+1）开盘成交
    pending_signal: Optional[Signal] = None
    # 该挂单已尝试的K线数，与 pending_signal 同生命周期（实盘引擎的
    # _pending_signal=(sig, tries) 同构）。此前用 id(sig) 做旁路字典的键：
    # Signal 被回收后地址会被 Python 复用给新信号，新挂单于是继承旧单的
    # 超时次数、第一根未触及就被判超时取消，且字典只增不减。
    pending_tries = 0
    # P0-1：intrabar 止损/止盈触价建模（策略声明 protective_levels 时生效）
    intrabar_stops = bool(getattr(cfg, "intrabar_stops", False))
    # P0-3：每根K线按持仓价值收取的资金费率（永续合约，默认 0 关闭）
    funding_rate = float(getattr(cfg, "funding_rate", 0.0) or 0.0)
    # 2026-10 真实资金费历史：序列按 bar 时间对齐（ffill），逐次结算取当期费率
    _fund_series_raw = getattr(cfg, "funding_series", None)
    _fund_arr = None
    if _fund_series_raw is not None:
        try:
            _fs = _fund_series_raw
            if hasattr(_fs, "reindex"):
                # 2026-10 时区归一化：行情索引常为 tz-aware(UTC)，而资金费序列
                # 由 ms 时间戳构造多为 tz-naive —— 直接 reindex 会 TypeError
                # （Invalid comparison between dtype=datetime64[ms, UTC] and Timestamp）。
                _sidx, _didx = getattr(_fs, "index", None), data.index
                _s_tz = getattr(_sidx, "tz", None)
                _d_tz = getattr(_didx, "tz", None)
                if _sidx is not None and _s_tz is None and _d_tz is not None:
                    _fs = _fs.copy()
                    _fs.index = _sidx.tz_localize(_d_tz)
                elif _sidx is not None and _s_tz is not None and _d_tz is None:
                    _fs = _fs.copy()
                    _fs.index = _sidx.tz_convert("UTC").tz_localize(None)
                _fund_arr = (_fs.reindex(_didx, method="ffill").fillna(0.0)
                             .to_numpy(dtype=float))
            else:
                _fund_arr = (__import__("pandas").Series(_fund_series_raw, index=data.index)
                             .fillna(0.0).to_numpy(dtype=float))
        except Exception:  # noqa: BLE001
            _fund_arr = None
    # P1-6 换手/成本统计（_execute_fill 内部无条件累计，与 record_buy_trade 无关）
    stats: dict = {"traded_notional": 0.0, "total_fees": 0.0}
    # 2026-10 合约口径：保证金/强平/资金费全部走 core/contract.py（单一真源）。
    # 现货语义（leverage==1 且 contract_short==False）下 _contract_enabled 为假，
    # 所有新增分支都不执行 ⇒ 输出与改造前逐位一致。
    spec = _margin_spec(cfg)
    counters: dict = {"liquidations": 0, "rejected_margin": 0,
                      "margin_used_peak": 0.0, "funding_paid": 0.0}
    # 2026-10-22（item 2）：成交质量统计（maker/taker 占比、限价成交比例、挂单超时率）
    counters.update(new_fill_counters())
    _contract = _contract_enabled(cfg, spec)
    _liquidate_on_break = bool(getattr(cfg, "liquidate_on_break", True))

    def _emit_intrabar_exit(ctx: dict, trigger_price: float, reason: str,
                            bar_volume: float) -> Optional[dict]:
        """盘中触价卖出（long 持仓的止损/止盈），返回 trade dict 或 None。"""
        nonlocal cash, position
        fill_price = float(trigger_price) * (1 - _safe_slip(cfg))
        # 2026-10-23 P0：**止损价不得高于市价**。
        # 撮合内核只判 `lows[i] <= stop` 就按 stop 价成交，**不检查 stop 是否
        # 已高于市价**。于是当止损位（按旧锚点算）高于当前市价时，
        # 成交价高于市价 ⇒ 变成"在高点卖出"的假盈利 ⇒ 逐根 K 线复利放大
        # （实测 BTC/USDT 1h light：终值 4.27e8 / +41850%，
        #   而 profit_factor 仅 1.0992 —— 策略其实接近盈亏平衡）。
        # 仓库早已记录同一病灶：strategies/ai_trading.py::AIGridStrategy
        # .protective_levels 的注释（"自省实测 +96295%"）。
        # 正确语义：止损位在市价之上 ⇒ 市价已经击穿它 ⇒ 应按**市价**成交
        # （跳空/击穿场景），而不是按一个已不可能到达的止损价成交。
        # 上界必须是**当根 K 线的最高价**：止损在当根内触发，成交价不得
        # 高于该根的最高价（成交必须发生在 K 线区间内）。
        # 用 ctx["price"]（上一根收盘价）做上界是不够的 —— 当根若高开，
        # 止损位仍可能高于当根最高价（实测 91.04 > high 90.59）。
        _bar_high = float(highs[i]) if i < len(highs) else 0.0
        if _bar_high > 0 and fill_price > _bar_high:
            fill_price = _bar_high * (1 - _safe_slip(cfg))
        sig = Signal(symbol, "sell", qty=position, strategy=strategy.name, reason=reason)
        filled, cash, position, trade = _execute_fill(
            cfg, sig, fill_price, symbol, data.index[i].isoformat(),
            cash, position, lots, trades, strategy,
            record_buy_trade=record_buy_trades, bar_volume=bar_volume,
            entry_i=i, exit_i=i, stats=stats, ref_price=trigger_price,
            counters=counters)
        if filled:
            strategy.on_fill(symbol, "sell", fill_price)
            return trade
        return None

    # R8：资金费结算时间戳（上上次/上次 8h 边界；None=首个有持仓的K线起点）
    _last_fund_ts: object = None
    for i in range(n):
        price_open, price_close = float(opens[i]), float(closes[i])
        bar_volume = float(volumes[i]) if volumes is not None else 0.0
        ind = snapshot_at(series, i)
        if need_sr:
            ind["sr"] = sr_series[i]  # type: ignore[index]
            ind["pa"] = pa_series[i]  # type: ignore[index]

        # 1) 若上一根收盘产生了信号，用当前K线开盘价成交（叠加滑点）
        trade_for_progress: Optional[dict] = None
        if pending_signal is not None:
            sig = pending_signal
            # 2026-10-22：限价成交比例（partial 模型下 <1 = 部分成交）；默认全成
            _limit_ratio_used = [1.0]
            tries = pending_tries
            pending_signal = None
            pending_tries = 0
            fill_price = price_open * (1 + _safe_slip(cfg)) if sig.side == "buy" else price_open * (1 - _safe_slip(cfg))
            skip_fill = False
            # ---- 限价单模拟（partial/probabilistic 模式） ----
            if (cfg.limit_order_model in ("partial", "probabilistic")
                    and getattr(sig, "order_type", None) == "limit"
                    and getattr(sig, "limit_price", None) is not None):
                fill_price, fill_ratio = _limit_fill_ratio(cfg, sig, float(lows[i]), float(highs[i]))
                # 2026-10-22：成交比例在限价分支内算出（partial 模型下 <1 = 部分成交），
                # 供成交统计使用；非限价单保持 1.0。
                _limit_ratio_used[0] = float(fill_ratio)
                record_limit_expired(counters)
                if fill_ratio <= 0:
                    # 未触及：挂单最多 3 根K线（超时取消），本根不成交但仍正常推进
                    tries += 1
                    if tries < _LIMIT_MAX_TRIES:
                        pending_signal = sig  # 重新放回，下一根重试
                        pending_tries = tries
                    skip_fill = True
                else:
                    # 触及成交：按 fill_ratio 部分成交
                    # P1-BUGFIX（平仓信号被静默吞掉）：部分成交的"基础数量"必须按
                    # 方向取基数。卖出曾一律用 `cash * size_pct / fill_price` ——
                    # 全仓买入后 cash≈0，卖出量被算成 ≈0，_execute_fill 里
                    # `if qty > 0` 为假 → 不成交、不平仓、平仓信号被丢弃
                    # （持仓留到期末强平）。卖出基数取 position，与 _execute_fill
                    # 卖出分支的 `qty = sig.qty or position` 同口径。
                    if sig.qty:
                        qty_total = sig.qty
                    elif sig.side == "sell":
                        qty_total = position
                    else:
                        qty_total = cash * sig.size_pct / fill_price
                    sig.qty = qty_total * fill_ratio
            # ---- 限价单结束 ----
            if not skip_fill:
                # C-① 滑点参考价：限价触及成交以 limit_price 为参考（成交偏离限价
                # 即滑点），市价口径以信号触发后下一根开盘价为参考。
                _is_limit_fill = (cfg.limit_order_model in ("partial", "probabilistic")
                                  and getattr(sig, "order_type", None) == "limit"
                                  and getattr(sig, "limit_price", None) is not None)
                ref_price = sig.limit_price if _is_limit_fill else price_open
                filled, cash, position, trade_for_progress = _execute_fill(
                    cfg, sig, fill_price, symbol, data.index[i].isoformat(),
                    cash, position, lots, trades, strategy,
                    record_buy_trade=record_buy_trades, bar_volume=bar_volume,
                    entry_i=i, exit_i=i, stats=stats, ref_price=ref_price,
                    counters=counters)
                # 只有实际成交才回调，避免"假成交"污染策略状态
                if filled:
                    strategy.on_fill(symbol, sig.side, fill_price)
                    # 2026-10-22（item 2）：成交质量统计——按订单类型归类，
                    # 并记录限价单的成交比例（partial 模型下 <1 表示部分成交）
                    _ot = getattr(sig, "order_type", "market")
                    record_fill(
                        counters, order_type=_ot,
                        fill_ratio=(float(_limit_ratio_used[0]) if _ot == "limit" else 1.0),
                        notional=abs(float(sig.qty or 0.0)) * float(fill_price),
                        maker_fee=getattr(cfg, "maker_fee_rate", None),
                        taker_fee=getattr(cfg, "taker_fee_rate", None))

        # 1.5) P0-1 intrabar 止损/止盈触价：持仓中且策略声明保护位时，
        #      用当前K线 high/low 判断是否盘中触及（收盘价判断会漏掉盘中触发）。
        # 2026-10 A1 前视修复：保护位必须只由**第 i 根开盘前已知**的信息决定。
        # 此前这里传的是当根 price_close=closes[i] 与 snapshot_at(series, i)——两者都要等
        # 第 i 根**收盘**才存在——却拿去和同为第 i 根、但盘中早已发生的 lows[i]/highs[i]
        # 比较并以该价位成交 ⇒「盘中触价」的成交与否/成交价含当根收盘信息。实证：
        # 同一根 open=100/high=110/low=99.45 下只改 close（101 → 109.5），
        # 前者盘中成交 @99.50495、后者完全不触发；price_action 的
        # sr_dist=(price-support)/price 直接吃当根收盘。
        # 改为传第 i-1 根的收盘/极值/指标快照（第 i 根开盘前即已知）。
        # 触发判据仍用当根 lows[i]/highs[i]（盘中路径本身是因果的），
        # 成交价仍由触价位决定（_emit_intrabar_exit 不使用 ctx 的价格）。
        _pending_sell = pending_signal is not None and getattr(
            pending_signal, "side", "") == "sell"
        if intrabar_stops and position > 0 and not _pending_sell and i > 0:
            # R4-G：挂单在途**不再整体禁用**保护性止损 —— 只有"平仓侧"挂单（sell）才跳过，
            # 加仓买单挂单不应当让现有持仓的保护位在崩盘K线上失效（此前 not pending_signal
            # 一刀切：任何挂单（含与持仓无关的买单）都让止损止盈停摆至多 _LIMIT_MAX_TRIES 根）。
            ctx_now = {
                "symbol": symbol, "price": float(closes[i - 1]), "position": position,
                "cash": cash, "indicators": snapshot_at(series, i - 1),
                "timeframe": cfg.timeframe,
                "high": float(highs[i - 1]), "low": float(lows[i - 1]),
            }
            try:
                levels = strategy.protective_levels(ctx_now)
            except Exception:  # noqa: BLE001
                levels = None
            if levels:
                stop = levels.get("stop")
                take_profit = levels.get("take_profit")
                # 保守次序：若同根K线既触及止损又触及止盈，先按止损处理（悲观）
                if stop is not None and float(lows[i]) <= float(stop):
                    trade_for_progress = _emit_intrabar_exit(ctx_now, float(stop), "盘中触价止损", bar_volume)
                elif take_profit is not None and float(highs[i]) >= float(take_profit):
                    trade_for_progress = _emit_intrabar_exit(ctx_now, float(take_profit), "盘中触价止盈", bar_volume)

        # 1.6) 2026-10 合约强平（成交后、按当根 high/low 判定）。
        # 口径：强平价唯一由 core/contract.liquidation_price 计算——注意该函数的
        # 公式是 `cash + qty*(p-entry) = |qty|*p*mmr`，其 `cash` 参数是**建仓时点
        # 的账户权益**（`cash + position*entry`），不是本内核的现金余额（后者已扣除
        # 建仓成本）。传错口径会让全仓强平价落到开仓价上方（开仓即爆仓），
        # 这里统一换算后再传，禁止在本地另写一套公式。
        # 逐仓/全仓、方向（多 low<=liq / 空 high>=liq）判定也走 contract.is_liquidated。
        if _contract and _liquidate_on_break and position != 0 and lots:
            _entry = _avg_entry(lots)
            if _entry:
                _equity_at_entry = cash + position * _entry
                _liq = liquidation_price(_entry, position, _equity_at_entry, spec)
                _touch = float(lows[i]) if position > 0 else float(highs[i])
                if _liq is not None and is_liquidated(_touch, position, _liq):
                    _side = "sell" if position > 0 else "buy"
                    _liq_sig = Signal(symbol, _side, qty=abs(position),
                                      strategy=strategy.name, reason="liquidation")
                    _liq_filled, cash, position, _liq_trade = _execute_fill(
                        cfg, _liq_sig, float(_liq), symbol, data.index[i].isoformat(),
                        cash, position, lots, trades, strategy,
                        record_buy_trade=record_buy_trades, bar_volume=bar_volume,
                        entry_i=i, exit_i=i, stats=stats, ref_price=float(_liq),
                        counters=counters)
                    if _liq_filled:
                        counters["liquidations"] = int(counters["liquidations"]) + 1
                        trade_for_progress = _liq_trade
                        strategy.on_fill(symbol, _side, float(_liq))

        # 1.7) 保证金占用峰值（仅合约口径；现货语义恒为 0，不引入行为差异）。
        # 用初始保证金口径（notional/leverage）按持仓均价计——与开仓校验同源。
        if _contract and position != 0 and lots:
            _entry_px = _avg_entry(lots)
            if _entry_px:
                _margin_used = initial_margin(abs(position) * _entry_px, spec)
                if _margin_used > counters["margin_used_peak"]:
                    counters["margin_used_peak"] = _margin_used

        # 2) 当前K线收盘后计算新信号（指标已由 snapshot_at 取预计算快照，O(1)）
        ctx = {
            "symbol": symbol, "price": price_close, "position": position,
            "cash": cash, "indicators": ind, "timeframe": cfg.timeframe,
        }
        signal = strategy.on_candle(ctx)
        if signal:
            # 新信号替换仍在挂的旧限价单，超时计数一并归零
            pending_signal = signal
            pending_tries = 0

        # 3) P0-3 资金费率：永续合约成本（默认 0 关闭）。
        # R8 修复：① 每 8h 结算周期只收一次——此前每根 K 线按 8h 档费率收取，
        # 15m 即约 32× 超收；② 空头对称计费（OKX 正资金费=多头付、空头收），
        # 此前 `position > 0` 只对多头收费、空头完全豁免。方向按持仓符号。
        _rate_now = float(_fund_arr[i]) if _fund_arr is not None else funding_rate
        # R4-E（子代理扫描 → 主代理复证）：持仓清空时空窗 ⇒ 计时器复位，
        # 否则重开仓首根 K 线会按旧（清仓前）时间戳一次性补收整个空窗期资金费。
        if position == 0:
            _last_fund_ts = None
        if (funding_rate or _fund_arr is not None) and position != 0:
            _bar_ts = data.index[i]
            if _last_fund_ts is None:
                _last_fund_ts = _bar_ts
            elif (_bar_ts - _last_fund_ts).total_seconds() >= 28800.0:
                _rate_used = float(_fund_arr[i]) if _fund_arr is not None else funding_rate
                # 2026-10 合约化：资金费方向+金额的唯一真源是 core/contract.funding_payment
                # （正=支付→多头付、空头收；负费率反向）。返回值语义就是"正=从账户付出"，
                # 因此 cash 直接减去即可；本地不再保留第二套正负号规则。
                fund = funding_payment(abs(position) * price_close, _rate_used, position)
                cash -= fund
                counters["funding_paid"] += fund  # 正=累计付出，负=累计收取
                if position > 0 and fund > 0:
                    stats["total_fees"] += fund  # 空头收进/负费率不计费用
                _last_fund_ts = _bar_ts

        equity = cash + position * price_close
        equity_curve.append(round(equity, 4))

        if on_progress:
            try:
                on_progress(i, n, ctx, trade_for_progress)
            except Exception as e:  # noqa: BLE001
                log.warning("[backtest] 进度回调异常: %s", e)

    return {
        "cash": cash,
        "position": position,
        "lots": lots,
        "equity_curve": equity_curve,
        "trades": trades,
        "traded_notional": round(stats["traded_notional"], 6),
        "total_fees": round(stats["total_fees"], 6),
        # 2026-10 合约统计（现货语义下恒为 0；由 stamp_contract_metrics 写进 metrics）
        "liquidations": int(counters["liquidations"]),
        "rejected_margin": int(counters["rejected_margin"]),
        # 2026-10-22（item 2）：成交质量统计（maker/taker 占比、限价成交比例、挂单超时率）
        # 2026-10-22（item 2）：成交质量统计（maker/taker 占比、限价成交比例、挂单超时率）
        "fill_quality": summarize_fill_quality(counters),
        "margin_used_peak": round(float(counters["margin_used_peak"]), 6),
        "funding_paid": round(float(counters["funding_paid"]), 6),
    }


def forced_liquidation(*, data: pd.DataFrame, cfg, closes: np.ndarray,
                       cash: float, position: float, lots: list[tuple[float, float, int]],
                       trades: list[dict], equity_curve: list[float],
                       stats: Optional[dict] = None) -> float:
    """期末强制平仓（FIFO 成本摊销）。修改 cash/position/trades/equity_curve 就地。

    返回平仓后的 cash（调用方原本忽略返回值、依赖就地修改；返回值保留供单测/新调用方使用）。
    """
    if position > 0 and lots:
        fill_price = float(closes[-1]) * (1 - _safe_slip(cfg))
        qty = position
        proceeds = qty * fill_price
        fee = proceeds * _order_fee_rate(cfg, Signal("", "sell"))
        cost_basis = sum(lq * lp for lq, lp, _li in lots)
        first_entry_i = min((li for _lq, _lp, li in lots), default=-1)
        pnl = qty * fill_price - cost_basis - fee
        cash += proceeds - fee
        if stats is not None:
            stats["traded_notional"] += qty * fill_price
            stats["total_fees"] += fee
        trades.append({
            "ts": data.index[-1].isoformat(), "symbol": cfg.symbol, "side": "sell",
            "price": round(fill_price, 6), "qty": round(qty, 8),
            "fee": round(fee, 6), "pnl": round(pnl, 6), "reason": "期末强制平仓",
            "entry_i": first_entry_i if first_entry_i >= 0 else len(closes) - 1,
            "exit_i": len(closes) - 1,
        })
    elif position < 0 and lots:
        # R4-G（子代理扫描 → 主代理复证）：空头期末强制平仓缺失——
        # 此前只平多头：contract_short 期末仍持空者不产生平仓成交、期末权益
        # 也不扣回补成本/滑点，与多头不对称（做空策略研究口径偏乐观）。
        fill_price = float(closes[-1]) * (1 + _safe_slip(cfg))
        qty = -position
        cost = qty * fill_price
        fee = cost * _order_fee_rate(cfg, Signal("", "buy"))
        proceeds = sum(lq * lp for lq, lp, _li in lots)
        first_entry_i = min((li for _lq, _lp, li in lots), default=-1)
        pnl = proceeds - cost - fee
        cash -= cost + fee
        if stats is not None:
            stats["traded_notional"] += cost
            stats["total_fees"] += fee
        trades.append({
            "ts": data.index[-1].isoformat(), "symbol": cfg.symbol, "side": "buy",
            "price": round(fill_price, 6), "qty": round(qty, 8),
            "fee": round(fee, 6), "pnl": round(pnl, 6),
            "close_short": True, "reason": "期末强制平仓（空头）",
            "entry_i": first_entry_i if first_entry_i >= 0 else len(closes) - 1,
            "exit_i": len(closes) - 1,
        })
    if equity_curve:
        equity_curve[-1] = round(cash, 4)
    return cash


def needs_sr(name: str, strategy) -> bool:
    """判断策略是否需要 S/R 与价格行为指标。

    检查策略的 executor 类型（动态策略）或名称（内置策略）是否为 price_action。
    AI 设计策略的 executor 可能是 price_action，但策略名是动态名。
    元控制器还要看它托管的子策略池：price_action 缺 sr/pa 时突破/回调判据
    恒不成立，作为子策略会静默产出零信号。

    R3 修复（P0）：`getattr(strategy, "executor", name)` 的 fallback 曾长期是**唯一**
    生效路径（全仓库没人给实例赋 executor）⇒ 动态名的 price_action 策略被判 False
    ⇒ 撮合循环不注入 sr/pa ⇒ 回测恒 0 成交，而实盘经 ws_market 快照恒带 sr/pa、
    照样下单（回测与实盘口径分叉）。
    现在 `strategies.get_strategy` 会挂 `executor`；这里再兜一层——实例没带该属性时
    **按名字回查注册表**，避免任何一个工厂漏设就让路由静默失效。
    """
    executor = getattr(strategy, "executor", None)
    if not executor:
        try:
            from strategies import get_dynamic
            spec = get_dynamic(name) or {}
        except Exception:  # noqa: BLE001  兜底查询失败不该影响回测主流程
            spec = {}
        executor = spec.get("executor") or name
    if executor == "price_action":
        return True
    if "price_action" in (getattr(strategy, "managed_executors", None) or []):
        return True
    # 2026-10-22：策略**自报**需要 S/R（如 ai_trader 的"挂支撑/阻力位"限价模式）。
    # 此前只有 price_action 系策略会注入 sr ⇒ ai_trader 的 ctx 永远没有 sr
    # ⇒ 关键位限价永远退化成市价（实验里表现为"与市价逐位相同"）。
    # 契约：策略实现 `needs_sr_data()` 返回 True 即视为需要（可选，默认 False）。
    hook = getattr(strategy, "needs_sr_data", None)
    if callable(hook):
        try:
            return bool(hook())
        except Exception:  # noqa: BLE001  自报失败不该拖垮回测
            return False
    return False
