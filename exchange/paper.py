"""纸面账户：无交易所 Key 也能完整跑通交易流程，支持自定义初始资金与手续费率。

持仓成本基准与回测引擎对齐（M1）：FIFO 逐笔记账（lots 队列），
分批建仓/部分平仓时 PnL 与回测引擎的 lots.pop(0) 逻辑一致，
而非加权平均成本（avg_price）。

2026-10 全局做空+杠杆（口径镜像 backtest/_matching.py 研究口径）：
- leverage>1：买入允许现金负债（借入资金，equity=cash+Σqty×price 恒等）；
- short_enabled：position==0 时可 sell 开空（负仓位），buy 回补（FIFO 反向摊销）；
- 默认 leverage=1 / short_enabled=False = 现货语义，行为与旧版一致。

模块级函数 fifo_consume() 供 order_manager 实盘 FIFO 队列共用，单一实现。

2026-10-19 合约化（口径单一真源 core/contract.py）：
- `margin_mode`（cross/isolated）与 `maint_margin_rate` 决定强平线；
- `mark_price()` 在价格触及 `liquidation_price()` 时调用 `liquidate()` 强制平仓，
  `liquidation_count` 记录次数（多头/空头双向生效）；
- `settle_funding()` 按 8h 结算资金费（正费率：多头付、空头收，见 `funding_payment`）。
"""
import time
from dataclasses import dataclass, field
from typing import Optional

from core.contract import (
    CROSS,
    DEFAULT_MAINT_MARGIN_RATE,
    MarginSpec,
    funding_payment,
    initial_margin as _initial_margin,
    is_liquidated,
    liquidation_distance as _liquidation_distance,
    liquidation_price as _liquidation_price,
    maintenance_margin as _maintenance_margin,
)

# 资金费结算周期（USDT 本位永续：每 8 小时一次）
FUNDING_INTERVAL_SECONDS = 8 * 3600


def fifo_consume(lots: list, qty: float) -> float:
    """FIFO 摊销并消费 lots 队列（与 backtest/engine.py 的 lots.pop(0) 逻辑一致）。

    从队列头部按 qty 反向摊销，消费队列中的 lot；返回已消费部分的加权平均成本价。
    调用方应自行保证 qty 不超 lots 总量（超出时仅消费队列中可覆盖的部分）。

    Returns:
        已消费部分的加权平均成本价；无消费时返回 0.0。
    """
    remaining = qty
    cost_basis = 0.0
    while remaining > 1e-12 and lots:
        lot_qty, lot_price = lots[0]
        take = min(lot_qty, remaining)
        cost_basis += take * lot_price
        remaining -= take
        if take >= lot_qty - 1e-12:
            lots.pop(0)
        else:
            lots[0] = (lot_qty - take, lot_price)
    consumed = qty - remaining
    if consumed <= 1e-12:
        return 0.0
    return cost_basis / consumed


@dataclass
class PaperAccount:
    start_cash: float
    fee_rate: float = 0.001        # 手续费率（默认 0.1%，可自定义）
    slippage: float = 0.0005       # 市价单滑点（默认与回测引擎一致；限价单不叠加）
    leverage: float = 1.0          # >1 时买入允许现金负债（研究口径，同回测）
    short_enabled: bool = False    # True 时 position==0 的 sell 开空（负仓位）
    margin_mode: str = CROSS       # cross=全仓 / isolated=逐仓（口径见 core/contract.py）
    maint_margin_rate: float = DEFAULT_MAINT_MARGIN_RATE
    cash: float = field(init=False)
    # symbol -> {"qty"(带符号净持仓), "lots"(多头FIFO), "short_lots"(空头FIFO)}
    positions: dict[str, dict] = field(default_factory=dict)
    # 强平次数（多头/空头触及强平价被强制平仓的次数）
    liquidation_count: int = 0
    # 累计资金费：正数=净支付、负数=净收取（逐次结算累加）
    funding_paid: float = 0.0
    last_funding_ts: Optional[float] = None   # 上次资金费结算时间（8h 周期基准）
    marks: dict[str, float] = field(default_factory=dict)   # 最近一次 mark 价（强平/资金费估值用）

    def __post_init__(self) -> None:
        # 统一走 MarginSpec 做钳制/校验（非法杠杆、保证金模式、mmr 不在这里各写一份）
        spec = self.spec
        self.leverage = spec.leverage
        self.margin_mode = spec.margin_mode
        self.maint_margin_rate = spec.maint_margin_rate
        self.cash = self.start_cash

    @property
    def spec(self) -> MarginSpec:
        """当前账户的合约口径（唯一来源：core/contract.py）。"""
        return MarginSpec(leverage=self.leverage, margin_mode=self.margin_mode,
                          maint_margin_rate=self.maint_margin_rate)

    def position_qty(self, symbol: str) -> float:
        """带符号净持仓（空头为负）。"""
        return float(self.positions.get(symbol, {}).get("qty", 0.0) or 0.0)


    def apply_fill(self, symbol: str, side: str, qty: float, price: float, fee: float = None) -> dict:
        # fee 缺省时按 fee_rate 计算
        if fee is None:
            fee = qty * price * self.fee_rate
        pos = self.positions.get(symbol, {"qty": 0.0, "lots": [], "short_lots": []})
        cost_price = None
        # 2026-10 修复（S2）：把"这一笔成交里有多少是**平仓**、多少是**开仓**"暴露出来。
        # 此前 apply_fill 只在内部知道 close/cover，调用方（引擎 _record_fill）只能靠
        # "side == sell" 猜是不是平仓 —— 做空的平仓腿是 buy（永远不算盈亏），而开空的
        # sell 又被当成平仓（把开仓手续费记成一笔已实现亏损）。
        closed_qty = 0.0    # 减少既有持仓的量（平多 / 平空回补）
        opened_qty = 0.0    # 新建/增加持仓的量（开多 / 开空）
        if side == "buy":
            # 平空优先（short_enabled 开空后回补：FIFO 反向摊销，与回测 cover 一致）
            short_qty = -pos["qty"] if pos["qty"] < 0 else 0.0
            cover = min(qty, short_qty)
            if cover > 1e-12:
                closed_qty += cover
                cost_price = fifo_consume(pos["short_lots"], cover)
                c_cost = cover * price
                c_fee = c_cost * self.fee_rate
                if c_cost + c_fee > self.cash and self.leverage <= 1.0:
                    raise ValueError("纸面账户余额不足")
                self.cash -= c_cost + c_fee
                pos["qty"] += cover
                qty -= cover
            if qty > 1e-12:
                opened_qty += qty
                # 加仓多头（杠杆>1 允许现金负债，研究口径同回测）
                if self.leverage <= 1.0:
                    if qty * price * (1 + self.fee_rate) > self.cash:
                        raise ValueError("纸面账户余额不足")  # legacy：整单拒绝
                total = qty * price
                f = total * self.fee_rate
                self.cash -= total + f
                pos["qty"] += qty
                pos["lots"].append((qty, price))
        else:  # sell
            long_qty = pos["qty"] if pos["qty"] > 0 else 0.0
            if not self.short_enabled and qty > long_qty + 1e-12:
                raise ValueError("纸面账户持仓不足")  # legacy：成交前整单拒绝
            close = min(qty, long_qty)
            if close > 1e-12:
                closed_qty += close
                # 平多：FIFO 摊销（与 order_manager._apply_fifo 共用 fifo_consume）
                cost_price = fifo_consume(pos["lots"], close)
                proceeds = close * price
                f = proceeds * self.fee_rate
                self.cash += proceeds - f
                pos["qty"] -= close
                qty -= close
            if qty > 1e-12 and self.short_enabled and pos["qty"] <= 1e-12:
                opened_qty += qty
                # 开空（position==0 时卖出开空，口径同 backtest/_matching.py）
                proceeds = qty * price
                f = proceeds * self.fee_rate
                self.cash += proceeds - f
                pos["qty"] -= qty
                pos["short_lots"].append((qty, price))
                if cost_price is None:
                    cost_price = price  # 开空均价（展示元数据）
            elif qty > 1e-12 and not self.short_enabled:
                raise ValueError("纸面账户持仓不足")
        if abs(pos["qty"]) < 1e-12:
            pos["qty"] = 0.0
        self.positions[symbol] = pos
        self.marks[symbol] = float(price)
        return {"cash": self.cash, "position": pos, "cost_price": cost_price,
                "closed_qty": closed_qty, "opened_qty": opened_qty}

    def avg_entry(self, symbol: str) -> float:
        """当前仓位 FIFO 剩余 lots 的加权开仓价（多头看 lots、空头看 short_lots）。

        与 `avg_price()` 的区别：后者仅覆盖多头（历史 API，保持原语义），
        本方法供强平价/资金费估值使用，空头返回其 short_lots 加权成本。
        """
        pos = self.positions.get(symbol, {})
        qty = float(pos.get("qty", 0.0) or 0.0)
        if qty > 0:
            lots = pos.get("lots") or []
        elif qty < 0:
            lots = pos.get("short_lots") or []
        else:
            return 0.0
        total_qty = sum(lq for lq, _lp in lots)
        if total_qty <= 1e-12:
            return 0.0
        return sum(lq * lp for lq, lp in lots) / total_qty

    def initial_margin(self, symbol: str, price: float) -> float:
        """当前仓位在 `price` 下的初始保证金（notional/leverage）。"""
        notional = abs(self.position_qty(symbol)) * max(float(price or 0.0), 0.0)
        return _initial_margin(notional, self.spec)

    def maintenance_margin(self, symbol: str, price: float) -> float:
        """当前仓位在 `price` 下的维持保证金（notional*maint_margin_rate）。"""
        notional = abs(self.position_qty(symbol)) * max(float(price or 0.0), 0.0)
        return _maintenance_margin(notional, self.spec)

    def liquidation_price(self, symbol: str) -> Optional[float]:
        """当前仓位的强平价；现货语义（leverage<=1）/ 无仓位返回 None。"""
        qty = self.position_qty(symbol)
        if abs(qty) <= 1e-12:
            return None
        return _liquidation_price(self.avg_entry(symbol), qty, self.cash, self.spec)

    def liquidation_distance(self, symbol: str, price: float) -> Optional[float]:
        """距强平价的相对距离（越小越危险）；无法计算返回 None。"""
        return _liquidation_distance(float(price or 0.0), self.liquidation_price(symbol))

    def mark_price(self, symbol: str, price: float) -> Optional[dict]:
        """喂入最新价：触及强平价则强制平仓，返回强平记录（否则 None）。

        多空双向生效：多头 `price <= liq`、空头 `price >= liq`（判定在
        `core.contract.is_liquidated`，此处不重复写方向）。
        """
        px = float(price or 0.0)
        if px <= 0:
            return None
        self.marks[symbol] = px
        qty = self.position_qty(symbol)
        if abs(qty) <= 1e-12:
            return None
        liq = self.liquidation_price(symbol)
        if liq is not None:
            # 浮点尾差（如 109.50000000000001）会让"正好触及"判不出来；
            # 价格精度远粗于 1e-12，比较前圆整不改变任何可成交价位。
            liq = round(liq, 12)
        if not is_liquidated(px, qty, liq):
            return None
        return self.liquidate(symbol, px)

    def liquidate(self, symbol: str, price: Optional[float] = None) -> Optional[dict]:
        """强制平掉整个仓位（按 mark/给定价成交），并累加 `liquidation_count`。"""
        qty = self.position_qty(symbol)
        if abs(qty) <= 1e-12:
            return None
        px = float(price) if price is not None else 0.0
        if px <= 0:
            px = float(self.marks.get(symbol) or self.avg_entry(symbol) or 0.0)
        if px <= 0:
            return None
        side = "buy" if qty < 0 else "sell"       # 空头买回、多头卖出
        closed = abs(qty)
        liq = self.liquidation_price(symbol)      # 平仓后仓位归零，先留档
        fill = self.apply_fill(symbol, side, closed, px)
        self.liquidation_count += 1
        return {
            "symbol": symbol, "side": side, "qty": closed, "price": px,
            "liquidation_price": liq,
            "liquidation_count": self.liquidation_count,
            "cash": fill["cash"], "cost_price": fill.get("cost_price"),
        }

    def settle_funding(self, rate: float, prices: Optional[dict[str, float]] = None,
                       ts: Optional[float] = None, force: bool = False) -> float:
        """按 8h 周期结算资金费，返本次净支付（正=支付、负=收取）。

        - 首次调用只建立周期基准（返回 0）；之后满 `FUNDING_INTERVAL_SECONDS`
          才结算，`force=True` 可立即结算（测试/手动对账用）。
        - 价格优先取 `prices`，其次 `marks`，最后 FIFO 开仓均价。
        - 方向由 `core.contract.funding_payment` 决定：正费率多头付、空头收。
        """
        now = time.time() if ts is None else float(ts)
        if not force:
            if self.last_funding_ts is None:
                self.last_funding_ts = now
                return 0.0
            if now - self.last_funding_ts < FUNDING_INTERVAL_SECONDS - 1e-9:
                return 0.0
        px_map = prices or {}
        total = 0.0
        for symbol, pos in list(self.positions.items()):
            qty = float(pos.get("qty", 0.0) or 0.0)
            if abs(qty) <= 1e-12:
                continue
            px = float(px_map.get(symbol) or self.marks.get(symbol) or self.avg_entry(symbol) or 0.0)
            if px <= 0:
                continue
            payment = funding_payment(abs(qty) * px, rate, qty)
            self.cash -= payment          # 支付减少现金、收取增加现金
            total += payment
        self.funding_paid += total
        self.last_funding_ts = now
        return total

    def avg_price(self, symbol: str) -> float:
        """当前持仓 FIFO 剩余 lots 的加权平均成本（供估值/展示兜底）。"""
        pos = self.positions.get(symbol, {})
        lots = pos.get("lots", [])
        total_qty = sum(lq for lq, _lp in lots)
        if total_qty <= 1e-12:
            return 0.0
        return sum(lq * lp for lq, lp in lots) / total_qty

    def positions_value(self, last_prices: dict[str, float]) -> float:
        # 2026-10-21（B-14 follow-up）：取价缺失时兜底成本必须用 avg_entry
        #（空头看 short_lots）——avg_price 只读多头 lots，空头会退化成 0，
        # 于是"缺价时用成本估值"变成了按 0 估值（市值恒 0、权益凭空减少）。
        return sum(p["qty"] * (last_prices.get(s) or self.avg_entry(s))
                   for s, p in self.positions.items())
