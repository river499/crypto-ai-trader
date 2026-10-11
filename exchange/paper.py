"""纸面账户：无交易所 Key 也能完整跑通交易流程，支持自定义初始资金与手续费率。

持仓成本基准与回测引擎对齐（M1）：FIFO 逐笔记账（lots 队列），
分批建仓/部分平仓时 PnL 与回测引擎的 lots.pop(0) 逻辑一致，
而非加权平均成本（avg_price）。

2026-10 全局做空+杠杆（口径镜像 backtest/_matching.py 研究口径）：
- leverage>1：买入允许现金负债（借入资金，equity=cash+Σqty×price 恒等）；
- short_enabled：position==0 时可 sell 开空（负仓位），buy 回补（FIFO 反向摊销）；
- 默认 leverage=1 / short_enabled=False = 现货语义，行为与旧版一致。

模块级函数 fifo_consume() 供 order_manager 实盘 FIFO 队列共用，单一实现。
"""
from dataclasses import dataclass, field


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
    cash: float = field(init=False)
    # symbol -> {"qty"(带符号净持仓), "lots"(多头FIFO), "short_lots"(空头FIFO)}
    positions: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cash = self.start_cash

    def apply_fill(self, symbol: str, side: str, qty: float, price: float, fee: float = None) -> dict:
        # fee 缺省时按 fee_rate 计算
        if fee is None:
            fee = qty * price * self.fee_rate
        pos = self.positions.get(symbol, {"qty": 0.0, "lots": [], "short_lots": []})
        cost_price = None
        if side == "buy":
            # 平空优先（short_enabled 开空后回补：FIFO 反向摊销，与回测 cover 一致）
            short_qty = -pos["qty"] if pos["qty"] < 0 else 0.0
            cover = min(qty, short_qty)
            if cover > 1e-12:
                cost_price = fifo_consume(pos["short_lots"], cover)
                c_cost = cover * price
                c_fee = c_cost * self.fee_rate
                if c_cost + c_fee > self.cash and self.leverage <= 1.0:
                    raise ValueError("纸面账户余额不足")
                self.cash -= c_cost + c_fee
                pos["qty"] += cover
                qty -= cover
            if qty > 1e-12:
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
                # 平多：FIFO 摊销（与 order_manager._apply_fifo 共用 fifo_consume）
                cost_price = fifo_consume(pos["lots"], close)
                proceeds = close * price
                f = proceeds * self.fee_rate
                self.cash += proceeds - f
                pos["qty"] -= close
                qty -= close
            if qty > 1e-12 and self.short_enabled and pos["qty"] <= 1e-12:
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
        return {"cash": self.cash, "position": pos, "cost_price": cost_price}

    def avg_price(self, symbol: str) -> float:
        """当前持仓 FIFO 剩余 lots 的加权平均成本（供估值/展示兜底）。"""
        pos = self.positions.get(symbol, {})
        lots = pos.get("lots", [])
        total_qty = sum(lq for lq, _lp in lots)
        if total_qty <= 1e-12:
            return 0.0
        return sum(lq * lp for lq, lp in lots) / total_qty

    def positions_value(self, last_prices: dict[str, float]) -> float:
        return sum(p["qty"] * last_prices.get(s, self.avg_price(s))
                   for s, p in self.positions.items())
