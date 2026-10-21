"""订单执行：纸面模式本地撮合 / 实盘模式走交易所，均记录成交到数据库。"""
import asyncio
import logging
import time
import uuid
from typing import Optional

from config.settings import settings
from core.bus import EventBus
from core.contract import MarginSpec, allow_short, resolve_spec
from core.database import Database
from core.events import Event, EventType
from exchange.manager import ExchangeManager
from exchange.paper import PaperAccount, fifo_consume
from exchange.symbols import base_currency, quote_currency
from strategies.base import Signal

from .protective_stop import ProtectiveStopManager

log = logging.getLogger(__name__)

# ccxt 订单终止态（各交易所/版本拼写不一，全部收进来）
_TERMINAL_ORDER_STATUS = {"closed", "canceled", "cancelled", "expired", "rejected"}

# 普通订单 create 网络异常时的额外重试次数（复用同一 clientOrderId 保证幂等）
_CREATE_RETRIES = 2


def replay_live_ledger(rows) -> tuple[list, float, float]:
    """重启回放的**纯数学**：按 Trade 行重建 FIFO lots + 带符号持仓。

    2026-10（快修包 #3）从 restore_live_state 抽出：此前只回放 FIFO lots、
    不回放 _live_signed ⇒ 重启后带符号账本恒空（做空方向丢失：平空回补被当新开多）；
    且平空回补的 buy 被当"开多"lot 追加 ⇒ 幻影多头 → 给不存在的持仓挂兜底止损。
    现在与成交路径 `_apply_signed` 同语义：buy 先冲抵空头（不记 lot），超出部分才
    记开多 lot；sell 先冲抵多头（fifo_consume），超出部分记为开空（无 lot）。

    Args:
        rows: 每项具备 side/qty/price 的可迭代——**同时支持 ORM 对象与 dict**
        （2026-10-19：每日对账本地侧传入的是 dict 行，此前 getattr 读不到 ⇒
        回放恒空、对账把本地持仓全判成 0）。
    Returns:
        (lots, signed, last_buy_price)：lots=FIFO 未平多仓、signed=带符号持仓、
        last_buy_price=末笔**开多**价（0.0=无）。
    """
    def _f(t, name, default=0.0):
        if isinstance(t, dict):
            return t.get(name, default)
        return getattr(t, name, default)

    lots: list[tuple[float, float]] = []
    signed = 0.0
    last_buy_price = 0.0
    for t in rows:
        qty = float(_f(t, "qty", 0.0) or 0.0)
        price = float(_f(t, "price", 0.0) or 0.0)
        if qty <= 0 or price <= 0:
            continue
        prev = signed
        if _f(t, "side", "") == "buy":
            closed = min(qty, -prev) if prev < 0 else 0.0
            closed = max(closed, 0.0)
            opened = max(qty - closed, 0.0)
            if opened > 0:
                lots.append((opened, price))
                last_buy_price = price
            signed = prev + qty
        else:  # sell
            closed = min(qty, prev) if prev > 0 else 0.0
            closed = max(closed, 0.0)
            if closed > 0:
                fifo_consume(lots, closed)
            signed = prev - qty
    return lots, signed, last_buy_price


# create 意图注册表的键前缀：真实 order id 未知时用它暂存，对账按 clientOrderId 认领
_INTENT_PREFIX = "intent:"
# create 意图在注册表里的存活上限（秒）：超过它仍在交易所 open 列表里认领不到
# （按 clientOrderId），就认为该 create 未生效 —— 丢弃登记并告警。
# **必须有上限**：无 TTL 时这条"幽灵意图"会活到进程结束，把 `_pending_sell_qty` 永久
# 撑大 → `_resync_protective` 把可保护量算成 0 → **服务端兜底止损被撤且不再重挂**
# （S3 实测：交易所持仓 0.1 BTC 裸奔，反复对齐也不恢复）。
_INTENT_TTL_SECONDS = 600.0


class OrderManager:
    def __init__(self, db: Database, bus: EventBus, paper: bool,
                 paper_account: Optional[PaperAccount] = None, leverage: float = 1.0) -> None:
        self._db = db
        self._bus = bus
        self.paper = paper
        self.paper_account = paper_account
        # 合约口径唯一入口：core.contract.resolve_spec(settings)。
        # `leverage` 参数仅为兼容既有直接构造/测试（引擎传的是同一个 settings 值）：
        # settings 已配置杠杆时以 settings 为准，未配置时才允许构造参数覆盖。
        resolved = resolve_spec(settings)
        lev = resolved.leverage
        if leverage is not None and float(leverage or 1.0) > 1.0 and lev <= 1.0:
            lev = float(leverage)
        self.spec: MarginSpec = MarginSpec(
            leverage=lev, margin_mode=resolved.margin_mode,
            maint_margin_rate=resolved.maint_margin_rate)
        self.leverage = self.spec.leverage   # 2026-10 杠杆：>1 参与下单 qty 放大（口径同回测）
        self.margin_mode = self.spec.margin_mode
        # 开空策略门（allow_short(settings, strategy)）：由引擎/测试注入当前策略；
        # None 时只看全局开关（策略维度缺省允许）。
        self.strategy: Optional[object] = None
        self.exchange: Optional[ExchangeManager] = None
        # open-order 注册表（key=order_id）：限价单撤单/未及时捕获的挂单，
        # 由对账循环每 ~30s 与交易所 open 订单比对，回灌迟到成交
        self._open_orders: dict[str, dict] = {}
        self._reconcile_task: Optional[asyncio.Task] = None
        # 实盘 FIFO 成本队列（仅 live 模式维护）：symbol -> [(qty, price), ...]
        # 与回测引擎 lots 逐笔记账同款——分批建仓/部分平仓时 PnL 口径一致
        self._live_lots: dict[str, list[tuple[float, float]]] = {}
        # 2026-10-20 互联修复（审计 B#14）：空头成本队列。此前 _live_lots 只记多头，
        # 平空回补的 buy 被无条件 append 成多头 lot ⇒ 幻影多头 → 给不存在的持仓挂
        # 服务端止损（触发即真反向开仓）。与 PaperAccount.short_lots 同语义。
        self._live_short_lots: dict[str, list[tuple[float, float]]] = {}
        # 实盘**带符号**持仓账本（仅 live 模式维护）：symbol -> 净持仓（空头为负）。
        # `_live_lots` 是 long-only 的 FIFO 成本队列（卖出只摊销、不记负仓位），做空后
        # 它恒为空 ⇒ 无法据此判断"当前是空头"，也就无法给"平空回补"封顶（S4）。
        # 合约模式下 fetch_balance 的 base free 常为 0（未联网验证），故不能只靠余额。
        self._live_signed: dict[str, float] = {}
        # 服务端兜底止损（仅实盘）：attach_exchange 时按配置构建，纸面恒为 None
        self.protective: Optional[ProtectiveStopManager] = None
        # 策略当前止损比例来源，由引擎注入（切换策略无需重建订单管理器）
        self._stop_pct_source = None
        # 告警中心（引擎注入；为 None 时静默，不影响订单主链路）
        self._monitor = None

    def set_monitor(self, monitor) -> None:
        """注入统一告警中心（引擎启动时调用）。"""
        self._monitor = monitor

    def set_strategy(self, strategy) -> None:
        """注入当前策略（策略级做空开关 `use_short`/`short_enabled` 由它表态）。"""
        self.strategy = strategy

    def _alert(self, level: str, kind: str, message: str, key: str = "") -> None:
        """安全告警：monitor 未注入时静默，异常绝不影响订单主链路。

        2026-10：订单侧此前多处"只写日志"（低于交易所下限跳过、粉尘仓平不掉、
        create 失败），用户界面与手机端完全看不到 —— 表现就是"策略不发单"，
        极易被误判为故障。统一从这里进告警中心（自带 5 分钟同键去重 + 计数）。
        """
        if self._monitor is None:
            return
        try:
            self._monitor.alert(level, kind, message, key=key)
        except Exception:  # noqa: BLE001
            pass

    def _apply_fifo(self, symbol: str, side: str, qty: float, price: float) -> Optional[float]:
        """实盘 FIFO 成本队列记账：buy 追加 lot，sell FIFO 摊销并返回成本价。

        摊销逻辑复用 fifo_consume（backtest/engine.py 的 lots.pop(0) 同款），
        与 PaperAccount.apply_fill 单一实现；仅 live 模式维护。
        卖出若超出队列覆盖（外部建仓的持仓），仅消费已覆盖部分并返回 None，
        交由 _record_fill 的 entry_price 兜底，避免用不完整成本算 PnL。
        """
        lots = self._live_lots.setdefault(symbol, [])
        shorts = self._live_short_lots.setdefault(symbol, [])
        if side == "buy":
            # 先平空（FIFO 反向摊销），剩余量才记多头 lot —— 否则平空回补会造出幻影多头
            short_qty = sum(lq for lq, _lp in shorts)
            cover = min(qty, short_qty)
            cost_price = fifo_consume(shorts, cover) if cover > 0 else None
            opened = qty - cover
            if opened > 1e-12:
                lots.append((opened, price))
            if cover > 0 and cost_price is None:
                log.warning("[order] 平空回补成本不可信（队列覆盖不足）%s: cover=%s", symbol, cover)
            return cost_price
        total_before = sum(lq for lq, _lp in lots)
        close_qty = min(qty, total_before)
        cost_price = fifo_consume(lots, close_qty) if close_qty > 0 else None
        opened = qty - close_qty
        if opened > 1e-12:
            # 卖出超出多头持仓的部分 = 开空，记入空头队列（成本用于日后回补 PnL）
            shorts.append((opened, price))
        if total_before + 1e-12 < qty:
            log.info("[order] %s 卖出 %s 超出多头 %s，超出部分按开空记账（%s）",
                     symbol, qty, total_before, opened)
        elif cost_price <= 0.0:
            # 队列为空/未消费到任何 lot：无成本参考
            cost_price = None
        if not lots:
            # 清仓后清理空 key，防 dict 无限增长（m3）
            self._live_lots.pop(symbol, None)
        # 2026-10-20：空头队列只在**空头也确实清空**时才删（此前误挂在 `if not lots`
        # 里，刚开空就被清掉 ⇒ 空头永远记不住，持仓口径恒 0）。
        if not shorts:
            self._live_short_lots.pop(symbol, None)
        return cost_price

    def _short_ok(self) -> bool:
        """是否允许开空（负仓位）。

        统一门：`core.contract.allow_short(settings, self.strategy)`（全局
        `contract_short`/旧 `strategy_short_enabled` AND 策略 `use_short`）。
        paper 额外尊重 `PaperAccount.short_enabled`——它才是真正接受/拒绝负仓位的
        账户层开关（两层都开才允许）。现货默认（全局关）下恒 False，行为与旧版一致。
        """
        if self.paper and not bool(getattr(self.paper_account, "short_enabled", False)):
            return False
        return bool(allow_short(settings, self.strategy))

    def _signed_position(self, symbol: str) -> float:
        """实盘本地**带符号**持仓（空头为负）。无记录时返回 0.0（=持平仓）。"""
        return float(self._live_signed.get(symbol, 0.0))

    def _apply_signed(self, symbol: str, side: str, qty: float) -> tuple[float, float]:
        """按真实成交更新带符号持仓账本（仅 live 调用）。

        返回 `(平仓数量, 开仓数量)`：带符号账本同时能判定"这一笔是平还是开"——
        做空的**平仓腿是 buy**，只靠 `side` 判断不出（S2 的根因）。
        """
        if qty <= 0:
            return 0.0, 0.0
        prev = self._signed_position(symbol)
        if side == "buy":
            closed = min(qty, -prev) if prev < 0 else 0.0
        else:
            closed = min(qty, prev) if prev > 0 else 0.0
        closed = max(closed, 0.0)
        opened = max(qty - closed, 0.0)
        cur = prev + (qty if side == "buy" else -qty)
        if abs(cur) < 1e-12:
            self._live_signed.pop(symbol, None)   # 清仓即清理，防 dict 无限增长
        else:
            self._live_signed[symbol] = cur
        return closed, opened

    def attach_exchange(self, exchange: ExchangeManager) -> None:
        self.exchange = exchange
        if self.paper:
            self.protective = None
            return
        self.protective = ProtectiveStopManager(
            exchange, self._bus,
            enabled=bool(settings.protective_stop_enabled),
            default_stop_pct=float(settings.protective_stop_default_pct),
            buffer_pct=float(settings.protective_stop_buffer_pct),
            stop_pct_source=self._stop_pct_source,
        )

    def set_stop_pct_source(self, source) -> None:
        """引擎注入策略止损比例来源；attach_exchange 之前注入也能生效。"""
        self._stop_pct_source = source
        if self.protective is not None:
            self.protective._stop_pct_source = source

    def _position_book(self, symbol: str) -> tuple[float, float]:
        """FIFO 队列 → (未平仓量, 加权均价)。"""
        lots = self._live_lots.get(symbol) or []
        qty = sum(lq for lq, _lp in lots)
        if qty > 1e-12:
            return qty, sum(lq * lp for lq, lp in lots) / qty
        # 2026-10-20：空头持仓从空头队列取（负号表示空头）。此前恒返回 0，
        # 导致 _resync_protective 算出"可保护量 0"并把兜底止损撤掉。
        shorts = self._live_short_lots.get(symbol) or []
        sq = sum(lq for lq, _lp in shorts)
        if sq > 1e-12:
            return -sq, sum(lq * lp for lq, lp in shorts) / sq
        return 0.0, 0.0

    def _pending_sell_qty(self, symbol: str) -> float:
        """仍在交易所挂着的引擎卖单数量（这部分基础币已被锁定，不能重复计入兜底止损）。

        必须排除兜底止损自身——它同样是一条 side=="sell" 的挂单，
        若计进来，下一次对齐会算出"剩余可保护量 0"而把它自己撤掉。

        2026-10 修复（S3）：**还要排除尚未在交易所确认的 `pending_create` 意图**。
        这类记录只代表"我们发过一次 create 且不知道结果"，其数量并不真的被锁定
        （实测：一条从未被受理的 sell 意图让 `_pending_sell_qty` 恒等于持仓量，
        兜底止损被算成 0 → 交易所侧止损被撤，且因为没有 TTL 而永远挂不回来，
        持仓在崩溃/断网期间彻底裸奔）。
        取舍：宁可短期少扣一点（对账循环一轮内 ~30s 就会把它认领成真实订单，
        届时又会正常计入；即便真的多挂了保护量而被交易所拒单，也是**显式可见、
        可恢复**的），也不要让"最后一道防线"被一条幽灵记录静默拆除。
        """
        total = 0.0
        for rec in self._open_orders.values():
            if rec.get("protective") or rec.get("pending_create"):
                continue
            if rec.get("symbol") != symbol or rec.get("side") != "sell":
                continue
            total += max(0.0, float(rec.get("qty") or 0.0) - float(rec.get("recorded_filled") or 0.0))
        return total

    async def _resync_protective(self, symbol: str, ref_price: float = 0.0) -> None:
        """把服务端兜底止损对齐到当前持仓；任何失败都不影响订单主链路。"""
        if self.paper or self.protective is None:
            return
        try:
            qty, entry = self._position_book(symbol)
            if qty < 0:
                # 空头：buy 方向兜底单（2026-10-20 起 protective_stop 支持 side）
                rec = await self.protective.sync(symbol, abs(qty), entry,
                                                 ref_price or entry, side="short")
            else:
                qty = max(0.0, qty - self._pending_sell_qty(symbol))
                rec = await self.protective.sync(symbol, qty, entry,
                                                 ref_price or entry, side="long")
            if rec and rec.get("id"):
                self._register_protective({**rec, "symbol": symbol})
        except Exception as e:  # noqa: BLE001
            log.warning("[order] 兜底止损同步失败 %s: %s", symbol, e)

    async def restore_live_state(self, symbol: str) -> dict:
        """重启回放：按 Trade 表重建实盘 FIFO 成本队列（仅 live 模式调用）。

        _live_lots 只活在进程内存里，重启即清空，此后每笔卖出都被判成
        "队列未覆盖全部卖出量"（成本走兜底、Trade.pnl 失真），策略 _entry
        也一起丢——price_action/dual_ma 的止损条件写作
        `position > 0 and self._entry`，于是实盘持仓在重启后再没有止损。
        回放口径 = `replay_live_ledger`（2026-10 自审核 L7）：与成交路径
        `_apply_signed` **逐位一致**——buy 先冲抵空头（不记 lot）、超出部分才记
        开多 lot；sell 先冲抵多头（fifo_consume）、超出部分记为开空（无 lot）。
        现货纯多语义下与 `_apply_fifo`（buy 追加/sell 摊销）等价。

        Returns:
            {"qty": 未平仓量, "entry": 末笔买入价（无成交时 0.0）, "trades": 回放笔数}
        """
        from sqlalchemy import select
        from core.database import Trade
        async with self._db.session() as s:
            rows = (await s.execute(
                select(Trade).where(Trade.symbol == symbol, Trade.exchange == "live")
                .order_by(Trade.ts.asc(), Trade.id.asc()))).scalars().all()
        lots: list[tuple[float, float]] = []
        last_buy_price = 0.0
        # 2026-10 修复（快修包 #3）：与成交路径 `_apply_signed` 同一套**带符号**账本
        # 语义回放 —— 此前只回放 FIFO lots、不回放 _live_signed ⇒ 重启后带符号账本
        # 恒空：做空方向丢失（平空回补被 _resolve_live_qty 当新开多、方向反了）、
        # 空头止损失效；且平空回补的 buy 被当"开多"lot 追加 ⇒ 幻影多头 → 给不存在
        # 的持仓挂服务端兜底止损卖单。纯数学见 replay_live_ledger（可单测）。
        lots, signed, last_buy_price = replay_live_ledger(rows)
        open_qty = sum(lq for lq, _lp in lots)
        if lots:
            self._live_lots[symbol] = lots
        else:
            self._live_lots.pop(symbol, None)
        if abs(signed) < 1e-12:
            self._live_signed.pop(symbol, None)
        else:
            self._live_signed[symbol] = signed
        log.info("[order] 实盘状态回放 %s: %d 笔成交 → 未平多仓 %s，带符号 %+.6f，FIFO 剩余 %d lot，末笔买入 %s",
                 symbol, len(rows), open_qty, signed, len(lots), last_buy_price)
        await self._restore_protective_stop(symbol)
        return {"qty": open_qty, "entry": last_buy_price, "trades": len(rows)}

    def _register_protective(self, rec: dict) -> None:
        """兜底止损单登记对账：它在交易所侧触发后，靠对账循环回灌成交，
        本地账本才不会残留一笔交易所早已卖掉的持仓。"""
        oid = str(rec.get("id") or "")
        symbol = str(rec.get("symbol") or "")
        if not oid or not symbol:
            return
        self._register_open_order(
            oid,
            Signal(symbol, "sell", qty=float(rec.get("qty") or 0.0),
                   strategy="protective_stop", reason="服务端兜底止损触发"),
            float(rec.get("qty") or 0.0), float(rec.get("trigger") or 0.0), protective=True)

    async def _restore_protective_stop(self, symbol: str) -> None:
        """重启后重建服务端兜底止损：能收养就收养（不撤不重挂），否则按回放出的持仓新挂。"""
        if self.paper or self.protective is None:
            return
        try:
            adopted = await self.protective.adopt(symbol)
            if adopted:
                self._register_protective({**adopted, "symbol": symbol})
            await self._resync_protective(symbol)
        except Exception as e:  # noqa: BLE001
            log.warning("[order] 兜底止损重启重建失败 %s: %s", symbol, e)

    async def close(self) -> None:
        """关闭对账任务（引擎 stop 时调用，防任务泄漏到下次启动）。"""
        if self._reconcile_task is not None:
            self._reconcile_task.cancel()
            try:
                await self._reconcile_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._reconcile_task = None

    def _ensure_reconcile(self) -> None:
        """惰性启动对账循环（首次实盘限价单挂出后）。"""
        if self._reconcile_task is None or self._reconcile_task.done():
            self._reconcile_task = asyncio.create_task(self._reconcile_loop(), name="order_reconcile")

    @staticmethod
    def _new_client_oid() -> str:
        """普通订单幂等标识：每次下单尝试生成一次，重试/对账认领都复用同一 id。

        必须**纯字母数字**（无下划线/连字符）：OKX 的 clOrdId 只允许 1–32 位字母数字，
        带下划线会被拒（实测 `51000 Parameter clOrdId error`）；Binance 允许 ≤36 位。
        "tr"+24 位 hex = 26 位，两端都安全。
        """
        return f"tr{uuid.uuid4().hex[:24]}"

    def _register_open_order(self, oid: str, signal: Signal, qty: float, limit_price: float,
                             protective: bool = False, client_oid: Optional[str] = None) -> None:
        """把撤单未成交的限价单登记进注册表（对账回灌迟到成交用）。"""
        self._open_orders[oid] = {
            "symbol": signal.symbol, "side": signal.side, "qty": qty,
            "strategy_name": signal.strategy or "", "placed_ts": time.time(),
            "limit_price": limit_price, "recorded_filled": 0.0,
            "reason": signal.reason, "protective": protective,
            "client_oid": client_oid,
        }
        self._ensure_reconcile()

    def _register_create_intent(self, client_oid: str, signal: Signal, qty: float, price: float) -> None:
        """create_order 网络异常（可能已生效但响应丢失）时登记“意图”：
        以 intent:<clientOrderId> 为键，对账循环用 clientOrderId 在交易所 open 订单中认领，
        防止“交易所侧已挂单、本地无记录”的隐性敞口（GAP-03）。
        """
        self._open_orders[f"{_INTENT_PREFIX}{client_oid}"] = {
            "symbol": signal.symbol, "side": signal.side, "qty": qty,
            "strategy_name": signal.strategy or "", "placed_ts": time.time(),
            "limit_price": price, "recorded_filled": 0.0,
            "reason": signal.reason, "protective": False,
            "client_oid": client_oid, "pending_create": True,
        }
        log.warning("[order] create 网络异常，登记意图待对账认领 clientOrderId=%s %s %s qty=%s",
                    client_oid, signal.side, signal.symbol, qty)
        if self._monitor is not None:
            self._monitor.alert("CRITICAL", "order_create_lost",
                                f"下单响应丢失，已登记意图待对账认领：{signal.side} {signal.symbol}",
                                key=f"{signal.symbol}:{client_oid}",
                                client_oid=client_oid, qty=qty, price=price)
        self._ensure_reconcile()

    async def _reconcile_loop(self) -> None:
        """对账循环：每 ~30s 跑一轮 _reconcile_once。

        循环体 try/except：单次失败不得杀死任务（参照 trading_engine._portfolio_loop 风格）。
        """
        while True:
            try:
                await self._reconcile_once()
            except Exception as e:  # noqa: BLE001
                log.exception("[order] 对账循环异常，30s 后继续: %s", e)
            await asyncio.sleep(30)

    async def _reconcile_once(self) -> None:
        """单轮对账：注册表里有、交易所 open 列表已无的订单复核——
        迟到成交（filled>0）→ 回灌 Trade 行 + ORDER_FILL(late) 事件。
        pending_create 意图按 clientOrderId 在 open 列表中认领（GAP-03）。
        """
        if self.paper or not self.exchange or not self._open_orders:
            return
        open_ids: set[str] = set()
        open_by_cid: dict[str, dict] = {}
        try:
            open_orders = await self.exchange.fetch_open_orders()
            open_ids = {str(o.get("id")) for o in open_orders if o.get("id")}
            for o in open_orders:
                cid = (o.get("clientOrderId")
                       or (o.get("info") or {}).get("clientOrderId")
                       or (o.get("info") or {}).get("clOrdId"))
                if cid:
                    open_by_cid[str(cid)] = o
        except Exception as e:  # noqa: BLE001
            log.warning("[order] 对账拉取 open 订单失败: %s", e)
        for oid, rec in list(self._open_orders.items()):
            if rec.get("pending_create"):
                # create 意图：交易所 open 列表里按 clientOrderId 认领真实订单
                cid = rec.get("client_oid") or oid[len(_INTENT_PREFIX):]
                found = open_by_cid.get(str(cid))
                if found is None or not found.get("id"):
                    # 交易所侧尚未出现（create 可能确实未生效），下轮再查 —— 但**必须有上限**：
                    # 无 TTL 时这条幽灵意图活到进程结束，S3 里它会把 `_pending_sell_qty`
                    # 永久撑大 → 兜底止损被算成 0 而撤掉且不再重挂。
                    age = time.time() - float(rec.get("placed_ts") or 0.0)
                    if age >= _INTENT_TTL_SECONDS:
                        self._open_orders.pop(oid, None)
                        log.warning("[order] create 意图超过 %.0fs 仍未在交易所认领，放弃登记并告警 "
                                    "clientOrderId=%s %s %s qty=%s（请人工核对交易所成交流水）",
                                    age, cid, rec.get("side"), rec.get("symbol"), rec.get("qty"))
                        if self._monitor is not None:
                            self._monitor.alert(
                                "HIGH", "order_create_intent_expired",
                                f"下单意图 {age:.0f}s 未被交易所认领，已放弃登记，请人工核对："
                                f"{rec.get('side')} {rec.get('symbol')}",
                                key=f"{rec.get('symbol')}:{cid}", client_oid=cid)
                    continue
                real_oid = str(found.get("id"))
                rec.pop("pending_create", None)
                rec["client_oid"] = cid
                # 换成交易所真实 order id 为键，继续走常规对账逻辑
                self._open_orders.pop(oid, None)
                self._open_orders[real_oid] = rec
                oid = real_oid
                log.info("[order] 对账认领 create 意图: clientOrderId=%s -> oid=%s", cid, real_oid)
                if oid in open_ids:
                    continue
            if oid in open_ids:
                continue  # 交易所仍挂单，保留注册表
            # 注册表有、交易所列表已无：撤单竞态/已成交/被取消——复核
            try:
                order = await self.exchange.fetch_order(oid, rec["symbol"])
            except Exception as e:  # noqa: BLE001
                log.warning("[order] 对账复核失败（保留注册表下轮再查）: oid=%s: %s", oid, e)
                continue
            filled = float(order.get("filled") or 0.0)
            if filled > 0:
                # 迟到成交（撤单竞态下已成交等）：回灌
                log.info("[order] 对账回灌迟到成交 oid=%s filled=%s", oid, filled)
                if self._monitor is not None:
                    self._monitor.alert("WARNING", "order_reconcile_late_fill",
                                        f"迟到成交回灌：{rec.get('side')} {rec.get('symbol')} "
                                        f"filled={filled}（撤单竞态/响应丢失）",
                                        key=f"{rec.get('symbol')}:{oid}", oid=oid, filled=filled)
                await self._backfill_fill(oid, rec, order)
            elif str(order.get("status") or "") in _TERMINAL_ORDER_STATUS:
                # 已终结且未成交（撤单/过期）：清理注册表
                log.info("[order] 对账：订单已终结未成交，清理注册表 oid=%s status=%s",
                         oid, order.get("status"))
                self._open_orders.pop(oid, None)
                if rec.get("protective") and self.protective is not None:
                    # 兜底止损在交易所侧已不存在（被外部撤销/过期）：
                    # 本地记录必须一起清掉，否则此后撤单永远失败、保护静默消失
                    self.protective.forget(rec["symbol"], oid)
                    await self._resync_protective(rec["symbol"])
            else:
                # 对账差异：本地注册表有、交易所列表未见但订单仍 open——
                # 可能是交易所侧订单列表过滤差异/API 不一致，属实盘高危残留
                log.warning("[order] 对账：注册表有但交易所列表未见且仍 open，下轮复查 oid=%s", oid)
                if self._monitor is not None:
                    self._monitor.alert("CRITICAL", "order_reconcile_missing",
                                        f"对账差异：本地有记录但交易所 open 列表未见 {rec.get('side')} "
                                        f"{rec.get('symbol')}（仍 open，下轮复查）",
                                        key=f"{rec.get('symbol')}:{oid}", oid=oid)

    async def _backfill_fill(self, oid: str, rec: dict, order: dict) -> None:
        """迟到成交回灌：记 Trade 行 + 发布 ORDER_FILL(late) 事件。

        引擎侧订阅 ORDER_FILL 后走公共记账方法 _record_fill（与即时成交同口径）。

        幂等（2026-10 修正）：**先落库，成功了才推进 `recorded_filled` 并清注册表**。
        旧实现是"先移除注册表再落库"，理由是怕重复回灌把 Trade/on_fill/日盈亏双计 ——
        但那会把 `_record_trade` 的**瞬时失败**（DB 锁等）变成**永久丢失**：记录已从
        注册表消失，下轮对账再也不会重试，而交易所侧已经成交 —— 实测
        「create 成功 + 落库失败」得到 Trade=0 行且注册表={}，本地零痕迹、也没有
        任何列表能让余额对账发现它。
        真正的幂等来源是下面的 delta：`filled = total_filled − recorded_filled`，
        而 `recorded_filled` **只在落库成功后**才推进 ⇒ 重试只补差额、绝不双计。
        """
        side = rec["side"]
        # M2：delta 回灌——仅补录之前未记录的成交数量
        total_filled = float(order.get("filled") or 0.0)
        recorded = float(rec.get("recorded_filled") or 0.0)
        filled = max(0.0, total_filled - recorded)
        if filled <= 1e-12:
            log.info("[order] 对账：订单已关闭且无新增成交，清理注册表 oid=%s", oid)
            self._open_orders.pop(oid, None)
            return
        price = float(order.get("average") or order.get("price") or 0.0)
        if price <= 0:
            # P2-7 顺手修复：交易所未返回 average 时用限价兜底，避免成交价 0 落库
            price = rec["limit_price"]
        fee_info = order.get("fee") or {}
        total_fee = float(fee_info.get("cost") or 0.0)
        # 部分成交已即时记账时，交易所返回的 fee 按新增量折算，避免手续费双计
        if total_filled > 0 and recorded > 0:
            fee = total_fee * (filled / total_filled)
        else:
            fee = total_fee
        sig = Signal(rec["symbol"], side, qty=filled, strategy=rec["strategy_name"],
                     reason=rec.get("reason") or "")
        if rec.get("protective") and self.protective is not None:
            # 兜底止损已在交易所侧了结（触发或被外部撤销）：清记录，避免去撤一个不存在的单
            self.protective.forget(rec["symbol"], oid)
        # 先落库，成功后 FIFO 队列才消费/追加——防 _record_trade 异常时队列污染
        trade_id = await self._record_trade(sig, price, filled, fee, rec["strategy_name"], oid)
        # 落库成功才推进已记录量（幂等的关键）：失败时记录留在注册表且
        # recorded_filled 不动 → 下轮按同一差额重试；重试成功也不会双计。
        rec["recorded_filled"] = total_filled
        cost_price = self._apply_fifo(rec["symbol"], side, filled, price) if price > 0 else None
        # 带符号持仓账本与成本队列分离更新：价格不可信（price<=0）时成本队列按旧行为跳过，
        # 但**持仓确实变了**，必须记账，否则后续"平空封顶"会误判为持平仓。
        # 同时拿到"平/开"拆分（S2）：做空的平仓腿是 buy，只靠 side 判断不出是否该记盈亏。
        closed_qty, opened_qty = self._apply_signed(rec["symbol"], side, filled)
        await self._bus.publish(Event(EventType.ORDER_FILL, {
            "symbol": rec["symbol"], "side": side, "price": price, "qty": filled,
            "trade_id": trade_id, "fee": fee, "strategy_name": rec["strategy_name"],
            "cost_price": cost_price, "late": True,
            "closed_qty": closed_qty, "opened_qty": opened_qty,
        }, source="order_manager"))
        await self._resync_protective(rec["symbol"], price)
        # 全流程走完（已落库 + 已发事件 + 已对齐止损）才清注册表
        self._open_orders.pop(oid, None)
        log.info("[order] 迟到成交回灌: %s %s oid=%s filled=%s price=%s",
                 side, rec["symbol"], oid, filled, price)

    async def place(self, signal: Signal, last_price: float, strategy_name: str) -> Optional[dict]:
        """下单并记录成交。返回成交信息或 None（未成交/跳过）。"""
        if self.paper:
            return await self._place_paper(signal, last_price, strategy_name)
        if self.exchange is None:
            log.warning("实盘模式但交易所未就绪，跳过订单 %s", signal)
            return None
        return await self._place_live(signal, last_price, strategy_name)

    def _resolve_qty(self, signal: Signal, price: float) -> float:
        """把信号换算成实际下单数量（**按方向分支**，与回测 `_matching._execute_fill` 同口径）。

        2026-10 修复（S4）：此前卖单一律取"当前多头持仓"、买入一律取"现金"，**没有任何做空
        分支** —— 做空支持落在 PaperAccount / _matching / dual_ma 三层，唯独这里的数量换算没改：
          * 空仓 sell（开空）恒得 0 ⇒ 引擎静默丢单（回测同一信号能开 −0.1）；
          * 空头回补的 buy 按现金定量（开空 proceeds 已计入现金，通常远大于空头规模）
            ⇒ 被风控"超过最大仓位比例"拦住（**止损无法离场**），或平空后翻成净多头。
        分支口径逐条对齐 `backtest/_matching.py`：
          平空（buy, pos<0）→ `min(qty or |pos|, |pos|)`（:100-103，绝不反手做多）
          开多/加多（buy, pos>=0）→ `cash*size_pct*lev/price`，lev<=1 时钳现金上限（:144-145）
          平多（sell, pos>0）→ 持仓（按 size_pct 比例）
          开空（sell, pos<=0 且允许做空）→ `cash*size_pct*lev/price`（:203-205）
        现货语义（short_enabled=False 且 leverage=1）下与修复前逐位一致。
        """
        if signal.qty:
            return signal.qty
        if not self.paper_account:
            return 0.0
        pos = float(self.paper_account.positions.get(signal.symbol, {}).get("qty", 0.0) or 0.0)
        cash = float(self.paper_account.cash)
        if signal.side == "buy":
            if pos < 0:
                # 平空回补：封顶在空头规模（镜像 _matching.py:102-103）
                qty = float(signal.qty) if signal.qty else abs(pos)
                return min(qty, abs(pos))
            # 2026-10 杠杆：qty 按 cash×size_pct×leverage 名义下单（回测口径）；
            # lev<=1（现货）仍钳制现金上限（留手续费），lev>1 允许现金负债（研究口径）。
            qty = cash * float(signal.size_pct or 0.5) * self.leverage / price
            if self.leverage <= 1.0:
                fee_rate = getattr(self.paper_account, "fee_rate", 0.001)
                qty = min(qty, cash / (price * (1 + fee_rate)))
            return qty
        # 卖出
        if pos > 0:
            # 平多：全部持仓（或按比例）
            pct = float(signal.size_pct or 1.0)
            return min(pos, pos * pct) if pct < 1.0 else pos
        if self._short_ok():
            # 开空：镜像 _matching.py:203-205（pos==0 的 sell 是开空）
            return max(cash * float(signal.size_pct or 1.0) * self.leverage / price, 0.0)
        return 0.0

    async def _place_paper(self, signal: Signal, last_price: float, strategy_name: str) -> Optional[dict]:
        try:
            # 成交价建模与回测引擎对齐：
            # - 限价单：按限价成交，不叠加滑点（与 backtest/_matching._limit_fill_ratio 一致）
            # - 市价单：买入按 last_price*(1+slippage)、卖出按 last_price*(1-slippage)，
            #   与 backtest 的 open*(1±slippage) 同向。此前纸面恒按 last_price 成交
            #   且无滑点，导致纸面系统性比回测更乐观、实盘结果无法复现回测。
            if signal.limit_price is not None:
                price = signal.limit_price
            else:
                price = last_price
                slippage = getattr(self.paper_account, "slippage", 0.0005) if self.paper_account else 0.0005
                if slippage:
                    price = price * (1 + slippage) if signal.side == "buy" else price * (1 - slippage)
            # 数量在滑点后的成交价上换算（与回测 _execute_fill 的 cash*size_pct/fill_price 同口径）
            qty = self._resolve_qty(signal, price)
            if qty <= 0:
                log.info("[order] 纸面订单跳过（数量为 0）：%s %s", signal.side, signal.symbol)
                return None
            # 使用账户配置的手续费率（默认 0.1%）
            fee_rate = getattr(self.paper_account, "fee_rate", 0.001) if self.paper_account else 0.001
            fee = qty * price * fee_rate
            fill = self.paper_account.apply_fill(signal.symbol, signal.side, qty, price, fee)
        except ValueError as e:
            # 余额/持仓不足等边界：曾直接抛出中断整根 K 线处理
            # （事件被 bus 吞掉，后续止损止盈信号全部丢失）
            log.warning("[order] 纸面成交被拒（%s %s）: %s", signal.side, signal.symbol, e)
            return None
        except Exception:  # noqa: BLE001
            log.exception("[order] 纸面成交异常: %s", signal)
            return None
        trade_id = await self._record_trade(signal, price, qty, fee, strategy_name)
        await self._bus.publish(Event(EventType.ORDER_FILL, {
                "symbol": signal.symbol, "side": signal.side, "price": price, "qty": qty, "trade_id": trade_id,
                "fee": fee, "cost_price": fill.get("cost_price"), "strategy_name": strategy_name,
                # S2：把"这一笔有多少是平仓"透传给引擎——做空的平仓腿是 buy，
                # 只靠 side 判断不出是否该记已实现盈亏。
                "closed_qty": fill.get("closed_qty", 0.0), "opened_qty": fill.get("opened_qty", 0.0),
            }, source="order_manager"))
        return {"price": price, "qty": qty, "fee": fee, "trade_id": trade_id, "cash": fill["cash"],
                "cost_price": fill.get("cost_price"),
                "closed_qty": fill.get("closed_qty", 0.0), "opened_qty": fill.get("opened_qty", 0.0)}

    async def _resolve_live_qty(self, signal: Signal, price: float) -> float:
        """实盘下单数量换算（**按方向分支**，口径与纸面/回测统一）。

        2026-10 修复：
          * S4：此前卖单一律"按持仓比例"、买入一律"按报价币可用现金" —— 没有做空分支。
            空仓开空恒得 0（静默丢单）；空头回补按现金定量（可能被风控挡住或平空翻多）。
            现改为与 `_resolve_qty`/`_matching._execute_fill` 同一套方向分支，
            持仓取**本地带符号账本**优先（合约模式下余额 base free 常为 0）。
          * S6：此前买入漏乘 `self.leverage`，实盘仓位恒为纸面/回测的 1/lev
            （风控却按 lev 倍估名义额 → 判定基数差 lev 倍）。
        """
        if signal.qty:
            return float(signal.qty)
        try:
            bal = await self.exchange.fetch_balance()
        except Exception as e:  # noqa: BLE001
            log.warning("[order] 获取实盘余额失败，无法换算下单数量: %s", e)
            return 0.0
        quote = quote_currency(signal.symbol)
        base = base_currency(signal.symbol)
        free_quote = float(bal.get(quote, {}).get("free", 0.0) or 0.0)
        bal_base = float(bal.get(base, {}).get("free", 0.0) or 0.0)
        # 带符号持仓：本地账本优先；无本地记录时退回"余额 base 视为多头"
        signed = self._signed_position(signal.symbol)
        pos = signed if abs(signed) > 1e-12 else bal_base
        if signal.side == "buy":
            if pos < 0:
                # 平空回补：封顶在空头规模，绝不反手做多（镜像 _matching.py:102-103）
                return min(abs(pos), abs(pos))
            qty = free_quote * float(signal.size_pct or 0.5) * self.leverage / price
            if self.leverage <= 1.0:
                # 留出手续费空间，避免下单被拒（lev>1 允许现金负债，不夹）
                qty = min(qty, free_quote / (price * (1 + 0.001)))
            return max(qty, 0.0)
        # 卖出
        if pos > 0:
            pct = float(signal.size_pct or 1.0)
            return min(pos, pos * pct) if pct < 1.0 else pos
        if self._short_ok():
            # 开空（pos==0 的 sell）：镜像 _matching.py:203-205
            return max(free_quote * float(signal.size_pct or 1.0) * self.leverage / price, 0.0)
        return 0.0

    def _market_spec(self, symbol: str) -> Optional[dict]:
        """交易所市场规格（精度/限额）。不可用时返回 None——规格是附加信息，
        绝不能因为它读不到就让下单链路崩掉。"""
        if self.exchange is None:
            return None
        try:
            return self.exchange.market(symbol)
        except Exception as e:  # noqa: BLE001
            log.warning("[order] 读取市场规格失败（本轮跳过精度修正）%s: %s", symbol, e)
            return None

    def _fit_live_qty(self, symbol: str, qty: float, price: float, side: str) -> float:
        """按交易所规格修正下单数量：精度截断 + 最小名义额。

        曾把原始 float 直接发给交易所：数量带十几位小数 → 精度拒单，小额单 →
        minNotional 拒单，两类错误都只在 _place_live 的宽泛 except 里留一行日志。
        卖单截断为 0 时原样返回——把止损单截成 0 等于不平仓，宁可让交易所裁决。
        """
        if qty <= 0:
            return qty
        mkt = self._market_spec(symbol)
        if not mkt:
            return qty
        try:
            rounded = float(self.exchange.amount_to_precision(symbol, qty))
        except Exception as e:  # noqa: BLE001
            log.warning("[order] 数量精度换算失败（原样下单）%s: %s", symbol, e)
            return qty
        if side == "sell":
            qty_min = float(((mkt.get("limits") or {}).get("amount") or {}).get("min") or 0.0)
            # 粉尘仓守卫（实盘证据 2026-09-18）：按最小额买入后手续费以 base 扣除，
            # 持仓 0.00000999 < min_amount 0.00001 → 市价平仓被 OKX 拒 51020，
            # 且反复重试都失败。此时明确报错并跳过，而不是每根K线打一次无效下单。
            # 仅当"原始数量本身"低于交易所最小量才判定为粉尘；若只是精度截断为 0
            # （原始量 ≥ min），仍按旧行为原样发出，交由交易所裁决。
            if qty_min > 0 and qty < qty_min:
                log.error("[order] 粉尘仓：卖出量 %s 低于交易所最小下单量 %s（%s），"
                          "无法平仓，请合并/兑换小额资产后处理", qty, qty_min, symbol)
                # 可见化（2026-10）：此前只写日志，用户界面/手机端完全看不到"平不掉仓"
                self._alert("CRITICAL", "order_dust_position",
                            f"{symbol} 卖出量 {qty} 低于交易所最小下单量 {qty_min}，"
                            "无法平仓（需合并/兑换小额资产）", key=symbol)
                return 0.0
            return rounded if rounded > 0 else qty
        cost_min = float(((mkt.get("limits") or {}).get("cost") or {}).get("min") or 0.0)
        if rounded <= 0 or (cost_min > 0 and price > 0 and rounded * price < cost_min):
            log.warning("[order] 买单低于交易所下限，跳过 %s: qty=%s 名义额=%s（最小 %s）",
                        symbol, rounded, rounded * price, cost_min)
            # 可见化：这类"静默跳过"此前只落日志 —— 用户看到的是"策略不发单"，
            # 与风控拦截一样属于最容易误判为故障的形态
            self._alert("WARNING", "order_below_exchange_min",
                        f"{symbol} 买单名义额 ${rounded * price:.2f} 低于交易所最小 "
                        f"${cost_min:.2f}，已跳过（需加大资金或提高 size_pct）",
                        key=f"{symbol}:{cost_min}")
            return 0.0
        return rounded

    def _fit_live_price(self, symbol: str, price: Optional[float]) -> Optional[float]:
        """限价按交易所 tick 截断（市价单传 None 即原样返回）。"""
        if not price or not self._market_spec(symbol):
            return price
        try:
            rounded = float(self.exchange.price_to_precision(symbol, price))
        except Exception as e:  # noqa: BLE001
            log.warning("[order] 价格精度换算失败（原样下单）%s: %s", symbol, e)
            return price
        return rounded or price

    # ---------- 合约路由（2026-10-19：口径见 core/contract.py） ----------
    def _is_contract_mode(self) -> bool:
        """是否走合约下单路径：leverage>1 / isolated / 全局 contract_short。

        本地撮合交易所（simulated）没有合约接口，仍走原实盘状态机（它的撮合语义
        是现货记账），否则模拟盘在杠杆设置下会整条链路拒单。
        """
        if getattr(self.exchange, "is_local_matching", False):
            return False
        return self.spec.is_contract or bool(getattr(settings, "contract_short", False))

    def _exchange_symbol(self, symbol: str) -> str:
        """下单/查询用的交易所 symbol：合约模式转 swap 统一代码。"""
        if self._is_contract_mode():
            return ExchangeManager.to_swap_symbol(symbol)
        return symbol

    def _is_closing_order(self, signal: Signal) -> bool:
        """该笔是否在减少既有仓位（合约平仓必须带 reduceOnly，防反向开仓）。"""
        pos = self._signed_position(signal.symbol)
        if signal.side == "buy":
            return pos < 0
        return pos > 0

    def _contract_params(self, client_oid: str, reduce_only: bool) -> dict:
        """合约下单参数：tdMode 必须显式传（create_contract_order 默认 isolated）。"""
        params = {"tdMode": self.spec.margin_mode, "clientOrderId": client_oid}
        if reduce_only:
            params["reduceOnly"] = True
        return params

    async def _submit_create_order(self, signal: Signal, qty: float,
                                   limit_price: Optional[float], client_oid: str) -> dict:
        """按模式选择下单 API：合约 → create_contract_order；现货 → create_order。"""
        if self._is_contract_mode():
            reduce_only = self._is_closing_order(signal)
            return await self.exchange.create_contract_order(
                self._exchange_symbol(signal.symbol), signal.order_type, signal.side,
                qty, limit_price, reduce_only=reduce_only,
                params=self._contract_params(client_oid, reduce_only))
        return await self.exchange.create_order(
            signal.symbol, signal.order_type, signal.side, qty, limit_price,
            params={"clientOrderId": client_oid})

    async def _place_live(self, signal: Signal, last_price: float, strategy_name: str) -> Optional[dict]:
        try:
            return await self._place_live_inner(signal, last_price, strategy_name)
        finally:
            # 卖出前会主动撤掉服务端兜底止损（避免余额锁定/重复卖出），
            # 因此不论这笔成不成、跳不跳过，结束时都要重新对齐
            await self._resync_protective(signal.symbol, last_price)

    async def _place_live_inner(self, signal: Signal, last_price: float, strategy_name: str) -> Optional[dict]:
        try:
            if signal.side == "sell" and self.protective is not None:
                # 2026-10-19 P1 修复：此前忽略 release() 返回值——撤单失败时交易所侧
                # 兜底止损仍在，再下卖单可能**重复卖出同一持仓**（合约变反向空头）。
                _released = await self.protective.release(signal.symbol)
                if not _released:
                    log.error("[order] 兜底止损撤单失败，中止本次卖单以防重复卖出: %s",
                              signal.symbol)
                    _mon = getattr(self, "_monitor", None)
                    if _mon is not None:
                        try:
                            _mon.alert("CRITICAL", "protective_release_failed",
                                       f"{signal.symbol} 兜底止损撤单失败，已中止本次卖单"
                                       "（防止同一持仓被卖两次）", key=signal.symbol)
                        except Exception:  # noqa: BLE001 告警失败不影响中止决策
                            pass
                    return None
            # 限价先按 tick 截断，数量再按 stepSize/minNotional 修正：
            # 曾两者都原样发出，规格不符的单被子交易所拒（只在宽泛 except 里留日志）
            # 合约模式用 swap 统一代码取规格（现货 symbol 在合约市场里不存在）。
            route_symbol = self._exchange_symbol(signal.symbol)
            limit_price = self._fit_live_price(route_symbol, signal.limit_price)
            price = limit_price or last_price
            qty = await self._resolve_live_qty(signal, price)
            qty = self._fit_live_qty(route_symbol, qty, price, signal.side)
            if qty <= 0:
                log.warning("[order] 实盘下单跳过（数量为 0：余额不足/低于最小名义额/换算失败）：%s %s",
                            signal.side, signal.symbol)
                return None
            if self._is_contract_mode() and not callable(
                    getattr(self.exchange, "create_contract_order", None)):
                # 选错路径必须显式失败：静默回落现货 create_order 会把永续单发成现货单
                log.error("[order] 合约模式（leverage=%s, margin_mode=%s, contract_short=%s）"
                          "但交易所未提供 create_contract_order，拒绝下单：%s %s",
                          self.spec.leverage, self.spec.margin_mode,
                          bool(getattr(settings, "contract_short", False)),
                          signal.side, signal.symbol)
                return None
            client_oid = self._new_client_oid()
            # 本地撮合交易所（simulated 模式）需要引擎侧的**市场参考价**：它的
            # 市价单按"最近价 ± 滑点"成交，而 _last_price 只由 set_last_price()
            # 赋值——生产路径从不喂价（只有测试调），于是恒回落到硬编码 50000，
            # 真实价 60000 也按 50000 成交：成交价/现金/持仓/PnL 全与行情脱节，
            # 策略 on_fill 的 _entry 也记错 → 立刻误判为止盈/止损。
            # 只喂市场参考价 last_price（不喂限价单的限价——那会把限价当最新价，
            # 让后续市价单按一个并不存在的价格成交）；仅本地撮合生效，
            # 真实交易所（无 is_local_matching）行为完全不变。
            if last_price and last_price > 0 and getattr(self.exchange, "is_local_matching", False):
                set_feeder = getattr(self.exchange, "set_last_price", None)
                if set_feeder is not None:
                    try:
                        set_feeder(float(last_price))
                    except Exception as e:  # noqa: BLE001  # 喂价失败不阻断下单（最坏退回旧行为）
                        log.warning("[order] 本地撮合交易所喂价失败（继续下单）%s: %s",
                                    signal.symbol, e)
            order = await self._place_live_settle(signal, qty, limit_price, price, client_oid)
            if order is None:
                return None
            # filled 口径：仅 status=="closed" 允许用 amount 兜底成交数量；
            # open 且 filled 为 None/0 → 保持 0（曾 `filled or amount` 在挂单未
            # 成交时误判全量成交——虚拟持仓/on_fill 假触发/频率计数污染）
            status = order.get("status", "closed")
            filled = float(order.get("filled") or 0.0)
            if status == "closed" and filled <= 0:
                filled = float(order.get("amount") or 0.0)
            price = float(order.get("average") or order.get("price") or 0.0)
            if price <= 0:
                # P2-7 同款兜底（对账回灌路径 _backfill_fill 已有）：部分交易所/
                # 部分时刻市价单不回传 average/price（ccxt 统一结构里为 None），
                # 曾直接按 0 落库——Trade.price/value=0、ORDER_FILL 事件 price=0，
                # 卖出 PnL 被算成 -(成本×数量)，污染每日盈亏与连亏冷却。
                # 限价单用限价、市价单用引擎参考价兜底。
                price = float(limit_price or last_price or 0.0)
            fee_info = order.get("fee") or {}
            fee = float(fee_info.get("cost") or 0.0)
            # 部分成交且仍挂单：剩余部分交易所继续撮合——落库成功后再登记
            # 对账注册表（M2），recorded_filled 才与已落库 Trade 一致
            partial_open = order.get("status") != "closed" and filled > 0
            if filled <= 0:
                # 限价单未成交（挂单中）：不落库、不发事件、返回 None——
                # 曾把 qty=0 当成交处理，导致策略 on_fill 假触发、频率计数污染
                log.info("[order] 实盘订单未成交（挂单中），跳过记录: %s %s oid=%s",
                         signal.side, signal.symbol, order.get("id", ""))
                return None
            # M1：成交入 FIFO 成本队列（buy 追加 lot / sell FIFO 摊销），
            # 返回成本价供 _record_fill 记账，与回测引擎 lots 口径一致。
            # 必须在 _record_trade 成功后执行，否则 _record_trade 抛出异常时
            # FIFO 队列已消费但 Trade 未落库，后续同 symbol 的 sell 成本基准偏移。
            # S1 第二触发点：`_record_trade` 落库失败此前会让整笔已成交订单掉进下面的
            # 宽泛 except → 返回 None，而交易所侧**已经成交**：本地 Trade=0、注册表={}、
            # 无策略 _entry、无兜底止损（实测 cash=4992.50 positions={'BTC':0.1}）。
            # 现在先把交易所 order id 登记进对账注册表（recorded_filled=0 → 由对账按
            # 交易所真实 filled 回灌 Trade），再安全退出。
            _oid = order.get("id", "")
            try:
                trade_id = await self._record_trade(signal, price, filled, fee, strategy_name, _oid)
            except Exception as e:  # noqa: BLE001
                log.exception("[order] 成交落库失败（已登记对账兜底，避免本地零痕迹）oid=%s: %s",
                              _oid, e)
                if _oid:
                    self._register_open_order(_oid, signal, qty, price, client_oid=client_oid)
                    self._open_orders[_oid]["recorded_filled"] = 0.0
                return None
            cost_price = self._apply_fifo(signal.symbol, signal.side, filled, price) if price > 0 else None
            # 带符号持仓账本（S4）：与成本队列分开更新——price<=0 时成本队列按旧行为跳过，
            # 但持仓已变，必须记账（否则平空封顶/开空判定会误判为持平仓）。
            # 返回值给出"平/开"拆分（S2）：实盘做空的平仓腿是 buy，只靠 side 判断不出。
            closed_qty, opened_qty = self._apply_signed(signal.symbol, signal.side, filled)
            if partial_open:
                oid = order.get("id", "")
                if oid:
                    self._register_open_order(oid, signal, qty, price, client_oid=client_oid)
                    self._open_orders[oid]["recorded_filled"] = filled
                    log.warning("[order] 订单部分成交且仍挂单（已登记对账，后续成交回灌）: %s %s oid=%s filled=%s/%s",
                                signal.side, signal.symbol, oid, filled, qty)
            await self._bus.publish(Event(EventType.ORDER_FILL, {
                "symbol": signal.symbol, "side": signal.side, "price": price, "qty": filled, "trade_id": trade_id,
                "fee": fee, "cost_price": cost_price, "strategy_name": strategy_name,
                "closed_qty": closed_qty, "opened_qty": opened_qty,
            }, source="order_manager"))
            return {"price": price, "qty": filled, "fee": fee, "trade_id": trade_id,
                    "cost_price": cost_price, "closed_qty": closed_qty, "opened_qty": opened_qty}
        except Exception:  # noqa: BLE001  # 实盘下单整体 guard：含 DB 落库（_record_trade）、交易所交互、FIFO 记账等多环节，保留宽泛以防单点异常导致引擎无响应
            log.exception("[order] 实盘下单失败: %s", signal)
            return None

    async def _record_trade(self, signal: Signal, price: float, qty: float, fee: float,
                            strategy_name: str, order_id: str = "") -> int:
        from core.database import Trade
        async with self._db.session() as s:
            trade = Trade(exchange="paper" if self.paper else "live", symbol=signal.symbol,
                          side=signal.side, price=price, qty=qty, value=price * qty, fee=fee,
                          strategy=strategy_name, order_id=order_id, reason=signal.reason)
            s.add(trade)
            await s.commit()
        # commit 已完成 flush，自增主键已回填（expire_on_commit=False）；refresh 是
        # 多余的一次 SELECT 往返（信号→下单热路径）。返回 id 供 update_trade_pnl 使用。
        return trade.id

    async def cancel(self, order_id: str, symbol: str) -> None:
        if not self.paper and self.exchange:
            await self.exchange.cancel_order(order_id, symbol)


    async def _place_live_settle(self, signal: Signal, qty: float, limit_price, price: float,
                                 client_oid: str) -> Optional[dict]:
        """实盘下单创建 + 成交确认（拆分自 _place_live_inner）。

        - create 带重试（网络异常复用同一 clientOrderId）；
        - 创建失败/响应丢失 → 登记 create 意图交对账认领（GAP-03），返回 None；
        - 市价单视作成交；限价单轮询状态，轮询失败/超时未成交 → 撤单并登记注册表
          兜底（曾静默丢单=隐性敞口），返回 None。
        - 返回：settled 后的 order（closed 或部分成交）。
        """
        # 阶段五冷启动优化：`import ccxt` 从模块级下沉到本方法（实盘路径）。
        # ccxt 是重依赖（实测 import 约 200-320ms，占冷启动 40%+）；而本方法
        # 只在实盘下单（!paper）时调用——纸面/模拟模式与全部测试路径不再为它
        # 付启动税。ccxt 仅用于两处 except 的异常类型，无模块级常量依赖。
        import ccxt
        # GAP-03 修复（S1）：**create 之前**就登记意图。
        # 此前只在"重试耗尽且异常全是网络类"时才登记 —— 但幂等重试天然会遇到的第二种形态
        # （首次 create 已到交易所/响应丢失，重试带着同一 clientOrderId 被判重复：
        # OKX 51016 / Binance -2010，都属 InvalidOrder/ExchangeError 而**非网络异常**）
        # 会直接冒泡到 `_place_live_inner` 的宽泛 except，注册表一个键都没有。
        # 实测该形态下交易所侧已成交（cash=4992.50 positions={'BTC':0.1}）而本地
        # Trade=0 行、注册表={}、无策略 _entry（→ 无软止损）、无兜底止损，
        # 对账循环也永远发现不了它（它不在任何列表里）。
        # 预登记后：网络异常、拒单（含重复 id）、任何未预期异常都会留下可认领的意图。
        self._register_create_intent(client_oid, signal, qty, price)
        route_symbol = self._exchange_symbol(signal.symbol)
        order = None
        create_err: Optional[Exception] = None
        for attempt in range(_CREATE_RETRIES + 1):
            try:
                order = await self._submit_create_order(
                    signal, qty, limit_price, client_oid)
                break
            except (ccxt.NetworkError, ccxt.RequestTimeout, asyncio.TimeoutError) as e:
                log.warning("[order] create 网络异常（第 %d/%d 次），复用 clientOrderId=%s: %s",
                            attempt + 1, _CREATE_RETRIES + 1, client_oid, e)
                if attempt < _CREATE_RETRIES:
                    await asyncio.sleep(0.5 * (attempt + 1))
            except Exception as e:  # noqa: BLE001
                # 非网络异常（最常见的是幂等重试的"重复 clientOrderId" —— 那说明订单
                # **已经存在**）。不再让它冒泡成静默丢单：意图已登记，交对账按
                # clientOrderId 认领。
                create_err = e
                break
        if order is None:
            log.warning("[order] create 失败（%s，意图已登记待对账认领）clientOrderId=%s %s %s: %s",
                        "非网络异常" if create_err is not None else "网络异常耗尽重试",
                        client_oid, signal.side, signal.symbol, create_err or "")
            # 可见化：下单失败是"钱相关"的最高优先事件，必须让用户看到（含 clientOrderId 便于对账）
            self._alert(
                "CRITICAL", "order_create_failed",
                f"{signal.side} {signal.symbol} 下单失败（clientOrderId={client_oid}）："
                f"{str(create_err or '网络异常耗尽重试')[:120]}；意图已登记，等待对账认领",
                key=f"{signal.symbol}:{signal.side}")
            return None
        # create 成功且拿到真实 order id：此后由真实 id 跟踪，撤掉预登记的意图键。
        # 不撤的话它会永久留在注册表里 —— S3 正是被这种"幽灵意图"把
        # `_pending_sell_qty` 算成已锁定的基础币，进而把兜底止损算成 0 而撤掉。
        _real_oid = order.get("id")
        if _real_oid:
            self._open_orders.pop(f"{_INTENT_PREFIX}{client_oid}", None)
        # 简化：市价单直接视为成交；限价单轮询状态（重试 3 次，间隔 1s——
        # 曾单次 fetch_order，网络抖动时订单已成交却返回 None，
        # 系统无 Trade 记录/on_fill 不触发，下次同向信号重复下单）
        status = order.get("status", "closed")
        if status != "closed":
            oid = order.get("id")
            if oid:
                for _ in range(3):
                    try:
                        order = await self.exchange.fetch_order(oid, route_symbol)
                    except Exception as e:  # noqa: BLE001
                        # 轮询期间网络异常：订单在交易所侧仍挂单/可能已成交，
                        # 但本地无 Trade 记录、未进注册表——对账循环无从得知它的
                        # 存在，静默丢失 = 隐性敞口。立即登记注册表交给对账兜底
                        # （曾异常冒泡到外层宽泛 except 被吞，仅留一行日志）。
                        log.warning("[order] 轮询订单状态失败，登记对账兜底 oid=%s: %s",
                                    oid, e)
                        self._register_open_order(oid, signal, qty, price, client_oid=client_oid)
                        return None
                    if order.get("status") == "closed" or float(order.get("filled") or 0.0) > 0:
                        break
                    await asyncio.sleep(1.0)
                status = order.get("status", "closed")
                if status != "closed" and float(order.get("filled") or 0.0) <= 0:
                    # 轮询超时仍未成交：主动撤单（防限价单滞留交易所产生隐性敞口）
                    try:
                        await self.exchange.cancel_order(oid, route_symbol)
                    except Exception as e:  # noqa: BLE001
                        log.warning("[order] 限价单撤单失败（保留注册表对账兜底）: %s %s oid=%s: %s",
                                    signal.side, signal.symbol, oid, e)
                    # 撤单竞态：撤销瞬间可能已成交，复核一次再判
                    try:
                        order = await self.exchange.fetch_order(oid, route_symbol)
                    except (ccxt.NetworkError, asyncio.TimeoutError) as e:  # 撤单后复核：网络错误或超时属于已知异常类型
                        log.warning("[order] 撤单后复核失败: %s", e)
                    if order.get("status") != "closed" and float(order.get("filled") or 0.0) <= 0:
                        # 确认未成交（仍 open）：登记注册表，交给对账循环回灌迟到成交
                        self._register_open_order(oid, signal, qty, price, client_oid=client_oid)
                        log.warning("[order] 限价单超时未成交已撤单，登记对账: %s %s oid=%s",
                                    signal.side, signal.symbol, oid)
        return order
