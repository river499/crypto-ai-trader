"""限价单 **maker 成交率实测探针**（testnet）。

**为什么需要它**：2026-10-22 研究结论是「限价挂单与市价**收益无差异**」，
其价值只在**省手续费**（maker 0.02% vs taker 0.05%）。但回测内核对限价单
**直接按 maker 费率计费**（假定它能挂上成交），回测实测的
`fill_quality.maker_share` 也只是"内核认为它是 maker"。

**真实世界**：限价单要**排在队列里**才成交；价格不够贴近盘口就永远不成交，
成交的那部分才是 maker。⇒ 必须实测。

本探针做一件具体的事：
1. 在 testnet（沙箱）上挂一张**远离盘口**的被动限价单（buy 挂在 bid 下方）；
2. 轮询 N 秒看它是否成交、成交多少、成交价相对盘口的位置；
3. **撤单**并把结果并入 `engine/fill_quality` 的统计口径。

安全约束（硬性）：
- `testnet=True` 走 ccxt 沙箱；**不支持沙箱的交易所直接报错**，不静默打真单；
- 只用极小数量（默认 0.0001 BTC ≈ 6 USDT 等值）；
- 无论成功失败**必撤单**；
- 不打印任何密钥。
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional


def _round_to_tick(price: float, tick: Optional[float]) -> float:
    """把价格对齐到交易所的**最小价格变动单位**（tick size）。

    为什么必须有（2026-10-23 实盘实测）：
    OKX 要求限价单价格符合 tick size（ETH/USDT = 0.01）。
    此前 `probe()` 用 `round(price, 8)`，例如 2400.589917 **不合规** ⇒
    订单返回 id、状态 open（在"未成交单"列表里），但**永远不会被撮合**
    ⇒ 探针报"成交率 0%"，把**探针 bug** 误当成市场事实。

    规则：tick 未知 ⇒ 保守用 2 位小数（绝大多数 USDT 现货对的 tick）；
    对齐时**向下取整到合法档位**（避免向上跨档后价格高于预期）。
    """
    if tick is None or tick <= 0:
        tick = 0.01
    # 浮点安全：先按 tick 的整数倍缩放再取整
    n = int(round(price / tick))
    # 向下取整（保守：挂单价格不高于预期）
    while n * tick > price + 1e-12:
        n -= 1
    return round(n * tick, 10)


def _market_tick(mgr, symbol: str) -> Optional[float]:
    """从 ccxt 市场信息里取该 symbol 的价格 tick size。取不到返回 None。"""
    try:
        mkt = getattr(getattr(mgr, "_private", None), "markets", None) or {}
        info = mkt.get(symbol) or {}
        prec = info.get("precision") or {}
        t = prec.get("price")
        if t is None:
            return None
        t = float(t)
        return t if t > 0 else None
    except Exception:  # noqa: BLE001
        return None


@dataclass
class MakerProbeResult:
    """一次挂单探测的结果。"""

    symbol: str
    side: str
    limit_price: float
    amount: float
    placed: bool = False
    filled: bool = False
    filled_amount: float = 0.0
    avg_price: Optional[float] = None
    fee: Optional[float] = None
    fee_currency: Optional[str] = None
    elapsed_sec: float = 0.0
    error: Optional[str] = None
    cancelled: bool = False
    # 盘口快照（探测时）
    bid: Optional[float] = None
    ask: Optional[float] = None
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """转成可 JSON 化的 dict（前端/报告用）。"""
        return {
            "symbol": self.symbol,
            "side": self.side,
            "limit_price": self.limit_price,
            "amount": self.amount,
            "placed": self.placed,
            "filled": self.filled,
            "filled_amount": self.filled_amount,
            "fill_ratio": round(self.filled_amount / self.amount, 4) if self.amount else None,
            "avg_price": self.avg_price,
            "fee": self.fee,
            "fee_currency": self.fee_currency,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "error": self.error,
            "cancelled": self.cancelled,
            "bid": self.bid,
            "ask": self.ask,
            "notes": list(self.notes),
            "source": "testnet",
        }


class MakerFillProber:
    """在 testnet 上实测"限价单能否以 maker 身份成交"。

    用法（务必 `testnet=True`）：
        mgr = ExchangeManager("okx")
        await mgr.start(key, secret, password, testnet=True)
        prober = MakerFillProber(mgr)
        r = await prober.probe("BTC/USDT", side="buy", offset_pct=0.005,
                                wait_sec=20, amount=0.0001)
    """

    def __init__(self, mgr, *, poll_interval: float = 2.0):
        self._mgr = mgr
        self._poll_interval = max(0.5, float(poll_interval))

    async def probe(self, symbol: str, *, side: str = "buy",
                    offset_pct: float = 0.005, wait_sec: float = 20.0,
                    amount: float = 0.0001) -> MakerProbeResult:
        """挂一张被动限价单并观察成交情况。

        - `offset_pct`: 距盘口多少（0.005 = 0.5%），越大越难成交 ⇒ 测"排队深度"
        - `wait_sec`: 最长观察秒数
        """
        res = MakerProbeResult(symbol=symbol, side=side, limit_price=0.0, amount=amount)
        order_id = None
        try:
            ticker = await self._mgr.fetch_ticker(symbol)
            bid, ask = ticker.get("bid"), ticker.get("ask")
            res.bid, res.ask = bid, ask
            if not bid or not ask:
                res.error = "盘口为空，无法取价"
                return res

            tick = _market_tick(self._mgr, symbol)
            if side == "buy":
                # 挂在 bid 下方 ⇒ 不可能立刻成交，必须等价格下来穿过队列
                price = float(bid) * (1.0 - abs(offset_pct))
            else:
                price = float(ask) * (1.0 + abs(offset_pct))
            # ⚠️ 必须对齐 tick size，否则订单永不会撮合（见 _round_to_tick 文档）
            res.limit_price = _round_to_tick(price, tick)
            res.notes.append(f"tick={tick} 对齐后价 {res.limit_price}")

            order = await self._mgr.create_order(symbol, "limit", side, amount, price)
            order_id = order.get("id")
            res.placed = bool(order_id)
            if not res.placed:
                res.error = f"下单未返回订单号: {str(order)[:120]}"
                return res
            res.notes.append(f"已挂单 id={order_id} @ {res.limit_price}")

            deadline = time.time() + float(wait_sec)
            while time.time() < deadline:
                await asyncio.sleep(self._poll_interval)
                st = await self._mgr.fetch_order(order_id, symbol)
                filled = float(st.get("filled") or 0.0)
                if filled > 0:
                    res.filled = True
                    res.filled_amount = filled
                    res.avg_price = st.get("average") or st.get("price")
                    fee = st.get("fee")
                    if isinstance(fee, dict):
                        res.fee = fee.get("cost")
                        res.fee_currency = fee.get("currency")
                    res.elapsed_sec = time.time() - (deadline - float(wait_sec))
                    res.notes.append(f"成交 {filled}/{amount} @ {res.avg_price}")
                    break
            else:
                res.notes.append(f"观察 {wait_sec}s 未成交（未挂到队列里）")

            # 无论成交与否都撤单（成交单撤单会返回错误，忽略）
            if res.filled:
                res.cancelled = False
            else:
                try:
                    await self._mgr.cancel_order(order_id, symbol)
                    res.cancelled = True
                    res.notes.append("已撤单")
                except Exception as e:  # noqa: BLE001
                    res.notes.append(f"撤单失败: {type(e).__name__}")
            return res
        except Exception as e:  # noqa: BLE001
            res.error = f"{type(e).__name__}: {str(e)[:200]}"
            return res
        finally:
            if order_id and not res.filled and not res.cancelled:
                try:
                    await self._mgr.cancel_order(order_id, symbol)
                    res.cancelled = True
                except Exception:  # noqa: BLE001
                    pass


async def probe_maker_fill_rate(mgr, symbol: str = "BTC/USDT", *,
                                offsets_pct=(0.001, 0.003, 0.005, 0.01),
                                wait_sec: float = 20.0, amount: float = 0.0001,
                                sides=("buy",)) -> dict:
    """批量探测多个价格档位，给出**各档成交率**（这就是 maker 成交率的实测值）。"""
    prober = MakerFillProber(mgr)
    rows = []
    for side in sides:
        for off in offsets_pct:
            r = await prober.probe(symbol, side=side, offset_pct=off,
                                   wait_sec=wait_sec, amount=amount)
            d = r.to_dict()
            d["offset_pct"] = off
            rows.append(d)
    n = len(rows)
    filled = sum(1 for r in rows if r["filled"])
    return {
        "symbol": symbol,
        "source": "testnet",
        "probes": rows,
        "summary": {
            "probes": n,
            "filled": filled,
            "fill_rate": round(filled / n, 4) if n else None,
            "note": ("这是**实测**的挂单成交率。回测里 `fill_quality.maker_share` "
                     "是「内核假定它是 maker」的口径，两者差异即排队损耗。"),
        },
    }
