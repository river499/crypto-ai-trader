"""成交质量统计（2026-10-22 item 2）。

**背景**：2026-10-22 的研究结论是「限价挂单（挂支撑/阻力位）与市价**收益无差异**，
胜 0 / 平 11 / 负 1」，其价值只在**省手续费**（maker 0.02% vs taker 0.05%）。
但那依赖一个**未被验证的前提**：限价单真的能以 maker 身份成交。
回测里 `_order_fee_rate` 对限价单直接按 maker 费率计费 —— 也就是说
**回测"假定"了 maker 成交**，而没有任何指标能回答"到底成交了多少、以什么身份成交"。

本模块补上这个**可观测性缺口**（在回测内核里统计，真实成交接入后同一套口径）：
- `maker_fills` / `taker_fills`：成交笔数（按订单类型）
- `limit_orders` / `limit_expired`：限价挂单数 / 超时未成交数（挂单失败率）
- `limit_fill_ratio_avg`：限价单的平均成交比例（partial 模型下 <1 表示部分成交）
- `maker_fee_saved`：按 taker−maker 费率差估算的**理论**节省（仅当确实 maker 成交时成立）

⚠️ **诚实声明**：这些是**回测口径**的成交质量统计，不是实盘 testnet 实测
（本地只有实盘凭据、无 testnet 密钥）。实盘接入后的同口径统计见
`engine/fill_quality.py` 的 live 分支（尚未启用）。
"""
from __future__ import annotations

from typing import Any, Optional

# 统计累加器的键（挂在 backtest 的 counters/stats 上）
FILL_KEYS = (
    "maker_fills",
    "taker_fills",
    "limit_orders",
    "limit_expired",
    "limit_fill_ratio_sum",
    "limit_fill_ratio_n",
    "maker_fee_saved",
)


def new_fill_counters() -> dict[str, Any]:
    """新建成交质量累加器（引擎与统计器共用同一份键名，避免两处漂移）。"""
    return {
        "maker_fills": 0,
        "taker_fills": 0,
        "limit_orders": 0,
        "limit_expired": 0,
        "limit_fill_ratio_sum": 0.0,
        "limit_fill_ratio_n": 0,
        "maker_fee_saved": 0.0,
    }


def record_fill(counters: dict[str, Any], *, order_type: str, fill_ratio: float = 1.0,
                notional: float = 0.0, maker_fee: Optional[float] = None,
                taker_fee: Optional[float] = None) -> None:
    """记一笔成交（引擎内部调用）。

    - `order_type`: "limit" | "market"
    - `fill_ratio`: 限价单的实际成交比例（1.0 = 全成）
    - `maker_fee` / `taker_fee`: 用于估算"若按 taker 计费会多付多少"
    """
    if order_type == "limit":
        counters["maker_fills"] = int(counters.get("maker_fills", 0)) + 1
        counters["limit_fill_ratio_sum"] = float(
            counters.get("limit_fill_ratio_sum", 0.0)) + float(fill_ratio)
        counters["limit_fill_ratio_n"] = int(
            counters.get("limit_fill_ratio_n", 0)) + 1
        if maker_fee is not None and taker_fee is not None:
            counters["maker_fee_saved"] = float(
                counters.get("maker_fee_saved", 0.0)) + max(
                    0.0, (float(taker_fee) - float(maker_fee)) * float(notional))
    else:
        counters["taker_fills"] = int(counters.get("taker_fills", 0)) + 1


def record_limit_expired(counters: dict[str, Any]) -> None:
    """记一次限价单挂单（用于统计挂单数与超时未成交率）。"""
    counters["limit_orders"] = int(counters.get("limit_orders", 0)) + 1


def summarize(counters: dict[str, Any]) -> dict:
    """汇总成交质量指标（可直接进 metrics）。"""
    maker = int(counters.get("maker_fills", 0))
    taker = int(counters.get("taker_fills", 0))
    total = maker + taker
    n_ratio = int(counters.get("limit_fill_ratio_n", 0))
    sum_ratio = float(counters.get("limit_fill_ratio_sum", 0.0))
    limit_orders = int(counters.get("limit_orders", 0))
    expired = int(counters.get("limit_expired", 0))
    return {
        "maker_fills": maker,
        "taker_fills": taker,
        "total_fills": total,
        "maker_share": round(maker / total, 4) if total else None,
        "limit_orders": limit_orders,
        "limit_expired": expired,
        "limit_expire_rate": round(expired / limit_orders, 4) if limit_orders else None,
        "limit_fill_ratio_avg": round(sum_ratio / n_ratio, 4) if n_ratio else None,
        "maker_fee_saved": round(float(counters.get("maker_fee_saved", 0.0)), 6),
        "source": "backtest",
        "caveat": ("回测口径：限价单**按 maker 费率计费**（内核假定它能挂上成交）；"
                   "真实成交比例/排队效果需 testnet 或实盘统计验证"),
    }
