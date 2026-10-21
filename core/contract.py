"""合约（USDT 本位永续）口径的**单一真源**：保证金、强平价、资金费、做空许可。

2026-10 全局做空 / 合约交易改造的共享契约（回测内核、纸面撮合、实盘引擎、风控、
API 一律调用本模块，禁止各自再写一份公式——历史上杠杆/做空口径漂移过多次）。

口径约定（OKX USDT 本位永续，单向持仓）：
- `qty > 0` 多头，`qty < 0` 空头；`notional = |qty| * price`
- 初始保证金 = notional / leverage
- 维持保证金 = notional * maint_margin_rate
- 逐仓强平价（不计手续费，OKX 公开公式的简化）：
    多：entry * (1 - 1/leverage + mmr)
    空：entry * (1 + 1/leverage - mmr)
- 全仓强平价：令 `cash + qty*(p-entry) = |qty|*p*mmr` 解 p（本模块实现）
- 资金费：`notional * rate`，正费率时长仓付、空仓收（OKX 同口径）
- 现货语义（leverage=1 且 qty>=0）下所有函数退化为恒等/零，保证旧行为逐位不变
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

SPOT = "spot"
CONTRACT = "contract"
CROSS = "cross"
ISOLATED = "isolated"

# OKX USDT 本位永续的常见档位（用户可用设置覆盖）
DEFAULT_MAINT_MARGIN_RATE = 0.005      # 0.5% 维持保证金率（低杠杆档）
MAX_LEVERAGE = 100.0


@dataclass(frozen=True)
class MarginSpec:
    """一次交易会话的合约口径（由 settings / live_config 解析而来）。"""

    leverage: float = 1.0
    margin_mode: str = CROSS
    maint_margin_rate: float = DEFAULT_MAINT_MARGIN_RATE

    @property
    def is_contract(self) -> bool:
        return self.leverage > 1.0 or self.margin_mode == ISOLATED

    def __post_init__(self) -> None:
        lev = float(self.leverage or 1.0)
        if lev != lev or lev <= 0:        # NaN / 非正
            lev = 1.0
        object.__setattr__(self, "leverage", min(max(lev, 1.0), MAX_LEVERAGE))
        mmr = float(self.maint_margin_rate)
        if mmr != mmr or not (0.0 <= mmr < 0.5):
            mmr = DEFAULT_MAINT_MARGIN_RATE
        object.__setattr__(self, "maint_margin_rate", mmr)
        mode = str(self.margin_mode or CROSS).lower()
        object.__setattr__(self, "margin_mode", mode if mode in (CROSS, ISOLATED) else CROSS)


def initial_margin(notional: float, spec: MarginSpec) -> float:
    """初始保证金（开仓占用）。"""
    return max(float(notional or 0.0), 0.0) / max(spec.leverage, 1.0)


def maintenance_margin(notional: float, spec: MarginSpec) -> float:
    """维持保证金（强平线以下的缓冲）。"""
    return max(float(notional or 0.0), 0.0) * spec.maint_margin_rate


def funding_payment(notional: float, rate: float, qty: float) -> float:
    """本结算周期资金费：正数=支付，负数=收取。

    正费率（多头付空头）时 `qty>0` 返回正（支付）；`qty<0` 返回负（收取）。
    """
    n = abs(float(notional or 0.0))
    r = float(rate or 0.0)
    if n <= 0 or r == 0:
        return 0.0
    return n * r if float(qty or 0.0) >= 0 else -n * r


def liquidation_price(entry: float, qty: float, cash: float, spec: MarginSpec) -> Optional[float]:
    """当前仓位的强平价；无仓位/无杠杆返回 None。

    逐仓：只看该仓保证金；全仓：用账户权益（cash + 未实现盈亏）与维持保证金比较。
    """
    e = float(entry or 0.0)
    q = float(qty or 0.0)
    if e <= 0 or q == 0 or spec.leverage <= 1.0:
        return None
    c = float(cash or 0.0)
    mmr = spec.maint_margin_rate
    if spec.margin_mode == ISOLATED:
        if q > 0:
            return max(e * (1.0 - 1.0 / spec.leverage + mmr), 0.0)
        return max(e * (1.0 + 1.0 / spec.leverage - mmr), 0.0)
    # 全仓：cash + q*(p-e) - |q|*p*mmr = 0
    if q > 0:
        denom = q * (1.0 - mmr)
        return max((q * e - c) / denom, 0.0) if denom > 0 else 0.0
    denom = q * (1.0 + mmr)          # q<0 ⇒ denom<0
    return (q * e - c) / denom if denom != 0 else 0.0


def liquidation_distance(price: float, liq: Optional[float]) -> Optional[float]:
    """距强平价的相对距离（正的百分比，越小越危险）；无法计算返回 None。"""
    if not liq or price <= 0:
        return None
    return abs(float(price) - float(liq)) / float(price)


def is_liquidated(price: float, qty: float, liq: Optional[float]) -> bool:
    """价格是否已触及/穿过强平价。"""
    if liq is None or qty == 0:
        return False
    return price <= liq if qty > 0 else price >= liq


def allow_short(settings_obj: Any, strategy: Any = None) -> bool:
    """做空许可：**全局开关 AND 策略开关**（2026-10-19 全局做空契约）。

    - 全局：`settings.contract_short`（合约账户允许做空）；旧字段
      `strategy_short_enabled` 继续兼容（任一为真即视为全局开放）。
    - 策略：`params["use_short"]` 或 `params["short_enabled"]`，缺省视为允许
      （"全部策略默认允许，可单策略关闭"——用户 2026-10-19 决策）。
    """
    # 2026-10-20：总开关关闭时一律不许做空（此前的 allow_short 不看总开关）
    if not bool(getattr(settings_obj, "contract_enabled", False)):
        return False
    g = bool(getattr(settings_obj, "contract_short", False)
             or getattr(settings_obj, "strategy_short_enabled", False))
    if not g:
        return False
    if strategy is None:
        return True
    p = getattr(strategy, "params", None) or {}
    for k in ("use_short", "short_enabled"):
        if k in p:
            return bool(p[k])
    return True


def resolve_spec(settings_obj: Any) -> MarginSpec:
    """从 settings 解析合约口径（唯一入口，禁止各处自行读字段）。

    2026-10-20 互联修复（P0）：**总开关 contract_enabled=False 时恒返回 1x**，
    不读 leverage —— 否则"关掉合约"只是界面上关了。
    """
    enabled = bool(getattr(settings_obj, "contract_enabled", False))
    return MarginSpec(
        leverage=(float(getattr(settings_obj, "contract_leverage", 1.0) or 1.0)
                  if enabled else 1.0),
        margin_mode=(str(getattr(settings_obj, "contract_margin_mode", CROSS) or CROSS)
                     if enabled else CROSS),
        maint_margin_rate=float(getattr(settings_obj, "contract_maint_margin_rate",
                                        DEFAULT_MAINT_MARGIN_RATE) or DEFAULT_MAINT_MARGIN_RATE),
    )
