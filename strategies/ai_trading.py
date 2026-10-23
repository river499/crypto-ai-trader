"""AI 交易板块策略族（2026-10-19）。

四套「AI 接管」交易策略 + 一个按市场状态自动切换的元策略。全部实现为**确定性**
策略（回测/纸面/实盘走同一条撮合与风控链路），AI 的作用是"选模式 + 调参数 + 风控
覆盖"（通过既有 AI 优化/参数热更入口），而不是让模型逐笔拍脑袋——这样才能回测、
能复现、能被风控门约束。

设计要点（对成熟平台方案的取舍）：
- **轻度进取型**（参考网格/区间双向下单）：震荡区间内多空对称分批，默认止盈；
  区间破位用**动态止损**一次性离场，避免"越跌越买"的抗单。
- **趋势 AI**：均线+斜率+RSI 三重同向过滤入场，ATR **吊灯追踪止损**（只上移不回退），
  金字塔加仓（浮盈才加），趋势反转立即离场。
- **网格 AI**：网格间距随 ATR 自适应；**库存感知**（越往下越少买）+ **破位/回撤
  双动态止损**（这是对原版网格"抗单"的核心修补）；空仓时向上再锚定（recenter）。
- **AI 马丁**：RSI 超卖分批倍投，但有三道刹车——①强逆势禁止加仓（趋势过滤）
  ②总敞口上限 ③自首单起的回撤熔断（stop_pct）——这是马丁类策略最常见的爆仓点。
- **ai_trader 元策略**：按 bb_width / |ma_slope| 判定震荡或趋势，自动在四者间切换；
  仅在**空仓**时允许切换（持仓中途换策略会让止损口径错乱）。

所有策略都实现 protective_levels()：把动态止损交给**回测撮合内核**做盘中触价成交。
⚠️ 口径边界（2026-10-19 自省）：`protective_levels()` 目前**只有回测**消费
（backtest/_matching.py:423），`engine/trading_engine.py` 的实盘/纸面链路**不调用**它。
因此实盘止损仍是"K 线收盘判定 + 下一根开盘成交"，外加实盘模式下的交易所兜底止损
（默认 7%+2%，且只认 `stop_loss_pct` 参数）。回测的盘中触价优于实盘，**不能**把
回测结果当作实盘止损口径。详见 `.optim/ai_trading_selfreview.md`。
"""
from typing import Any, Optional

from .base import Signal, Strategy


def _f(x: Any, default: float = 0.0) -> float:
    """安全取浮点（指标可能缺失/为 None）。"""
    try:
        v = float(x)
        return v if v == v else default     # NaN → default
    except (TypeError, ValueError):
        return default


def _atr_abs(ctx: dict, price: float) -> float:
    """由 atr_pct 换算绝对 ATR（指标里只有百分比时用它）。"""
    ind = ctx.get("indicators") or {}
    pct = _f(ind.get("atr_pct"), 0.0)
    if pct <= 0:
        return price * 0.01
    return price * pct / 100.0


def _ind_vals(ctx: dict) -> dict:
    """把两套指标口径**归一化**成同一组数：实时快照(compute_latest) vs 回测序列
    (precompute_indicator_series)。

    回测序列只有 `atr`（绝对）/`ma_fast`/`ma_slow`/`rsi`/`bb_*`，**没有**
    `atr_pct`、`ma_slope`、`bb_width` —— 2026-10-19 实测：ai_trend 因
    `ma_slope` 缺失恒为 0 而零成交；ai_grid 把绝对 ATR 当比例用而零成交。
    这里统一派生：
      - atr：优先绝对 atr；否则 price*atr_pct/100
      - slope：两条路径都用 (MA快-MA慢)/atr（不用 ma_slope，避免单位漂移）
      - bb_width：优先由 bb_upper/lower/mid 派生（无单位、两条路径一致）；
        只有缺上下轨时才用 `bb_width`，且它来自 compute_latest、单位是**百分数**
        （见 indicators/technical.py:413），必须 /100。
        旧实现用 `>1.0` 猜单位 ⇒ 0.8% 的窄带被当成 80% 带宽（网络/前端 100× 偏差）。
    """
    ind = ctx.get("indicators") or {}
    price = _f(ctx.get("price"))
    ma_fast = _f(ind.get("ma_fast"))
    ma_slow = _f(ind.get("ma_slow"))
    atr = _f(ind.get("atr"))
    atr_pct = _f(ind.get("atr_pct"))
    if atr <= 0:
        atr = price * (atr_pct / 100.0) if atr_pct > 0 else price * 0.01
    if atr_pct <= 0 and price > 0:
        atr_pct = atr / price * 100.0
    # 2026-10-19：**统一口径**——两条路径都用 (MA快-MA慢)/ATR 作为趋势强度，
    # 避免实时(ma_slope 单位不同)与回测(无该键)行为漂移。
    slope = ((ma_fast - ma_slow) / atr) if (ma_fast and ma_slow and atr > 0) else 0.0
    bb_up, bb_low, bb_mid = _f(ind.get("bb_upper")), _f(ind.get("bb_lower")), _f(ind.get("bb_mid"))
    if bb_up > 0 and bb_low > 0 and bb_mid > 0:
        width = (bb_up - bb_low) / bb_mid      # 无单位比值：回测/实时同源
    else:
        width = max(_f(ind.get("bb_width")), 0.0) / 100.0   # compute_latest 的单位是 %
    return {
        "price": price, "ma_fast": ma_fast, "ma_slow": ma_slow,
        "atr": atr, "atr_pct": atr_pct, "slope": _f(slope),
        "rsi": _f(ind.get("rsi"), 50.0), "bb_width": width,
        "bb_upper": bb_up, "bb_lower": bb_low,
        "bb_mid": bb_mid, "bb_position": _f(ind.get("bb_position")),
        "macd_hist": _f(ind.get("macd_hist")),
    }


class _BaseAI(Strategy):
    """AI 交易策略公共风控（止损/止盈/敞口上限），子类只实现 _decide。"""

    # 这些参数所有 AI 策略共用（子类可覆盖 schema）
    def reset(self) -> None:
        self._entry_px: Optional[float] = None    # 当前持仓成本（子类可覆盖）
        self._peak = 0.0                          # 多头期间最高价（追踪止损用）
        self._trough = 0.0                        # 空头期间最低价
        self._first_entry: Optional[float] = None  # 首单价（马丁回撤熔断用）
        self._adds = 0
        self._side = ""                           # "long" / "short" / ""
        self._last_px = 0.0                       # 最新成交价（阶梯加仓/马丁间距基准）
        self._ctx_last: dict = {}

    # ---- 与引擎的持仓状态兼容（实盘重启回填） ----
    # engine/trading_engine.py::_restore_symbol_position_state 只认 `_entry`/`_entry_price`
    # 两个属性名，AI 策略实际用 `_entry_px`。此前重启后回填落空 ⇒ `_side`/`_entry_px`
    # 恒为空 ⇒ 交易所里的真实持仓**没有止损**（protective_levels 返回 None），
    # 且策略以为自己空仓、可能继续加仓。这里用 property 把两者接到同一份状态。
    @property
    def _entry(self) -> Optional[float]:
        return self._entry_px

    @_entry.setter
    def _entry(self, px: Any) -> None:
        v = _f(px)
        if v <= 0:
            return
        self._side = "long"                 # 引擎只在 qty>0 时回填
        self._entry_px = v
        self._first_entry = self._first_entry or v
        self._peak = max(self._peak, v)
        # 区间/网格类策略的锚点无从恢复，用入场价兜底（否则首根K线会把锚点设成
        # 当前价，破位止损瞬间放宽一个区间，真实持仓的保护变弱）。
        if hasattr(self, "_anchor") and getattr(self, "_anchor", None) is None:
            self._anchor = v

    @property
    def _entry_price(self) -> Optional[float]:
        return self._entry_px

    @_entry_price.setter
    def _entry_price(self, px: Any) -> None:
        self._entry = px

    # ---- 公共工具 ----
    def _stop_price(self, price: float) -> Optional[float]:
        p = self.params
        stop_pct = _f(p.get("stop_pct"), 0.03)
        if self._side == "long" and self._entry_px:
            return self._entry_px * (1.0 - stop_pct)
        if self._side == "short" and self._entry_px:
            return self._entry_px * (1.0 + stop_pct)
        return None

    def protective_levels(self, ctx: dict) -> Optional[dict]:
        """把动态止损交给撮合内核做盘中触价（与实盘兜底止损同口径）。"""
        if not self._entry_px or not self._side:
            return None
        stop = self._stop_price(_f(ctx.get("price")))
        if stop is None or stop <= 0:
            return None
        tp = None
        tp_pct = _f(self.params.get("tp_pct"), 0.0)
        if tp_pct > 0:
            tp = self._entry_px * (1.0 + tp_pct) if self._side == "long" \
                else self._entry_px * (1.0 - tp_pct)
        return {"stop": stop, "take_profit": tp}

    def on_fill(self, symbol: str, side: str, price: float) -> None:
        """成交后维护成本/方向/加仓计数（引擎与回测都会调用）。"""
        px = _f(price)
        if px <= 0:
            return
        self._last_px = px
        if side == "buy":
            if self._side == "short":          # 平空
                self._side, self._entry_px, self._adds = "", None, 0
                self._first_entry = None
                self._peak = 0.0
            else:                               # 开多 / 加多
                self._side = "long"
                self._adds += 1 if self._entry_px else 0
                self._entry_px = px if not self._entry_px else (self._entry_px + px) / 2.0
                self._first_entry = self._first_entry or px
                self._peak = max(self._peak, px)
        else:  # sell
            if self._side == "long":            # 平多
                self._side, self._entry_px, self._adds = "", None, 0
                self._first_entry = None
                self._trough = 0.0
            else:                               # 开空 / 加空
                self._side = "short"
                self._adds += 1 if self._entry_px else 0
                self._entry_px = px if not self._entry_px else (self._entry_px + px) / 2.0
                self._first_entry = self._first_entry or px
                self._trough = min(self._trough or px, px)

    def _close_signal(self, symbol: str, reason: str, size_pct: float = 1.0) -> Signal:
        side = "sell" if self._side == "long" else "buy"
        return Signal(symbol, side, size_pct=size_pct, strategy=self.name, reason=reason,
                      confidence=1.0)


class AILightStrategy(_BaseAI):
    """轻度进取型：震荡区间内多空对称分批，默认止盈 + 破位动态止损。"""

    name = "ai_light"
    description = ("轻度进取型（AI 震荡区间）：在多空两侧按固定档距分批建仓、"
                   "默认止盈水平分批平仓；区间破位立即动态止损离场，不做抗单。")
    default_params = {
        "grid_pct": 0.02,       # 每档间距（真实数据扫描：0.02 最优）
        "max_adds": 3,          # 每侧最多补仓次数
        "tp_pct": 0.01,         # 单侧止盈
        "stop_pct": 0.03,       # 破位动态止损
        "size_pct": 0.2,        # 单次下单占权益比例
        # 2026-10-19 用户决策「全部策略默认允许做空，可单策略关闭」→ 默认 True；
        # 实际下单仍需全局 contract_short 放行（core.contract.allow_short）
        "use_short": True,
        "cooldown_bars": 6,     # 破位止损后的冷却根数（防"止损→立刻回补→再止损"死亡螺旋）
    }
    param_schema = {
        "grid_pct": {"type": "float", "min": 0.002, "max": 0.1, "label": "档距"},
        "max_adds": {"type": "int", "min": 1, "max": 10, "label": "每侧补仓次数"},
        "tp_pct": {"type": "float", "min": 0.001, "max": 0.1, "label": "止盈比例"},
        "stop_pct": {"type": "float", "min": 0.003, "max": 0.2, "label": "破位止损"},
        "size_pct": {"type": "float", "min": 0.02, "max": 1.0, "label": "单次仓位占比"},
        "use_short": {"type": "bool", "label": "允许做空（合约）"},
        "cooldown_bars": {"type": "int", "min": 0, "max": 50, "label": "止损后冷却根数"},
    }
    param_constraints = (("grid_pct", "stop_pct", "破位止损必须大于档距，否则每档都会被止损"),)

    def on_fill(self, symbol: str, side: str, price: float) -> None:
        """成交后维护状态；**离场后重置区间锚点**（2026-10-23 P0）。

        根因：锚点（区间上沿）此前只在 on_candle 的**收盘规则**分支里重置，
        而**盘中触价止损**走的是 on_fill 回调 ⇒ 锚点停在旧值。
        于是 protective_levels 用旧锚点算出止损价（实测恒为 9303.84），
        而下一轮新仓开在**该止损价下方**（实测 8640）⇒ 止损立即触发且
        成交价高于成本 ⇒ 每轮"止损"都是固定盈利 ⇒ 复利爆炸
        （实测 BTC/USDT 1h light：终值 4.27e8 / +41850%，
          而 profit_factor 仅 1.0992 —— 策略其实接近盈亏平衡）。

        只在**区间策略**里做：网格（grid）的锚点用于管理阶梯档位，
        其语义与区间不同，不能在这里重置。
        """
        was_open = bool(self._side)
        super().on_fill(symbol, side, price)
        if was_open and not self._side:      # 刚平仓 → 重置锚点 + 冷却
            self._anchor = None
            self._cooldown = int(_f(self.params.get("cooldown_bars"), 6))

    def protective_levels(self, ctx: dict) -> Optional[dict]:
        """与 on_candle 的破位止损**同价**（单一事实源）。

        此前走基类的 entry×(1-stop_pct)=3%，而收盘规则是 anchor×(1-band-stop)=9%：
        回测的盘中触价永远先用更紧的那条，于是"区间破位止损"在回测里从未真正生效，
        与实盘（不消费 protective_levels）是两套口径。
        """
        if self._side != "long" or not self._entry_px:
            return None
        p = self.params
        stop = None
        if self._anchor:
            band = _f(p.get("grid_pct"), 0.012) * int(_f(p.get("max_adds"), 3))
            stop = self._anchor * (1.0 - band - _f(p.get("stop_pct"), 0.02))
        if stop is None or stop <= 0:
            stop = self._stop_price(_f(ctx.get("price")))
        if stop is None or stop <= 0:
            return None
        tp_pct = _f(p.get("tp_pct"), 0.0)
        tp = self._entry_px * (1.0 + tp_pct) if tp_pct > 0 else None
        return {"stop": stop, "take_profit": tp}

    def on_candle(self, ctx: dict) -> Optional[Signal]:
        p = self.params
        price = _f(ctx.get("price"))
        symbol = str(ctx.get("symbol") or "")
        if price <= 0 or not symbol:
            return None
        self._ctx_last = ctx
        if self._cooldown > 0:
            self._cooldown -= 1
        if self._anchor is None:
            self._anchor = price
            return None
        grid = _f(p.get("grid_pct"), 0.012)
        max_adds = int(_f(p.get("max_adds"), 3))
        tp = _f(p.get("tp_pct"), 0.008)
        stop = _f(p.get("stop_pct"), 0.02)
        size = _f(p.get("size_pct"), 0.2)
        band = grid * max_adds

        # 1) 破位动态止损：跌出区间下沿/涨出上沿 → 立刻离场（不做抗单）
        # 离场后**必须重置锚点并冷却**：否则旧锚点（例如 100）留在原地，
        # 单边下跌里每次回补都会在 1~2 根内再次触发同一个破位价，
        # 形成"止损→回补→再止损"的死亡螺旋（实测 -2%×20 根：8 次止损）。
        if self._side == "long" and price <= self._anchor * (1 - band - stop):
            self._anchor = None
            self._cooldown = int(_f(p.get("cooldown_bars"), 6))
            return self._close_signal(symbol, f"区间破位动态止损（-{stop:.1%}）")
        if self._side == "short" and price >= self._anchor * (1 + band + stop):
            self._anchor = None
            self._cooldown = int(_f(p.get("cooldown_bars"), 6))
            return self._close_signal(symbol, f"区间破位动态止损（+{stop:.1%}）")

        # 2) 止盈
        if self._side == "long" and self._entry_px and price >= self._entry_px * (1 + tp):
            return self._close_signal(symbol, f"区间止盈 +{tp:.1%}")
        if self._side == "short" and self._entry_px and price <= self._entry_px * (1 - tp):
            return self._close_signal(symbol, f"区间止盈 -{tp:.1%}")

        # 冷却期内不再开新仓（止盈离场不冷却，只有破位止损冷却）
        if self._cooldown > 0:
            return None

        # 3) 分批建仓：多侧（下跌补仓）
        if self._side in ("", "long") and self._adds < max_adds:
            # 2026-10-19 修复：阶梯基准用**最新成交价**（没有则锚点），且建仓时
            # 绝不下移锚点——否则区间下沿随价格一起下沉，止损永远够不着 = 抗单。
            ref = self._last_px or self._anchor
            if price <= ref * (1 - grid):
                return Signal(symbol, "buy", size_pct=size, strategy=self.name,
                              reason=f"区间多侧补仓 #{self._adds + 1}", confidence=0.9)
        # 4) 空侧（上涨补空，仅允许做空时）
        if bool(p.get("use_short")) and self._side in ("", "short") and self._adds < max_adds:
            ref = self._last_px or self._anchor
            if price >= ref * (1 + grid):
                return Signal(symbol, "sell", size_pct=size, strategy=self.name,
                              reason=f"区间空侧补仓 #{self._adds + 1}", confidence=0.9)
        # 5) 区间再锚定（空仓且价格明显离开旧锚点）
        if self._side == "" and (price > self._anchor * (1 + band) or price < self._anchor * (1 - band)):
            self._anchor = price
        return None

    def __init__(self) -> None:
        self._anchor: Optional[float] = None
        super().__init__()

    def reset(self) -> None:
        super().reset()
        self._anchor = None
        self._cooldown = 0


class AITrendStrategy(_BaseAI):
    """趋势 AI：三重同向过滤入场 + ATR 吊灯追踪止损 + 浮盈金字塔。"""

    name = "ai_trend"
    description = ("趋势 AI：均线多头排列 + 斜率向上 + RSI 未过热时做多，ATR 吊灯止损"
                   "只上移不回退；浮盈时按金字塔加仓，趋势反转立即离场。")
    default_params = {
        "atr_mult": 2.0,        # 吊灯止损 = 峰值 - atr_mult*ATR（扫描：2.0）
        "tp_pct": 0.0,          # 0=纯追踪（不设固定止盈）
        "stop_pct": 0.06,       # 兜底止损（追踪失效时）
        "max_adds": 2,
        "size_pct": 0.25,
        "rsi_max": 75.0,
        "slope_enter": 2.0,     # 入场所需趋势强度（扫描：2.0，少而准）
        "slope_exit": 1.2,      # 反向强度达到该值才离场（防均线翻转whipsaw）
        "cooldown_bars": 8,     # 平仓后冷却根数（防 whipsaw）
        # 2026-10-19 用户决策「全部策略默认允许做空，可单策略关闭」→ 默认 True
        # （实际下单还需全局 contract_short 放行）
        "use_short": True,
    }
    param_schema = {
        "atr_mult": {"type": "float", "min": 1.0, "max": 8.0, "label": "ATR 追踪倍数"},
        "tp_pct": {"type": "float", "min": 0.0, "max": 0.2, "label": "固定止盈(0=纯追踪)"},
        "stop_pct": {"type": "float", "min": 0.01, "max": 0.3, "label": "兜底止损"},
        "max_adds": {"type": "int", "min": 0, "max": 5, "label": "金字塔加仓次数"},
        "size_pct": {"type": "float", "min": 0.02, "max": 1.0, "label": "单次仓位占比"},
        "rsi_max": {"type": "float", "min": 50.0, "max": 95.0, "label": "RSI 过热上限"},
        "slope_enter": {"type": "float", "min": 0.1, "max": 5.0, "label": "入场趋势强度"},
        "slope_exit": {"type": "float", "min": 0.1, "max": 5.0, "label": "反转离场强度"},
        "cooldown_bars": {"type": "int", "min": 0, "max": 50, "label": "平仓后冷却根数"},
        "use_short": {"type": "bool", "label": "允许做空（合约）"},
    }

    def reset(self) -> None:
        super().reset()
        self._bars = 0
        self._cooldown = 0

    def on_fill(self, symbol: str, side: str, price: float) -> None:
        was_open = bool(self._side)
        super().on_fill(symbol, side, price)
        if was_open and not self._side:      # 刚平仓 → 进入冷却
            self._cooldown = int(_f(self.params.get("cooldown_bars"), 5))

    def protective_levels(self, ctx: dict) -> Optional[dict]:
        """与 on_candle 的吊灯止损**同价**（峰值/谷值 ± atr_mult×ATR，兜底止损取更紧者）。

        此前基类只给 entry×(1-stop_pct)：回测盘中触价用的是 6% 硬止损，
        而收盘规则用的是 ATR 追踪——同一次持仓两套止损口径。
        """
        if not self._entry_px or not self._side:
            return None
        p = self.params
        mult = _f(p.get("atr_mult"), 2.0)
        hard_pct = _f(p.get("stop_pct"), 0.06)
        atr = _ind_vals(ctx)["atr"]
        if self._side == "long":
            stop = max((self._peak or self._entry_px) - mult * atr,
                       self._entry_px * (1.0 - hard_pct))
        else:
            stop = min((self._trough or self._entry_px) + mult * atr,
                       self._entry_px * (1.0 + hard_pct))
        if stop <= 0:
            return None
        tp_pct = _f(p.get("tp_pct"), 0.0)
        tp = None
        if tp_pct > 0:
            tp = (self._entry_px * (1.0 + tp_pct) if self._side == "long"
                  else self._entry_px * (1.0 - tp_pct))
        return {"stop": stop, "take_profit": tp}

    def on_candle(self, ctx: dict) -> Optional[Signal]:
        p = self.params
        price = _f(ctx.get("price"))
        symbol = str(ctx.get("symbol") or "")
        if price <= 0 or not symbol:
            return None
        v = _ind_vals(ctx)
        self._ctx_last = ctx
        ma_fast = v["ma_fast"]
        ma_slow = v["ma_slow"]
        slope = v["slope"]
        rsi = v["rsi"]
        atr = v["atr"]
        atr_mult = _f(p.get("atr_mult"), 3.0)
        stop_pct = _f(p.get("stop_pct"), 0.05)
        size = _f(p.get("size_pct"), 0.25)
        max_adds = int(_f(p.get("max_adds"), 2))
        rsi_max = _f(p.get("rsi_max"), 75.0)
        slope_enter = _f(p.get("slope_enter"), 1.2)
        slope_exit = _f(p.get("slope_exit"), 1.2)
        self._bars += 1
        if self._cooldown > 0:
            self._cooldown -= 1

        # 趋势强度（(MA快-MA慢)/ATR）：>0 多头趋势，<0 空头趋势
        # 2026-10-19：入场要求**价格在快线同侧**（顺势确认）——只凭斜率会在回调里
        # 追高进场、随即被追踪止损扫出（15m 实测胜率仅 16%）。
        up = (ma_fast > 0 and ma_slow > 0 and slope >= slope_enter
              and rsi < rsi_max and price >= ma_fast)
        down = (ma_fast > 0 and ma_slow > 0 and slope <= -slope_enter
                and rsi > 100 - rsi_max and price <= ma_fast)

        # ---- 持仓管理：吊灯追踪止损（只上移）+ 强反转离场 ----
        if self._side == "long":
            self._peak = max(self._peak, price)
            trail = self._peak - atr_mult * atr
            hard = self._entry_px * (1 - stop_pct) if self._entry_px else 0.0
            stop = max(trail, hard)
            if price <= stop:
                return self._close_signal(symbol, f"趋势追踪止损（峰值回撤 {atr_mult:.1f}×ATR）")
            # 2026-10-19：只在**强反转**（|slope|≥slope_exit）时离场；不再因均线
            # 轻微翻转就走（原来 650 笔/胜率 18.6% 的 whipsaw 元凶）。
            if slope <= -slope_exit:
                return self._close_signal(symbol, f"趋势强反转离场（slope {slope:.2f}）")
            tp_pct = _f(p.get("tp_pct"), 0.0)
            if tp_pct > 0 and self._entry_px and price >= self._entry_px * (1 + tp_pct):
                return self._close_signal(symbol, f"趋势止盈 +{tp_pct:.1%}")
            # 浮盈金字塔：回调到快线附近再加
            if self._adds < max_adds and ma_fast > 0 and price <= ma_fast * 1.002 and up:
                return Signal(symbol, "buy", size_pct=size * 0.6, strategy=self.name,
                              reason=f"趋势金字塔加仓 #{self._adds}", confidence=0.85)
            return None
        if self._side == "short":
            self._trough = min(self._trough or price, price)
            trail = self._trough + atr_mult * atr
            hard = self._entry_px * (1 + stop_pct) if self._entry_px else 0.0
            stop = min(trail, hard)
            if price >= stop:
                return self._close_signal(symbol, f"趋势追踪止损（谷值反弹 {atr_mult:.1f}×ATR）")
            if slope >= slope_exit:
                return self._close_signal(symbol, f"趋势强反转离场（slope {slope:.2f}）")
            return None
        # ---- 空仓：顺势入场（含冷却） ----
        if self._cooldown > 0:
            return None
        if up:
            return Signal(symbol, "buy", size_pct=size, strategy=self.name,
                          reason=f"趋势入场：MA多头 + 强度 {slope:.2f}", confidence=0.9)
        if down and bool(p.get("use_short")):
            return Signal(symbol, "sell", size_pct=size, strategy=self.name,
                          reason=f"趋势入场：MA空头 + 强度 {slope:.2f}", confidence=0.9)
        return None


class AIGridStrategy(_BaseAI):
    """网格 AI：ATR 自适应 + 库存感知 + 破位/回撤双动态止损（修补原版抗单）。"""

    name = "ai_grid"
    description = ("网格 AI：网格间距随 ATR 自适应、越跌买得越少（库存感知）；"
                   "价格破位或持仓回撤超限时**动态止损离场**，不做原版网格的无限抗单。")
    default_params = {
        "atr_mult": 0.5,        # 网格间距 = atr_mult × ATR（扫描：0.5）
        "min_step_pct": 0.004,
        "max_grids": 4,
        "tp_pct": 0.015,        # 每档止盈（扫描：1.5%）
        "stop_pct": 0.05,       # 破位/回撤动态止损
        "size_pct": 0.12,
        "recenter_pct": 0.05,   # 空仓且价格高于锚点该比例时上移锚点
        # 2026-10-20 做空：锚点上方开/加空，回落止盈、向上破位止损（含库存感知）
        "use_short": True,
    }
    param_schema = {
        "atr_mult": {"type": "float", "min": 0.2, "max": 3.0, "label": "网格 ATR 倍数"},
        "min_step_pct": {"type": "float", "min": 0.001, "max": 0.05, "label": "最小间距"},
        "max_grids": {"type": "int", "min": 1, "max": 20, "label": "最大网格数"},
        "tp_pct": {"type": "float", "min": 0.001, "max": 0.1, "label": "每档止盈"},
        "stop_pct": {"type": "float", "min": 0.005, "max": 0.2, "label": "动态止损"},
        "size_pct": {"type": "float", "min": 0.02, "max": 1.0, "label": "单格仓位占比"},
        "recenter_pct": {"type": "float", "min": 0.01, "max": 0.2, "label": "向上再锚定"},
        "use_short": {"type": "bool", "label": "允许做空（合约）"},
    }
    param_constraints = (("min_step_pct", "stop_pct", "动态止损必须大于最小间距"),)

    def __init__(self) -> None:
        self._anchor: Optional[float] = None
        self._step = 0.0
        self._grids = 0
        self._last_buy: Optional[float] = None
        self._grids_short = 0            # 空头侧已用档位（与多头分开计数）
        self._last_sell: Optional[float] = None
        super().__init__()

    def reset(self) -> None:
        super().reset()
        self._anchor = None
        self._step = 0.0
        self._grids = 0
        self._last_buy = None
        self._grids_short = 0
        self._last_sell = None

    def on_fill(self, symbol: str, side: str, price: float) -> None:
        """成交后推进网格阶梯；**只在成交时计数**。

        `_grids` 是"本锚点区间已用掉的档位数"（库存阶梯），一轮止盈平仓后
        这些档仍算已用过（同一价位不重复买），直到锚点重置（破位止损/上移再锚定）
        才归零。此前计数在发信号时就 +1（被风控拒绝也会虚增），且破位止损后
        新锚点继承旧档位 ⇒ 第二轮只剩 2 格可用（实测）。
        """
        super().on_fill(symbol, side, price)
        if side == "buy" and self._side == "long":
            self._grids += 1
            self._last_buy = _f(price)
        elif side == "sell" and self._side == "short":
            self._grids_short += 1
            self._last_sell = _f(price)

    def protective_levels(self, ctx: dict) -> Optional[dict]:
        """沿用基类：entry×(1-stop_pct) / entry×(1+tp_pct)。

        ⚠️ 不要改成 anchor 口径：撮合内核 `_emit_intrabar_exit` 只判
        `lows[i] <= stop` 就按 stop 价成交，**不检查 stop 是否已高于市价**。
        grid 的加仓可以一路买到 anchor×(1-stop) 之下，anchor 口径的止损会落在
        市价上方 ⇒ 每根K线都以高于市价的价格"止损"成交（自省实测 +96295%）。
        这个内核缺陷不属于本模块，已记入 .optim/ai_trading_selfreview.md 残留风险；
        在它修好之前，网格的盘中保护位只能保守地取成本价口径。
        """
        return super().protective_levels(ctx)

    def on_candle(self, ctx: dict) -> Optional[Signal]:
        p = self.params
        price = _f(ctx.get("price"))
        symbol = str(ctx.get("symbol") or "")
        if price <= 0 or not symbol:
            return None
        self._ctx_last = ctx
        atr = _ind_vals(ctx)["atr"]
        atr_mult = _f(p.get("atr_mult"), 0.8)
        min_step = _f(p.get("min_step_pct"), 0.004)
        max_grids = int(_f(p.get("max_grids"), 6))
        tp = _f(p.get("tp_pct"), 0.006)
        stop = _f(p.get("stop_pct"), 0.035)
        size = _f(p.get("size_pct"), 0.12)
        recenter = _f(p.get("recenter_pct"), 0.05)
        # 2026-10-19 修复：网格间距必须是**比例**（曾把 ATR 绝对值当比例用，
        # step=0.68 被当成 68% 间距 ⇒ ai_grid 永不成交）。
        step = max(min_step, (atr / price) * atr_mult)

        if self._anchor is None:
            self._anchor, self._step = price, step
            return None
        if self._step <= 0:
            self._step = step

        # 1) 动态止损（核心补丁）：破位 或 持仓回撤超限 → 全部离场并重置网格
        broke = price <= self._anchor * (1 - stop)
        if self._side == "long" and self._entry_px and price <= self._entry_px * (1 - stop):
            broke = True
        if broke and self._side == "long":
            self._anchor = None
            self._grids = 0          # 新锚点 = 新阶梯；旧档位不得继续占用
            self._last_buy = None
            return self._close_signal(symbol, f"网格破位/回撤动态止损（{stop:.1%}）")

        # 1b) 空头侧动态止损/止盈（2026-10-20）：向上破位或空头回撤超限 → 回补并重置
        if self._side == "short":
            broke_up = price >= self._anchor * (1 + stop)
            if self._entry_px and price >= self._entry_px * (1 + stop):
                broke_up = True
            if broke_up:
                self._anchor = None
                self._grids_short = 0
                self._last_sell = None
                return self._close_signal(symbol, f"网格空头破位止损（{stop:.1%}）")
            if self._last_sell and price <= self._last_sell * (1 - tp):
                return self._close_signal(symbol, f"网格空头止盈 -{tp:.1%}（全平）")

        # 2) 每档止盈（撮合内核的 sell 一律按**全仓**成交：backtest/_matching.py:184
        #    `qty = sig.qty if sig.qty else position`，size_pct 对卖出无效。
        #    此前写 size_pct=1/grids 看似"分批止盈"，实际是全平，且与 on_fill 状态不符。）
        if self._side == "long" and self._last_buy and price >= self._last_buy * (1 + tp):
            return self._close_signal(symbol, f"网格止盈 +{tp:.1%}（全平）")

        # 3) 库存感知买入：越往下，单次仓位越小（防止越跌越重仓）
        if self._side in ("", "long") and self._grids < max_grids:
            ref = self._last_buy if self._last_buy else self._anchor
            if price <= ref * (1 - self._step):
                n = self._grids + 1          # 仅为文案；计数在 on_fill 成交后推进
                shrink = max(0.25, 1.0 - self._grids / max(max_grids, 1) * 0.7)
                return Signal(symbol, "buy", size_pct=size * shrink, strategy=self.name,
                              reason=f"网格买入 #{n}（库存 {n}/{max_grids}）",
                              confidence=0.8)
        # 3b) 空头侧库存感知卖出：越涨卖得越少（与多头镜像）
        if bool(p.get("use_short")) and self._side in ("", "short") \
                and self._grids_short < max_grids:
            ref = self._last_sell if self._last_sell else self._anchor
            if price >= ref * (1 + self._step):
                n = self._grids_short + 1
                shrink = max(0.25, 1.0 - self._grids_short / max(max_grids, 1) * 0.7)
                return Signal(symbol, "sell", size_pct=size * shrink, strategy=self.name,
                              reason=f"网格开空/加空 #{n}（空头库存 {n}/{max_grids}）",
                              confidence=0.8)
        # 4) 空仓且价格向上离开锚点 → 上移锚点（做空关闭时才有意义）
        if (self._side == "" and not bool(p.get("use_short"))
                and price >= self._anchor * (1 + recenter)):
            self._anchor, self._step, self._grids, self._last_buy = price, step, 0, None
        return None


class AIMartingaleStrategy(_BaseAI):
    """AI 马丁：超卖分批倍投 + 三道刹车（逆势禁加/敞口上限/回撤熔断）。"""

    name = "ai_martin"
    description = ("AI 马丁：RSI 超卖时分批加仓并按倍数放大，但有严格风控——"
                   "强逆势趋势禁止加仓、总敞口有上限、自首单起回撤超限立即熔断离场。")
    default_params = {
        "base_size_pct": 0.08,
        "multiplier": 1.3,
        "max_adds": 2,
        "add_step_pct": 0.015,   # 每档加仓间距
        "tp_pct": 0.02,          # 按成本均价止盈（扫描：2%）
        "stop_pct": 0.05,        # 回撤熔断（自首单起）
        "rsi_buy": 35.0,
        "trend_filter": True,    # 强逆势不加仓
        "slope_block": -0.02,
        "max_exposure": 0.6,     # 总敞口上限（占权益）
        # 2026-10-20 做空：RSI 超买做空、上涨加空，熔断/止盈与多头镜像
        "use_short": True,
    }
    param_schema = {
        "base_size_pct": {"type": "float", "min": 0.01, "max": 0.5, "label": "首单仓位"},
        "multiplier": {"type": "float", "min": 1.0, "max": 3.0, "label": "倍投系数"},
        "max_adds": {"type": "int", "min": 0, "max": 6, "label": "最大加仓次数"},
        "add_step_pct": {"type": "float", "min": 0.002, "max": 0.1, "label": "加仓间距"},
        "tp_pct": {"type": "float", "min": 0.002, "max": 0.1, "label": "均价止盈"},
        "stop_pct": {"type": "float", "min": 0.005, "max": 0.2, "label": "回撤熔断"},
        "rsi_buy": {"type": "float", "min": 5.0, "max": 50.0, "label": "超卖阈值"},
        "trend_filter": {"type": "bool", "label": "强逆势禁加仓"},
        "slope_block": {"type": "float", "min": -0.1, "max": 0.0, "label": "逆势斜率阈值"},
        "max_exposure": {"type": "float", "min": 0.1, "max": 1.0, "label": "总敞口上限"},
        "use_short": {"type": "bool", "label": "允许做空（合约）"},
    }
    param_constraints = (("add_step_pct", "stop_pct", "熔断幅度应大于加仓间距"),)

    def protective_levels(self, ctx: dict) -> Optional[dict]:
        """与 on_candle 同价：熔断基准是**首单价**（不是均价）、止盈基准是均价。

        此前基类用均价做熔断：加仓越多均价越低 ⇒ 盘中止损位比实际熔断线更靠下，
        同一个持仓在回测里比在收盘规则里多扛一截（实测 ETH 15m 有 3 笔"盘中触价止损"
        本应更早被熔断）。
        """
        if self._side != "long" or not self._entry_px:
            return None
        p = self.params
        ref = self._first_entry or self._entry_px
        stop = ref * (1.0 - _f(p.get("stop_pct"), 0.04))
        if stop <= 0:
            return None
        tp_pct = _f(p.get("tp_pct"), 0.0)
        tp = self._entry_px * (1.0 + tp_pct) if tp_pct > 0 else None
        return {"stop": stop, "take_profit": tp}

    def on_candle(self, ctx: dict) -> Optional[Signal]:
        p = self.params
        price = _f(ctx.get("price"))
        symbol = str(ctx.get("symbol") or "")
        if price <= 0 or not symbol:
            return None
        v = _ind_vals(ctx)
        self._ctx_last = ctx
        rsi = v["rsi"]
        slope = v["slope"]
        atr = v["atr"]
        add_step = max(_f(p.get("add_step_pct"), 0.015), atr / price * 1.5 if price else 0.0)
        tp = _f(p.get("tp_pct"), 0.01)
        stop = _f(p.get("stop_pct"), 0.04)
        max_adds = int(_f(p.get("max_adds"), 3))
        mult = _f(p.get("multiplier"), 1.6)
        base = _f(p.get("base_size_pct"), 0.08)
        rsi_buy = _f(p.get("rsi_buy"), 35.0)
        slope_block = _f(p.get("slope_block"), -0.02)
        max_exposure = _f(p.get("max_exposure"), 0.6)
        trend_filter = bool(p.get("trend_filter"))

        if self._side == "long":
            # ① 回撤熔断（自首单起）：马丁最危险的是"加不完的仓"
            if self._first_entry and price <= self._first_entry * (1 - stop):
                return self._close_signal(symbol, f"马丁回撤熔断（自首单 -{stop:.1%}）")
            # ② 均价止盈
            if self._entry_px and price >= self._entry_px * (1 + tp):
                return self._close_signal(symbol, f"马丁均价止盈 +{tp:.1%}")
            # ③ 加仓：间距 + 逆势过滤 + 敞口上限
            if self._adds < max_adds and self._entry_px:
                adverse = trend_filter and slope <= slope_block
                next_add = (self._last_px or self._entry_px) * (1 - add_step)
                est_exposure = base * (sum(mult ** i for i in range(self._adds + 1)))
                if price <= next_add and not adverse and est_exposure <= max_exposure:
                    return Signal(symbol, "buy", size_pct=base * (mult ** self._adds),
                                  strategy=self.name,
                                  reason=f"马丁加仓 #{self._adds + 1}（间距达标，无强逆势）",
                                  confidence=0.7)
            return None
        if self._side == "short":
            # ① 反向熔断：价格上涨超过首单 stop（空头最危险的"越涨越加"）
            if self._first_entry and price >= self._first_entry * (1 + stop):
                return self._close_signal(symbol, f"马丁空头熔断（自首单 +{stop:.1%}）")
            # ② 均价止盈（价格跌到 均价×(1-tp)）
            if self._entry_px and price <= self._entry_px * (1 - tp):
                return self._close_signal(symbol, f"马丁空头均价止盈 -{tp:.1%}")
            # ③ 加空：间距 + 强逆势（上涨趋势）过滤 + 敞口上限
            if self._adds < max_adds and self._entry_px:
                adverse = trend_filter and slope >= -slope_block
                next_add = (self._last_px or self._entry_px) * (1 + add_step)
                est_exposure = base * (sum(mult ** i for i in range(self._adds + 1)))
                if price >= next_add and not adverse and est_exposure <= max_exposure:
                    return Signal(symbol, "sell", size_pct=base * (mult ** self._adds),
                                  strategy=self.name,
                                  reason=f"马丁加空 #{self._adds + 1}（间距达标，无强逆势）",
                                  confidence=0.7)
            return None
        # 空仓：超买做空（镜像超卖做多）；受 use_short 与全局开关双重约束
        if bool(p.get("use_short")) and rsi >= (100.0 - rsi_buy):
            return Signal(symbol, "sell", size_pct=base, strategy=self.name,
                          reason=f"马丁首单：RSI {rsi:.0f} ≥ {100 - rsi_buy:.0f} 超买（做空）",
                          confidence=0.8)
        # 空仓：超卖入场
        if rsi <= rsi_buy:
            return Signal(symbol, "buy", size_pct=base, strategy=self.name,
                          reason=f"马丁首单：RSI {rsi:.0f} ≤ {rsi_buy:.0f} 超卖", confidence=0.8)
        return None


class AITraderStrategy(Strategy):
    """AI 交易元策略：按市场状态在四套子策略间自动切换（仅空仓时切）。

    mode: auto|light|trend|grid|martin —— auto 时用 bb_width 与 |ma_slope| 判定
    震荡/趋势。**这是确定性规则，不是大模型逐笔决策**（可回测/可复现）；
    `/api/ai-trading/decide` 里的 AI 只负责给出 bias/confidence 来覆盖模式选择。

    `stop_pct`/`tp_pct`/`size_pct` 是本策略增加的**统一风控覆盖**（0=跟随子策略默认），
    解决"想调 ai_grid 的 stop_pct 却只能改代码默认值"的问题：子策略被创建/热更新时
    按同名字段下发（ai_martin 的仓位字段是 base_size_pct，自动映射）。
    """

    name = "ai_trader"
    description = ("AI 交易总控：自动识别震荡/趋势行情，在轻度进取型、趋势 AI、网格 AI、"
                   "AI 马丁之间切换；AI 可指定某一模式接管，动态止损始终生效。")
    default_params = {
        "mode": "auto",
        "trend_slope": 2.5,       # 趋势强度超过该值判趋势（实测 2.5 四组数据全正）
        "range_bb_width": 0.02,   # bb_width 低于该值判震荡（实测 0.02 最稳）
        # 统一风控覆盖（0 = 跟随子策略默认，不改变已验证的参数组合）
        "stop_pct": 0.0,
        "tp_pct": 0.0,
        "size_pct": 0.0,
        # 限价挂单（0 = 关闭，保持市价；>0 = 开仓挂单的让价比例）
        # 2026-10-22：只有开仓会限价化；止损/平仓/加仓一律市价（见 _apply_limit_order）
        "limit_offset_pct": 0.0,
        # 挂关键位模式（2026-10-22 item 2）：1 = 开仓限价挂在支撑/阻力位（被动成交），
        # 0 = 沿用「现价 ± 让价」。实验证明让价模式是净损失，挂在关键位才是正解。
        "limit_at_levels": 0,
        # 关键位与现价的最大距离（超出则放弃挂单、保持市价）——避免"挂到够不着的位置"
        "limit_max_distance_pct": 0.02,
    }
    param_schema = {
        "mode": {"type": "str", "choices": ["auto", "light", "trend", "grid", "martin"],
                 "label": "模式"},
        "trend_slope": {"type": "float", "min": 0.0, "max": 10.0, "label": "趋势强度阈值"},
        "range_bb_width": {"type": "float", "min": 0.002, "max": 0.2, "label": "震荡带宽阈值"},
        "stop_pct": {"type": "float", "min": 0.0, "max": 0.2,
                     "label": "统一止损(0=跟随子策略)"},
        "tp_pct": {"type": "float", "min": 0.0, "max": 0.2,
                   "label": "统一止盈(0=跟随子策略)"},
        "size_pct": {"type": "float", "min": 0.0, "max": 1.0,
                     "label": "统一单次仓位(0=跟随子策略)"},
        "limit_offset_pct": {"type": "float", "min": 0.0, "max": 0.05,
                             "label": "开仓限价让价(0=市价)"},
        "limit_at_levels": {"type": "int", "min": 0, "max": 1,
                            "label": "挂支撑/阻力位(1=开)"},
        "limit_max_distance_pct": {"type": "float", "min": 0.0, "max": 0.2,
                                   "label": "关键位最大距离"},
    }

    _MAP = {"light": AILightStrategy, "trend": AITrendStrategy,
            "grid": AIGridStrategy, "martin": AIMartingaleStrategy}

    def __init__(self) -> None:
        self._sub: Optional[Strategy] = None
        self._sub_mode = ""
        self._restored_entry: Optional[float] = None
        super().__init__()

    def reset(self) -> None:
        self._sub = None
        self._sub_mode = ""
        self._restored_entry = None

    # ---- 引擎重启回填兼容（见 _BaseAI 同名属性） ----
    @property
    def _entry(self) -> Optional[float]:
        if self._sub is not None:
            return getattr(self._sub, "_entry_px", None)
        return self._restored_entry

    @_entry.setter
    def _entry(self, px: Any) -> None:
        v = _f(px)
        if v <= 0:
            return
        self._restored_entry = v
        if self._sub is not None:
            self._sub._entry = v

    @property
    def _entry_price(self) -> Optional[float]:
        return self._entry

    @_entry_price.setter
    def _entry_price(self, px: Any) -> None:
        self._entry = px

    def _sub_overrides(self) -> dict[str, Any]:
        """把元策略的统一风控字段翻译成子策略参数字典（0=不覆盖）。"""
        p = self.params
        out: dict[str, Any] = {}
        for key in ("stop_pct", "tp_pct"):
            v = _f(p.get(key), 0.0)
            if v > 0:
                out[key] = v
        size = _f(p.get("size_pct"), 0.0)
        if size > 0:
            # ai_martin 的仓位参数叫 base_size_pct
            out["base_size_pct" if self._sub_mode == "martin" else "size_pct"] = size
        return out

    def _ensure(self, mode: str) -> Strategy:
        if self._sub is None or self._sub_mode != mode:
            sub = self._MAP[mode]()
            self._sub, self._sub_mode = sub, mode
            overrides = {k: v for k, v in self._sub_overrides().items()
                         if k in sub.param_schema}
            sub.update_params(overrides)
            # 实盘重启：把引擎回填的入场价交给新子策略，否则真实持仓没有止损
            if self._restored_entry and not sub._side:
                sub._entry = self._restored_entry
        return self._sub

    def update_params(self, params: dict[str, Any]) -> dict[str, Any]:
        applied = super().update_params(params)
        # 子策略已存在时同步覆盖参数（否则热更"看着生效、实际跑旧值"）
        if self._sub is not None:
            overrides = {k: v for k, v in self._sub_overrides().items()
                         if k in self._sub.param_schema}
            self._sub.update_params(overrides)
        return applied

    def _pick(self, ctx: dict) -> str:
        mode = str(self.params.get("mode") or "auto")
        if mode in self._MAP:
            return mode
        v = _ind_vals(ctx)
        slope = abs(v["slope"])
        width = v["bb_width"]
        if slope >= _f(self.params.get("trend_slope"), 2.5):
            return "trend"
        if width <= _f(self.params.get("range_bb_width"), 0.02):
            return "light"
        return "grid"

    def on_candle(self, ctx: dict) -> Optional[Signal]:
        pos = _f(ctx.get("position"), 0.0)
        if self._sub is not None and abs(pos) > 1e-12:
            # 持仓中：沿用当前子策略（换策略会让止损口径错乱）
            sub = self._sub
        else:
            mode = self._pick(ctx)
            if self._sub is None or self._sub_mode != mode:
                self._sub = None      # 空仓时才允许切换
            sub = self._ensure(mode)
        # 空仓重建子策略后若引擎仍报告持仓（重启/回放），补回入场价
        if abs(pos) > 1e-12 and not sub._side and self._restored_entry:
            sub._entry = self._restored_entry
        sig = sub.on_candle(ctx)
        if sig is not None:
            sig.strategy = self.name
            sig.reason = f"[{self._sub_mode}] {sig.reason}"
            self._apply_limit_order(sig, ctx, pos)
        return sig

    def needs_sr_data(self) -> bool:
        """是否需要 S/R（支撑/阻力）数据——仅"挂关键位限价"模式需要。

        契约（2026-10-22）：回测引擎 `backtest/_matching.py::needs_sr` 会调用本方法，
        返回 True 时把 `indicators["sr"]` 注入 ctx。默认（限价关闭）⇒ False，
        **不增加任何回测开销**。
        """
        return bool(self.params.get("limit_at_levels"))

    def _apply_limit_order(self, sig: Signal, ctx: dict, pos: float) -> None:
        """把**开仓**信号改成限价挂单；其余情况不动（安全第一）。

        为什么只限价化开仓：
        - 止损/平仓挂限价 ⇒ 撤单不及时会把风险敞口留在场上，尾部风险不可控；
        - 加仓挂限价 ⇒ 成交价与"摊薄均价"的记账口径会错位（引擎按成交价更新均价）。

        判定用**持仓状态**（ctx.position），不解析 reason 文本（文本会变、不可靠）：
        无仓 ⇒ 开仓（可限价）；有仓 ⇒ 平仓或加仓（保持市价）。
        """
        offset = _f(self.params.get("limit_offset_pct"), 0.0)
        at_levels = bool(self.params.get("limit_at_levels"))
        if offset <= 0.0 and not at_levels:
            return                                   # 默认：完全保持市价行为
        if getattr(sig, "order_type", "market") == "limit":
            return                                   # 已经是限价（子策略自己发的）
        if abs(pos) > 1e-12:
            return                                   # 有仓 ⇒ 平仓或加仓 ⇒ 保持市价
        px = _f(ctx.get("price"), 0.0)
        if px <= 0.0:
            return
        if at_levels:
            lv = self._level_limit_price(sig.side, ctx, px)
            if lv is None:
                return                               # 无有效关键位 ⇒ 保持市价（不乱挂）
            sig.limit_price = lv
            sig.order_type = "limit"
            sig.reason = f"{sig.reason}｜限价挂关键位({lv:.6g})"
            return
        if sig.side == "buy":
            sig.limit_price = px * (1.0 - offset)
        else:
            sig.limit_price = px * (1.0 + offset)
        sig.order_type = "limit"
        sig.reason = f"{sig.reason}｜限价挂单(让价{offset:.2%})"

    def _level_limit_price(self, side: str, ctx: dict, px: float) -> Optional[float]:
        """算出"挂关键位"的限价；不可用时返回 None（⇒ 保持市价）。

        规则：
        - 买入 ⇒ 挂在**最近的支撑位下方**（支撑是价格回落会到的地方）；
        - 卖出 ⇒ 挂在**最近的阻力位上方**；
        - 关键位必须与现价**同侧**（买要低于现价、卖要高于现价）；
        - 与现价距离超过 `limit_max_distance_pct` ⇒ 放弃（挂太远够不着）。
        """
        sr = (ctx.get("indicators") or {}).get("sr") or {}
        if not isinstance(sr, dict):
            return None
        max_dist = _f(self.params.get("limit_max_distance_pct"), 0.02)
        if max_dist <= 0:
            return None
        if side == "buy":
            cands = [x for x in (sr.get("support_levels") or [])
                     if isinstance(x, (int, float)) and 0 < x < px]
            if not cands:
                sup = sr.get("support")
                if isinstance(sup, (int, float)) and 0 < sup < px:
                    cands = [float(sup)]
            if not cands:
                return None
            level = max(cands)                       # 最近的支撑（价格下方最高的那档）
        else:
            cands = [x for x in (sr.get("resistance_levels") or [])
                     if isinstance(x, (int, float)) and x > px]
            if not cands:
                res = sr.get("resistance")
                if isinstance(res, (int, float)) and res > px:
                    cands = [float(res)]
            if not cands:
                return None
            level = min(cands)                       # 最近的阻力
        if abs(level - px) / px > max_dist:
            return None                              # 太远，够不着
        # 挂在关键位**外侧**：买在支撑下方一点点、卖在阻力上方一点点
        # （否则贴价成交就退化成市价单，失去被动成交的意义）
        tick = max(abs(level) * 1e-4, 1e-8)
        return float(level - tick) if side == "buy" else float(level + tick)

    def on_fill(self, symbol: str, side: str, price: float) -> None:
        if self._sub is not None:
            self._sub.on_fill(symbol, side, price)
            if not self._sub._side:
                self._restored_entry = None

    def protective_levels(self, ctx: dict) -> Optional[dict]:
        return self._sub.protective_levels(ctx) if self._sub is not None else None
