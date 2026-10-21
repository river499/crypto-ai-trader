"""因子择时策略：把量化因子（动量/RSI/MACD/量比/布林位置/自定义表达式/RL组合）转为可执行的买卖信号。

这是"因子使用场景"的落地实现——高 IC 因子不再只是分析图表，而是：
- 因子值 → z-score/阈值 → 当前买卖/中性信号
- 直接接入回测引擎跑绩效（配合过拟合检测验证有效性）

因子来源：
- 内置因子：复用 fast_engine 已预计算的指标序列（ind 快照），不重复计算
- 自定义因子：factor="custom" + expression 参数，用因子表达式沙箱（FactorExecutor，
  factors/mining.py）在策略自维护的滚动 OHLCV 缓冲上实时计算——AI 挖掘的因子、
  进化变体、手动表达式都能直接拿来当信号源
- RL 组合因子：factor="combo" + combo_spec 参数（JSON：{因子key: 权重}，来自
  /api/drl/mine-factor 的输出）——RL 因子挖掘选出的组合在策略端实时重建
支持的因子 key 与信号逻辑：
- mom_ma10/mom_ma30: 均线偏离动量（趋势跟随，>0 做多）
- macd_hist: MACD 柱方向（动量强弱）
- rsi_osc: RSI 超买超卖反转（<超卖做多，>超买做空）
- vol_break: 量比 + 价格突破（放量突破做多）
- bb_pos: 布林带位置（均值回归）
- custom: 任意白名单表达式（如 close / ma(close, 30) - 1）
- combo: RL 挖掘的组合因子（combo_spec 指定因子与权重）
"""
from typing import Any, Optional

import logging

from .base import Signal, Strategy

log = logging.getLogger(__name__)

# 滚动缓冲上限（与 rl_adaptive 一致；表达式窗口最大 200，留足余量）
_BUFFER_MAX = 300


class FactorSignalStrategy(Strategy):
    name = "factor_signal"
    description = "因子择时策略：将量化因子（动量/RSI/MACD/量比/布林位置/自定义表达式/RL组合）转为买卖信号，让高IC因子可回测可实盘"
    default_params = {
        "factor": "macd_hist",
        "mode": "trend",            # trend=顺势 / reversal=反转
        "buy_threshold": 0.0,       # 入场阈值（趋势>0买；反转<阈值买）
        "sell_threshold": 0.0,      # 离场阈值
        "stop_loss_pct": 0.03,
        "take_profit_pct": 0.06,
        "size_pct": 0.5,
        "min_hold_bars": 0,         # 最短持仓K线数（压换手；0=旧行为不限）
        "expression": "",           # factor="custom" 时的因子表达式（沙箱白名单）
        "combo_spec": "",           # factor="combo" 时的因子组合 JSON（{key: 权重}，来自 RL 挖掘）
        # 2026-10-19 全局做空契约：默认允许做空（zhold 模式 z<0 开空），
        # 可单策略关闭；实际下单还需全局 contract_short 放行（core.contract.allow_short）
        "use_short": True,
    }
    param_schema = {
        "factor": {"type": "str", "choices": ["mom_ma10", "mom_ma30", "macd_hist", "rsi_osc", "vol_break", "bb_pos", "custom", "combo"],
                   "label": "因子"},
        "mode": {"type": "str", "choices": ["trend", "reversal", "zhold"], "label": "模式(顺势/反转/z符号持续持仓)"},
        # R3：条件参数统一用 `applies_when` 声明（提示词渲染器显示"仅 … 时生效"），
        # 不再只靠 label 里的散文——两种写法并存会让"哪些参数是条件参数"无法被机械核对。
        "buy_threshold": {"type": "float", "min": -100.0, "max": 100.0, "label": "买入阈值",
                          "applies_when": "mode=trend 或 reversal；zhold 模式不比较阈值"},
        "sell_threshold": {"type": "float", "min": -100.0, "max": 100.0, "label": "卖出阈值",
                           "applies_when": "mode=trend 或 reversal；zhold 模式不比较阈值"},
        "stop_loss_pct": {"type": "float", "min": 0.001, "max": 0.2, "label": "止损比例"},
        "take_profit_pct": {"type": "float", "min": 0.001, "max": 0.5, "label": "止盈比例"},
        "size_pct": {"type": "float", "min": 0.05, "max": 1.0, "label": "下单比例"},
        "min_hold_bars": {"type": "int", "min": 0, "max": 1000, "label": "最短持仓K线数(压换手)"},
        # 生效条件只在 `applies_when` 里写一次（标签不再重复，避免同一信息两处维护）
        "expression": {"type": "str", "label": "自定义因子表达式",
                       "applies_when": "factor=custom"},
        "combo_spec": {"type": "str", "label": "RL组合因子 JSON（如 {\"vol_ratio\":-0.04}）",
                       "applies_when": "factor=combo"},
        # 2026-10 多标挖因子直通修复：部署主标（combo_spec 键带标前缀时按它剥前缀，
        # 只取本标的列；不参与 UI 编辑（部署时由 spec 注入，回填展示））
        "base_symbol": {"type": "str", "label": "部署主标（组合因子按此标的剥前缀）"},
        "use_short": {"type": "bool", "label": "允许做空（合约）"},
    }
    # ⚠️ 刻意**不**声明静态 `param_constraints`：本执行器的阈值语义随 mode 反转 ——
    # trend 模式要求 sell_threshold < buy_threshold（:261/:295），
    # 而 reversal 模式恰好相反（:263/:300 是 `f < buy` 买、`f > sell` 卖）。
    # 静态声明会在另一半模式下把**正确**的参数改坏，故改为覆写
    # `_apply_param_constraints` 做**模式相关**的检查（见下）。

    def _apply_param_constraints(self) -> None:
        """模式相关的阈值顺序约束（覆写基类的静态声明，见上方注释）。

        R3-10：AI/用户常把两个阈值填反（或按 `-100~100` 的假区间填），
        而填反的后果不是"不出信号"就是"反向巨亏却高频成交"——**密度门只数成交笔数、
        不看盈亏方向**，所以后者能顺利过门。本机实测（demo 1000 根、rsi_osc）：
        `trend + buy=100/sell=-100` → 0 笔（被密度门拒）；按 RSI 真实量纲的
        `trend + buy=65/sell=35` → 11 笔 / 收益 -8.37%（仍未达 15 笔门槛）。
        这里按当前 mode 检查并把**反向**的填法对调，同时写进 param_warnings。
        等值时视为合法（出厂默认 buy=sell=0.0，必须原样保留）。
        """
        mode = str(self.params.get("mode") or "")
        buy = self.params.get("buy_threshold")
        sell = self.params.get("sell_threshold")
        if mode not in ("trend", "reversal") or buy is None or sell is None:
            return
        try:
            b, s = float(buy), float(sell)
        except (TypeError, ValueError):
            return
        if mode == "trend":
            wrong, why = s > b, "trend 模式：f>buy 买、f<sell 卖，故需 卖出阈值 ≤ 买入阈值"
        else:
            wrong, why = b > s, "reversal 模式：f<buy 买、f>sell 卖，故需 买入阈值 ≤ 卖出阈值"
        if not wrong:
            return
        self.params["buy_threshold"], self.params["sell_threshold"] = sell, buy
        self.param_warnings.append(
            f"{why}：收到 buy_threshold={buy!r}/sell_threshold={sell!r}，"
            f"已自动对调为 buy_threshold={sell!r}/sell_threshold={buy!r}")
        log.warning("[strategy] %s 阈值顺序与 mode=%s 矛盾：buy=%r/sell=%r → 已对调",
                    self.name, mode, buy, sell)

    def reset(self) -> None:
        self._entry = None
        self._short_entry = None   # 2026-10：空头止损此前恒死（开空即 _entry=None）
        self._bars_held = 0
        self._closes: list[float] = []
        self._opens: list[float] = []
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._volumes: list[float] = []

    def _push_ohlcv(self, ctx: dict) -> None:
        """把当前K线追加到滚动缓冲（供自定义表达式使用）。"""
        ind = ctx.get("indicators", {})
        price = float(ctx["price"])
        self._closes.append(float(ind.get("close", price) or price))
        self._opens.append(float(ind.get("open", price) or price))
        self._highs.append(float(ind.get("high", price) or price))
        self._lows.append(float(ind.get("low", price) or price))
        self._volumes.append(float(ind.get("volume", 0.0) or 0.0))
        if len(self._closes) > _BUFFER_MAX:
            self._closes = self._closes[-_BUFFER_MAX:]
            self._opens = self._opens[-_BUFFER_MAX:]
            self._highs = self._highs[-_BUFFER_MAX:]
            self._lows = self._lows[-_BUFFER_MAX:]
            self._volumes = self._volumes[-_BUFFER_MAX:]

    def _custom_factor_value(self) -> Optional[float]:
        """在滚动缓冲上执行自定义因子表达式，返回最新因子值（非法/异常返回 None）。"""
        expr = str(self.params.get("expression", "")).strip()
        if not expr:
            return None
        if len(self._closes) < 5:
            return None
        import pandas as pd
        from factors.mining import FactorExecutor
        df = pd.DataFrame({
            "open": self._opens, "high": self._highs, "low": self._lows,
            "close": self._closes, "volume": self._volumes,
        })
        try:
            s = FactorExecutor(expr).eval(df).astype(float)
            v = s.iloc[-1]
            return None if v is None or v != v else float(v)  # NaN 视为无效
        except Exception:  # noqa: BLE001
            return None

    def _combo_factor_value(self) -> Optional[float]:
        """计算 RL 挖掘的组合因子（combo_spec：{因子key: 权重}）。

        2026-10 修复（多标挖因子直通链路）：combo_spec 权重键来自多标矩阵，
        带标前缀（"BTC/USDT/mom_accel"）+ 跨标相对列（"rel_mom10"）。原实现
        直接 get_factor(整键) → 必然 None → 组合因子恒 None → combo 策略
        永不交易（trades=0，因子端 IC 5/5 过门却从未转化为收益的根因）。

        本实现与部署主标对齐（与 multi_asset._build_composite_factor 同语义）：
        - 键含 "/" → 只保留本标的（base_symbol 前缀）的列，剥前缀取裸因子名；
        - 其它标的列 / rel_* 跨标列在单标滚动缓冲上无法重建 → 跳过并记录；
        - 裸因子键（单标时代配方）原样保留。
        再复用 CompositeFactorEvaluator（expanding z 无前视，与训练端
        composite_factor(z_mode="expanding") 同式）计算最新组合因子值。
        """
        spec = str(self.params.get("combo_spec", "")).strip()
        if not spec:
            return None
        if len(self._closes) < 20:
            return None
        try:
            import json
            raw = json.loads(spec)
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(raw, dict) or not raw:
            return None
        _base = str(self.params.get("base_symbol", "") or "").strip().upper()
        w: dict = {}
        _skipped: list[str] = []
        _base_pref = f"{_base}/" if _base else ""
        for k, v in raw.items():
            ks = str(k)
            if "/" not in ks:
                # 裸键：单标配方原样；rel_* 等跨标聚合列在单标缓冲上无市场
                # 参照，get_factor 找不到 → 提前跳过（避免每次 compute_factor_matrix
                # 重复报"未知因子"刷屏）
                from factors.library import get_factor
                if get_factor(ks) is None:
                    _skipped.append(ks)
                    continue
            elif _base_pref and ks.startswith(_base_pref):
                # 键格式 {标}/因子，标自身含 '/'（BTC/USDT/mom_accel 有两层 /）：
                # 整前缀剥除取裸因子名（mom_accel）
                ks = ks[len(_base_pref):]
            else:
                # 无 base_symbol（手工配置无法判标）或其它标的的列：
                # 单标部署无法重建 → 跳过（与 multi_asset._build_composite_factor 同语义）
                _skipped.append(ks)
                continue
            try:
                w[ks] = float(v)
            except (TypeError, ValueError):  # noqa: BLE001
                _skipped.append(ks)
        if not w:
            if _skipped:
                log.warning("[factor_signal] 组合因子 %s 无本标的可用列，跳过信号生成",
                            _base or "?")
            return None
        if _skipped:
            log.debug("[factor_signal] 组合因子跳过非本标/跨标列 %d 个: %s",
                      len(_skipped), ",".join(_skipped[:6]))
        import pandas as pd
        from factors.mining import CompositeFactorEvaluator
        df = pd.DataFrame({
            "open": self._opens, "high": self._highs, "low": self._lows,
            "close": self._closes, "volume": self._volumes,
        })
        try:
            return CompositeFactorEvaluator(w).eval(df)
        except Exception:  # noqa: BLE001
            return None

    def _factor_value(self, ind: dict) -> float:
        """从指标快照计算当前因子值（与 fast_engine 预计算一致）。"""
        p = self.params
        f = p["factor"]
        if f == "mom_ma10":
            return ind.get("close", 0.0) - ind.get("ma_fast", 0.0)
        if f == "mom_ma30":
            return ind.get("close", 0.0) - ind.get("ma_slow", 0.0)
        if f == "macd_hist":
            return ind.get("macd_hist", 0.0)
        if f == "rsi_osc":
            return ind.get("rsi", 50.0)
        if f == "vol_break":
            # 量比 + 价格相对布林带中轨（无量纲化：价格偏离用百分比）
            close = ind.get("close", 0.0)
            bb_mid = ind.get("bb_mid", 0.0)
            return (ind.get("vol_ratio", 1.0) - 1.0) + ((close - bb_mid) / bb_mid if bb_mid else 0.0)
        if f == "bb_pos":
            # 价格在布林带中的位置（0=下轨 1=上轨）
            up = ind.get("bb_upper", 0.0)
            lo = ind.get("bb_lower", 0.0)
            c = ind.get("close", 0.0)
            return (c - lo) / (up - lo + 1e-9)
        if f == "custom":
            v = self._custom_factor_value()
            return v if v is not None else 0.0
        if f == "combo":
            v = self._combo_factor_value()
            return v if v is not None else 0.0
        return 0.0

    def on_candle(self, ctx: dict[str, Any]) -> Optional[Signal]:
        p = self.params
        ind = ctx.get("indicators", {})
        price = ctx["price"]
        position = ctx.get("position", 0.0)
        symbol = ctx["symbol"]
        # 暖机守卫：指标未就绪（NaN 被快照置 0）时不得交易，
        # 否则 RSI=0 等在最初 30 根内产生大量假信号
        if int(ind.get("candles_count", 999)) < 30:
            return None
        # 因子下线隔离：库内注册因子因 IC 衰变下线时跳过该策略（仅调试日志，不抛异常）
        # 仅对因果子库 key 生效（bb_pos 在库内，mom_ma10/macd_hist 等不在库内不受影响）
        f_name = p.get("factor", "")
        if f_name not in ("custom", "combo"):
            try:
                from factors.library import factor_is_live, get_factor
                if get_factor(f_name) is not None and not factor_is_live(f_name):
                    log.debug("[factor_signal] 因子 %s 已下线，跳过信号生成", f_name)
                    return None
            except Exception:
                pass
        self._push_ohlcv(ctx)
        f = self._factor_value(ind)
        mode = p.get("mode", "trend")

        # ---- 持仓管理：止损止盈 ----
        # 2026-10 bug 搜查修复 R6：持仓期对空头同样累计（此前 position>0 时空头恒为 0，
        # zhold 模式空头离场受 min_hold 门控时永不触发——只靠止损离场，多空不对称）
        self._bars_held = (self._bars_held + 1) if position != 0 else 0
        min_hold = int(p.get("min_hold_bars", 0) or 0)
        if position > 0 and self._entry:
            chg = (price - self._entry) / self._entry
            # 止损永远放行（资金安全第一，不受最短持仓期约束）
            if chg <= -p["stop_loss_pct"]:
                return Signal(symbol, "sell", 1.0, strategy=self.name, reason=f"止损 {chg:.2%}")
            # zhold（z 符号持续持仓）：信号转负即离场（保住弱信号的长期持有，
            # 只在 z 穿零时换手；无止盈让趋势跑——弱但真的信号需低换手全身而退）。
            if mode == "zhold":
                if f <= 0.0 and self._bars_held >= min_hold:
                    return Signal(symbol, "sell", 1.0, strategy=self.name, reason=f"z符号转负离场(f={f:.2f})")
                return None
            # 止盈/因子离场受 min_hold_bars 约束（压换手；0=不限，旧行为）
            if chg >= p["take_profit_pct"] and self._bars_held >= min_hold:
                return Signal(symbol, "sell", 1.0, strategy=self.name, reason=f"止盈 {chg:.2%}")
            # 信号反向时离场
            if mode == "trend" and f < p["sell_threshold"] and self._bars_held >= min_hold:
                return Signal(symbol, "sell", 1.0, strategy=self.name, reason=f"因子转弱离场(f={f:.2f})")
            if mode == "reversal" and f > (p["sell_threshold"] if p["sell_threshold"] else 70) and self._bars_held >= min_hold:
                return Signal(symbol, "sell", 1.0, strategy=self.name, reason=f"超买离场(f={f:.2f})")
            return None

        if position < 0:
            # ---- 空头持仓（contract_short 已开空）：f 转正即平空回补 ----
            # 空头止损：价格上涨超过阈值 → 强制平空（与多头止损镜像）。
            # 2026-10 修复：此前用 `self._entry`（开空成交即被 on_fill 置 None）
            # ⇒ 空头止损分支恒死，zhold 空头只剩"z 穿零"离场、亏损无上限。
            if self._short_entry and price > self._short_entry * (1 + p["stop_loss_pct"]):
                return Signal(symbol, "buy", 1.0, strategy=self.name,
                              reason=f"空头止损 {((price - self._short_entry) / self._short_entry):.2%}")
            if mode == "zhold":
                if f >= 0.0 and self._bars_held >= min_hold:
                    return Signal(symbol, "buy", 1.0, strategy=self.name,
                                  reason=f"z符号转正平空(f={f:.2f})")
                return None
            return None

        if position > 0:
            return None

        # ---- 空仓入场 ----
        if mode == "zhold":
            # z 符号持续持仓：信号转正即入场（阈值 0，吃满 z>0 的全部持有期）
            if f > 0.0:
                return Signal(symbol, "buy", p["size_pct"], strategy=self.name,
                              reason=f"z符号转正入场(f={f:.2f})")
            # 做空（contract_short 配置开启时）：z<0 且空仓 → 开空（负仓位）。
            # 信号同 buy 反向；撮合层按 contract_short 开关决定是否接受负仓位。
            if f < 0.0:
                return Signal(symbol, "sell", p["size_pct"], strategy=self.name,
                              reason=f"z符号转负开空(f={f:.2f})")
        elif mode == "trend":
            if f > p["buy_threshold"]:
                return Signal(symbol, "buy", p["size_pct"], strategy=self.name,
                              reason=f"因子转强(f={f:.2f})")
        else:  # reversal
            # RSI 类因子：低于阈值超卖买入
            if f < p["buy_threshold"]:
                return Signal(symbol, "buy", p["size_pct"], strategy=self.name,
                              reason=f"超卖买入(f={f:.2f})")
        return None

    def on_fill(self, symbol: str, side: str, price: float) -> None:
        """带符号的入场价跟踪（2026-10 修复空头止损死代码）。

        此前 `self._entry = price if buy else None`：开空(sell)成交即置 None，
        空头止损分支 `if self._entry` 恒假。现在多头/空头各记各的入场价：
        - buy：若此前持空（_short_entry 非空）⇒ 平空回补，清空头入场价；
          否则 ⇒ 开多，记多头入场价。
        - sell：若此前持多（_entry 非空）⇒ 平多，清多头入场价；
          否则 ⇒ 开空，记空头入场价。
        """
        if side == "buy":
            if self._short_entry is not None:
                self._short_entry = None
            else:
                self._entry = price
        else:  # sell
            if self._entry is not None:
                self._entry = None
            else:
                self._short_entry = price
        if side == "sell" or self._entry is None:
            self._bars_held = 0
