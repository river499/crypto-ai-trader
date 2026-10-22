"""总调度引擎：行情→策略→风控→下单，调度 AI 任务 + AI 策略工坊。"""
import asyncio
import json
import logging
import math
import re
import time
from collections import deque
from typing import Optional

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from ai import AIClient, MarketAnalyst, ParamOptimizer, StrategyIteration, TradeReviewer
from ai.strategy_designer import StrategyDesigner
from drl.evolve_engine import EvolveEngine
from backtest.metrics import compute_metrics
from config.settings import settings
from core.bus import EventBus
from core.contract import MarginSpec, allow_short, resolve_spec
from core.database import Database
from core.events import Event, EventType
from exchange.manager import ExchangeManager
from exchange.paper import PaperAccount
from exchange.symbols import base_currency, parse_symbol, quote_currency
from exchange.ws_market import MarketDataHub
from strategies import get_strategy, list_strategies
from strategies.base import Signal
from .order_manager import OrderManager, replay_live_ledger
from .portfolio import PortfolioManager
from .risk import RiskManager
from .ai_linkage import AILinkage

log = logging.getLogger(__name__)


def _merge_candle_ohlc(indicators: dict, candles: list) -> dict:
    """把本根已收K线的 OHLCV **补进** indicators（只补缺失键）。

    2026-10-21（BACKLOG B-11，P1）：实时与分析用的指标方言。
    actor_signal/meta/
l_adaptive 读 ind.get("open", price) 这类兜底，
    而实时 compute_latest 产出的 indicators **没有** open/high/low ⇒ 兜底全部取 price，
    等价于"全平价K线"（open=high=low=close）：突破类/区间类/ATR 类因子在该取到真值
    却拿到常数，信号被系统性稀释且**没有任何报错**。
    回测方言（precompute_indicator_series）已有这些键，故只补缺失键、绝不覆盖。
    """
    if not isinstance(indicators, dict) or not candles:
        return indicators
    try:
        last = candles[-1]
    except Exception:  # noqa: BLE001
        return indicators
    for key, idx in (("open", 1), ("high", 2), ("low", 3), ("close", 4), ("volume", 5)):
        try:
            if indicators.get(key) is None and len(last) > idx and last[idx] is not None:
                indicators[key] = float(last[idx])
        except (TypeError, ValueError):
            continue
    return indicators




class TradingEngine:
    def __init__(self, db: Database, bus: EventBus) -> None:
        self.db = db
        self.bus = bus
        # 合约口径（core/contract.py 单一真源：杠杆/保证金模式/维持保证金率）。
        # 启动时（_start_locked）会按最新 settings 重新解析并注入各执行组件。
        self.contract_spec: MarginSpec = resolve_spec(settings)
        self.paper = settings.paper_trading
        self.running = False
        self._tasks: list[asyncio.Task] = []
        # 统一告警中心（GAP-07 运维）：断链/下单失败/对账差异/风控熔断/无保护持仓
        # 汇聚成分级告警 → data/logs/alerts.log + SYSTEM 事件（前端可见）
        from engine.monitor import AlertMonitor
        self.monitor = AlertMonitor(bus, log_dir=settings.log_dir)
        self.exchange_id = settings.default_exchange
        self.symbol = settings.default_symbol
        self.timeframe = settings.default_timeframe
        self.start_cash = settings.default_start_cash
        self.paper_fee_rate = 0.001
        self.paper_slippage = settings.paper_slippage
        # 成交时点：True=信号在下一根K线开盘成交（与回测一致），False=当前K线收盘即时成交
        self.trade_on_open = bool(settings.trade_on_open)
        # 待成交信号（trade_on_open 时：上一根收盘产生、待下一根开盘成交的信号，(signal, 挂单尝试次数)）
        # 待成交信号（trade_on_open 时：上一根收盘产生、待下一根开盘成交的信号）
        # 多标的：按 symbol 存 _pending_signals；单标的旧引用经 property 兼容。

        self.paper_account = (PaperAccount(
            start_cash=settings.default_start_cash,
            leverage=self.contract_spec.leverage,
            margin_mode=self.contract_spec.margin_mode,
            maint_margin_rate=self.contract_spec.maint_margin_rate)
            if self.paper else None)
        self.exchange: Optional[ExchangeManager] = None
        self.hub: Optional[MarketDataHub] = None
        self.order_manager = OrderManager(db, bus, self.paper, self.paper_account,
                                          leverage=self.contract_spec.leverage)
        self.portfolio = PortfolioManager(db, bus, self.paper, self.paper_account, None)
        # 风控同样按合约口径构造：杠杆影响比例下单估值，保证金模式/维持保证金率
        # 影响保证金占用与强平价估算（公式全部来自 core/contract.py）
        self.risk = RiskManager(
            db, leverage=self.contract_spec.leverage,
            margin_mode=self.contract_spec.margin_mode,
            maint_margin_rate=self.contract_spec.maint_margin_rate,
            contract_short=bool(getattr(settings, "contract_short", False)))
        self.ai_client = AIClient(db, settings.model_dump())
        self.analyst = MarketAnalyst(self.ai_client, db, bus)
        self.optimizer = ParamOptimizer(self.ai_client, db)
        self.reviewer = TradeReviewer(self.ai_client, db)
        self.designer = StrategyDesigner(self.ai_client, db, bus)
        self.iteration = StrategyIteration(self.ai_client, db)
        # 持续进化引擎（DRL 因子挖掘 + 策略训练自动持续学习）
        self.evolve = EvolveEngine(db, bus, settings.data_dir / "models")

        # R3-17（本轮修复）：**默认策略解析不得让整站起不来**。
        # settings.default_strategy 可能指向一个动态策略（AI 设计/迭代/DRL 产物），
        # 而它的 DB 记录可能损坏、executor 已失效（被 register_dynamic 拒收）或读取失败；
        # 此前这里直接抛异常 ⇒ TradingEngine 构造失败 ⇒ lifespan 失败 ⇒
        # **整个 Web UI 无法启动**（实测 get_strategy(坏名) 抛
        # `ValueError: 动态策略 ghost_exec 的 executor 无效`）。
        # 现在退回内置 dual_ma 并**大声告警**（引擎此时 running=False，不会自动开始交易；
        # 用户能进站在设置页改默认策略——这正是"可用性优先、但绝不静默"的取舍）。
        try:
            self.strategy = get_strategy(settings.default_strategy)
        except Exception as e:  # noqa: BLE001
            log.error("[engine] 默认策略 %r 无法加载（%s: %s）→ 已退回内置 dual_ma。"
                      "请到设置页把默认策略改成可用项；此前的 AI 策略记录可能已损坏或失效",
                      settings.default_strategy, type(e).__name__, e)
            self.strategy = get_strategy("dual_ma")
            # 供 UI/排障读取：本次启动发生了默认策略回退
            self.default_strategy_fallback = {
                "configured": str(settings.default_strategy),
                "reason": f"{type(e).__name__}: {e}",
            }
        # 合约口径注入（此时策略实例已就绪：做空许可要读策略参数，
        # 纸面账户/订单管理器/风控都要看到同一个 spec）
        self._apply_contract_spec()
        # GAP-06 多标的：symbols 列表 + 每标的独立策略实例。
        # 兼容层：self.symbol = symbols[0]（主标的），self.strategy = 主标的策略
        # （既有 40+ 处 self.symbol/self.strategy 引用全部仍指向主标的，行为不变；
        # 多标的时其余标的的行情/信号走 same 路径但用各自策略实例）。
        self.symbols: list[str] = [self.symbol]
        self.strategies: dict[str, object] = {self.symbol: self.strategy}
        # 每符号待成交信号（trade_on_open 时按 symbol 存）；旧单值 _pending_signal
        # 以 property 形式只读写主标的，兼容既有测试与单标的路径
        self._pending_signals: dict[str, tuple] = {}
        # 2026-10-20 互联：上一根K线收盘时策略给出的触价保护位
        # {symbol: {"stop": float, "take_profit": float|None}}
        self._prot_levels: dict[str, dict] = {}
        # 信号门数学期望缓存（2026-09-22，P1-①）：同一根 K 线内多个 buy 信号
        # 复用一次 math_analysis（key=最新K线时间戳），新 K 线自动失效。
        self._math_ev_cache: dict = {}
        # 当前策略的 MA 快/慢线周期（dual_ma 的 fast_period/slow_period 生效，
        # 回测与实时关键路径同一来源 strategies.base.strategy_ma_periods）
        self._ma_fast_period, self._ma_slow_period = self._strategy_ma_periods()
        self._trade_times: deque = deque()
        # 每日盈亏不在此处副本：单一来源在 RiskManager（跨日归档 + KV 持久化）
        self._paper_equity = settings.default_start_cash
        self._last_analysis = 0.0
        self._last_optimize = 0.0
        self._last_review = 0.0
        # 生命周期互斥锁：防止 start/stop 并发竞态（重复下单风险）
        self._lifecycle_lock = asyncio.Lock()
        # K线处理互斥锁：事件总线并发分发时（重连补历史等场景），
        # 多个 MARKET_CANDLE 事件可能同时进入 _on_candle——风控检查与下单
        # 之间存在 await 点，并发执行会导致重复下单，必须串行化
        self._candle_lock = asyncio.Lock()
        # 策略切换/参数热更新 vs K 线处理互斥（必须在 __init__ 创建：
        # 曾只在 start 时创建，引擎未启动时 select_strategy 等直接 AttributeError 500）
        self._strategy_lock = asyncio.Lock()
        # 主事件循环引用：后台 AI worker 线程经 run_coroutine_threadsafe 把
        # 参数应用调度回主循环（持 _strategy_lock），避免跨循环用锁
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        # 实盘余额缓存（避免每根K线打 REST）
        self._live_balance: dict = {}
        self._live_balance_ts: float = 0.0
        # 每日对账状态（T2）
        self._daily_reconciled_today: bool = False
        self._last_reconcile_date: str = ""
        # 断链平仓状态（T5）
        self._stale_alerted: bool = False
        # run25 R1：断链自动平仓失败后待重试标志（_stale_alerted 只控制告警；
        # 平仓失败若不复位该标志会永不重试，仓位裸奔直到行情恢复）
        self._stale_close_pending: bool = False
        # 运维看门狗 heartbeat：_portfolio_loop 每 15s 打点，
        # /api/health 据此判定"引擎主循环是否活着"——REST 进程活着但引擎
        # 线程卡死（阻塞交易所请求/死锁）时 heartbeat 停止增长即暴露
        self._heartbeat_ts: float = time.time()

        bus.subscribe(EventType.MARKET_CANDLE, self._on_candle)
        # 高频价格采样：供风控闪崩/暴涨检测使用（hub 约每秒发布一次 ticker）
        bus.subscribe(EventType.MARKET_TICKER, self._on_ticker)
        # 成交事件：对账回灌的迟到成交（late=True）走公共记账 _record_fill；
        # 普通成交事件（即时路径已直接记账）忽略
        bus.subscribe(EventType.ORDER_FILL, self._on_order_fill)
        # 2026-10-22（BACKLOG C-03，P1）：`AI_ANALYSIS` 此前**零订阅**——AI 每轮分析完
        # 把结论扔进总线后什么都不发生：不落库、不参与评估、无法回看"AI 说得对不对"。
        # 这里接上消费端：最新结论落 KV（省重复 LLM 调用）+ 与规则口径对账留痕 +
        # 高置信度冲突告警（只提示，不改仓 —— 遵守 ADR-0004 的 AI 边界）。
        self.ai_linkage = AILinkage(self.db, bus, getattr(self, "monitor", None))
        bus.subscribe(EventType.AI_ANALYSIS, self.ai_linkage.on_analysis)
        # 持续进化部署后热加载当前运行实例：策略与锁均已就绪
        self.evolve.set_deployment_reload(self.reload_active_strategy_model)

    # ---------------- 多标的兼容层 ----------------
    @property
    def _pending_signal(self) -> Optional[tuple]:
        """旧单值待成交信号：读写主标的（`_pending_signals[self.symbol]`）。

        GAP-06 多标的后信号按 symbol 存；保留本 property 让既有单标的代码
        （_on_candle_locked_inner 的 trade_on_open 路径、select_strategy 重置、
        测试直接读写）行为完全不变。
        """
        return self._pending_signals.get(self.symbol)

    @_pending_signal.setter
    def _pending_signal(self, val: Optional[tuple]) -> None:
        if val is None:
            self._pending_signals.pop(self.symbol, None)
        else:
            self._pending_signals[self.symbol] = val

    def _strategy_for(self, symbol: str) -> object:
        """取某标的的策略实例。

        主标的始终返回 self.strategy（外部代码/测试直接替换 self.strategy 时兼容）；
        副标的用 strategies[symbol]，缺失回退主标的策略（防 KeyError 拖垮行情循环）。
        """
        if symbol == self.symbol:
            return self.strategy
        return self.strategies.get(symbol) or self.strategy

    # ---------------- 合约口径（core/contract.py 单一真源） ----------------
    def _apply_contract_spec(self) -> MarginSpec:
        """解析并注入合约口径到各执行组件（杠杆/保证金模式/做空许可）。

        一律走 `resolve_spec(settings)` / `allow_short(settings, strategy)`——
        禁止在引擎里二次推导公式或字段（历史上杠杆/做空口径漂移过多次）。

        PaperAccount / OrderManager 的 `margin_mode` 以属性注入：它们的构造函数
        属其它模块，当前签名没有该参数；用属性注入既立即可用，也不破坏既有
        构造调用（合约口径的唯一事实仍是本方法注入的 spec）。
        """
        spec = resolve_spec(settings)
        self.contract_spec = spec
        om = getattr(self, "order_manager", None)
        if om is not None:
            om.leverage = spec.leverage
            om.margin_mode = spec.margin_mode
            # order_manager 内部用 spec 做量纲/保证金换算：必须与引擎同一份口径
            om.spec = spec
            # 做空许可统一：order_manager 用 allow_short(settings, strategy) 判定，
            # 因此必须持有**当前策略实例**（策略切换时同步，见 select_strategy）
            om.strategy = self.strategy
        risk = getattr(self, "risk", None)
        if risk is not None:
            risk.leverage = spec.leverage
            risk.margin_mode = spec.margin_mode
            risk.maint_margin_rate = spec.maint_margin_rate
            risk.contract_short = bool(getattr(settings, "contract_short", False))
            # 2026-10-20：风控与下单必须用同一做空判据（allow_short(settings, strategy)）
            risk.strategy = self.strategy
        pa = getattr(self, "paper_account", None)
        if pa is not None:
            pa.leverage = spec.leverage
            pa.margin_mode = spec.margin_mode
            # 纸面账户才是真正接受/拒绝负仓位的地方：策略参数（use_short/
            # short_enabled）必须在这里生效，否则"单策略关闭做空"只是句空话
            pa.short_enabled = allow_short(settings, self.strategy)
        return spec

    async def apply_contract_config(self, enabled=None, leverage=None, margin_mode=None,
                                    maint_margin_rate=None, short_enabled=None,
                                    **_ignored) -> dict:
        """热应用合约配置（2026-10-20 互联）。

        此前 POST /api/trading/contract 探测的是 **公开** pply_contract_config，
        而引擎只提供私有 _apply_contract_spec ⇒ 运行中改杠杆/保证金模式/做空开关
        被静默跳过（只有 settings+KV 变了），必须重启才生效。名字对不上就是断链。

        入参缺省时沿用当前 settings；返回**实际生效值**供 API 回显。
        """
        # 总开关先行：关闭时杠杆/做空一律归一（否则 resolve_spec 仍可能读到旧杠杆）
        if enabled is not None:
            settings.contract_enabled = bool(enabled)
        _on = bool(getattr(settings, "contract_enabled", False))
        if leverage is not None:
            settings.contract_leverage = float(leverage) if _on else 1.0
        if margin_mode is not None:
            settings.contract_margin_mode = str(margin_mode)
        if maint_margin_rate is not None:
            settings.contract_maint_margin_rate = float(maint_margin_rate)
        if short_enabled is not None:
            settings.contract_short = bool(short_enabled) and _on
        elif enabled is not None:
            settings.contract_short = bool(enabled)
        spec = self._apply_contract_spec()
        if not self.paper and self.exchange is not None:
            await self._apply_exchange_leverage()
        applied = {
            "enabled": bool(getattr(settings, "contract_enabled", False)),
            "leverage": spec.leverage,
            "margin_mode": spec.margin_mode,
            "maint_margin_rate": spec.maint_margin_rate,
            "short_enabled": bool(getattr(settings, "contract_short", False)),
        }
        log.info("[engine] 合约配置已热应用: %s", applied)
        return applied

    async def _restore_contract_and_ai_state(self) -> None:
        """启动恢复：KV 里的合约配置与 AI 接管状态（2026-10-20 互联）。

        两者此前只落 KV，**重启就丢**：面板显示"已开启"，引擎却按默认现货跑。
        """
        try:
            kv = await self.db.kv_json_get("contract_config", {})
            if isinstance(kv, dict) and kv:
                await self.apply_contract_config(
                    enabled=kv.get("enabled"), leverage=kv.get("leverage"),
                    margin_mode=kv.get("margin_mode"),
                    maint_margin_rate=kv.get("maint_margin_rate"),
                    short_enabled=kv.get("short_enabled"))
                log.info("[engine] 已从 KV 恢复合约配置: %s", kv)
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 恢复合约配置失败（按 settings 运行）: %s", e)
        try:
            ai = await self.db.kv_json_get("ai_trading_state", {})
            # 2026-10-22（A-06）：用户手动选过策略 ⇒ 不得在重启时被强制切回 ai_trader
            if isinstance(ai, dict) and ai.get("manual_override") and not ai.get("enabled"):
                log.info("[engine] AI 接管已被手动策略覆盖（manual_override），跳过恢复")
            elif isinstance(ai, dict) and ai.get("enabled"):
                await self.select_strategy("ai_trader")
                mode = str(ai.get("mode") or "auto")
                await self.update_strategy_params({"mode": mode})
                log.info("[engine] 已恢复 AI 全权接管: mode=%s", mode)
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 恢复 AI 接管状态失败: %s", e)

    async def _apply_exchange_leverage(self) -> None:
        """合约模式：把杠杆/保证金模式同步到交易所（失败只告警，绝不阻断启动）。

        注意 `ExchangeManager.set_leverage` 的 `tdMode` 默认值**是 isolated**，
        必须显式传 `{"tdMode": margin_mode}`，否则 cross 账户会在交易所侧被
        静默切成逐仓（本地口径与交易所事实不一致，强平价全部失真）。
        """
        spec = self.contract_spec
        ex = self.exchange
        if spec is None or not spec.is_contract or ex is None:
            return
        if getattr(ex, "is_local_matching", False):
            # 本地撮合交易所（simulated）：杠杆是本地账户参数，交易所侧无此概念
            log.debug("[engine] 本地撮合交易所无需设置杠杆（%s x）", spec.leverage)
            return
        set_lev = getattr(ex, "set_leverage", None)
        if not callable(set_lev):
            log.warning("[engine] 合约模式但交易所适配器 %s 不支持 set_leverage，"
                        "跳过交易所侧杠杆设置（本地下单仍按 %gx %s）",
                        type(ex).__name__, spec.leverage, spec.margin_mode)
            return
        try:
            await set_lev(int(round(spec.leverage)), self.symbol,
                          {"tdMode": spec.margin_mode})
            log.info("[engine] 已同步交易所杠杆: %s %gx tdMode=%s",
                     self.symbol, spec.leverage, spec.margin_mode)
        except Exception as e:  # noqa: BLE001  设杠杆失败只是"交易所侧口径不同"，
            # 不阻断启动：行情/风控/下单主链路仍可用，用户能看到告警并手动处理
            log.warning("[engine] 设置交易所杠杆失败（继续启动，交易所侧杠杆可能与本地下单"
                        "口径不一致）: symbol=%s leverage=%g tdMode=%s: %s",
                        self.symbol, spec.leverage, spec.margin_mode, e)

    async def _load_live_config(self) -> None:
        """从数据库 KV 读取实盘/模拟启动配置（交易所/交易对/周期/初始资金/手续费）。"""
        try:
            mode = await self.db.kv_get("trading_mode", "paper")
            self.trading_mode = mode
            cfg = await self.db.kv_json_get("live_trading_config")
            if cfg:
                self.exchange_id = cfg.get("exchange") or self.exchange_id
                self.symbol = cfg.get("symbol") or self.symbol
                self.timeframe = cfg.get("timeframe") or self.timeframe
                # GAP-06 多标的：cfg["symbols"] 可为逗号分隔字符串或 list；
                # 缺省/空 = 单标的（完全向后兼容）。主 symbol 保持第一个。
                syms = cfg.get("symbols") or []
                if isinstance(syms, str):
                    syms = [s.strip() for s in syms.split(",") if s.strip()]
                if isinstance(syms, (list, tuple)) and syms:
                    syms = [str(s) for s in syms]
                    if self.symbol not in syms:
                        syms.insert(0, self.symbol)  # 主标的必须在内
                    self.symbols = syms
                    self.symbol = syms[0]
                    # 同步每 symbol 独立策略实例：修剪不在 symbols 的残留键
                    #（__init__ 默认建了 settings.default_symbol 的实例），
                    # 再给缺的标的补独立实例（否则副标的会回退主策略实例）
                    self.strategies = {s: self.strategies.get(s) for s in self.symbols}
                    base = self.strategy
                    for s in self.symbols:
                        if self.strategies.get(s) is None:
                            self.strategies[s] = (base.clone() if hasattr(base, "clone")
                                                  else get_strategy(base.name))
                # 启动策略：实盘启动参数可指定策略名，启动时应用（无效策略名回退默认，不阻断启动）
                # 必须位于 if cfg 守卫内：全新数据库无该 KV 时 cfg 为 None
                try:
                    strat = cfg.get("strategy") or ""
                    if strat and strat != self.strategy.name:
                        await self.select_strategy(strat)
                        log.info("[engine] 应用实盘启动策略: %s", strat)
                except (ValueError, KeyError) as e:
                    log.warning("[engine] 应用实盘启动策略 %s 失败（保持默认 %s）: %s",
                                cfg.get("strategy"), self.strategy.name, e)
            # 模拟实盘：用真实行情 + 模拟账户撮合（paper=True，不真实下单）
            # 实盘：真实下单（paper=False）
            self.paper = (mode in ("paper", "simulated"))
            # 初始资金按模式取来源：
            # - live/simulated（模拟实盘=用实盘参数做模拟验证）：用实盘配置的资金
            # - paper：用模拟配置的资金（曾 simulated 只读模拟配置，
            #   用户在"实盘配置"窗口设置的资金不生效）
            # 防御：DB 中可能残留历史 NaN 值（校验被绕过写入），非有限值回退默认
            if mode in ("live", "simulated") and (cfg or {}).get("start_cash"):
                v = float(cfg["start_cash"])
                if math.isfinite(v) and v > 0:
                    self.start_cash = v
            # 模拟模式配置：手续费率（纸面/模拟实盘共用可自定义费率）；
            # 纸面模式的资金也来自本配置
            paper_cfg = await self.db.kv_json_get("paper_trading_config")
            if paper_cfg:
                if mode == "paper":
                    v = float(paper_cfg.get("start_cash") or self.start_cash)
                    if math.isfinite(v) and v > 0:
                        self.start_cash = v
                f = float(paper_cfg.get("fee_rate") or self.paper_fee_rate)
                if math.isfinite(f) and 0 <= f <= 0.1:
                    self.paper_fee_rate = f
                s = float(paper_cfg.get("slippage") or self.paper_slippage)
                if math.isfinite(s) and 0 <= s <= 0.1:
                    self.paper_slippage = s
                if "trade_on_open" in paper_cfg:
                    self.trade_on_open = bool(paper_cfg["trade_on_open"])
        except (json.JSONDecodeError, KeyError, ValueError) as e:  # 读取配置：JSON 解析/键缺失/类型错误属于已知异常类型
            log.warning("[engine] 读取配置失败: %s", e)

    # ---------------- 生命周期 ----------------
    async def start(self) -> None:
        async with self._lifecycle_lock:
            await self._start_locked()

    async def _start_locked(self) -> None:
        if self.running:
            return
        await self._load_dynamic_strategies()
        await self._load_live_config()  # 读取实盘/模拟配置
        # 合约口径：启动前按最新 settings 重新解析并注入（_load_live_config 里可能
        # 已切换策略，做空许可要按新策略实例计算）
        self._apply_contract_spec()
        mode = getattr(self, "trading_mode", "paper")
        # 快照启动前状态：启动失败时复位（P1-5——失败后引擎状态干净、可重试）
        saved = (self.paper, self.paper_account, self.order_manager,
                 self.portfolio, self.exchange, self.hub)
        tasks_created: list[asyncio.Task] = []
        try:
            await self._bootstrap_mode(mode)
            api_key, secret, password = await self._load_exchange_secrets()

            # 实盘：真实下单。模拟实盘：若配了密钥也连交易所（验证连接/看真实余额），但订单仍模拟
            if mode == "live":
                self.exchange = ExchangeManager(self.exchange_id)
                await self.exchange.start(api_key, secret, password)
                # 关键：重建订单/组合管理器走真实下单——否则沿用纸面模式下创建的
                # OrderManager（paper 标志为 True），实盘订单会被静默撮合进纸面账户
                self.paper_account = None
                self.paper = False
                self.order_manager = OrderManager(self.db, self.bus, False, None,
                                                  leverage=self.contract_spec.leverage)
                self.order_manager.attach_exchange(self.exchange)
                # 兜底止损的触发深度跟随策略软止损（热更新参数后自动生效）
                self.order_manager.set_stop_pct_source(
                    lambda: getattr(self.strategy, "params", {}).get("stop_loss_pct"))
                self.order_manager.set_monitor(self.monitor)
                self.portfolio = PortfolioManager(self.db, self.bus, False, None, self.exchange)
            elif mode == "simulated" and api_key and secret:
                # 注：simulated 已在上面分支创建 SimulatedExchange（本地撮合），
                # 不再连真实交易所覆盖 self.exchange——行情仍走真实 hub，
                # 撮合/余额/持仓全部本地模拟（曾连交易所仅展示余额，掩盖实盘状态机）
                log.info("[engine] 模拟实盘：本地撮合（配置了真实密钥，但订单/余额均走模拟）")

            # 合约口径二次注入：上面的分支可能重建了 order_manager / paper_account
            #（live 分支走真实下单、simulated 走向本地撮合状态机），必须让新建对象
            # 拿到同一个 spec；随后把杠杆/保证金模式同步到交易所（失败只告警）
            self._apply_contract_spec()
            await self._apply_exchange_leverage()
            # 2026-10-20 互联：KV 里的合约配置 / AI 接管状态必须在启动时恢复，
            # 否则"面板说已开启、引擎按默认跑"（重启即丢）。
            await self._restore_contract_and_ai_state()

            # 预热风控的每日盈亏（跨重启恢复 + 跨日归档），引擎不再持有副本
            try:
                await self.risk.get_daily_pnl()
            except (ValueError, KeyError) as e:  # 恢复每日盈亏：值/键错误属于已知异常类型
                log.warning("[engine] 恢复每日盈亏失败: %s", e)
            # 连亏/冷却/人工确认状态同样要跨重启保留：曾纯内存，
            # 重启一次就把"连续亏损暂停交易"这道防线清零
            await self.risk.restore_state()
            if mode in ("live", "simulated"):
                # 实盘/模拟实盘持仓状态回放（FIFO 成本队列 + 策略入口价）——
                # 否则重启后无止损；simulated 的 Trade 同样落 exchange="live"
                #（paper=False），回放逻辑天然复用（exp17）
                await self._restore_live_position_state()

            # 2026-10-21（BACKLOG C-01，P0）：纸面/模拟的持仓来自 PaperAccount，而策略实例
            # 是新建的（_entry/_side 全空）⇒ 重启后策略当自己空仓、不为既有仓位止损。
            # live/simulated 已由 _restore_live_position_state() 回灌，这里补 paper 分支。
            if mode not in ("live", "simulated"):
                await self._restore_strategy_position_context(why="启动恢复(paper)")

            # 2026-10-21（B-14 follow-up）：把**带符号账本**注入持仓展示层——
            # 此前实盘 summary 只从现货钱包 total 推持仓，做空时 base=0 ⇒ 空头整体消失，
            # 且 avg_price/unrealized_pnl 恒 0。注入后由 PortfolioManager 补齐并算真实成本。
            self.portfolio.symbols = list(self.symbols)
            self.portfolio.position_source = self._position_snapshot

            self.hub = MarketDataHub(self.exchange_id, list(self.symbols), [self.timeframe], self.bus,
                                     ma_fast_period=self._ma_fast_period, ma_slow_period=self._ma_slow_period)
            self.running = True
            # 启动时清空上一轮残留的待成交信号（跨重启不携带）。
            # 2026-10-19 P1 修复：之前用属性赋值只 pop 主标的 —— 多标的 + trade_on_open
            # 时副标的旧信号跨 stop/start 残留，重启后以新价被执行。
            self._pending_signals.clear()
            # 逐个收集局部列表：列表推导式中途 create_task 抛异常会丢失已建任务引用
            # （孤儿任务不被取消，下次 start 新旧任务并存重复下单）
            for name, coro in (
                ("hub", self.hub.run()),
                ("portfolio", self._portfolio_loop()),
                ("ai_scheduler", self._ai_scheduler()),
                ("event_bus", self.bus.run()),  # 启动事件分发循环
            ):
                tasks_created.append(asyncio.create_task(coro, name=name))
            self._tasks = tasks_created
            # 启动持续进化引擎（后台训练循环，不阻塞主流程）
            try:
                await self.evolve.start()
            except Exception as e:  # noqa: BLE001
                log.warning("[engine] 启动持续进化引擎失败: %s", e)
            await self.bus.publish(Event(EventType.ENGINE_STATE, {"state": "running"}, source="engine"))
            log.info("交易引擎启动: paper=%s exchange=%s symbol=%s strategy=%s",
                     self.paper, self.exchange_id, self.symbol, self.strategy.name)
        except Exception:  # noqa: BLE001
            await self._rollback_start(saved, tasks_created)
            raise
            raise

    async def stop(self) -> None:
        async with self._lifecycle_lock:
            if not self.running:
                return
            self.running = False
            tasks = self._tasks
            self._tasks = []
            # 清空待成交信号，避免重启后误成交上一轮的信号
            # 2026-10-19 P1 修复：全清（属性赋值只 pop 主标的，副标的会残留）
            self._pending_signals.clear()
            for t in tasks:
                t.cancel()
            if self.hub:
                self.hub.stop()
            # 等待所有任务真正退出，避免快速重启时新旧任务并存导致重复下单。
            # 带超时：live 模式下取消中的 _on_candle 可能卡在交易所请求上，
            # 曾无 timeout 极端时 stop 永久挂起（孤儿单由交易所侧对账兜底）
            if tasks:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*tasks, return_exceptions=True), timeout=10.0)
                except asyncio.TimeoutError:
                    log.warning("[engine] 任务退出超时，强制继续停止流程")
            if self.exchange:
                await self.exchange.close()
            # 关闭订单对账任务（防泄漏到下次启动；订单注册表随 stop 清空，
            # 交易所侧残留挂单由人工/交易所兜底，stop 不强行撤单）
            try:
                await self.order_manager.close()
            except Exception as e:  # noqa: BLE001
                log.warning("[engine] 关闭订单对账任务失败: %s", e)
            # 停止持续进化引擎
            try:
                await self.evolve.stop()
            except Exception as e:  # noqa: BLE001
                log.warning("[engine] 停止持续进化引擎失败: %s", e)
            await self.bus.publish(Event(EventType.ENGINE_STATE, {"state": "stopped"}, source="engine"))
            try:
                from core.notify import notify
                await notify(self.db, "引擎已停止",
                             f"{self.exchange_id} {self.symbol} {self.timeframe} · 策略 {self.strategy.name}")
            except Exception:  # noqa: BLE001
                pass
            log.info("交易引擎已停止")

    def status(self) -> dict:
        # 追加 degraded/bus 键（现有 6 键顺序与取值不变）：
        # /api/health 经 web/main.py 原样带出 engine.degraded（零改动接线）
        b = self.bus.health()
        out = {"running": self.running, "paper": self.paper,
               "mode": getattr(self, "trading_mode", "paper" if self.paper else "live"),
               "exchange": self.exchange_id,
               "symbol": self.symbol, "timeframe": self.timeframe, "strategy": self.strategy.name,
               # GAP-06 多标的：symbols 列表（主标的在前）；单标的场景 = [symbol] 向后兼容
               "symbols": list(self.symbols),
               "degraded": b["degraded"], "bus": b["handlers"]}
        prot = getattr(self.order_manager, "protective", None)
        out["protective_stop"] = prot.status() if prot is not None else None
        # 合约口径（2026-10 全局做空/合约交易）：**新增键**，不改任何旧键——
        # 前端/运维据此显示当前杠杆、保证金模式、保证金占用与强平价；
        # used_margin/liquidation_price 取风控最近一次检查的预估快照（无仓位=0/None）。
        try:
            spec = self.contract_spec
            risk = getattr(self, "risk", None)
            out["margin_mode"] = spec.margin_mode
            out["leverage"] = spec.leverage
            out["used_margin"] = round(float(getattr(risk, "used_margin", 0.0) or 0.0), 8)
            out["liquidation_price"] = getattr(risk, "last_liquidation_price", None)
        except Exception:  # noqa: BLE001  观测字段失败不影响主状态
            pass
        # 行情新鲜度（第1项完善）：断链检测/通知/强平已由 _check_market_stale 负责，
        # 这里把判定结果暴露给 status/前端——否则"行情断流"只有日志与一次性通知，
        # 前端状态条看不到，用户重启页面后无法感知正在断流。
        # hub 未启动 / 阈值显式关闭（<=0）时返回 None（不可用），不误报。
        try:
            t = self._stale_threshold()
            if self.hub is not None and t > 0:
                smap = self._market_stale_map(t)
                stale_syms = [s for s, a in smap.items()
                              if a == float("inf") or a > t]
                stale = bool(stale_syms)
                pool = [smap[s] for s in stale_syms] if stale else list(smap.values())
                worst = max(pool, key=lambda a: (a == float("inf"), a)) if pool else 0.0
                out["market_stale"] = stale
                out["market_stale_sec"] = -1 if worst == float("inf") else int(worst)
                out["market_stale_symbols"] = stale_syms   # 慎重包 #8：多标的也暴露
                out["market_stale_threshold"] = int(t)
        except Exception:  # noqa: BLE001 观测字段失败不影响主状态
            pass
        # 告警摘要（前端可展示最近告警，运维不必登服务器看日志）
        try:
            out["alerts"] = self.monitor.summary()
        except Exception:  # noqa: BLE001
            pass
        # 运维看门狗：引擎主循环心跳（_portfolio_loop 每 15s 打点）。
        # loop_alive = 引擎运行时心跳未超过 60s 停滞；REST 进程活着但引擎
        # 线程卡死时 heartbeat_age 持续增长，外部监控据此发现假死。
        try:
            hb_age = time.time() - self._heartbeat_ts
            out["heartbeat_age_sec"] = int(hb_age)
            out["engine_loop_alive"] = bool(
                (not self.running) or hb_age <= 60.0
            )
        except Exception:  # noqa: BLE001
            pass
        return out

    async def _load_dynamic_strategies(self) -> None:
        """启动时从数据库恢复 AI 设计的策略（与 web 启动路径同一实现）。"""
        from strategies.dynamic_store import restore_from_db
        count = await restore_from_db(self.db)
        log.info("已加载 %d 个 AI 设计策略", count)

    # ---------------- 行情处理 ----------------
    async def _on_ticker(self, event: Event) -> None:
        """高频价格采样：供风控闪崩/暴涨检测使用（hub 约每秒发布一次）。

        GAP-06 多标的：主标的参与闪崩/暴涨检测（保持向后兼容），其余标的跳过
        （风险采样是主标的风控阈值，多标的组合风控在 _portfolio_loop 每 15s 巡检）。
        """
        if not self.running:
            return
        if event.payload.get("symbol") != self.symbol:
            return
        ticker = event.payload.get("ticker") or {}
        price = float(ticker.get("last") or 0.0)
        if price > 0:
            # 2026-10-21（B-13 配套）：价格历史已按标的隔离，ticker 采样必须带上标的，
            # 否则样本落进"无标的"序列而检测只读标的桶 ⇒ 5min 闪崩检测在高周期上失效。
            self.risk._add_price_sample(price, self.symbol)

    async def _live_balance_cached(self) -> dict:
        """实盘余额缓存（30 秒刷新），避免每根K线都打 REST。

        失败时保留上次成功的缓存：曾清空为 {}，导致 position=0 → 风控
        "平仓豁免"判定失效，止损卖单在冷却规则下再次被拦截（行情剧烈、
        交易所限流概率最高的场景）。缓存陈旧的风险远小于丢持仓口径。

        本地撮合交易所（SimulatedExchange）无网络成本，且状态必须实时——
        走缓存会让 simulated 模式在 <30s 内读到陈旧持仓（cash/position 恒为
        初始值），策略误判持续开仓直到余额耗尽。标记 is_local_matching 即跳过缓存。
        """
        if getattr(self.exchange, "is_local_matching", False):
            return await self.exchange.fetch_balance()
        now = time.time()
        if now - self._live_balance_ts > 30:
            try:
                self._live_balance = await self.exchange.fetch_balance() if self.exchange else {}
                self._live_balance_ts = now
            except Exception as e:  # noqa: BLE001
                # 保留上次成功缓存，不清空
                log.warning("[engine] 获取实盘余额失败(保留旧缓存): %s", e)
        return self._live_balance

    async def _on_candle(self, event: Event) -> None:
        # 串行化：防止并发 MARKET_CANDLE 事件绕过风控/频率检查导致重复下单
        async with self._candle_lock:
            await self._on_candle_locked(event)

    async def _on_candle_locked(self, event: Event) -> None:
        # 策略锁：select_strategy/update_strategy_params 与 K 线处理整段互斥。
        # 曾无锁——切换策略可在 on_candle 与 on_fill 之间发生：旧策略信号配新策略
        # on_fill（_entry 成本基被污染），参数热更新读到混合参数
        async with self._strategy_lock:
            await self._on_candle_locked_inner(event)

    async def _on_candle_locked_inner(self, event: Event) -> None:
        snap = event.payload.get("snapshot", {})
        if not snap or not self.running:
            return
        symbol = snap.get("symbol")
        if symbol not in self.symbols:
            return
        # GAP-06 多标的：每个 symbol 用独立策略实例（主标的 = self.strategy）
        strategy = self._strategy_for(symbol)
        indicators = snap.get("indicators", {})
        price = float(indicators.get("close") or 0.0)
        vol_ratio = float(indicators.get("vol_ratio") or 1.0)
        # 价格有限性守卫：交易所脏数据（NaN/Inf/0）不得进入交易路径——
        # NaN 价格会把纸面账户现金/持仓污染成 NaN、_record_trade 抛 IntegrityError，
        # 0 价格导致 _resolve_qty 除零被宽泛 except 静默吞掉（信号丢单无告警）。
        if not math.isfinite(price) or price <= 0.0:
            log.warning("[engine] K线收盘价非法，跳过本根处理: price=%s symbol=%s",
                        price, symbol)
            return

        # ---- 纸面/模拟：喂价强平 + 8h 资金费（2026-10-20 互联）----
        # 此前 PaperAccount.mark_price/settle_funding 只有测试调用 ⇒ 纸面永不强平、
        # 永不收资金费，而回测在合约语义下两者都发生（"纸面比回测好看"）。
        if await self._paper_mark_and_funding(symbol, price):
            return

        # ---- 策略动态保护位（2026-10-20 互联）：上一根收盘算出的止损/止盈当成本根
        # 的**触价单**检查，与回测撮合内核（backtest/_matching.py::_emit_intrabar_exit）
        # 同口径。此前只有回测消费 protective_levels，实盘/纸面只在 on_candle 内按
        # 收盘价判止损 ⇒ 同一策略回测/实盘的止损精度不一致（回测更"神"，实盘更迟钝）。
        if await self._try_protective_exit(symbol, snap, price):
            return

        # ---- 成交时点：trade_on_open=True 时，先在当前K线开盘成交上一根收盘产生的信号 ----
        # （与回测引擎口径一致：信号在第 i 根收盘产生、第 i+1 根开盘成交，杜绝前视）
        if self.trade_on_open and self._pending_signals.get(symbol) is not None:
            candles = snap.get("candles") or []
            if candles:
                open_ = float(candles[-1][1])
                high_ = float(candles[-1][2])
                low_ = float(candles[-1][3])
            else:
                open_ = high_ = low_ = 0.0
            sig, tries = self._pending_signals[symbol]
            self._pending_signals.pop(symbol, None)
            fill_ref: Optional[float] = None
            lim = getattr(sig, "limit_price", None)
            if getattr(sig, "order_type", "market") == "limit" and lim is not None:
                lp = float(lim)
                if low_ <= lp <= high_:
                    # 限价触及成交（与 backtest _limit_fill_ratio 的 OHLC 触碰逻辑同口径）
                    fill_ref = lp
                else:
                    # 未触及：挂单最多重试 3 根K线（与 backtest _LIMIT_MAX_TRIES 一致），超时取消
                    tries += 1
                    if tries < 3:
                        self._pending_signals[symbol] = (sig, tries)
                    else:
                        log.info("[engine] 限价单挂单超时取消（3根K线未触及）: %s %s", sig.side, sig.symbol)
            elif open_ > 0:
                fill_ref = open_
            if fill_ref is not None:
                await self._execute_signal(sig, fill_ref, vol_ratio)

        # ---- 当前K线收盘：生成信号 ----
        position, cash_now, pos_value, entry_price = await self._current_state(symbol, price)
        # GAP-06 多标的：用该 symbol 自己的策略实例生成信号
        # 2026-10-21（B-11）：补齐 OHLCV（见 _merge_candle_ohlc 说明）。
        # 注意 candles 只在部分分支绑定，这里取"局部变量或快照"，两条路径都覆盖且不抛。
        _local_candles = locals().get("candles")
        _snap = locals().get("snap")
        if not _local_candles and isinstance(_snap, dict):
            _local_candles = _snap.get("candles")
        indicators = _merge_candle_ohlc(indicators, _local_candles or [])
        ctx = {
            "symbol": symbol, "price": price, "position": position,
            "cash": cash_now,
            "indicators": indicators, "timeframe": self.timeframe,
        }
        # 记录本根收盘后的保护位（下一根做触价判定；异常不影响交易主链路）
        try:
            _lv = strategy.protective_levels(ctx) or None
            if _lv:
                self._prot_levels[symbol] = _lv
            else:
                self._prot_levels.pop(symbol, None)
        except Exception as e:  # noqa: BLE001
            log.debug("[engine] 读取策略保护位失败（忽略）%s: %s", symbol, e)
        signal = strategy.on_candle(ctx)
        if not signal:
            return
        if self.trade_on_open:
            # 延迟到下一根K线开盘成交（先记信号，不立即下单）
            self._pending_signals[symbol] = (signal, 0)
            return
        # 默认（向后兼容）：当前收盘即时执行
        await self._execute_signal(signal, price, vol_ratio)

    async def _paper_mark_and_funding(self, symbol: str, price: float) -> bool:
        """纸面/模拟：喂价触发强平 + 8h 资金费。返回 True = 已强平（本根不再交易）。

        与回测同口径：强平判定走 core.contract，资金费方向走 unding_payment。
        异常只记 debug —— 展示层能力不得打断真实下单链路。
        """
        pa = getattr(self, "paper_account", None)
        if not (self.paper and pa is not None):
            return False
        try:
            liq = pa.mark_price(symbol, price)
            if liq:
                self._prot_levels.pop(symbol, None)
                log.warning("[engine] %s 纸面强平：qty=%s @ %s（保证金不足）",
                            symbol, liq.get("qty"), liq.get("price"))
                mon = getattr(self, "monitor", None)
                if mon is not None:
                    try:
                        mon.alert("CRITICAL", "paper_liquidation",
                                  f"{symbol} 保证金不足被强平 @ {liq.get('price')}",
                                  key=f"liq:{symbol}")
                    except Exception:  # noqa: BLE001
                        pass
                return True
            rate = float(getattr(settings, "exchange_contract_funding_rate", 3.13e-06) or 0.0)
            if rate:
                paid = pa.settle_funding(rate, {symbol: price})
                if paid:
                    log.info("[engine] %s 纸面资金费结算：%+.6f（正=支付）", symbol, paid)
        except Exception as e:  # noqa: BLE001
            log.debug("[engine] 纸面强平/资金费接入失败（忽略）: %s", e)
        return False

    async def _try_protective_exit(self, symbol: str, snap: dict, price: float) -> bool:
        """按策略保护位做**盘中触价**判定；触发则以触价位平仓并返回 True。

        与回测同口径：多头看 low <= stop / high >= take_profit，空头镜像。
        平仓走 ypass_risk=True——最需要离场时不能被冷却/频率/亏损上限拦住。
        """
        levels = self._prot_levels.get(symbol) or {}
        if not levels:
            return False
        candles = snap.get("candles") or []
        if not candles:
            return False
        try:
            high = float(candles[-1][2])
            low = float(candles[-1][3])
        except (TypeError, ValueError, IndexError):
            return False
        if not (math.isfinite(high) and math.isfinite(low)) or high <= 0 or low <= 0:
            return False
        qty = await self._signed_position_now(symbol)
        if abs(qty) <= 1e-12:
            self._prot_levels.pop(symbol, None)
            return False
        stop = levels.get("stop")
        tp = levels.get("take_profit")
        if stop:
            hit = (low <= float(stop)) if qty > 0 else (high >= float(stop))
            if hit:
                await self._close_at_protective(symbol, qty, float(stop), "策略保护止损（盘中触价）")
                return True
        if tp:
            hit = (high >= float(tp)) if qty > 0 else (low <= float(tp))
            if hit:
                await self._close_at_protective(symbol, qty, float(tp), "策略保护止盈（盘中触价）")
                return True
        return False

    async def _signed_position_now(self, symbol: str) -> float:
        """当前带符号持仓（纸面取账户，实盘取本地账本）。"""
        if self.paper and self.paper_account:
            return float(self.paper_account.positions.get(symbol, {}).get("qty", 0.0) or 0.0)
        try:
            return float(self.order_manager._signed_position(symbol))
        except Exception:  # noqa: BLE001
            return 0.0

    async def _close_at_protective(self, symbol: str, qty: float, level: float,
                                   reason: str) -> None:
        """以保护位价格平掉当前仓位（符号决定买卖方向）。"""
        side = "sell" if qty > 0 else "buy"
        sig = Signal(symbol=symbol, side=side, size_pct=1.0, strategy="protective",
                     reason=reason, confidence=1.0)
        self._prot_levels.pop(symbol, None)
        log.info("[engine] %s %s（qty=%s @ %s）", symbol, reason, round(qty, 8), level)
        await self._execute_signal(sig, level, 1.0, bypass_risk=True)

    async def _current_state(self, symbol: str, price: float) -> tuple[float, float, float, Optional[float]]:
        """计算当前持仓/现金/持仓价值/策略入场价（成交与信号生成共用，保持同口径）。

        price: 估值参考价（成交场景传成交参考价：开盘/收盘；信号场景传收盘价）。
        """
        self.portfolio.update_prices({symbol: price})
        if self.paper and self.paper_account:
            self._paper_equity = self.paper_account.cash + self.paper_account.positions_value({symbol: price})
        position = 0.0
        cash_now = 0.0
        pos_value = 0.0
        if self.paper and self.paper_account:
            position = self.paper_account.positions.get(symbol, {}).get("qty", 0.0)
            cash_now = self.paper_account.cash
            # 2026-10-21 修（BACKLOG B-12，P1）：纸面此前传**全组合**市值，而实盘传
            # **单标的** (position*price)。多标的时风控的 closing 判定是
            # sell and pos_value>0 ⇒ 别的标的的仓位会把它点亮，把开仓单误判成平仓，
            # 于是冷却/频率/亏损上限**全部豁免**（静默失效）。统一为单标的带符号名义额。
            pos_value = float(position) * float(price)
        elif self.exchange and self.exchange.has_private:
            # 实盘：用真实余额参与风控，避免 0 余额导致仓位上限恒拦截买入
            bal = await self._live_balance_cached()
            base, quote, _settle = parse_symbol(symbol)
            bal_base_total = float(bal.get(base, {}).get("total", 0.0) or 0.0)
            # 2026-10-19（慎重包 #2）：实盘持仓事实源统一到**本地带符号账本**
            # （order_manager._live_signed，成交/回灌/重启回放共同维护）——
            # 此前用交易所 base total：做空时交易所 total=0 ⇒ 空头对风控/止损/
            # 策略完全隐身；现货里账本与交易所微差（外部交易/漏回灌）也会让
            # 卖出定量与风控判定各看一个数。
            # 账本为零时"收养"交易所余额（外部/重启中途持仓的启动口径），并留痕。
            signed = self.order_manager._signed_position(symbol)
            if abs(signed) > 1e-12:
                position = signed
                if abs(bal_base_total) > 1e-12:
                    _desync = abs(bal_base_total - signed) / max(abs(signed), 1e-12)
                    if _desync > 0.05:
                        log.debug("[engine] %s 持仓口径分歧：账本=%s 交易所=%s（%s），"
                                  "以账本为准（差异交给每日对账）",
                                  symbol, round(signed, 6), round(bal_base_total, 6),
                                  f"{_desync:.1%}")
            elif bal_base_total > 0:
                position = bal_base_total
                log.info("[engine] %s 本地账本为空但交易所持有 %s（外部/历史持仓），"
                         "按交易所余额收养为当前持仓", symbol, bal_base_total)
                # 2026-10-19 P1 修复：收养必须**写回带符号账本**——否则平掉这笔
                # 持仓后 _apply_signed 以 prev=0 记账，得到 -qty 幽灵空头（风控按
                # 空头走、回补会建出系统看不见的真实多头）。
                try:
                    self.order_manager._live_signed[symbol] = bal_base_total
                except Exception as _e:  # noqa: BLE001
                    log.warning("[engine] %s 收养写回账本失败: %s", symbol, _e)
            else:
                position = 0.0
            cash_now = float(bal.get(quote, {}).get("free", 0.0) or 0.0)
            pos_value = position * price
            # 2026-10 修复（基数）_paper_equity 此前只在 paper 分支更新，实盘恒为
            # settings.default_start_cash ⇒ AI 复盘的总收益/回撤/净利相对错误基数计算
            # （实盘配置 start_cash=5000 而默认 10000 时，收益率被系统性低估一半）。
            # 2026-10-18（自审核 L3）：权益用**报价币 total**（含挂单锁定），
            # 此前用 free 现金 + 持仓市值 ⇒ 有挂单/锁仓时低估真实权益。
            _quote_total = float(bal.get(quote, {}).get("total", 0.0) or 0.0)
            self._paper_equity = _quote_total + pos_value
        # 策略入口价属性名不统一：price_action/rl_adaptive 用 _entry，dual_ma 用 _entry_price，两者都兼容。
        # GAP-06 多标的：取该 symbol 自己的策略实例（曾取主标的的入场价，
        # 副标的风控"止损预估亏损"用错成本基）
        st = self._strategy_for(symbol)
        entry_price = getattr(st, "_entry", None)
        if entry_price is None:
            entry_price = getattr(st, "_entry_price", None)
        return position, cash_now, pos_value, entry_price

    async def _restore_live_position_state(self) -> None:
        """实盘重启：回放 Trade 重建 FIFO 成本队列并回填策略入口价。

        两者都只在内存里，重启即丢：入口价丢失后 price_action/dual_ma 的
        止损判据 `position > 0 and self._entry` 恒不成立，交易所里的真实持仓
        再无止损；FIFO 队列丢失后卖出成本走兜底、Trade.pnl 失真。

        GAP-06 多标的：逐个 symbol 回放——曾只回放/只回填主标的，副标的
        真实持仓重启后 _entry 恒为 None（止损判据失效、仓位裸奔）。
        """
        for symbol in list(self.symbols or [self.symbol]):
            await self._restore_symbol_position_state(symbol)

    async def _restore_symbol_position_state(self, symbol: str) -> None:
        """单个 symbol 的实盘重启回放（见 _restore_live_position_state）。"""
        try:
            state = await self.order_manager.restore_live_state(symbol)
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 实盘持仓状态回放失败 %s（止损/成本将走兜底）: %s", symbol, e)
            return
        qty = float(state.get("qty") or 0.0)
        entry = float(state.get("entry") or 0.0)
        if qty <= 0 or entry <= 0:
            return
        # 策略入口价属性名不统一（price_action/rl_adaptive 用 _entry，dual_ma 用 _entry_price）；
        # 取该 symbol 自己的策略实例（曾恒写主策略，副标的入场价无处落地）
        st = self._strategy_for(symbol)
        for attr in ("_entry", "_entry_price"):
            if hasattr(st, attr):
                setattr(st, attr, entry)
        log.warning("[engine] 重启回填实盘持仓: %s qty=%s entry=%s（止损/止盈恢复生效）",
                    symbol, qty, entry)
        await self.bus.publish(Event(EventType.SYSTEM, {
            "kind": "position_state_restored", "symbol": symbol, "qty": qty, "entry": entry,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, source="engine"))

    async def _alert_risk_block(self, signal, reason: str) -> None:
        """风控拦截进告警中心（仅在**未被去重**时额外推送一次通知）。

        2026-10 修复：`RISK_BLOCKED` 事件此前**全仓无订阅者**（只有 EventType 定义 +
        两处 publish + 测试），拦截原因只落日志文件 —— 界面/手机端都看不到，用户把
        "每一单都被风控拒"误判为"策略不交易/软件坏了"，一个"$1 本金 vs $10 最小下单额"
        的配置矛盾因此拖了 6 周才被发现。这里统一进 AlertMonitor（自带 5 分钟同键去重
        与 suppressed 计数），并只在首次（未去重）时推送通知，避免每根 K 线都推。
        """
        try:
            rec = self.monitor.alert(
                "WARNING", "risk_blocked",
                f"{signal.side} {signal.symbol} 被风控拦截：{reason}",
                key=f"{signal.symbol}:{signal.side}:{reason[:40]}")
        except Exception:  # noqa: BLE001  告警不得影响交易主链路
            return
        if rec is None:
            return  # 5 分钟内同键已报过（suppressed 已计数，不重复推送）
        try:
            from core.notify import notify
            await notify(self.db, "风控拦截",
                         f"{signal.symbol} {signal.side}：{reason}")
        except Exception:  # noqa: BLE001  通道未配置/网络异常均静默
            pass

    async def _execute_signal(self, signal, exec_price: float, vol_ratio: float,
                              bypass_risk: bool = False) -> None:
        """风控检查 → 发布 SIGNAL → 下单 → 记账（即时成交与延迟成交共用执行路径）。

        bypass_risk=True 用于保护性平仓：止损/断连平仓不能被冷却、频率或
        亏损上限拦住（否则最需要平仓时反而平不掉），但仍照常记账。

        调用方须在 _strategy_lock 内（_on_candle_locked 已持；延迟路径同在锁内）。
        exec_price: 市价单的成交参考价（延迟路径=当前K线开盘，即时路径=当前K线收盘），
        滑点由 order_manager 按模式叠加（纸面叠加 paper_slippage，实盘以交易所真实成交价为准）。
        """
        symbol = signal.symbol
        position, cash_now, pos_value, entry_price = await self._current_state(symbol, exec_price)
        if bypass_risk:
            allowed, reason = True, ""
        else:
            # 每日盈亏向风控现取：只有它会在日历跨日时归零。引擎旧副本
            # 全程只增不减，熔断一旦触发就要等到重启才解除
            allowed, reason = await self.risk.check(signal, exec_price, cash_now, pos_value,
                                                    await self.risk.get_daily_pnl(),
                                                    self._trade_times, entry_price,
                                                    vol_ratio=vol_ratio)
        if not allowed:
            await self.bus.publish(Event(EventType.RISK_BLOCKED, {"signal": signal.__dict__, "reason": reason}, source="risk"))
            log.warning("[risk] 拦截信号 %s: %s", signal.side, reason)
            # 可见化（2026-10）：RISK_BLOCKED 事件全仓无订阅者（只有定义+发布+测试），
            # 拦截原因此前只落日志文件 → 界面/手机端看不到，用户把"每单都被风控拒"
            # 误判成"策略不交易/软件坏了"。统一进告警中心（5 分钟同键去重 + suppressed 计数）。
            await self._alert_risk_block(signal, reason)
            return

        # AI 数学期望信号门（2026-09-22，§19 落地）：风控通过后，buy 信号若
        # 数学期望 < signal_math_ev_min 则拦截新开多（负期望抑制买入；sell/
        # 止损/减仓不拦、数据缺失放行）。异常自吞（不影响交易路径）。
        if not bypass_risk:
            try:
                from config.settings import settings as _s
                if getattr(_s, "signal_math_ev_gate", False) and getattr(signal, "side", "") == "buy":
                    from ai.math_gate import math_ev_gate_decision as _gate
                    from ai.math_gate import math_ev_cached as _ev_cache
                    from ai.math_analysis import math_analysis as _math
                    # 2026-10-19 P1 修复：按**信号标的**取快照（多标的下曾恒用主标的
                    # 快照算 EV ⇒ 副标的用错标的的数学期望拦买）
                    _snap = await self._current_snapshot(
                        symbol=getattr(signal, "symbol", None) or None)
                    # P1-①：同一根 K 线内多个 buy 信号复用一次 math_analysis（缓存）
                    _ev, _hit = (_ev_cache(_snap, _math, self._math_ev_cache)
                                 if _snap else (None, False))
                    _allow, _reason = _gate(
                        "buy", _ev, True,
                        float(getattr(_s, "signal_math_ev_min", 0.0) or 0.0))
                    if not _allow:
                        await self.bus.publish(Event(EventType.RISK_BLOCKED,
                                                     {"signal": signal.__dict__, "reason": _reason},
                                                     source="risk"))
                        log.warning("[risk] 拦截买入信号（数学期望门）: %s", _reason)
                        await self._alert_risk_block(signal, f"数学期望门：{_reason}")
                        return
            except Exception as e:  # noqa: BLE001
                log.warning("[engine] 数学期望信号门计算失败（放行）: %s", e)

        await self.bus.publish(Event(EventType.SIGNAL, signal.__dict__, source="engine"))
        # GAP-06 多标的：记账用信号自带的策略名（signal.strategy 由生成它的策略实例填写）
        strat_name = getattr(signal, "strategy", "") or self.strategy.name
        fill = await self.order_manager.place(signal, exec_price, strat_name)
        if fill:
            # 成交后处理走公共记账方法（即时路径；回灌迟到成交走 _on_order_fill）
            await self._record_fill(symbol, signal.side, fill, strat_name,
                                    entry_price, reason=signal.reason, signal_dict=signal.__dict__)

    async def _on_order_fill(self, event: Event) -> None:
        """成交回灌处理：仅处理 order_manager 对账回灌的迟到成交（late=True）。

        普通成交事件（即时路径）已由 _on_candle_locked_inner 直接记账，这里
        忽略（订阅前无人消费，等价无操作，避免重复记账）。整体持 _strategy_lock
        与即时路径互斥（on_fill 写策略状态）。
        """
        if not event.payload.get("late"):
            return
        p = event.payload
        async with self._strategy_lock:
            # 策略入口价属性名不统一（price_action/rl_adaptive 用 _entry，
            # dual_ma 用 _entry_price，两者都兼容）——与即时路径同口径；
            # GAP-06 多标的：取该 symbol 自己的策略实例（曾取主标的，回灌的
            # 副标的卖出会用主标的成本基算 PnL 并写进 Trade/每日盈亏）
            st = self._strategy_for(p.get("symbol", ""))
            entry_price = getattr(st, "_entry", None)
            if entry_price is None:
                entry_price = getattr(st, "_entry_price", None)
            await self._record_fill(
                p.get("symbol", ""), p.get("side", ""),
                {"price": p.get("price", 0.0), "qty": p.get("qty", 0.0),
                 "fee": p.get("fee", 0.0), "trade_id": p.get("trade_id"),
                 "cost_price": p.get("cost_price")},
                p.get("strategy_name", ""), entry_price=entry_price)

    async def _record_fill(self, symbol: str, side: str, fill: dict, strategy_name: str,
                           entry_price: Optional[float], reason: str = "",
                           signal_dict: Optional[dict] = None) -> None:
        """成交后处理公共记账（即时成交与对账回灌迟到成交共用一套逻辑）：
        _trade_times 记录、strategy.on_fill、卖出时 risk.record_trade（每日盈亏
        唯一来源）/update_trade_pnl 同口径更新、TRADE 事件发布。

        调用方须保证在 _strategy_lock 内（即时路径天然在锁内，回灌路径
        _on_order_fill 显式持锁）。
        """
        # P2-2：入队时剪枝——只保留最近 1 小时内的成交时间（risk.check 的频率
        # 限制只用 cutoff=now-3600 窗口过滤），防止列表无限增长、每次风控检查
        # 的 O(n) 过滤越拖越慢（append 单调递增，头部弹出即正确）
        _now = time.time()
        self._trade_times.append(_now)
        while self._trade_times and self._trade_times[0] < _now - 3600:
            self._trade_times.popleft()
        # GAP-06 多标的：成交回报必须投递到**该标的自己的策略实例**。
        # 曾恒用 self.strategy（主标的实例）：副标的成交价直接覆盖主标的
        # _entry/_entry_price → 主标的持仓的止损止盈判据 (price-_entry)/_entry
        # 用错成本基，下一根 K 线就被误判成"止盈/止损"错误清仓；
        # 同时副标的自己的 _entry 永远为 None（它的止损也就不存在）。
        self._strategy_for(symbol).on_fill(symbol, side, fill["price"])
        # 平仓腿判定（S2，2026-10 修复）：做空的**平仓腿是 buy**，只按 `side == "sell"`
        # 判断会两头出错 ——
        #   ① 开空的 sell 被当成平仓：`apply_fill` 给开空返回 cost_price=开空均价
        #      （展示元数据），于是 pnl=(price-price)*qty-fee = **-fee**，
        #      一笔开仓手续费被记成"已实现亏损"，污染每日盈亏与连亏冷却；
        #   ② 平空回补的 buy 从不记账：真实已实现盈亏（开空均价−买回价）永远不进风控
        #      ⇒ `max_daily_loss_usd` 对空头静默失效（实测漏记 205.2/210.2 ≈ 40×），
        #      盈利的空头反而被记成亏损。
        # 成交侧现在透传 `closed_qty`/`opened_qty`（"这一笔有多少是平仓"）。
        # 兼容：旧调用方/旧事件不带该键时退回原行为（sell 即平仓），既有测试与
        # 第三方发布者不受影响。
        has_split = "closed_qty" in fill or "opened_qty" in fill
        is_close = ((float(fill.get("closed_qty") or 0.0) > 1e-12) if has_split
                    else (side == "sell"))
        if is_close:
            # M1：成本基准与回测引擎对齐——FIFO 逐笔记账（_place_paper 从
            # PaperAccount 的 lots/short_lots 队列摊销，_place_live 从 _live_lots
            # 摊销，成交时已随 fill 返回 cost_price，与回测 lots.pop(0) 同款
            # 口径）；entry_price 仅作兜底（单点，会被最后一次买入价覆盖）
            qty_total = float(fill.get("qty") or 0.0)
            qty_closed = float(fill.get("closed_qty") or 0.0) if has_split else qty_total
            if qty_closed <= 0:
                qty_closed = qty_total
            fee_total = float(fill.get("fee") or 0.0)
            # 手续费按平仓量占比摊销：一单同时"平仓+开仓"时，只把属于平仓部分的手续费
            # 计入已实现盈亏（否则平仓盈亏被整单手续费放大）
            fee_part = fee_total * (qty_closed / qty_total) if qty_total > 1e-12 else fee_total
            cost_price = fill.get("cost_price")
            if not cost_price:
                # 0.0 同样兜底（队列无消费/无成本参考时 FIFO 返回 0.0 / None）
                cost_price = entry_price
            # 无入场价跟踪的策略（如 grid 不维护 _entry）无法算真实盈亏：
            # 置 0 而非记 -fee，否则每日盈亏被手续费污染、连续亏损冷却误触发
            if cost_price is None:
                pnl = 0.0
            elif side == "buy":
                # 平空回补：开空均价 − 买回价（与回测 cover 的 pnl 符号互为镜像）
                pnl = (cost_price - fill["price"]) * qty_closed - fee_part
            else:
                pnl = (fill["price"] - cost_price) * qty_closed - fee_part
            # 记录平仓盈亏给风控（连续亏损冷却判断 + 每日盈亏累计持久化）
            await self.risk.record_trade(pnl, reason)
            # 平仓盈亏回写 Trade 行：曾只累加内存/风控 KV，性能页的
            # win_rate/total_pnl/avg_win/avg_loss 与 AI 复盘按 pnl=0 聚合全部失真
            if fill.get("trade_id"):
                try:
                    await self.db.update_trade_pnl(fill["trade_id"], pnl)
                except (SQLAlchemyError, asyncio.TimeoutError) as e:  # 平仓盈亏落库：DB/超时错误属于已知异常类型
                    log.warning("[engine] 平仓盈亏落库失败: %s", e)
        if signal_dict is None:
            # 回灌路径无原始 Signal：构造最小 dict（TRADE 事件仅作展示/留痕）
            signal_dict = {"symbol": symbol, "side": side, "qty": fill.get("qty", 0.0),
                           "reason": reason, "strategy": strategy_name}
        await self.bus.publish(Event(EventType.TRADE, {"fill": fill, "signal": signal_dict}, source="engine"))

    # ---------------- 定时任务 ----------------
    async def _analysis_context(self, snap: dict) -> tuple[float, list]:
        """行情分析上下文：当前持仓数量 + 近期平仓记录（供 AI 解读联动账户状态）。"""
        symbol = snap.get("symbol", self.symbol)
        pos = 0.0
        if self.paper and self.paper_account:
            pos = self.paper_account.positions.get(symbol, {}).get("qty", 0.0)
        elif self.exchange and self.exchange.has_private:
            try:
                bal = await self._live_balance_cached()
                pos = float(bal.get(base_currency(symbol), {}).get("total", 0.0) or 0.0)
            except Exception:  # noqa: BLE001
                pass
        recent = await self._recent_trades(10)
        return float(pos), recent

    async def _portfolio_loop(self) -> None:
        while self.running:
            try:
                self._heartbeat_ts = time.time()  # 看门狗打点
                snap = await self.portfolio.snapshot()
                await self._daily_reconcile_if_due()   # T2
                await self._check_market_stale()        # T5
                # 统一告警巡检（断链/无保护持仓/风控冷却/总线降级）
                if len(self.symbols) > 1:
                    await self._check_portfolio_risk(snap)  # GAP-06 组合层风控
                await self.monitor.health_check(self)
            except Exception as e:  # noqa: BLE001
                log.warning("[portfolio] 快照失败: %s", e)
            await asyncio.sleep(15)

    # ---------------- T2 每日对账 ----------------
    async def _daily_reconcile_if_due(self) -> None:
        """每日 0 点做一次交易所全量持仓对账（仅 live 模式）。

        放宽为"0 点后 5 分钟内补跑一次"（_daily_reconciled_today 防重复），
        跨 0 点重置。此为刻意容错。
        """
        today = time.strftime("%Y-%m-%d")
        if self._last_reconcile_date != today:
            self._daily_reconciled_today = False
            self._last_reconcile_date = today
        if self._daily_reconciled_today:
            return
        trading_mode = getattr(self, "trading_mode", "paper")
        if trading_mode != "live":
            return  # 纸面/模拟无真实余额可比
        from datetime import datetime
        now = datetime.now()
        if not (now.hour == 0 and 0 <= now.minute < 5):
            return
        self._daily_reconciled_today = True  # 标记已处理（今天不再重跑）
        await self._reconcile_positions()

    async def _local_positions_from_trades(self) -> dict[str, float]:
        """从本地 Trade 账本回放各标的带符号持仓（**与交易所无关**的"本地侧"真源）。

        2026-10-19（慎重包 #4 修复）：每日对账此前"本地侧"用的是
        `_live_balance_cached()`——它读的也是交易所余额 ⇒ 对账两边**同源**，
        恒等成立、永远发现不了真实差异（纯形式对账）。
        现在本地侧 = Trade 表回放（与重启回放同一套 `replay_live_ledger`：FIFO +
        带符号持仓）：应用侧记账与交易所钱包两侧各自独立，差异才有检测意义。
        返回 {基础币: 带符号数量}（空仓/无成交返回空 dict）。
        """
        from sqlalchemy import select
        from core.database import Trade
        try:
            async with self.db.session() as s:
                rows = (await s.execute(
                    select(Trade).where(Trade.exchange == "live")
                    .order_by(Trade.ts.asc(), Trade.id.asc()))).scalars().all()
        except Exception as e:  # noqa: BLE001
            log.warning("[reconcile] 本地 Trade 账本读取失败，按空持仓对账: %s", e)
            return {}
        if not rows:
            return {}
        by_sym: dict[str, list] = {}
        for r in rows:
            try:
                by_sym.setdefault(r.symbol, []).append(
                    {"side": r.side, "qty": float(r.qty), "price": float(r.price)})
            except (TypeError, ValueError, AttributeError):
                continue
        pos: dict[str, float] = {}
        for sym, rs in by_sym.items():
            _lots, signed, _last = replay_live_ledger(rs)
            base = base_currency(sym)
            if base and abs(float(signed)) > 1e-12:
                pos[base] = pos.get(base, 0.0) + float(signed)
        return pos

    async def _reconcile_positions(self) -> None:
        """全量对比本地持仓与交易所钱包，发布 SYSTEM 事件。"""
        try:
            api_key = await self.db.kv_get_secret(f"exchange_{self.exchange_id}_api_key") or ""
            secret = await self.db.kv_get_secret(f"exchange_{self.exchange_id}_secret") or ""
            password = await self.db.kv_get_secret(f"exchange_{self.exchange_id}_password") or ""
            if not api_key or not secret:
                log.warning("[reconcile] 未配置交易所密钥，跳过每日对账")
                return
            bal = await self.portfolio.fetch_live_balance(api_key, secret, password)
            # 交易所钱包持仓（asset -> qty）
            exchange_pos: dict[str, float] = {}
            # 2026-10-21 修（BACKLOG B-07）：**永续持仓不在钱包余额里**。
            # 此前无论什么模式都读 bal["total"]（现货钱包）⇒ 合约模式下多空两侧
            # 都看不见，对账恒等、永远发现不了真实差异（空头尤其为负，被 q > 0 直接丢弃）。
            from core.contract import resolve_spec as _resolve_spec
            _spec = _resolve_spec(settings)
            if _spec.is_contract and getattr(self.exchange, "has_private", False):
                try:
                    from exchange.manager import from_swap_symbol as _from_swap
                except Exception:  # noqa: BLE001
                    _from_swap = None
                try:
                    poss = await self.exchange.fetch_positions() or []
                    for pos in poss:
                        try:
                            contracts = float(pos.get("contracts") or 0.0)
                            if abs(contracts) <= 0:
                                continue
                            side = str(pos.get("side") or "").lower()
                            q = -abs(contracts) if side in ("short", "sell") else abs(contracts)
                            psym = str(pos.get("symbol") or "")
                            spot_sym = _from_swap(psym) if _from_swap else psym
                            cs = float(await self.exchange.contract_size(psym) or 1.0)
                            base = base_currency(spot_sym)
                            exchange_pos[base] = exchange_pos.get(base, 0.0) + q * cs
                        except (TypeError, ValueError, AttributeError):
                            continue
                except Exception as e:  # noqa: BLE001
                    log.warning("[reconcile] 合约持仓读取失败（本轮仅比对钱包余额）: %s", e)
                    for asset, qty in (bal.get("total") or {}).items():
                        try:
                            q = float(qty or 0.0)
                            if abs(q) > 0:
                                exchange_pos[asset] = q
                        except (TypeError, ValueError):
                            pass
            else:
                for asset, qty in bal.get("total", {}).items():
                    try:
                        q = float(qty or 0.0)
                        if abs(q) > 0:      # 带符号保留（现货不会出现负数，但不再无谓丢弃）
                            exchange_pos[asset] = q
                    except (TypeError, ValueError):
                        pass
        except Exception as e:  # noqa: BLE001
            log.warning("[reconcile] 每日对账失败（交易所不可达，改日重试）: %s", e)
            self._daily_reconciled_today = False  # 失败改日重试
            return

        # ---- 本地持仓快照（应用侧记账，与交易所余额相互独立） ----
        local_pos: dict[str, float] = {}
        if self.exchange and self.exchange.has_private:
            # 2026-10-19 修复（慎重包 #4）：此前用 `_live_balance_cached()`（读的也是
            # 交易所余额）当"本地侧" ⇒ 两侧同源、对账恒等，永远发现不了真实差异。
            # 改为 Trade 账本回放（应用侧记账），与交易所钱包各自独立才有对账意义。
            local_pos = await self._local_positions_from_trades()
        elif self.paper and self.paper_account:
            for sym, p in self.paper_account.positions.items():
                local_pos[base_currency(sym)] = p["qty"]
        else:
            log.warning("[reconcile] 本地持仓来源不可用，跳过")
            return

        # ---- 排除计价币（USDT 等 quote 币不视为持仓） ----
        quote = quote_currency(self.symbol) or "USDT"
        local_pos.pop(quote, None)
        exchange_pos.pop(quote, None)

        # ---- 差异判定与告警 + SYSTEM 事件 ----
        syms = set(local_pos) | set(exchange_pos)
        for asset in syms:
            lq, eq = local_pos.get(asset, 0.0), exchange_pos.get(asset, 0.0)
            if lq > 0 and eq <= 0:
                await self._emit_reconcile("MISSING_POSITION", f"{asset}/{quote}", lq, eq)
            elif eq > 0 and lq <= 0:
                await self._emit_reconcile("UNKNOWN_POSITION", f"{asset}/{quote}", lq, eq)
            elif lq > 0 and eq > 0:
                diff = abs(eq - lq) / max(lq, 1e-12)
                if diff > 0.05:
                    await self._emit_reconcile("QTY_MISMATCH", f"{asset}/{quote}", lq, eq, round(diff, 4))

    async def _emit_reconcile(self, rtype: str, symbol: str, lq: float, eq: float, diff: float = 0.0) -> None:
        """发布对账差异 SYSTEM 事件（架构 §2.2 契约）。"""
        log.warning("[reconcile] %s %s: local=%s exchange=%s diff_pct=%s",
                    rtype, symbol, lq, eq, diff)
        from datetime import datetime, timezone
        await self.bus.publish(Event(EventType.SYSTEM, {
            "kind": "reconcile", "type": rtype, "symbol": symbol,
            "local_qty": round(lq, 8), "exchange_qty": round(eq, 8),
            "diff_pct": diff, "ts": datetime.now(timezone.utc).isoformat(),
        }, source="engine"))

    # ---------------- T5 断链检测 ----------------
    def _stale_threshold(self) -> int:
        """断流阈值秒数：未配置时按当前周期取 2 根 K 线；<=0 表示显式关闭。"""
        cfg = settings.max_stale_seconds
        if cfg is None:
            from backtest.data_loader import timeframe_seconds
            return timeframe_seconds(self.timeframe) * 2
        return int(cfg)

    def _market_stale_map(self, threshold: int) -> dict[str, float]:
        """逐标的断流判定：{symbol: age_sec}（全标的，不只主标的）。

        2026-10-19（慎重包 #8）：断链检测此前只查 `self.symbol`——
        多标的模式下副标的行情断流（WS 只喂主标的/单标的订阅断开）完全无感，
        直到风控/对账才暴露。遍历 `self.symbols`（兜底 [self.symbol]），
        无数据返回 inf（与 hub.last_kline_age 语义一致）。
        """
        if self.hub is None:
            return {}
        syms = list(getattr(self, "symbols", None) or [self.symbol])
        return {s: float(self.hub.last_kline_age(s, self.timeframe)) for s in syms}

    def _ensure_snapshot_fresh(self, symbol: str, timeframe: str, snap: dict) -> None:
        """设计/分析前的行情**新鲜度闸门**（与交易侧共用同一份事实源）。

        R3 修复：设计通道在"同品种/周期"时直接用 hub 的缓存缓冲，
        **从不校验新鲜度** —— 行情断流（WS 断、REST 回退也没刷）时会把
        **几天前的K线**当成"当前行情"喂给 AI，于是设计出与当下市场无关的策略，
        而用户以为它基于最新行情（实测：5 天前的K线直接进 AI、刷新次数 0；
        `/analyze` 则有 1 次刷新）。

        事实源与交易侧 `_check_market_stale` 完全一致：
        `hub.last_kline_age()` + `_stale_threshold()`（`settings.max_stale_seconds`
        为 None 时按当前周期取 2 根，0 表示显式关闭 —— 关闭时这里同样不拦截）。
        hub 没记录时（例如指定了别的品种、或刚注入历史快照）用**快照最后一根K线的
        开盘时间**兜底：它会随快照一起前进，能识别"缓冲停更"。
        超阈值抛 RuntimeError（调用方映射为 400），而不是拿旧数据继续设计。
        """
        thr = self._stale_threshold()
        if thr <= 0:
            return                      # 显式关闭断流判定：与交易侧语义一致
        age: Optional[float] = None
        if self.hub is not None:
            try:
                age = float(self.hub.last_kline_age(symbol, timeframe))
            except Exception:  # noqa: BLE001
                age = None
        if age is None or age == float("inf"):
            candles = (snap or {}).get("candles") or []
            if candles:
                try:
                    age = max(0.0, time.time() - int(candles[-1][0]) / 1000.0)
                except (TypeError, ValueError, IndexError):
                    age = None
        if age is None or age == float("inf"):
            log.warning("[engine] 无法判定 %s %s 的行情新鲜度，放行本次设计（请留意行情源）",
                        symbol, timeframe)
            return
        if age > thr:
            log.warning("[engine] 行情不新鲜（%s %s 已 %.0f 秒无新K线 > 阈值 %d 秒），拒绝设计",
                        symbol, timeframe, age, thr)
            raise RuntimeError(
                f"行情已 {int(age)} 秒没有新K线（阈值 {thr} 秒）：为避免用陈旧行情设计出与"
                f"当下市场无关的策略，已取消本次设计；请先恢复行情（检查行情源/网络/引擎状态）"
                f"后重试")

    async def _check_portfolio_risk(self, snap: Optional[dict] = None) -> None:
        """GAP-06 组合层风控：总仓位/单标的占比/总权益独立于单标的 RiskManager。

        仅多标的模式启用（单标的由 risk.check 已覆盖）。用 monitor 告警播报，
        不做强制平仓（组合风控以"人看得见"为前提，强制动作留给单标的风控）。
        """
        try:
            equity = float((snap or {}).get("equity") or 0.0)
            if equity <= 0:
                return
            positions = (snap or {}).get("positions") or []
            # 只统计我们订阅的 symbols（交易所账户里可能有其它币种）
            sym_set = set(self.symbols)
            per_sym: dict[str, float] = {}
            pos_value = 0.0
            for p in positions:
                sym = p.get("symbol") or ""
                if sym not in sym_set:
                    continue
                v = float(p.get("value") or 0.0)
                per_sym[sym] = per_sym.get(sym, 0.0) + v
                pos_value += v
            total_ratio = pos_value / equity
            worst = max(per_sym.items(), key=lambda kv: kv[1]) if per_sym else ("", 0.0)
            worst_ratio = worst[1] / equity if equity > 0 else 0.0
            # 阈值：可调（默认总仓位 95%、单标的 60%，仅播报不阻断）
            if total_ratio > 0.95:
                self.monitor.alert("CRITICAL", "portfolio_exposure",
                                   f"组合总仓位 {total_ratio:.0%} 超限（>95%）",
                                   key="portfolio", total_ratio=round(total_ratio, 3))
            if worst_ratio > 0.60:
                self.monitor.alert("WARNING", "portfolio_concentration",
                                   f"单标的 {worst[0]} 仓位 {worst_ratio:.0%} 超限（>60%）",
                                   key=worst[0], ratio=round(worst_ratio, 3))
        except Exception as e:  # noqa: BLE001
            log.debug("[engine] 组合风控检查异常: %s", e)

    async def _check_market_stale(self) -> None:
        """断链检测：K 线超过阈值未更新 → live 平仓 / 其他告警。

        恢复后发布 recovered 事件，且不自动重新开仓（需人工）。
        """
        threshold = self._stale_threshold()
        if not self.hub or threshold <= 0:
            return
        # 2026-10-19（慎重包 #8）：逐标的判定（此前只看主标的 → 副标的断流无感）
        stale_map = self._market_stale_map(threshold)
        stale_syms = [s for s, a in stale_map.items()
                      if a == float("inf") or a > threshold]
        stale = bool(stale_syms)
        # 代表值：断流时取最差 age（inf → -1），正常时取全标的里最差者
        pool = [stale_map[s] for s in stale_syms] if stale else list(stale_map.values())
        worst = max(pool, key=lambda a: (a == float("inf"), a)) if pool else 0.0
        age_repr = -1 if worst == float("inf") else int(worst)
        _syms_txt = "、".join(stale_syms) if stale_syms else self.symbol
        live = getattr(self, "trading_mode", "paper") == "live"
        if stale and not self._stale_alerted:
            self._stale_alerted = True
            await self.bus.publish(Event(EventType.SYSTEM, {
                "kind": "market_stale", "symbol": self.symbol,
                "stale_symbols": stale_syms,
                "timeframe": self.timeframe,
                "stale_sec": age_repr,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, source="engine"))
            log.warning("[ws] 行情断流 %s：%ss 未更新（阈值 %ss）%s",
                        _syms_txt, age_repr, threshold,
                        "（live 模式：触发自动平仓）" if live else "（非 live：仅告警）")
            closed_qty, close_err = (0.0, "")
            if live:
                closed_qty, close_err = await self._force_close_stale_position()
                if close_err:
                    # run25 R1：平仓失败——标记待重试，断链期间每轮循环重试
                    # （曾一次性尝试，失败后仓位裸奔直到行情恢复）
                    self._stale_close_pending = True
                else:
                    self._stale_close_pending = False
            try:
                from core.notify import notify
                if closed_qty > 0:
                    tail = f"，已市价平仓 {closed_qty}"
                elif live:
                    tail = f"，自动平仓失败（持仓裸奔）：{close_err}" if close_err else "，无持仓可平"
                else:
                    tail = ""
                await notify(self.db, "行情断流告警",
                             f"{_syms_txt} {self.timeframe} K线已 {age_repr}s 未更新"
                             f"（阈值 {threshold}s）" + tail)
            except Exception:  # noqa: BLE001
                pass
        elif stale and self._stale_alerted and self._stale_close_pending:
            # run25 R1：断链期间平仓失败重试（不重复告警；无持仓/成功后 pending 清空）
            closed_qty, close_err = await self._force_close_stale_position()
            if not close_err:
                self._stale_close_pending = False
                if closed_qty > 0:
                    log.warning("[ws] 断链平仓重试成功：已市价平仓 %s", closed_qty)
                    try:
                        from core.notify import notify
                        # run40 E1：独立标题——L771 首次告警同标题会被 60s 防抖误伤，
                        # 重试通常在断链初期快速成功（落在首次告警防抖窗内），
                        # 曾致平仓成功确认被吞、用户收不到"已平仓"
                        await notify(self.db, "行情断链：平仓重试成功",
                                     f"{self.symbol} {self.timeframe} 自动平仓重试成功：已平仓 {closed_qty}")
                    except Exception:  # noqa: BLE001
                        pass
            else:
                log.warning("[ws] 断链平仓重试仍失败: %s（下次循环再试）", close_err)
        elif not stale and self._stale_alerted:
            self._stale_alerted = False
            self._stale_close_pending = False
            await self.bus.publish(Event(EventType.SYSTEM, {
                "kind": "market_recovered", "symbol": self.symbol,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, source="engine"))
            log.info("[ws] 行情恢复（后续开仓需人工确认）")
            try:
                from core.notify import notify
                await notify(self.db, "行情恢复", f"{self.symbol} 行情已恢复，后续开仓需人工确认")
            except Exception:  # noqa: BLE001
                pass

    async def _force_close_stale_position(self) -> tuple[float, str]:
        """断连保护性平仓：真下市价单，遍历全部标的，返回 (平仓量, 错误详情)。

        曾只 publish EventType.SIGNAL —— 全仓库无 SIGNAL 订阅者，实际不会下单，
        而告警文案已写"已触发自动平仓"，用户据此以为裸仓已受保护。

        2026-10 修复（S5）：与 `close_all_positions` 同因 —— 只处理 `self.symbol`，
        且把负仓位（空头）当"无持仓"直接返回 `(0.0, "")`：**空 err 被调用方视为成功**，
        于是 `_stale_close_pending` 不置位、永不重试、不告警，而副标的敞口与空头
        在断链期间完全无人处置。改为遍历全部标的，并把任一标的的失败放进 err。
        """
        closed_total = 0.0
        errors: list[str] = []
        for sym in self._close_targets():
            try:
                if abs(self._current_position_qty(sym)) < 1e-12:
                    continue
            except Exception as e:  # noqa: BLE001
                errors.append(f"{sym}: 读取持仓失败 {e}")
                continue
            closed, err = await self._close_position_of(sym, "交易所断连自动平仓",
                                                        kind="stale_close",
                                                        require_price=False)
            if err:
                errors.append(err)
            else:
                closed_total += closed
        return closed_total, "；".join(errors)

    def _close_targets(self) -> list[str]:
        """紧急离场要覆盖的标的集合：self.symbols ∪ self.symbol（去重、保序）。

        调用方可能只改了 `self.symbol` 而没同步 `self.symbols`（测试与部分运行路径如此），
        取并集才不会漏平。
        """
        out: list[str] = []
        for s in [*(self.symbols or []), self.symbol]:
            if s and s not in out:
                out.append(s)
        return out

    async def _close_position_of(self, sym: str, reason: str,
                                 kind: str = "manual_close_all",
                                 require_price: bool = True) -> tuple[float, str]:
        """平掉**单个标的**的全部持仓（多头卖出 / 空头买回），返回 (平掉数量, 错误)。

        2026-10 修复（S5）：此前两条紧急离场路径都硬编码 `self.symbol`、且以
        `position <= 0` 当"无持仓"判据 —— 多标的（GAP-06）与做空（2026-10）之后都没跟着改：
          * {BTC: 0.1, ETH: 2.0} 只平 BTC，却返回 ok=True/"已发送市价平仓"（≈6000 USDT 的
            ETH 仍裸奔）；
          * 空头 -0.1 被判"无持仓"，直接 ok=True。
        现在按 `abs(position)` 判有无仓位、按符号决定方向（pos<0 → buy 回补），
        并如实返回复核结果（粉尘仓没平掉 → 非空错误）。
        """
        pos = self._current_position_qty(sym)
        if abs(pos) < 1e-12:
            return 0.0, ""
        price = float((self.hub.last_price(sym) if self.hub else None) or 0.0)
        if require_price and price <= 0:
            # 仅"人工一键清仓"要求有效最新价（它本就有这条既有验收：无价则取消，
            # 让用户先确认行情而不是盲平）。**断链平仓不设此闸**——那条路径的历史语义
            # 与契约就是"无论如何把单发出去"（tests/test_stale_market.py 明确断言
            # 订单必须到达 order_manager），紧急离场时"没有参考价"恰恰是最需要平仓的场景。
            return 0.0, f"{sym}: 无有效最新价，已取消平仓"
        side = "sell" if pos > 0 else "buy"      # 空头：买回补（不再被当成"无持仓"）
        try:
            strat_name = self._strategy_for(sym).name
        except Exception:  # noqa: BLE001  取策略名失败不该阻断平仓
            strat_name = self.strategy.name
        signal = Signal(sym, side, qty=abs(pos), order_type="market",
                        reason=reason, strategy=strat_name)
        try:
            async with self._strategy_lock:
                await self._execute_signal(signal, price, 1.0, bypass_risk=True)
        except Exception as e:  # noqa: BLE001
            log.exception("[engine] 平仓失败 %s: %s", sym, e)
            await self.bus.publish(Event(EventType.SYSTEM, {
                "kind": f"{kind}_failed", "symbol": sym,
                "qty": pos, "detail": str(e),
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, source="engine"))
            return 0.0, f"{sym}: {e}"
        # 复核：市价单可能被跳过（粉尘仓低于交易所最小下单量 → _fit_live_qty 返回 0）。
        # 实盘证据（OKX 2026-09-18）：只买入最小额时手续费吃掉 base，持仓低于 min_amount
        # 后平仓被拒 51020；此处必须如实告知"没平掉"，绝不能报 ok=True 让用户以为已离场。
        remaining = pos
        try:
            if self.exchange and self.exchange.has_private:
                if getattr(self.exchange, "is_local_matching", False):
                    self._live_balance = await self._live_balance_cached()
                else:
                    self._live_balance = await self.exchange.fetch_balance()
                    self._live_balance_ts = time.time()
            remaining = self._current_position_qty(sym)
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 平仓后复核余额失败（按已发送处理）%s: %s", sym, e)
        if abs(remaining) >= abs(pos) * 0.999:
            detail = (f"{sym} 持仓未减少（{remaining}）：可能低于交易所最小下单量"
                      f"（粉尘仓）或被拒单，请人工处理")
            await self.bus.publish(Event(EventType.SYSTEM, {
                "kind": f"{kind}_not_filled", "symbol": sym,
                "qty": pos, "remaining": remaining, "detail": detail,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, source="engine"))
            return 0.0, detail
        await self.bus.publish(Event(EventType.SYSTEM, {
            "kind": kind, "symbol": sym, "qty": pos,
            "reason": reason, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, source="engine"))
        return max(abs(pos) - abs(remaining), 0.0), ""

    async def close_all_positions(self, reason: str = "manual_close_all") -> dict:
        """人工一键清仓（GAP-05）：**遍历全部持仓标的**按当前持仓数量市价平掉。

        - 绕过风控的新开仓限制（closing 语义与断链平仓一致），但照常记账；
        - paper/simulated/live 三种模式统一走 _execute_signal；
        - 停引擎≠清仓：本接口必须在引擎运行时调用；
        - 任一标的没平掉 → `ok=False` + 明细（GAP-05 追加项："绝不报 ok=True 让用户
          误以为已离场"）。
        """
        if not self.running:
            return {"ok": False, "closed_qty": 0.0, "detail": "引擎未运行"}
        if self.exchange and self.exchange.has_private:
            try:
                if getattr(self.exchange, "is_local_matching", False):
                    # simulated 本地撮合：跳过 30s 缓存，取实时余额并回写属性
                    # （_live_balance_cached 直接返回新余额但不更新 self._live_balance）
                    self._live_balance = await self._live_balance_cached()
                else:
                    # live：手动操作前强制刷新交易所余额，避免按 30s 旧缓存平仓
                    self._live_balance = await self.exchange.fetch_balance()
                    self._live_balance_ts = time.time()
            except Exception as e:  # noqa: BLE001
                log.warning("[engine] 清仓前刷新余额失败（按缓存/本地持仓继续）: %s", e)
        closed_total = 0.0
        failures: list[str] = []
        per_symbol: list[dict] = []
        for sym in self._close_targets():
            try:
                before = self._current_position_qty(sym)
            except Exception as e:  # noqa: BLE001
                failures.append(f"{sym}: 读取持仓失败 {e}")
                continue
            if abs(before) < 1e-12:
                continue
            closed, err = await self._close_position_of(sym, reason)
            per_symbol.append({"symbol": sym, "qty": abs(before),
                               "closed": round(closed, 12), "error": err})
            if err:
                failures.append(err)
            else:
                closed_total += closed
        if failures:
            return {"ok": False, "closed_qty": round(closed_total, 12),
                    "detail": "；".join(failures), "symbols": per_symbol}
        if not per_symbol:
            return {"ok": True, "closed_qty": 0.0, "detail": "无持仓", "symbols": []}
        return {"ok": True, "closed_qty": round(closed_total, 12),
                "detail": "已发送市价平仓", "symbols": per_symbol}

    def _current_position_qty(self, symbol: str = "") -> float:
        """返回当前持仓数量（供断链平仓/组合风控/无保护持仓告警使用）。

        GAP-06：多标的时按 symbol 取（缺省 = 主标的，向后兼容）。
        2026-10-19 P1 修复：与 `_current_state` 统一事实源——优先本地带符号账本
        （做空时交易所 base total=0，此前空头被当成"无持仓"，断链强平/清仓/
        无保护告警全部跳过）。账本为空时才回退交易所余额。
        """
        symbol = symbol or self.symbol
        if self.paper and self.paper_account:
            return self.paper_account.positions.get(symbol, {}).get("qty", 0.0)
        if self.exchange and self.exchange.has_private:
            signed = self.order_manager._signed_position(symbol)
            if abs(signed) > 1e-12:
                return float(signed)
            bal = self._live_balance if hasattr(self, "_live_balance") else {}
            base = base_currency(symbol)
            return float(bal.get(base, {}).get("total", 0.0)) if bal else 0.0
        return 0.0

    async def _ai_scheduler(self) -> None:
        """AI 定时任务：市场解读 / 全自动优化(价格行为) / 复盘。

        市场解读由自动分析开关控制（ai_auto_analysis_enabled，可在 Web 界面切换）。
        循环体整体 try/except：任一非 AI 异常（DB locked、类型错误等）不得杀死任务。
        """
        while self.running:
            try:
                now = time.time()
                snap = await self._current_snapshot()
                if snap:
                    # 自动行情解读：受开关控制
                    auto_on = (await self.db.kv_get("ai_auto_analysis_enabled", "1")) != "0"
                    if auto_on and now - self._last_analysis >= settings.ai_market_analysis_interval:
                        # 2026-10：自动分析也带**大一级周期关键位**（与手动 /ai/analyze
                        # 同口径；ai.market_sr 内部有 TTL 缓存，定时轮询不重复发网络）。
                        # 失败静默降级：大周期是增强，绝不能拖死自动解读。
                        try:
                            from ai.market_sr import attach_htf_sr
                            await attach_htf_sr(self, snap, timeout=15.0)
                        except Exception as _e:  # noqa: BLE001
                            log.debug("[engine] 自动分析大周期关键位附加失败（忽略）: %s", _e)
                        # 注入真实持仓（曾恒传 0/空，提示词持仓死数据）
                        pos, _recent = await self._analysis_context(snap)
                        # safe_analyze 签名 (snap, position)——recent_trades 仅 analyze
                        # 支持、safe_analyze 不转发，曾传 recent_trades=… 必抛 TypeError，
                        # 自动分析每次触发即失败被循环体吞掉（"看似运行实则已死"）
                        await self.analyst.safe_analyze(snap, position=pos)
                        # run37 E1：置位从调用前移到调用成功后——外层异常（_analysis_context/
                        # DB locked 等）被循环体吞掉时不置位，下轮 30s 重试而非静默跳过
                        # 一整周期（600s/86400s/604800s）；AI 错误已由 safe_analyze 内部
                        # 吞掉返回 None，置位语义与旧版一致（配置缺失等间隔再试）
                        self._last_analysis = now
                    if now - self._last_optimize >= settings.ai_optimize_interval:
                        perf = await self._recent_performance()
                        # 锁内仅快照策略名与参数（短持锁；AI 网络调用最坏数分钟，
                        # 不得阻塞 K 线处理——_on_candle_locked 需要同一把锁）
                        async with self._strategy_lock:
                            target = self.strategy
                            name, params_before = target.name, dict(target.params)
                        # 锁外执行 AI 网络调用（apply=False：内部不写策略参数）
                        result = await self.optimizer.optimize_price_action(
                            target, perf, snap, "价格行为与关键位", apply=False)
                        if result and result.get("params"):
                            # AI 参数热更新验证门：先回测 + 过拟合校验，通过才应用。
                            # 否则 AI 纯凭一张快照改实盘参数，无样本外验证（曾直接 apply）。
                            if settings.ai_optimize_validate:
                                ok, vinfo = await self._validate_param_update(
                                    name, result["params"], params_before)
                                if ok:
                                    # 锁内应用（短持锁；按 name 重新获取，容忍锁外策略被切换）
                                    await self.apply_strategy_params(name, result["params"])
                                log.info("[ai] 参数优化验证 %s: %s",
                                         "通过并应用" if ok else "未通过，保留当前参数",
                                         vinfo.get("reason", ""))
                            else:
                                await self.apply_strategy_params(name, result["params"])
                        # run37 E1：成功返回后置位（含 optimize_price_action 内部已吞的
                        # AI 错误返回 None）；仅外层异常路径不置位 → 下轮 30s 重试
                        self._last_optimize = now
                    if now - self._last_review >= settings.ai_review_interval:
                        trades = await self._recent_trades(limit=100)
                        if trades:
                            # 用真实交易累计构建权益曲线（曾传假曲线 [x]*2，
                            # 导致 total_return/sharpe/max_drawdown 恒 0，复盘数据失真）
                            # P2-11：_recent_trades 按 ts 倒序查询，必须先反转再累计，
                            # 否则曲线按时间倒序构造，total_return/sharpe/回撤全部失真
                            equity = [self._paper_equity]
                            for t in reversed(trades):
                                equity.append(equity[-1] + (t.get("pnl") or 0.0))
                            summary = compute_metrics(equity, trades, self.timeframe, self._paper_equity)
                            # validator 反谄媚校验依赖 total_pnl（compute_metrics 无此键，补上）
                            summary["total_pnl"] = round(float(summary.get("final_equity", 0.0)) - self._paper_equity, 4)
                            await self.reviewer.review(trades, summary)
                        # run37 E1：成功返回后置位；外层异常不置位 → 下轮 30s 重试
                        self._last_review = now
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                log.exception("[ai_scheduler] AI 定时任务异常，30s 后继续: %s", e)
            await asyncio.sleep(30)

    # ---------------- AI 策略工坊 ----------------
    async def _current_snapshot(self, symbol: Optional[str] = None,
                                timeframe: Optional[str] = None) -> Optional[dict]:
        """取当前行情快照（含 S/R 与价格行为）。

        数据源优先级：
        1. WebSocket hub 快照（引擎运行时）
        2. Binance 官方 .vision 数据域（国内可直连，无需代理）
        3. ccxt REST（带代理）

        2026-10-19（P1 修复）：symbol/timeframe 可选 —— 多标的模式下
        `_math_ev_gate` 等按信号标的取快照，此前恒取主标的快照（副标的用错 EV）。
        """
        sym = symbol or self.symbol
        tf = timeframe or self.timeframe
        if self.hub:
            snap = self.hub.snapshot(sym, tf)
            if snap:
                return snap
        # 优先用国内可直连的 Binance .vision 数据域（已验证无需代理）
        ohlcv = await self._fetch_vision_ohlcv(limit=150, symbol=sym, timeframe=tf)
        if ohlcv is None:
            # 兜底：ccxt REST（自动走本地代理）
            try:
                from exchange.manager import ExchangeManager
                mgr = ExchangeManager(self.exchange_id)
                await mgr.start()
                try:
                    ohlcv = await mgr.fetch_ohlcv(sym, tf, limit=120)
                finally:
                    await mgr.close()
            except Exception as e:
                log.warning("[engine] ccxt 快照兜底失败: %s", e)
                return None
        if not ohlcv:
            return None
        from indicators.technical import compute_latest
        ohlcv = [list(c) for c in ohlcv]
        ind = compute_latest(ohlcv)
        return {"symbol": sym, "timeframe": tf, "candles": ohlcv,
                "closes": [c[4] for c in ohlcv], "indicators": ind}

    async def _fetch_vision_ohlcv(self, limit: int = 150, symbol: Optional[str] = None,
                                  timeframe: Optional[str] = None) -> Optional[list]:
        """从 Binance 官方 .vision 数据域拉取K线（国内可直连，无需代理）。

        symbol/timeframe 可选：默认用引擎当前配置；传参时用指定品种/周期。
        """
        import httpx
        sym = (symbol or self.symbol).replace("/", "").upper()
        tf = timeframe or self.timeframe
        url = "https://data-api.binance.vision/api/v3/klines"
        params = {"symbol": sym, "interval": tf, "limit": limit}
        try:
            # .vision 大陆可直连：不挂代理（本地代理故障时不被拖死）
            async with httpx.AsyncClient(timeout=10) as client:
                r = await client.get(url, params=params)
                r.raise_for_status()
                rows = r.json()
                out = [[int(c[0]), float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])] for c in rows]
                log.info("[engine] 从 .vision 拉取 %s %s 共 %d 根K线", sym, tf, len(out))
                return out
        except Exception as e:
            log.warning("[engine] .vision 拉取失败: %s", e)
            return None

    # 注册前守卫（信号密度门 + 过拟合前推）所需的历史K线根数。
    # 密度门只看最近 1000 根，但过拟合 CSCV/PBO 分折要更多样本才不至于"无法判定"。
    GUARD_CANDLES = 3000

    async def _fetch_history_ohlcv(self, target: int, symbol: Optional[str] = None,
                                   timeframe: Optional[str] = None) -> list:
        """取最近 target 根真实K线：本地库优先，缺口分页回填。

        不能直接把 _fetch_vision_ohlcv 的 limit 调到 3000：/api/v3/klines 单次上限
        1000 根，更大的 limit 会被静默截断 —— 守卫因此长期"数据不足→无法判定→等于放行"。
        """
        from backtest import kline_store
        sym = symbol or self.symbol
        tf = timeframe or self.timeframe
        rows = await asyncio.to_thread(kline_store.load_rows, "binance", sym, tf)
        if len(rows) < target:
            fetched = await self._fetch_klines_pages(target, sym, tf)
            if fetched:
                await asyncio.to_thread(kline_store.save_rows, "binance", sym, tf, fetched)
                rows = await asyncio.to_thread(kline_store.load_rows, "binance", sym, tf)
        if len(rows) < target:
            log.warning("[engine] %s %s 历史K线仅 %d 根（需 %d 根），守卫按可得数据判定",
                        sym, tf, len(rows), target)
        return [list(r) for r in rows[-target:]]

    async def _fetch_klines_pages(self, target: int, sym: str, tf: str) -> list:
        """REST 向历史回退分页（endTime 逐步前移），每页 ≤1000 根。"""
        import time as _time
        import httpx
        url = "https://data-api.binance.vision/api/v3/klines"
        api_sym = sym.replace("/", "").upper()
        out: list = []
        end = int(_time.time() * 1000)
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                for _ in range((target + 999) // 1000):
                    r = await client.get(url, params={"symbol": api_sym, "interval": tf,
                                                      "limit": 1000, "endTime": end})
                    r.raise_for_status()
                    page = [[int(c[0]), float(c[1]), float(c[2]), float(c[3]),
                             float(c[4]), float(c[5])] for c in r.json()]
                    if not page or page[0][0] >= end:  # 无数据 / 无进展 → 停，防死循环
                        break
                    out = page + out
                    end = page[0][0] - 1
                    if len(page) < 1000:
                        break  # 已触到该品种历史起点
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 分页拉取K线失败: %s", e)
            return []
        log.info("[engine] 分页拉取 %s %s 共 %d 根K线", sym, tf, len(out))
        return out

    async def _recent_backtests(self, limit: int = 3) -> list[dict]:
        """读取最近的回测结果摘要，供 AI 策略设计/优化/迭代参考。"""
        try:
            from core.database import BacktestResult
            from sqlalchemy import select
            async with self.db.session() as s:
                rows = (await s.execute(
                    select(BacktestResult).order_by(BacktestResult.id.desc()).limit(limit)
                )).scalars().all()
                out = []
                for r in rows:
                    try:
                        m = json.loads(r.metrics_json or "{}")
                        cfg = json.loads(r.config_json or "{}")
                        if m.get("status") == "running" or m.get("error"):
                            continue
                        out.append({
                            "id": r.id,
                            "strategy": cfg.get("strategy_name", ""),
                            "symbol": cfg.get("symbol", ""),
                            "timeframe": cfg.get("timeframe", ""),
                            "total_return": m.get("total_return"),
                            "annual_return": m.get("annual_return"),
                            "max_drawdown": m.get("max_drawdown"),
                            "sharpe": m.get("sharpe"),
                            "win_rate": m.get("win_rate"),
                            "profit_factor": m.get("profit_factor"),
                            "total_trades": m.get("total_trades"),
                            "elapsed_sec": m.get("elapsed_sec"),
                        })
                    except Exception:  # noqa: BLE001
                        continue
                return out
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 读取历史回测失败: %s", e)
            return []

    async def _previous_iterations(self, based_on: str, limit: int = 3) -> list[dict]:
        """读取基于同一基础策略的历史 AI 迭代记录（critique/改进点/版本）。

        用于迭代正循环：AI 迭代时能看到上一代说了什么、改了什么、效果如何，
        从而避免重复同样错误、真正做到"每一代正向提升"。

        除已注册的成功迭代外，还会把同一基础策略最近被验证门拒绝的记录
        （iteration_blocked）一并喂给 AI——被拒迭代不落 ai_strategies 表，
        此前下一轮 AI 完全看不到失败原因，只能盲目重试（如 grid 网格间距
        超出验证窗口波动导致 0 成交、四指标全 0，被误报"绩效下降"后
        死循环 v11→v17）。把"上一轮为何被拒"明确反馈回去，AI 才能收敛参数。
        """
        try:
            from core.database import AiStrategy, OptimizationLog
            from sqlalchemy import select
            async with self.db.session() as s:
                rows = (await s.execute(
                    select(AiStrategy).order_by(AiStrategy.id.desc()).limit(200)
                )).scalars().all()
                blocked = (await s.execute(
                    select(OptimizationLog)
                    .where(OptimizationLog.kind == "iteration_blocked")
                    .order_by(OptimizationLog.id.desc()).limit(20)
                )).scalars().all()
            out = []
            # 基础名归一化：对 dual_ma_v2 再迭代时 based_on 是 "dual_ma_v2"，
            # 但存储的记录 based_on="dual_ma"——曾精确匹配拉不到任何前代历史
            base = re.sub(r"_v\d+$", "", based_on)
            for r in rows:
                try:
                    spec = json.loads(r.spec_json or "{}")
                    if spec.get("created_by") != "ai_iteration":
                        continue
                    if spec.get("based_on") not in (based_on, base):
                        continue
                    if spec.get("name") == based_on:
                        # R3-19 修复：**排除"当前正在被迭代的这份策略自己"**。
                        # 它自己的 based_on 也是基础名，因此会被当成"前代记录"喂回 AI ——
                        # AI 看到的是"自己"，既挤掉了真正的历史代次，也会被误导成
                        # "上一代就是这么做的"（实测：迭代 dual_ma_v2 时 v2 自身出现在
                        # 前代列表里，且 `_previous_iterations` 的结果直接进提示词）。
                        continue
                    out.append({
                        "name": spec.get("name", ""),
                        "version": spec.get("version", ""),
                        "critique": spec.get("critique", ""),
                        "improvements": spec.get("improvements", []),
                        "summary": spec.get("summary", ""),
                        "params": spec.get("params", {}),
                        # 注册时的回测验证指标（迭代验证门持久化，AI 可见"上一代真实表现"）
                        "backtest": spec.get("backtest"),
                    })
                    if len(out) >= limit:
                        break
                except Exception:  # noqa: BLE001
                    continue
            # 被拒记录追加在尾部（_previous_block 的 recent 取最后 3 条，被拒原因
            # 因此优先进入"最近一代完整记录"）；summary 形如
            # "策略[grid_dense_5m_v10] 迭代 [grid_dense_5m_v11] 验证窗口无成交（0/0 笔）被拒绝"
            for lg in blocked:
                try:
                    text = lg.summary or ""
                    if f"[{base}" not in text and f"[{based_on}" not in text:
                        continue
                    m = re.search(r"迭代\s*\[([^\]]+)\]", text)
                    rej_name = m.group(1) if m else ""
                    suggestion = json.loads(lg.suggestion or "{}")
                    comp = suggestion.get("comparison") if isinstance(suggestion, dict) else None
                    if not comp:
                        comp = None
                    out.append({
                        "name": rej_name,
                        "version": "",
                        "critique": f"上一版被拒：{text}",
                        "improvements": [],
                        "summary": text,
                        "params": json.loads(lg.params_json or "{}"),
                        "backtest": comp,
                        "rejected": True,
                    })
                    if len(out) >= limit + 2:
                        break
                except Exception:  # noqa: BLE001
                    continue
            return out
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 读取历史迭代失败: %s", e)
            return []

    async def design_strategy(self, symbol: str = "", timeframe: str = "",
                              strategy_type: str = "", custom_requirement: str = "") -> dict:
        """AI 设计策略：可指定品种/周期/策略类型/自定义要求。

        symbol/timeframe 传参时按指定品种拉取行情快照（否则用引擎当前配置）。
        strategy_type: trend/breakout/mean_reversion/grid/custom
        custom_requirement: 用户自由打字的设计要求
        """
        use_symbol = symbol or self.symbol
        use_tf = timeframe or self.timeframe
        snap = await self._current_snapshot()
        if not snap:
            raise RuntimeError("无法获取行情快照，请先启动引擎或稍后重试")
        # 指定了品种或周期时，拉取对应品种/周期的K线构造快照
        if (symbol or timeframe) and (symbol != self.symbol or timeframe != self.timeframe):
            ohlcv = await self._fetch_vision_ohlcv(limit=150, symbol=use_symbol, timeframe=use_tf)
            if ohlcv:
                from indicators.technical import compute_latest
                ohlcv = [list(c) for c in ohlcv]
                snap = {"symbol": use_symbol, "timeframe": use_tf, "candles": ohlcv,
                        "closes": [c[4] for c in ohlcv], "indicators": compute_latest(ohlcv)}
            else:
                # R3 修复（F3）：**不再静默回退引擎主标的**。此前拉取失败就继续用引擎
                # 当前快照（例如 BTC/USDT 1h），而 guard_candles 仍按 use_symbol 拉，
                # 于是"标签=主标的、数据=用户指定品种"，密度门照标签报告、策略照样注册
                # ——用户以为在设计 ETH/USDT 5m，拿到的却是 BTC/USDT 1h 的结论。
                # 宁可明确失败（调用方映射为 400），也不要给出标的不符的设计。
                raise RuntimeError(
                    f"无法获取 {use_symbol} {use_tf} 的历史K线，已取消本次设计"
                    "（不会退回当前引擎品种：那会设计出与你所选品种无关的策略）")
        trades = await self._recent_trades(50)
        backtests = await self._recent_backtests(3)
        # R3：设计前先过行情新鲜度闸门（见 _ensure_snapshot_fresh）——陈旧行情不得进 AI
        self._ensure_snapshot_fresh(use_symbol, use_tf, snap)
        guard_candles = await self._fetch_history_ohlcv(self.GUARD_CANDLES, symbol=use_symbol,
                                                        timeframe=use_tf) \
            or snap.get("candles", [])
        return await self.designer.design(snap, trades, backtests, guard_candles=guard_candles,
                                          strategy_type=strategy_type,
                                          custom_requirement=custom_requirement,
                                          baseline_strategy=self.strategy.name if self.strategy else None,
                                          baseline_params=dict(self.strategy.params or {}) if self.strategy else None)

    async def _recent_trades(self, limit: int = 100) -> list[dict]:
        from core.database import Trade
        async with self.db.session() as s:
            rows = (await s.execute(select(Trade).order_by(Trade.ts.desc()).limit(limit))).scalars().all()
            return [{"ts": t.ts.isoformat(), "symbol": t.symbol, "side": t.side, "price": t.price,
                     "qty": t.qty, "fee": t.fee, "pnl": t.pnl, "strategy": t.strategy, "reason": t.reason} for t in rows]

    async def _recent_performance(self, trades_limit: int = 200) -> dict:
        """取近期交易绩效（胜率/盈亏 + 按日盈亏序列）。

        daily_pnl：按交易日聚合已实现盈亏（最多 30 天），供 AI 深度反思迭代观察
        "策略是否正在退化"（近期 vs 早期对比），而不只是一堆聚合数字。
        """
        trades = await self._recent_trades(trades_limit)
        pnls = [t["pnl"] for t in trades if t["side"] == "sell" and t["pnl"]]
        wins = [p for p in pnls if p > 0]
        daily: dict[str, float] = {}
        for t in trades:
            if t["side"] == "sell" and t.get("pnl") is not None:
                day = str(t.get("ts") or "")[:10]
                if day:
                    daily[day] = round(daily.get(day, 0.0) + float(t["pnl"]), 4)
        days = sorted(daily)
        return {"total_trades": len(pnls), "win_rate": round(len(wins) / len(pnls), 4) if pnls else 0,
                "total_pnl": round(sum(pnls), 4), "recent_pnl": round(sum(pnls[-10:]), 4),
                "daily_pnl": [{"date": d, "pnl": daily[d]} for d in days[-30:]],
                "sample_days": len(days)}

    # ---------------- AI 参数热更新验证门 ----------------
    async def _validation_df(self, bars: int):
        """取用于验证的历史K线 DataFrame（优先 .vision 数据域；失败回退 hub 内存缓存）。

        bars 保持在 1000 以内：本路径是单次 REST 拉取，更大的 limit 会被静默截断。
        """
        from backtest.data_loader import _to_df
        ohlcv = await self._fetch_vision_ohlcv(limit=bars)
        if (not ohlcv or len(ohlcv) < 200) and self.hub:
            snap = self.hub.snapshot(self.symbol, self.timeframe)
            ohlcv = (snap or {}).get("candles") or ohlcv
        if not ohlcv or len(ohlcv) < 200:
            return None
        return _to_df([list(c) for c in ohlcv])

    async def _validate_param_update(self, name: str, proposed: dict, current: dict) -> tuple[bool, dict]:
        """AI 参数热更新验证门：在最近窗口上跑当前/建议参数的回测 + 过拟合检测，
        通过才允许应用（否则保留当前参数，保守优先）。

        返回 (ok, info)。数据不足或无法验证时一律不应用（ok=False）。
        回测/过拟合为 CPU 密集，放 asyncio.to_thread 避免阻塞事件循环。
        """
        # L2：草稿（未证明）策略不接受 AI 参数热更新。人工手动启用草稿是人的决定，
        # 但 AI 不该在"证据不足 / 过拟合未过"的策略上无人值守地继续调参并接管实盘
        # ——那等于让系统的自动化把一个没通过验证的策略推上线。
        from strategies import is_draft
        if is_draft(name):
            return False, {"reason": f"策略 {name} 是草稿（未证明：过拟合未过或样本外证据不足），"
                                    "AI 不接管其参数更新；如需使用请人工确认后手动应用",
                           "applied": False, "draft": True}
        df = await self._validation_df(settings.ai_optimize_validation_bars)
        if df is None or len(df) < 200:
            return False, {"reason": "验证数据不足（<200 根），跳过应用", "applied": False}

        def _compute() -> tuple[bool, dict]:
            from backtest.engine import BacktestConfig
            from backtest.fast_engine import run_backtest_fast

            def _run(params: dict, data=None) -> dict | None:
                # 2026-10-20 互联修复（审计 B#24）：参数验证回测必须与**实盘同一合约口径**。
                # 此前固定现货（leverage=1/contract_short=False），等于"用现货多头验证
                # 10x 双向实盘"——保证金/强平/资金费全没参与评估。
                from core.contract import resolve_spec
                _spec = getattr(self, "contract_spec", None) or resolve_spec(settings)
                cfg = BacktestConfig(symbol=self.symbol, timeframe=self.timeframe,
                                     strategy_name=name, strategy_params=dict(params),
                                     start_cash=self.start_cash, fee_rate=self.paper_fee_rate,
                                     slippage=self.paper_slippage,
                                     leverage=_spec.leverage,
                                     margin_mode=_spec.margin_mode,
                                     maint_margin_rate=_spec.maint_margin_rate,
                                     contract_short=bool(getattr(settings, "contract_short", False)),
                                     funding_rate=float(getattr(
                                         settings, "exchange_contract_funding_rate", 3.13e-06) or 0.0))
                try:
                    return run_backtest_fast(data if data is not None else df, cfg,
                                             bootstrap=False)["metrics"]  # P2-13 验证门只需基础指标
                except Exception as e:  # noqa: BLE001
                    log.warning("[ai] 参数验证回测失败（%s）: %s", name, e)
                    return None

            # P1-8 纯 OOS 预留：整段末尾 ~10% 作为从不参与拟合/过拟合检测的
            # 纯样本外段，建议参数必须在纯 OOS 上也不劣于当前参数才应用。
            # OOS 段过短（<60 根）时降级为普通回测对比，不硬性拦截。
            oos_len = max(0, len(df) // 10)
            oos_df = df.iloc[-oos_len:] if oos_len >= 60 else None
            fit_df = df.iloc[:-oos_len] if oos_len >= 60 else df

            cur_m = _run(current)
            prop_m = _run(proposed)
            if not cur_m or not prop_m:
                return False, {"reason": "回测失败，跳过应用", "current": cur_m, "proposed": prop_m}
            # 建议参数至少要有真实交易，否则应用后策略停摆
            if int(prop_m.get("total_trades", 0)) < 1:
                return False, {"reason": f"建议参数回测无交易（{prop_m.get('total_trades', 0)} 笔），跳过应用",
                               "current": cur_m, "proposed": prop_m}

            overfit, _reject = _overfit_gate(fit_df, name, proposed, cur_m, prop_m)
            if _reject:
                return False, _reject

            prop_ret = float(prop_m.get("total_return", -1.0) or -1.0)
            cur_ret = float(cur_m.get("total_return", -1.0) or -1.0)
            prop_dd = float(prop_m.get("max_drawdown", 1.0) or 1.0)
            cur_dd = float(cur_m.get("max_drawdown", 0.0) or 0.0)
            # 门槛：收益不比当前差太多（容忍 0.5%），且回撤不明显恶化
            not_worse = prop_ret >= cur_ret - 0.005
            dd_ok = prop_dd <= max(0.5, cur_dd + 0.05)
            if not (not_worse and dd_ok):
                return False, {"reason": f"建议参数未通过收益/回撤门槛（ret {cur_ret:.4f}→{prop_ret:.4f}，dd {cur_dd:.4f}→{prop_dd:.4f}）",
                               "overfit": overfit, "current": cur_m, "proposed": prop_m}

            oos_info, _reject = _oos_gate(oos_df, _run, oos_len, overfit, cur_m, prop_m,
                                                current, proposed)
            if _reject:
                return False, _reject

            return True, {"reason": f"回测通过（ret {cur_ret:.4f}→{prop_ret:.4f}，dd {cur_dd:.4f}→{prop_dd:.4f}）",
                          "overfit": overfit, "oos": oos_info,
                          "current": cur_m, "proposed": prop_m}

        return await asyncio.to_thread(_compute)




    async def validate_and_apply_ai_params(self, name: str, proposed: dict,
                                           current: Optional[dict] = None) -> tuple[bool, dict]:
        """验证 AI 候选参数，且仅在验证通过后执行一次热更新。"""
        if not isinstance(proposed, dict) or not proposed:
            return False, {"reason": "AI 未返回可应用的参数", "applied": False}
        async with self._strategy_lock:
            if self.strategy.name != name:
                return False, {"reason": f"策略已切换为 {self.strategy.name}，跳过应用",
                                "applied": False}
            snapshot = dict(current if current is not None else self.strategy.params)
        if not bool(getattr(settings, "ai_optimize_validate", True)):
            applied = await self.apply_strategy_params(name, proposed)
            return True, {"reason": "已关闭 AI 参数性能验证门", "applied": True,
                          "validation_bypassed": True, "applied_params": applied}
        ok, info = await self._validate_param_update(name, proposed, snapshot)
        info = dict(info or {})
        if not ok:
            info["applied"] = False
            return False, info
        async with self._strategy_lock:
            if self.strategy.name != name or dict(self.strategy.params) != snapshot:
                return False, {**info, "reason": "验证期间策略参数已变化，跳过应用",
                                "applied": False}
        applied = await self.apply_strategy_params(name, proposed)
        info["applied"] = True
        info["applied_params"] = applied
        return True, info

    # ---------------- 策略管理 ----------------
    def _strategy_ma_periods(self) -> tuple[int, int]:
        """当前策略的 MA 快/慢线周期（与回测引擎同源 strategies.base.strategy_ma_periods）。"""
        from strategies.base import strategy_ma_periods
        return strategy_ma_periods(self.strategy)

    def _sync_hub_ma_periods(self) -> None:
        """策略切换/参数热更新后，把新 MA 周期同步到行情中枢（实时指标跟随策略参数）。"""
        if self.hub is None:
            return
        fast_p, slow_p = self._strategy_ma_periods()
        try:
            self.hub.set_ma_periods(fast_p, slow_p)
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 同步行情中枢 MA 周期失败（继续使用旧周期）: %s", e)

    def _position_snapshot(self, symbol: str) -> tuple[float, float]:
        """某标的的 (带符号持仓, 均价)。纸面读 PaperAccount，实盘读 FIFO 账本。"""
        pa = getattr(self, "paper_account", None)
        if self.paper and pa is not None:
            return float(pa.position_qty(symbol)), float(pa.avg_entry(symbol) or 0.0)
        om = getattr(self, "order_manager", None)
        if om is None:
            return 0.0, 0.0
        qty, entry = om._position_book(symbol)      # 空头为负、空头均价由空头队列给出
        return float(qty), float(entry or 0.0)

    async def _restore_strategy_position_context(self, why: str = "") -> int:
        """把**已存在的持仓**回灌给策略实例（BACKLOG C-01，P0）。

        现象：select_strategy 用全新克隆，策略内部 _entry/_side/_last_px 全空，
        而引擎仍持着仓 ⇒ 新策略当自己空仓：既不为既有仓位止损/止盈，还可能再开一笔。
        做法：只调**接口方法 on_fill**（Strategies 的公开钩子），不碰任何私有字段，
        因此对所有策略（含第三方/自定义）都成立。
        返回成功回灌的标的数。
        """
        restored = 0
        for sym in list(getattr(self, "symbols", []) or []):
            st = (getattr(self, "strategies", None) or {}).get(sym)
            if st is None:
                continue
            try:
                qty, entry = self._position_snapshot(sym)
            except Exception as e:  # noqa: BLE001
                log.warning("[engine] 读取 %s 持仓快照失败，跳过上下文回灌: %s", sym, e)
                continue
            if abs(qty) <= 1e-12 or entry <= 0:
                continue
            side = "buy" if qty > 0 else "sell"
            try:
                st.on_fill(sym, side, entry)
                restored += 1
                log.info("[engine] %s 持仓上下文已回灌给 %s：%s qty=%s entry=%s%s",
                         sym, getattr(st, "name", "?"), side, round(qty, 8),
                         round(entry, 6), f"（{why}）" if why else "")
            except Exception as e:  # noqa: BLE001
                log.warning("[engine] %s 持仓上下文回灌失败（策略 %s）: %s",
                            sym, getattr(st, "name", "?"), e)
        return restored

    async def select_strategy(self, name: str) -> dict:
        async with self._strategy_lock:
            new_strat = get_strategy(name)
            # GAP-06 多标的：同一策略名应用到所有 symbol 的独立实例
            #（每实例独立 reset/_entry 状态，K线按 symbol 分发到各自实例）
            if hasattr(new_strat, "clone"):
                clones = {s: new_strat.clone() for s in self.symbols}
            else:
                clones = {s: get_strategy(name) for s in self.symbols}
            self.strategies = clones
            self.strategy = clones[self.symbol]
            # 清空待成交信号：旧策略的信号不得在新策略下成交（否则 on_fill 污染新策略状态）
            self._pending_signals.clear()
            self._ma_fast_period, self._ma_slow_period = self._strategy_ma_periods()
            # 做空许可统一：order_manager 持有**新**策略实例（allow_short 读它的
            # use_short/short_enabled），纸面账户 short_enabled 同步重算——
            # 否则切换策略后"单策略关闭做空"不生效（仍沿用旧策略的许可）
            self._apply_contract_spec()
            log.info("切换策略: %s（symbols=%s）", name, self.symbols)
            # 锁内同步（hub.set_ma_periods 非 async，无提交点）
            self._sync_hub_ma_periods()
            # 2026-10-21（BACKLOG C-01，P0）：把已有持仓回灌给新策略，
            # 否则新策略当自己空仓——既不为既有仓位止损，还可能再开一笔。
            restored = await self._restore_strategy_position_context(why=f"切换策略→{name}")
            return {"name": name, "params": self.strategy.params, "symbols": self.symbols,
                    "position_context_restored": restored}

    async def update_strategy_params(self, params: dict) -> dict:
        async with self._strategy_lock:
            # GAP-06 多标的：参数应用到所有 symbol 的策略实例（主标的返回实际生效值）
            last = {"params": self.strategy.update_params(params)}
            for sym in self.symbols:
                if sym != self.symbol:
                    self.strategies[sym].update_params(params)
            # 2026-10-20 互联修复（审计 A#4）：热更新后同步 MA 周期到行情中枢——
            # 否则改 dual_ma 的 fast/slow 后信号不变，界面却提示"已热更"。
            self._ma_fast_period, self._ma_slow_period = self._strategy_ma_periods()
            self._sync_hub_ma_periods()
            return last

    async def _persist_applied_params(self, name: str, applied: dict) -> None:
        """把热更新的参数写回该策略的 spec（**内存注册表 + DB 行**），使其重启后仍生效。

        R3-13：此前热更新只改内存 —— 重启时 `restore_from_db` 按 `spec_json` 重建策略，
        参数静默回退到设计值（实测 `breakout_pct 0.0055 → 0.003`），
        用户/AI 刚验证并应用的改动"看着生效、重启即丢"，而界面上仍显示新值。

        只对**动态策略**（AI 设计/迭代/Pine 导入产物）落库：内置策略在策略库里没有 spec 行，
        其参数属代码默认值，改动本就不该被持久化成"策略库里的另一份事实"。
        锁外调用（DB IO 不得阻塞 K 线主循环）；失败只告警——内存已生效，如实说明重启会回退。
        """
        if not applied:
            return
        from strategies import _DYNAMIC
        spec = _DYNAMIC.get(name)
        if spec is None:
            return
        spec["params"] = dict(applied)
        try:
            from core.database import AiStrategy
            from sqlalchemy import select
            async with self.db.session() as s:
                row = (await s.execute(
                    select(AiStrategy).where(AiStrategy.name == name))).scalar_one_or_none()
                if row is None:
                    log.warning("[engine] 动态策略 %s 无 DB 行，参数仅内存生效（重启会回退）", name)
                    return
                data = json.loads(row.spec_json or "{}")
                if not isinstance(data, dict):
                    data = {}
                data["params"] = dict(applied)
                row.spec_json = json.dumps(data, ensure_ascii=False)
                await s.commit()
            log.info("[engine] 参数已随策略落库（重启后保持）: %s %s", name, applied)
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 参数落库失败（本次仅内存生效，重启会回退）: %s", e)

    async def apply_strategy_params(self, name: str, params: dict) -> dict:
        """带策略锁应用参数——后台 AI worker 线程经 run_coroutine_threadsafe 调回主循环。

        曾 worker 直接 strategy.update_params 绕过锁，与 _on_candle_locked 持锁期间
        并发写 params（多键非原子），信号读到混合参数。
        曾 get_strategy(name) 每次返回新实例，参数更新在无人引用的实例上——
        "热更新"从不生效；改为 name 与当前策略一致时直接作用于 self.strategy
        （容忍锁外策略被切换：不一致时仅记录，参数不生效但错误可见）。
        R3-13：应用成功后**落库**（见 _persist_applied_params），否则重启即回退。
        """
        async with self._strategy_lock:
            if self.strategy.name == name:
                applied = self.strategy.update_params(params)
                # 2026-10-20 互联修复（审计 C#B1/B2）：多标的下**必须同步所有克隆实例**。
                # 此前只改主标的 ⇒ AI 优化/验证门/策略仓库/AI 接管四条入口在副标的上
                # "看着生效、实际还是旧参数"。
                for _sym, _st in (getattr(self, "strategies", None) or {}).items():
                    if _sym == self.symbol or getattr(_st, "name", "") != name:
                        continue
                    try:
                        _st.update_params(params)
                    except Exception as e:  # noqa: BLE001
                        log.warning("[engine] 副标的 %s 参数热更新失败（主标的已生效）: %s", _sym, e)
                # 参数热更新后同步 MA 周期到行情中枢（dual_ma 周期实际生效）
                self._ma_fast_period, self._ma_slow_period = self._strategy_ma_periods()
                self._sync_hub_ma_periods()
                log.info("[engine] 参数热更新（主循环持锁）: %s", applied)
                switched = False
            else:
                st = get_strategy(name)
                applied = st.update_params(params)
                log.warning("[engine] 参数热更新跳过（策略已切换为 %s，目标 %s）: %s",
                            self.strategy.name, name, applied)
                switched = True
        # 锁外落库：一致时把它写回该策略自己的 spec；已切换时不动目标策略的库
        # （参数没作用到正在跑的策略上，写库会制造"库里改了、实际没跑"的假象）
        if not switched:
            await self._persist_applied_params(name, applied)
        return applied

    def list_strategies(self) -> list[dict]:
        return list_strategies()

    async def reload_active_strategy_model(self, model_name: str, version: int,
                                           meta: dict) -> dict:
        """持续进化部署后的运行时热加载：让当前策略实例使用刚回退/接受的模型。

        只在当前策略确实运行目标模型族时才重载（strategy_drl/rl_evolve/DRL_ 谱系
        → RL 策略，meta_controller → 元控制器）；用户当前用的是其他策略时返回
        skipped，绝不替换用户选中的策略。持 _strategy_lock，与 K 线处理互斥。
        2026-10 谱系隔离：部署入口现以**谱系名**（DRL_<品种>_<周期>_<指纹>）调用
        本回调——DRL_ 前缀一律视为 RL 策略族。
        """
        from strategies.rl_adaptive import RLAdaptiveStrategy
        from strategies.meta import MetaController
        async with self._strategy_lock:
            st = self.strategy
            if model_name == "meta_controller" and isinstance(st, MetaController):
                self._pending_signal = None
                if st.reload_model():
                    log.info("[engine] 元控制器模型已热加载 (v%d)", version)
                    return {"status": "reloaded", "model": model_name, "version": version}
                return {"status": "failed", "model": model_name, "version": version,
                        "error": "元控制器模型重载失败"}
            if ((model_name in ("strategy_drl", "rl_evolve")
                 or str(model_name or "").startswith("DRL_"))
                and isinstance(st, RLAdaptiveStrategy)):
                self._pending_signal = None
                if st.reload_model():
                    log.info("[engine] RL 策略模型已热加载 (v%d)", version)
                    return {"status": "reloaded", "model": model_name, "version": version}
                return {"status": "failed", "model": model_name, "version": version,
                        "error": "RL 策略模型重载失败（状态维度/因子元数据不匹配？）"}
            log.info("[engine] 当前策略 %s 与部署目标 %s 无关，跳过运行时热加载",
                     getattr(st, "name", "?") if st else "无", model_name)
            return {"status": "skipped", "model": model_name, "version": version,
                    "reason": f"当前策略 {getattr(st, 'name', '?') if st else '无'} 非部署目标"}


    async def _load_exchange_secrets(self) -> tuple:
        """读取交易所密钥（解密失败降级为空串，避免密钥损坏导致引擎无法启动）。"""
        # 读取交易所密钥（解密失败降级为空串，避免纸面/模拟模式因密钥损坏无法启动）
        try:
            api_key = await self.db.kv_get_secret(f"exchange_{self.exchange_id}_api_key") or ""
            secret = await self.db.kv_get_secret(f"exchange_{self.exchange_id}_secret") or ""
            password = await self.db.kv_get_secret(f"exchange_{self.exchange_id}_password") or ""
        except Exception as e:  # noqa: BLE001
            log.warning("[engine] 读取交易所密钥失败（降级为空）: %s", e)
            api_key = secret = password = ""
        return api_key, secret, password


    async def _bootstrap_mode(self, mode: str) -> None:
        """按运行模式装配账户/订单/组合管理器（paper 模拟撮合；simulated 本地撮合实盘状态机）。"""
        # 纸面：用模拟账户撮合（不下真实单）
        if mode == "paper":
            self.paper_account = PaperAccount(start_cash=self.start_cash, fee_rate=self.paper_fee_rate,
                                              slippage=self.paper_slippage,
                                              # 2026-10 全局做空+杠杆（settings 开关；默认关=现货语义）
                                              leverage=settings.contract_leverage,
                                              short_enabled=settings.strategy_short_enabled,
                                              # 合约口径（core/contract.py 单一真源）：
                                              # 保证金模式/维持保证金率决定强平价与保证金占用
                                              margin_mode=self.contract_spec.margin_mode,
                                              maint_margin_rate=self.contract_spec.maint_margin_rate)
            self.order_manager = OrderManager(self.db, self.bus, True, self.paper_account,
                                              leverage=self.contract_spec.leverage)
            self.portfolio = PortfolioManager(self.db, self.bus, True, self.paper_account, None)
        # 模拟实盘：真实走 _place_live 订单状态机（本地撮合交易所）——
        # 曾与 paper 同路径（paper=True→_place_paper），实盘状态机从未被模拟演练
        elif mode == "simulated":
            from exchange.simulated import SimulatedExchange
            # 重启复用既有模拟交易所实例：其现金/持仓/成交历史是账户真相
            # （等价实盘重启后交易所侧持仓仍在）。曾每次新建实例 → 重启即丢
            # 现金重置/持仓清零/历史清空，策略误判持续开仓（exp17 修复）。
            if not isinstance(self.exchange, SimulatedExchange):
                self.exchange = SimulatedExchange(start_cash=self.start_cash,
                                                  fee_rate=self.paper_fee_rate,
                                                  slippage=self.paper_slippage)
            self.paper = False
            self.paper_account = None
            self.order_manager = OrderManager(self.db, self.bus, False, None,
                                              leverage=self.contract_spec.leverage)
            self.order_manager.attach_exchange(self.exchange)
            self.order_manager.set_stop_pct_source(
                lambda: getattr(self.strategy, "params", {}).get("stop_loss_pct"))
            self.order_manager.set_monitor(self.monitor)
            self.portfolio = PortfolioManager(self.db, self.bus, False, None, self.exchange)
            log.info("[engine] 模拟实盘：本地撮合，订单走 _place_live 全状态机")


    async def _rollback_start(self, saved, tasks_created) -> None:
        """启动失败路径：清理新建资源 + 恢复快照 + 取消已建任务（P1-5，失败后引擎状态干净可重试）。"""
        # P1-5 失败路径：清理新建资源 + 恢复快照 + running=False + 取消已建任务，
        # 然后 re-raise——main.py lifespan 降级逻辑与 /api/trading/start 的 500 行为保持不变
        log.exception("[engine] 引擎启动失败，复位状态")
        if self.exchange is not None:
            try:
                await self.exchange.close()
            except Exception:  # noqa: BLE001
                pass
        (self.paper, self.paper_account, self.order_manager,
         self.portfolio, self.exchange, self.hub) = saved
        self.running = False
        self._tasks = []
        for t in tasks_created:
            t.cancel()
        if tasks_created:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks_created, return_exceptions=True), timeout=5.0)
            except asyncio.TimeoutError:
                pass


def _overfit_gate(fit_df, name: str, proposed: dict, cur_m, prop_m) -> tuple:
    """过拟合检测（数据够长才做；失败不阻断，仅降级为回测对比）。只在 fit 段上做。

    返回 (overfit, reject)：reject 为 info 时调用方 return False, reject（拆分自 _compute）。
    """
    # 过拟合检测（数据够长才做；失败不阻断，仅降级为回测对比）。
    # 只在 fit 段上做：walk-forward 末折 OOS 与纯 OOS 段重叠时，
    # 建议参数会"提前见过"尾部行情，纯 OOS 校验就失去意义。
    overfit = None
    if len(fit_df) >= 400:
        try:
            from backtest.overfit import OverfitConfig, detect_overfit
            rep = detect_overfit(fit_df, name, proposed, OverfitConfig())
            overfit = {"verdict": rep.verdict, "score": rep.score,
                       "oos_ret": rep.oos_ret, "pbo": rep.pbo,
                       "decay": rep.decay, "n_folds": rep.n_folds}
            if rep.verdict in ("严重过拟合", "无法判定", "疑似过拟合"):
                # 无法判定＝证据不足（样本外交易太少）：可以留在策略库里人工用，
                # 但不允许 AI 无人值守地接管实盘。
                # "疑似过拟合" 同样拦截（2026-09-12）：verdict=通过 现在要求
                # 统计显著（DSR≥0.95 或 bootstrap 夏普 CI 下界>0），达不到的会被
                # 降级为"疑似过拟合"——若这里放行，降级就形同虚设。
                # 实测 BTC/USDT 1h 近 3000 根上内置执行器默认参数的 DSR 全在
                # 0.0002~0.13，即"检测不出技术优势"，本就不该无人值守接管实盘。
                return overfit, {"reason": f"过拟合检测未通过（{rep.verdict}，score={rep.score}）",
                               "overfit": overfit, "current": cur_m, "proposed": prop_m}
        except Exception as e:  # noqa: BLE001
            log.warning("[ai] 参数验证过拟合检测失败（降级为回测对比）: %s", e)
    return overfit, None


def _oos_gate(oos_df, _run, oos_len: int, overfit, cur_m, prop_m,
              current, proposed) -> tuple:
    """P1-8 纯 OOS 硬校验：建议参数在预留尾部 OOS 上不得劣于当前（OOS 过短降级普通对比）。

    返回 (oos_info, reject)：reject 为 info 时调用方 return False, reject（拆分自 _compute）。
    """
    # ---- P1-8 纯 OOS 硬校验：建议参数在预留尾部 OOS 上不得劣于当前 ----
    oos_info: dict = {"enabled": False, "reason": "OOS 段过短，降级为普通对比"}
    if oos_df is not None:
        cur_oos = _run(current, oos_df)
        prop_oos = _run(proposed, oos_df)
        if not cur_oos or not prop_oos:
            oos_info = {"enabled": True,
                        "reason": "纯 OOS 回测失败，跳过（保守）"}
        elif int(prop_oos.get("total_trades", 0)) < 1 or int(cur_oos.get("total_trades", 0)) < 1:
            # OOS 段交易过少 → 收益噪音大，不硬拦但如实标注
            oos_info = {"enabled": True,
                        "reason": f"纯 OOS 交易过少（cur {cur_oos.get('total_trades', 0)} / prop {prop_oos.get('total_trades', 0)}），不构成可靠证据",
                        "oos_bars": oos_len,
                        "cur_oos_ret": cur_oos.get("total_return", 0.0),
                        "prop_oos_ret": prop_oos.get("total_return", 0.0)}
        else:
            cur_oos_ret = float(cur_oos.get("total_return", -1.0) or -1.0)
            prop_oos_ret = float(prop_oos.get("total_return", -1.0) or -1.0)
            oos_info = {"enabled": True, "oos_bars": oos_len,
                        "cur_oos_ret": cur_oos_ret, "prop_oos_ret": prop_oos_ret}
            # 纯 OOS 门槛（容忍 0.5%）
            if prop_oos_ret < cur_oos_ret - 0.005:
                return oos_info, {"reason": f"建议参数在纯 OOS 段劣于当前（ret {cur_oos_ret:.4f}→{prop_oos_ret:.4f}），跳过应用",
                               "overfit": overfit, "oos": oos_info,
                               "current": cur_m, "proposed": prop_m}
    return oos_info, None
