"""风险管理：单笔最大亏损、每日最大亏损、频率限制、最小订单金额、连续亏损冷却等。

借鉴成熟量化项目（freqtrade）的 Protection 机制：
- 连续亏损冷却：连续 N 笔亏损后暂停交易 M 分钟，防止策略失效期持续爆仓
- 记录最近交易盈亏，供冷却判断
- 闪崩/暴涨保护：检测异常价格波动，自动暂停交易
- 成交量异常保护：检测流动性危机信号
- 每日盈亏持久化：跨重启保留日盈亏状态
"""
import asyncio
import bisect
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from core.contract import (
    CROSS,
    DEFAULT_MAINT_MARGIN_RATE,
    MarginSpec,
    initial_margin,
    liquidation_distance,
    liquidation_price,
)
from core.database import Database

log = logging.getLogger(__name__)

DEFAULT_RULES = {
    "max_loss_per_trade_usd": 50.0,
    "max_daily_loss_usd": 200.0,
    "min_order_value_usd": 10.0,
    "max_trades_per_hour": 20,
    "max_position_pct": 0.9,
    "max_consecutive_losses": 3,      # 连续亏损 N 笔
    "cooldown_minutes": 15,           # 触发后冷却 M 分钟
    # 闪崩/暴涨保护
    "flash_crash_5min_drop_pct": 0.10,   # 5分钟跌幅超过 10% → 暂停
    "flash_crash_24h_drop_pct": 0.25,    # 24小时跌幅超过 25% → 暂停
    "flash_rally_5min_rise_pct": 0.20,   # 5分钟涨幅超过 20% → 暂停（防追高）
    "flash_cooldown_minutes": 30,        # 闪崩触发后冷却 30 分钟
    # 成交量异常保护
    "max_vol_ratio": 3.0,               # 成交量超过均量 3 倍 → 暂停
    # 熔断人工确认恢复（T3）
    "risk_manual_recovery": 0,          # 0=自动恢复, 1=冷却到期后需人工确认
    # 波动率目标仓位（volatility targeting）：高波动自动缩仓
    "vol_target_enabled": 0,            # 0=关闭, 1=开启（只缩仓不加杠杆）
    "vol_target_annual_pct": 0.40,      # 目标年化波动率（仓位贡献的波动）
    "vol_target_lookback_hours": 24.0,  # 已实现波动率回看窗口（小时）
}

# 风控冷却状态落库键（连亏记录/冷却到期时间/人工确认标记）
RISK_STATE_KEY = "risk_state"

# 风控规则上下界（update_rules 强制钳制，防止误配/恶意配置关闭风控）
_RULE_BOUNDS = {
    "max_loss_per_trade_usd": (1.0, 1_000_000.0),
    "max_daily_loss_usd": (1.0, 1_000_000.0),
    "min_order_value_usd": (0.0, 1_000_000.0),
    "max_trades_per_hour": (1.0, 1000.0),
    "max_position_pct": (0.05, 1.0),
    "max_consecutive_losses": (1.0, 100.0),
    "cooldown_minutes": (0.0, 1440.0),
    "flash_crash_5min_drop_pct": (0.0, 1.0),
    "flash_crash_24h_drop_pct": (0.0, 1.0),
    "flash_rally_5min_rise_pct": (0.0, 2.0),
    "flash_cooldown_minutes": (0.0, 1440.0),
    "max_vol_ratio": (1.0, 100.0),
    "vol_target_enabled": (0.0, 1.0),
    "vol_target_annual_pct": (0.05, 5.0),
    "vol_target_lookback_hours": (1.0, 168.0),
}


@dataclass
class RiskManager:
    db: Database
    leverage: float = 1.0        # 2026-10 杠杆：比例下单的 order_value 估算乘此系数
    # 2026-10-19 合约口径（由引擎用 core.contract.resolve_spec 注入，默认值=现货语义）：
    margin_mode: str = CROSS                  # cross=全仓 / isolated=逐仓
    maint_margin_rate: float = DEFAULT_MAINT_MARGIN_RATE
    contract_short: bool = False              # 合约账户允许做空（即使杠杆=1 也按合约口径风控）
    # 两道合约闸门（仅合约模式生效；可被 engines/设置覆盖）
    max_margin_ratio: float = 0.8             # 初始保证金占用 / 权益 的上限
    min_liq_distance: float = 0.03            # 开仓后强平价距现价的最小距离（3%）
    # 最近一次风控检查的合约快照（status/前端展示；现货或无仓位时保持 0/None）
    _last_used_margin: float = 0.0
    _last_liquidation_price: Optional[float] = None
    # default_factory 而非 None 默认：声明即 list，mypy 试点可覆盖本文件，
    # __post_init__ 仍保留 None 兜底（外部显式传 None 时不炸）
    _recent_pnls: list[dict] = field(default_factory=list)  # 最近平仓盈亏记录 [{ts, pnl, reason}]
    _cooldown_until: float = 0.0     # 冷却截止时间戳
    # 闪崩保护状态
    _flash_cooldown_until: float = 0.0
    # 2026-10-21：闪崩冷却**按标的**（此前单闸会因一个标的闪崩而停掉全部新开仓）。
    # 键 ""=无标的调用；"*"=旧 KV 标量值的兼容键（升级前已在冷却中，仍对全部标的生效）。
    _flash_cooldown_by_symbol: dict[str, float] = field(default_factory=dict)
    # 价格样本**按标的隔离**（B-13）：曾用一条全局序列，多标的（engine_symbols
    # [BTC/USDT, ETH/USDT]）的价位交替入样（60000 与 3000 混在一条序列里），
    # 5min 涨跌幅/24h 跌幅/已实现波动全部被污染 → 误判"闪崩"并锁 30 分钟。
    # 每个标的一条序列：保留 48h、5s 节流、按 ts 升序（bisect 定位窗口），
    # 与修复前的单序列口径逐项一致（只是按标的分桶）。
    _price_history_by_symbol: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    # 未携带标的的样本单独一条**未标注序列**（engine._on_ticker 只传 price、
    # 无 symbol 的旧调用/旧实例）。绝不与任何具体标的桶混用——混用正是本缺陷。
    _price_history: list[tuple[float, float]] = field(default_factory=list)
    # 每日盈亏持久化
    _daily_pnl: float = 0.0
    _daily_pnl_date: str = ""
    _daily_pnl_loaded: bool = False
    # 规则缓存（check() 在每根 K 线热路径，避免每次信号检查都打 DB）
    _rules_cache: Optional[dict] = None
    _rules_cache_ts: float = 0.0
    _rules_updated_at: float = 0.0     # 规则最后更新（DB/内存）时间戳，供健康信号展示
    # 熔断人工确认恢复（T3）
    _manual_recovery: bool = False
    # 已经触发过连亏冷却的连亏笔数（同一段连亏只触发一次）。
    # 曾每次 check 都重新武装冷却：冷却到期后 losses 仍 >= 阈值
    # （_recent_pnls 只有 20 条条数上限、没有时间窗，连亏计数不会自然过期），
    # 于是注释声明的"自动恢复"永远走不到——默认配置（risk_manual_recovery=0）
    # 下连亏冷却被无限续期；空仓时又产生不了新的平仓记录去打破连亏，
    # 引擎从此再也开不了新仓（风控永久停机）。
    _armed_streak: int = 0
    # 冷却状态是否已从 KV 恢复（restore_state 幂等）
    _state_restored: bool = False

    def __post_init__(self) -> None:
        # 声明默认已是 []；仅兜底外部显式传 None 的调用
        if self._recent_pnls is None:
            self._recent_pnls = []
        if self._price_history is None:
            self._price_history = []
        if self._price_history_by_symbol is None:
            self._price_history_by_symbol = {}
        # 合约闸门阈值防呆：NaN/Inf/越界一律回落安全默认。
        # （NaN 参与比较恒为 False ⇒ 闸门会静默失效，与"配置错误必须拒单"相反）
        try:
            ratio = float(self.max_margin_ratio)
        except (TypeError, ValueError):
            ratio = 0.8
        self.max_margin_ratio = ratio if math.isfinite(ratio) and 0.0 < ratio <= 1.0 else 0.8
        try:
            dist = float(self.min_liq_distance)
        except (TypeError, ValueError):
            dist = 0.03
        self.min_liq_distance = dist if math.isfinite(dist) and 0.0 <= dist < 1.0 else 0.03
        # 每日盈亏在引擎启动时通过 get_daily_pnl() 异步加载（DB 是 async 接口）

    # ---------------- 合约口径（core/contract.py 单一真源） ----------------
    @property
    def contract_spec(self) -> MarginSpec:
        """本风控实例用于计算的合约口径（杠杆/保证金模式/维持保证金率）。"""
        return MarginSpec(leverage=self.leverage, margin_mode=self.margin_mode,
                          maint_margin_rate=self.maint_margin_rate)

    @property
    def used_margin(self) -> float:
        """最近一次检查估算的初始保证金占用（开仓后，含本单；供 status 展示）。"""
        return float(self._last_used_margin)

    @property
    def last_liquidation_price(self) -> Optional[float]:
        """最近一次检查估算的强平价（现货/无杠杆/空仓为 None）。"""
        return self._last_liquidation_price

    def _short_allowed(self) -> bool:
        """做空许可（2026-10-20 互联修复）：与下单路径**同一判据**。

        此前风控只看 settings.contract_short，而下单走
        llow_short(settings, strategy)（含旧字段 strategy_short_enabled 与策略
        use_short）⇒ 旧配置下**真开空**、但保证金占用/强平距离两道闸门整体短路。
        """
        from config.settings import settings
        from core.contract import allow_short
        # 取"或"：任一侧说允许做空就**开启**合约闸门——闸门多开是保守的，
        # 而此前的分裂（闸门关、下单却真开空）才是危险方向。
        if bool(getattr(self, "contract_short", False)):
            return True
        try:
            return bool(allow_short(settings, getattr(self, "strategy", None)))
        except Exception:  # noqa: BLE001
            return False

    def _is_contract_mode(self) -> bool:
        """是否合约口径：杠杆>1 / 逐仓 / 允许做空——任一成立即按合约风控。

        现货（leverage==1 且 contract_short=False 且非逐仓）返回 False，
        所有合约闸门短路，行为与改造前逐位一致。
        """
        return self.contract_spec.is_contract or self._short_allowed()

    async def _rollover(self, today: str) -> None:
        """跨日归档：昨日累计写回 KV，今日清零。

        曾只在 add_daily_pnl（即有成交）时归档——零成交的隔天，昨日亏损
        一直留在内存，「每日最大亏损」熔断触发后永不解除。
        """
        if self._daily_pnl_date == today:
            return
        if self._daily_pnl_date:
            try:
                await self.db.kv_set(f"daily_pnl_{self._daily_pnl_date}",
                                     f"{self._daily_pnl_date}|{self._daily_pnl:.4f}")
            except (ValueError, KeyError) as e:  # 归档昨日盈亏：值/键错误属于已知异常类型
                log.warning("[risk] 归档昨日盈亏失败: %s", e)
            log.info("[risk] 每日盈亏跨日重置: %s(%.2f) → %s(0)",
                     self._daily_pnl_date, self._daily_pnl, today)
        # 日期为空（今日尚无成交）时同样要对齐，否则隔天进来仍判不出跨日
        self._daily_pnl_date = today
        self._daily_pnl = 0.0

    async def get_daily_pnl(self) -> float:
        """加载并返回**今日**累计盈亏（跨重启持久化恢复 + 跨日自动归零）。"""
        if not self._daily_pnl_loaded:
            try:
                today = time.strftime("%Y-%m-%d")
                stored = await self.db.kv_get(f"daily_pnl_{today}", None)
                if stored:
                    parts = str(stored).split("|")
                    if len(parts) == 2:
                        self._daily_pnl_date = parts[0]
                        self._daily_pnl = float(parts[1])
                        log.info("[risk] 恢复每日盈亏: date=%s pnl=%.2f", self._daily_pnl_date, self._daily_pnl)
            except (ValueError, KeyError) as e:  # 加载每日盈亏：值/键错误属于已知异常类型
                log.warning("[risk] 加载每日盈亏失败: %s", e)
            self._daily_pnl_loaded = True
        await self._rollover(time.strftime("%Y-%m-%d"))
        return self._daily_pnl

    async def add_daily_pnl(self, pnl: float) -> None:
        """累计每日盈亏；跨日时归档昨日并重置；每次更新持久化（跨重启保留）。"""
        # 确保先加载持久化值：曾直接覆盖当日 KV，若 record_trade 先于
        # get_daily_pnl 调用会把历史累计清零（丢数据）
        if not self._daily_pnl_loaded:
            await self.get_daily_pnl()
        today = time.strftime("%Y-%m-%d")
        await self._rollover(today)
        self._daily_pnl += pnl
        try:
            await self.db.kv_set(f"daily_pnl_{today}", f"{today}|{self._daily_pnl:.4f}")
        except (ValueError, KeyError) as e:  # 保存每日盈亏：值/键错误属于已知异常类型
            log.warning("[risk] 保存每日盈亏失败: %s", e)

    async def record_trade(self, pnl: float, reason: str = "") -> None:
        """记录一笔平仓盈亏，供连续亏损冷却判断。"""
        self._recent_pnls.append({"ts": time.time(), "pnl": pnl, "reason": reason})
        if pnl >= 0:
            # 非亏损平仓即打破连亏（_consecutive_losses 遇 pnl>=0 即停）：
            # 清掉"本连亏已触发过冷却"标记，下一段连亏仍能正常触发冷却
            self._armed_streak = 0
        if len(self._recent_pnls) > 20:
            self._recent_pnls = self._recent_pnls[-20:]
        # 每日盈亏累计（含盈利与亏损，跨重启持久化）——曾只累计亏损，
        # 重启后当日盈利清零、风控"每日最大亏损"基准被低估
        await self.add_daily_pnl(pnl)
        await self.persist_state()

    async def persist_state(self) -> None:
        """连亏/冷却状态落库（跨重启保留）。

        曾全在内存：重启即清零，"连续亏损 N 笔后暂停交易"这道防线只要重启一次
        就形同作废（策略失效期继续下单），待人工确认的熔断也会凭空解除。
        """
        try:
            await self.db.kv_json_set(RISK_STATE_KEY, {
                "recent_pnls": self._recent_pnls[-20:],
                "cooldown_until": self._cooldown_until,
                "flash_cooldown_until": self._flash_cooldown_until,
                "manual_recovery": self._manual_recovery,
                "armed_streak": self._armed_streak,
                # 2026-10-21：按标的冷却（旧版读不到该键会退回标量字段，安全）
                "flash_cooldown_by_symbol": {
                    k: float(v) for k, v in
                    getattr(self, "_flash_cooldown_by_symbol", {}).items()
                    if float(v or 0.0) > time.time()},
            })
        except Exception as e:  # noqa: BLE001  # 落库失败只降级为"重启丢状态"，不得影响风控判定
            log.warning("[risk] 冷却状态落库失败: %s", e)

    async def restore_state(self) -> None:
        """启动时恢复连亏/冷却状态（幂等）。"""
        if self._state_restored:
            return
        self._state_restored = True
        try:
            raw = await self.db.kv_json_get(RISK_STATE_KEY)
        except Exception as e:  # noqa: BLE001
            log.warning("[risk] 冷却状态读取失败: %s", e)
            return
        if not isinstance(raw, dict):
            return
        rows = raw.get("recent_pnls")
        if isinstance(rows, list):
            clean: list[dict] = []
            for r in rows:
                try:
                    clean.append({"ts": float(r["ts"]), "pnl": float(r["pnl"]),
                                  "reason": str(r.get("reason", ""))})
                except (TypeError, KeyError, ValueError):
                    continue
            self._recent_pnls = clean[-20:]
        try:
            self._cooldown_until = float(raw.get("cooldown_until") or 0.0)
            self._flash_cooldown_until = float(raw.get("flash_cooldown_until") or 0.0)
            # 2026-10-21：按标的冷却恢复。旧版只存标量 ⇒ 落到 "*" 键对全部标的生效，
            # 宁可多锁一轮，也不让升级瞬间把正在生效的熔断静默清掉。
            _by_sym = raw.get("flash_cooldown_by_symbol")
            if isinstance(_by_sym, dict):
                for _k, _v in _by_sym.items():
                    try:
                        _fv = float(_v or 0.0)
                    except (TypeError, ValueError):
                        continue
                    if _fv > time.time():
                        self._flash_cooldown_by_symbol[str(_k)] = _fv
            elif self._flash_cooldown_until > time.time():
                self._flash_cooldown_by_symbol["*"] = self._flash_cooldown_until
        except (TypeError, ValueError):
            pass
        self._manual_recovery = bool(raw.get("manual_recovery"))
        try:
            self._armed_streak = int(raw.get("armed_streak") or 0)
        except (TypeError, ValueError):
            self._armed_streak = 0
        if self._recent_pnls or self._cooldown_until > time.time():
            log.info("[risk] 恢复风控状态: 最近平仓 %d 笔，连亏冷却剩余 %.0fs",
                     len(self._recent_pnls), max(0.0, self._cooldown_until - time.time()))

    def _consecutive_losses(self) -> int:
        """连续亏损笔数（从最近一笔往前数）。"""
        count = 0
        for t in reversed(self._recent_pnls):
            if t["pnl"] < 0:
                count += 1
            else:
                break
        return count

    async def get_rules(self) -> dict:
        # 5s TTL 缓存：check() 在每根 K 线热路径上（实盘/纸面/模拟），
        # 每次都 kv_json_get 会引入一次 DB 往返；update_rules 时主动失效
        now = time.time()
        if self._rules_cache is not None and now - self._rules_cache_ts < 5.0:
            return self._rules_cache
        try:
            rules = await self.db.kv_json_get("risk_rules")
        except Exception as e:
            log.warning("[risk] DB 读取风控规则失败，使用默认规则: %s", e)
            rules = None
        if not rules:
            rules = dict(DEFAULT_RULES)
            # DB 不可用时只读不写，避免重复异常
            try:
                await self.db.kv_json_set("risk_rules", rules)
            except Exception as e:
                log.warning("[risk] DB 写入风控规则失败（忽略）: %s", e)
        # 合并默认值：旧配置缺新字段时补默认
        changed = False
        for k, v in DEFAULT_RULES.items():
            if k not in rules:
                rules[k] = v
                changed = True
        if changed:
            try:
                await self.db.kv_json_set("risk_rules", rules)
            except Exception as e:
                log.warning("[risk] DB 写入合并后风控规则失败（忽略）: %s", e)
        self._rules_cache = rules
        self._rules_cache_ts = now
        # 首次从 DB 加载时记录更新时间（用于健康信号；DB 更新走 update_rules 单独记录）
        if self._rules_updated_at <= 0:
            self._rules_updated_at = now
        return rules

    async def update_rules(self, rules: dict) -> dict:
        merged = await self.get_rules()
        for k in ("max_loss_per_trade_usd", "max_daily_loss_usd", "min_order_value_usd",
                  "max_trades_per_hour", "max_position_pct",
                  "max_consecutive_losses", "cooldown_minutes",
                  "flash_crash_5min_drop_pct", "flash_crash_24h_drop_pct",
                  "flash_rally_5min_rise_pct", "flash_cooldown_minutes",
                  "max_vol_ratio", "risk_manual_recovery",
                  "vol_target_enabled", "vol_target_annual_pct", "vol_target_lookback_hours"):
            if k not in rules:
                continue
            try:
                v = float(rules[k])
            except (TypeError, ValueError):
                log.warning("[risk] 忽略非法规则值 %s=%r", k, rules[k])
                continue
            # JSON NaN/Infinity 字面量可绕过 max/min 钳制（比较恒 False → 钳到上界），
            # 直接把每日亏损/单笔亏损/闪崩保护全部失效；非有限值一律拒绝
            if not math.isfinite(v):
                log.warning("[risk] 忽略非有限规则值 %s=%r", k, rules[k])
                continue
            lo, hi = _RULE_BOUNDS.get(k, (None, None))
            # _RULE_BOUNDS 的每项都是 (下限, 上限) 成对常量，lo 非空即 hi 非空；
            # 显式判 hi 是为了让类型收窄成立（原写法 max(lo, min(None, v)) 类型不通过）
            if lo is not None and hi is not None:
                v = max(lo, min(hi, v))
            merged[k] = v
        await self.db.kv_json_set("risk_rules", merged)
        # 更新后立即失效缓存，check() 下根 K 线即用新规则
        self._rules_cache = merged
        self._rules_cache_ts = time.time()
        return merged

    def cooldown_status(self) -> dict:
        """当前冷却状态（供前端/API 展示）。"""
        remaining = self._cooldown_until - time.time()
        # 2026-10-21：按标的取最晚解冻时间（兼容旧标量：`*` 键代表全局）
        _flash_ts = max([float(v or 0.0) for v in
                         getattr(self, "_flash_cooldown_by_symbol", {}).values()] or
                        [self._flash_cooldown_until])
        flash_remaining = _flash_ts - time.time()
        manual = self._manual_recovery
        awaiting = False
        if self._cooldown_until > 0 and remaining <= 0 and manual:
            awaiting = True  # 冷却时长已到，但需人工确认
        return {
            "active": (remaining > 0) or awaiting,
            "remaining_sec": max(0, int(remaining)),
            "consecutive_losses": self._consecutive_losses(),
            "flash_cooling": flash_remaining > 0,
            "flash_remaining_sec": max(0, int(flash_remaining)),
            "manual_recovery": manual,
            "awaiting_clear": awaiting,
        }

    def clear_cooldown(self) -> None:
        """人工确认解除冷却（冷却到期后 awaiting_clear 状态可调用）。

        人工确认视为接受当前连亏状态：同时重置连亏计数，避免解除后
        下一次 check 立即因历史连亏再次触发冷却（模块 C T3 验证路径）。
        """
        self._cooldown_until = 0.0
        self._manual_recovery = False
        self._recent_pnls = []
        self._armed_streak = 0
        log.info("[risk] 冷却已人工解除（连亏计数已重置）")

    def _price_series(self, symbol: Optional[str] = None) -> list[tuple[float, float]]:
        """取（必要时创建）某标的的价格序列；symbol 为空 → 未标注标的的序列。

        B-13 单一真源：闪崩/24h 跌幅/已实现波动**只读本函数返回的序列**，
        绝不跨标的读取（共用一条序列会让 BTC 60000 与 ETH 3000 互相污染）。
        """
        if self._price_history is None:  # 外部显式传 None 的兜底
            self._price_history = []
        by_symbol = getattr(self, "_price_history_by_symbol", None)
        if by_symbol is None:
            # 旧实例（object.__new__ 绕过 __init__/反序列化）没有分桶容器：
            # 回落到旧口径的单序列，行为与改造前一致，不抛异常。
            return self._price_history
        if not symbol:
            return self._price_history
        series = by_symbol.get(symbol)
        if series is None:
            # 内存护栏：标的名可能来自动态配置/策略，桶数不设上限会被无界撑大。
            # 新建桶前清掉空桶与已过 48h 保留期的陈旧桶（活跃标的绝不被清）。
            if len(by_symbol) >= 64:
                now = time.time()
                for stale_key in [k for k, s in by_symbol.items()
                                  if not s or now - s[-1][0] > 172800]:
                    del by_symbol[stale_key]
            series = []
            by_symbol[symbol] = series
        return series

    def _peek_price_series(self, symbol: Optional[str] = None) -> list[tuple[float, float]]:
        """只读取序列（不存在则返回空列表，不建桶）——热路径读用。"""
        by_symbol = getattr(self, "_price_history_by_symbol", None)
        if by_symbol is None or not symbol:
            return self._price_history or []
        return by_symbol.get(symbol) or []

    def _add_price_sample(self, price: float, symbol: Optional[str] = None) -> None:
        """记录价格样本，用于闪崩/24h 跌幅检测（按标的隔离，B-13）。

        - 节流：至少间隔 5 秒采一个点（ticker 事件约每秒一次，避免列表无限膨胀）
        - 保留 48 小时：支撑 24h 窗口检测（此前只留 2h，1h 周期下样本永远凑不满）
        - list 按 ts 升序：bisect 定位过期边界一次切片修剪（O(log n) 定位 + 头切）
        - symbol 为空 → 未标注序列（旧调用方 engine._on_ticker(price) 的兼容路径）
        """
        now = time.time()
        series = self._price_series(symbol)
        if series and now - series[-1][0] < 5.0:
            return
        series.append((now, price))
        cutoff = now - 172800
        idx = bisect.bisect_left(series, cutoff, key=lambda x: x[0])
        if idx > 0:
            del series[:idx]

    def _check_flash_crash(self, rules: dict, symbol: Optional[str] = None) -> Optional[str]:
        """检测**该标的**的闪崩/暴涨，返回原因字符串（异常则返回），正常返回 None。"""
        series = self._peek_price_series(symbol)
        if len(series) < 5:
            return None
        now = time.time()
        # 5分钟前的价格：bisect 定位 5min 切点（序列按 ts 升序），
        # 避免全量列表推导（样本量 ~34.5k 时每次信号 O(n) 拖慢热路径）
        cutoff_5m = now - 300
        idx = bisect.bisect_right(series, cutoff_5m, key=lambda x: x[0])
        if idx == 0 or idx == len(series):
            return None
        old_price = series[idx - 1][1]
        new_price = series[-1][1]
        if old_price <= 0:
            return None
        drop_pct = (old_price - new_price) / old_price
        rise_pct = (new_price - old_price) / old_price

        threshold_drop = rules.get("flash_crash_5min_drop_pct", 0.10)
        threshold_rise = rules.get("flash_rally_5min_rise_pct", 0.20)

        if drop_pct >= threshold_drop:
            return f"闪崩检测：5分钟跌幅 {drop_pct:.1%} >= {threshold_drop:.0%}"
        if rise_pct >= threshold_rise:
            return f"暴涨检测：5分钟涨幅 {rise_pct:.1%} >= {threshold_rise:.0%}"
        return None

    def _check_vol_spike(self, vol_ratio: float, rules: dict) -> Optional[str]:
        """检测成交量异常放大。"""
        max_ratio = rules.get("max_vol_ratio", 3.0)
        if vol_ratio > max_ratio:
            return f"成交量异常：量比 {vol_ratio:.1f}x 超过阈值 {max_ratio:.1f}x"
        return None

    async def check(self, signal, price: float, cash: float, position_value: float,
                    daily_pnl: float, trade_times: Iterable[float], entry_price: Optional[float],
                    vol_ratio: float = 1.0) -> tuple[bool, str]:
        """返回 (是否放行, 原因)。

        vol_ratio: 当前成交量与均量比值，用于成交量异常检测。
        daily_pnl: 调用方应传 await get_daily_pnl()（本类维护、跨日归零），
        自持副本会让「每日最大亏损」熔断跨日不解封。

        fail-safe：任何内部异常 → 按拦截处理（绝不放行新单），
        避免风控检查崩溃被事件总线吞掉后"引擎看似运行实则已死"
        （每次风控检查必炸，下单/止损/止盈静默停止）。
        """
        try:
            # 2026-10-21：按标的冷却也必须纳入变更检测，否则武装后不触发落库（重启即丢）
            _flash_snapshot = tuple(sorted(
                (str(k), float(v or 0.0)) for k, v in
                getattr(self, "_flash_cooldown_by_symbol", {}).items()))
            before = (self._cooldown_until, self._flash_cooldown_until,
                      self._manual_recovery, _flash_snapshot)
            result = await self._check(signal, price, cash, position_value,
                                       daily_pnl, trade_times, entry_price, vol_ratio)
            # 冷却/闪崩/人工确认状态变更时落库（稀有事件，值比较本身零成本）
            _flash_snapshot_after = tuple(sorted(
                (str(k), float(v or 0.0)) for k, v in
                self._flash_cooldown_by_symbol.items()))
            if (self._cooldown_until, self._flash_cooldown_until,
                    self._manual_recovery, _flash_snapshot_after) != before:
                await self.persist_state()
            return result
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("[risk] 风控检查异常，按拦截处理: %s", e)
            return False, f"风控检查异常（拦截下单）: {e}"


    def _realized_vol_annualized(self, lookback_hours: float,
                                 symbol: Optional[str] = None) -> Optional[float]:
        """已实现年化波动率：**该标的**价格历史对数收益 std × 年化系数。

        采样自 ticker（5s 节流），样本充足；不足 30 个样本或跨度 < 15 分钟
        时返回 None（不缩仓，避免用噪声估计）。纯 Python 实现（样本 ≤ 1.7 万，
        仅在信号时调用，不引 numpy 依赖）。
        """
        series = self._peek_price_series(symbol)
        if len(series) < 30:
            return None
        cutoff = time.time() - lookback_hours * 3600.0
        # bisect 定位 lookback 起点，避免全量遍历（样本 ~34.5k 时 O(n) 拖慢热路径）
        idx = bisect.bisect_left(series, cutoff, key=lambda x: x[0])
        pts = [(t, p) for t, p in series[idx:] if p > 0]
        if len(pts) < 30 or pts[-1][0] - pts[0][0] < 900:
            return None
        rets = []
        for i in range(1, len(pts)):
            if pts[i][1] > 0 and pts[i - 1][1] > 0:
                rets.append(math.log(pts[i][1] / pts[i - 1][1]))
        if len(rets) < 20:
            return None
        n = len(rets)
        mean = sum(rets) / n
        var = sum((x - mean) ** 2 for x in rets) / max(n - 1, 1)
        sd = math.sqrt(var)
        # 年化：按样本平均间隔缩放（秒 → 年）
        span = pts[-1][0] - pts[0][0]
        avg_dt = max(span / n, 1.0)
        return sd * math.sqrt(31536000.0 / avg_dt)

    def _apply_vol_target(self, signal, rules: dict) -> None:
        """波动率目标仓位：按 目标波动/已实现波动 比例缩放 size_pct。

        只缩不加（scale ≤ 1.0）：低波动时不放大仓位，避免杠杆化；
        仅作用于比例开仓（size_pct）的买单，qty 明确的单不干预。
        """
        if signal.side != "buy" or signal.qty is not None:
            return
        if not rules.get("vol_target_enabled"):
            return
        lookback = float(rules.get("vol_target_lookback_hours", 24.0))
        target = float(rules.get("vol_target_annual_pct", 0.40))
        if target <= 0:
            return
        rv = self._realized_vol_annualized(
            lookback, getattr(signal, "symbol", None) or None)
        if rv is None or rv <= 0:
            return
        scale = min(1.0, target / rv)
        if scale >= 0.98:
            return
        old_pct = float(signal.size_pct or 0.5)
        new_pct = max(0.01, old_pct * scale)
        signal.size_pct = new_pct
        log.info("[risk] 波动率目标仓位：已实现波动 %.1f%% > 目标 %.1f%%，仓位 %.0f%% → %.0f%%",
                 rv * 100, target * 100, old_pct * 100, new_pct * 100)

    async def _notify_safe(self, title: str, message: str) -> None:
        """风控熔断通知：**通知失败绝不影响风控判定**（吞异常，但留 debug 日志）。

        2026-10 整理：`_check` 内原本 4 处重复的 `try: notify(...) except: pass` 样板，
        统一到此处；顺带补上失败留痕（原实现静默吞掉，排查时看不到通知没发出去）。
        """
        try:
            from core.notify import notify
            await notify(self.db, title, message)
        except Exception as e:  # noqa: BLE001
            log.debug("[risk] 熔断通知发送失败（不影响风控判定）: %s", e)

    def _arm_flash_cooldown(self, rules: dict, symbol: Optional[str] = None) -> float:
        """武装闪崩冷却，返回生效分钟数。

        必须保留小数：曾用 int() 截断——0.5 分钟被截成 0，冷却区间为空（风控静默
        失效），而日志仍打印"触发 0.5 分钟冷却"。`_RULE_BOUNDS` 明确放行 (0.0, 1440.0) 小数。
        """
        cooldown_min = float(rules.get("flash_cooldown_minutes", 30))
        until = time.time() + cooldown_min * 60
        # 2026-10-21（用户批准）：只锁**触发闪崩的那个标的**。
        # ""=无标的调用（旧的全局语义，保持兼容）；不再写全局单闸。
        self._flash_cooldown_by_symbol[symbol or ""] = max(
            float(self._flash_cooldown_by_symbol.get(symbol or "", 0.0) or 0.0), until)
        # 展示口径：最近一次闪崩冷却的结束时间（不再参与拦截判定）
        self._flash_cooldown_until = max(self._flash_cooldown_until, until)
        return cooldown_min

    def _contract_guards(self, signal, price: float, cash: float,
                         position_value: float, order_value: float,
                         closing: bool) -> Optional[str]:
        """合约模式的两道闸门（返回拒单原因；None=放行）。

        1. **保证金占用上限**：`(已用初始保证金 + 本单初始保证金) / 权益`
           不得超过 `max_margin_ratio`（默认 0.8）。公式全部来自 core/contract.py。
        2. **强平距离下限**：按开仓后的仓位预估强平价，若距现价
           < `min_liq_distance`（默认 3%）则拒单 —— 高杠杆下"一开仓就在强平线
           边上"的单子不该成交（回测/实盘口径一致）。

        只在**新开仓**上校验：`closing=True`（平多/平空回补）直接放行，否则
        止损单会被"占用超限/距离过近"拦住，仓位裸奔。
        现货语义（leverage==1 且 contract_short=False）短路返回 None，与改造前
        逐位一致（reason/放行结论都不变）。
        """
        if closing:
            return None
        if not self._is_contract_mode():
            return None
        equity = float(cash or 0.0) + float(position_value or 0.0)
        price = float(price or 0.0)
        if equity <= 0.0 or price <= 0.0:
            # 权益/价格非法时不在此重复判定：既有"仓位上限/最小金额"等规则负责拒单
            return None
        spec = self.contract_spec

        # ---- 1) 保证金占用上限（初始保证金口径，单一真源） ----
        used = initial_margin(abs(float(position_value or 0.0)), spec)
        add = initial_margin(abs(float(order_value or 0.0)), spec)
        projected = used + add
        self._last_used_margin = projected
        ratio = projected / equity
        if ratio > self.max_margin_ratio:
            return (
                f"保证金占用 {ratio:.1%} 超过上限 {self.max_margin_ratio:.0%}"
                f"（已用 ${used:.2f} + 本单 ${add:.2f} = ${projected:.2f}"
                f" / 权益 ${equity:.2f}；{spec.leverage:g}x {spec.margin_mode}）")

        # ---- 2) 开仓后强平距离下限 ----
        notional_after = abs(float(position_value or 0.0)) + float(order_value or 0.0)
        direction = 1.0 if signal.side == "buy" else -1.0
        qty_after = direction * notional_after / price
        liq = liquidation_price(price, qty_after, equity, spec)
        self._last_liquidation_price = liq
        dist = liquidation_distance(price, liq)
        if dist is not None and dist < self.min_liq_distance:
            return (
                f"强平距离仅 {dist:.2%} < 下限 {self.min_liq_distance:.0%}"
                f"（预估强平价 ${liq:.2f} vs 现价 ${price:.2f}；"
                f"{spec.leverage:g}x {spec.margin_mode}）")
        return None

    async def _check(self, signal, price: float, cash: float, position_value: float,
                     daily_pnl: float, trade_times: Iterable[float], entry_price: Optional[float],
                     vol_ratio: float = 1.0) -> tuple[bool, str]:
        """风控检查主体（check() 的 fail-safe 包装内执行）。"""
        rules = await self.get_rules()

        # 平仓（卖出持仓 / 空头回补）豁免所有"防新开仓"的冷却类规则：
        # 连续亏损冷却/每日亏损上限/闪崩冷却/成交量异常/频率限制/24h 跌幅，
        # 否则止损单会被冷却规则拦截，亏损继续扩大（违背止损本意）。
        # 2026-10 做空支持：buy 且 position_value<0 是平空（含"空头止损"回补），同样豁免。
        closing = (signal.side == "sell" and position_value > 0) or \
                  (signal.side == "buy" and position_value < 0)

        # 0) 更新价格历史（用于闪崩检测）——按标的隔离（B-13）
        symbol = getattr(signal, "symbol", None) or None
        self._add_price_sample(price, symbol)

        flash_reason = await self._flash_guard(closing, rules, symbol)
        if flash_reason:
            return False, flash_reason

        # 0.2) 成交量异常保护
        vol_reason = self._check_vol_spike(vol_ratio, rules)
        if vol_reason and not closing:
            log.warning("[risk] %s", vol_reason)
            return False, vol_reason

        # 0.3) 波动率目标仓位：高波动时自动缩仓（只缩不加）
        self._apply_vol_target(signal, rules)

        # 1) 订单金额：qty 明确时 = qty*price；比例下单时按 cash*size_pct 估算实际金额
        if signal.qty is not None:
            order_value = signal.qty * price
        else:
            # 2026-10 修复：比例下单估算乘杠杆——否则杠杆下单时 pos-cap/最低金额
            # 均按未放大金额判定，仓位上限最多可被突破 lev×
            order_value = cash * float(signal.size_pct or 0.5) * self.leverage
        if closing:
            # 2026-10 修复（S4）：**平仓腿的估算值必须按持仓夹住**。
            # 撮合端的平仓/回补量被 |position| 封顶（`_resolve_qty`/`_resolve_live_qty`
            # 已与回测 `_matching` 对齐），但这里的比例估算用的是 cash×size_pct×lev ——
            # 空头回补时现金里含着开空收到的 proceeds，估算值可达实际回补额的 2 倍以上，
            # 于是第 7 步的仓位上限把一次**正常止损回补**误拦（实测 position=-0.2、
            # size_pct=1.0 → 估 order_value=19995 vs 实补 0.2×52000=10400，
            # −10400+19995 > 8635.5 ⇒ 判"超过最大仓位比例"，持仓留在 −0.2 继续亏）。
            # 夹住后：−10400+10400=0 ≤ 上限 ⇒ 放行；显式超量平仓（qty 超出持仓）
            # 仍按真实 qty 走上面的分支，不受此豁免影响。
            order_value = min(order_value, abs(position_value))

        loss_reason = await self._loss_cooldown_guard(closing, rules)
        if loss_reason:
            return False, loss_reason

        # 3) 最小订单金额（仅限新开仓：小仓位止损单必须能离场）
        if order_value < rules["min_order_value_usd"] and not closing:
            return False, f"订单金额 ${order_value:.2f} 低于最小限额 ${rules['min_order_value_usd']:.2f}"

        # 4) 每日最大亏损（仅限新开仓，保证持仓可随时离场）
        if daily_pnl <= -rules["max_daily_loss_usd"] and not closing:
            await self._notify_safe(
                "风控熔断：每日亏损上限",
                f"今日已亏损 ${-daily_pnl:.2f}，达上限 ${rules['max_daily_loss_usd']}，暂停新开仓")
            return False, f"今日已亏损 ${-daily_pnl:.2f}，触发每日最大亏损限制"

        # 5) 交易频率限制（每小时；仅限新开仓）
        cutoff = time.time() - 3600
        recent = [t for t in trade_times if t >= cutoff]
        if len(recent) >= int(rules["max_trades_per_hour"]) and not closing:
            return False, f"1小时内交易次数已达上限 {rules['max_trades_per_hour']}"

        # 6) 单笔最大亏损（卖出止盈/止损 + 空头止损回补场景）
        # 注意：绝不拦截止损单——拒绝执行止损只会让亏损继续扩大。
        # 超过上限时记录告警日志（供复盘），放行成交。
        is_long_stop = signal.side == "sell" and "止损" in signal.reason
        is_short_stop = signal.side == "buy" and position_value < 0 and \
                        "止损" in signal.reason
        if entry_price is not None and (is_long_stop or is_short_stop):
            qty = signal.qty or (abs(position_value) / price if price > 0 else 0.0)
            if is_long_stop:
                est_loss = (entry_price - price) * qty
            else:  # 空头止损：买回价高于开空价 → (price - entry) 为亏损
                est_loss = (price - entry_price) * qty
            if est_loss > rules["max_loss_per_trade_usd"]:
                log.warning("[risk] 止损预估亏损 $%.2f 超过单笔上限 $%.2f（止损放行）",
                            est_loss, rules["max_loss_per_trade_usd"])

        # 7) 仓位上限（多头/开空对称：2026-10 做空支持前 sell 开空完全绕过此检查）
        if signal.side == "buy" and position_value + order_value > (cash + position_value) * rules["max_position_pct"]:
            return False, "超过最大仓位比例"
        if (signal.side == "sell" and position_value <= 0
                and abs(position_value) + order_value > (cash + position_value) * rules["max_position_pct"]):
            return False, "超过最大仓位比例（开空）"

        # 8) 合约闸门（保证金占用上限 + 强平距离下限）：现货模式短路，行为不变
        contract_reason = self._contract_guards(signal, price, cash, position_value,
                                               order_value, closing)
        if contract_reason:
            log.warning("[risk] 合约闸门拦截 %s: %s", signal.side, contract_reason)
            return False, contract_reason

        drop24_reason = await self._check_24h_drop_guard(closing, rules, symbol)
        if drop24_reason:
            return False, drop24_reason

        return True, ""


    def _flash_until(self, symbol: Optional[str] = None) -> float:
        """该标的的闪崩冷却截止时间（单一读取入口）。

        取「本标的」与「兼容全局键 `*`」的较大值：旧 KV 里只有标量时，
        升级后仍对全部标的生效，避免升级瞬间把既有冷却静默吞掉。
        """
        d = self._flash_cooldown_by_symbol
        return max(float(d.get(symbol or "", 0.0) or 0.0),
                   float(d.get("*", 0.0) or 0.0))

    async def _flash_guard(self, closing: bool, rules: dict,
                           symbol: Optional[str] = None) -> Optional[str]:
        """闪崩/暴涨保护：冷却中拦截 + 触发时武装冷却并通知（拆分自 _check）。

        检测按标的隔离（B-13）；冷却锁仍为**全局**单闸（=_flash_cooldown_until，
        时长语义与 KV 恢复口径都不变），一次闪崩仍暂停全部新开仓。
        """
        # 0.1) 闪崩/暴涨保护（2026-10-21：冷却按标的，不再全局停摆）
        _until = self._flash_until(symbol)
        if _until > time.time() and not closing:
            remaining = int(_until - time.time())
            return f"闪崩冷却中（{symbol or '全局'}），剩余 {remaining}s"
        flash_reason = self._check_flash_crash(rules, symbol)
        if flash_reason and not closing:
            # P1-BUGFIX：曾用 int() 截断冷却时长——0.5 分钟被截成 0，冷却区间为
            # 空（风控静默失效），而日志仍打印"触发 0.5 分钟冷却"。
            # _RULE_BOUNDS 明确放行 (0.0, 1440.0) 的小数，故此处必须保留小数。
            cooldown_min = self._arm_flash_cooldown(rules, symbol)
            log.warning("[risk] %s，触发 %g 分钟冷却", flash_reason, cooldown_min)
            await self._notify_safe("风控熔断：闪崩保护",
                                    f"{flash_reason}，触发 {cooldown_min} 分钟冷却")
            return flash_reason + f"，触发 {cooldown_min} 分钟冷却"
        return None


    async def _loss_cooldown_guard(self, closing: bool, rules: dict) -> Optional[str]:
        """连续亏损冷却保护（仅限新开仓）：冷却中/人工确认拦截 + 达标触发武装并通知。"""
        # 2) 连续亏损冷却保护（仅限新开仓）
        # closing（平仓豁免）：止损/止盈单即使处于冷却或人工确认模式也绝不拦截
        if not closing and self._cooldown_until > 0:
            remaining = int(self._cooldown_until - time.time())
            if remaining > 0:
                return f"连续亏损冷却中，剩余 {remaining}s（暂停新开仓）"
            # 冷却时长已到：开启人工确认模式时等待 clear_cooldown()，否则自动恢复
            if self._manual_recovery:
                return "连续亏损冷却已到期，等待人工确认解除（暂停新开仓）"
            self._manual_recovery = False
        losses = self._consecutive_losses()
        # 连亏被打破（出现盈利平仓/人工解除）→ 清掉"本连亏已触发过冷却"标记，
        # 下一次连亏达标时仍能正常触发冷却
        if losses < self._armed_streak:
            self._armed_streak = 0
        # losses > _armed_streak：同一段连亏只触发一次冷却——否则冷却一到期
        # 就被下一根 K 线的 check 立刻重新武装（见 _armed_streak 注释）
        if (losses >= int(rules.get("max_consecutive_losses", 3)) and not closing
                and losses > self._armed_streak):
            self._armed_streak = losses
            # P1-BUGFIX：同上——int() 会把 <1 分钟的冷却截断为 0 秒（风控静默失效），
            # 且日志仍按原始值打印"触发冷却 0.5 分钟"，与实际生效区间矛盾。
            self._cooldown_until = time.time() + float(rules.get("cooldown_minutes", 15)) * 60
            self._manual_recovery = bool(rules.get("risk_manual_recovery", False))
            log.warning("[risk] 连续 %d 笔亏损，触发 %s 分钟冷却%s",
                        losses, rules.get("cooldown_minutes", 15),
                        "（人工确认模式）" if self._manual_recovery else "")
            await self._notify_safe(
                "风控熔断：连续亏损",
                f"连续 {losses} 笔亏损，冷却 {rules.get('cooldown_minutes', 15)} 分钟"
                + ("（需人工确认解除）" if self._manual_recovery else ""))
            return f"连续 {losses} 笔亏损，触发冷却 {rules.get('cooldown_minutes', 15)} 分钟"
        return None


    async def _check_24h_drop_guard(self, closing: bool, rules: dict,
                                    symbol: Optional[str] = None) -> Optional[str]:
        """24 小时跌幅检测（仅限新开仓，**按标的隔离**）：跨度校验 + 触发冷却并通知。"""
        # 7) 24小时跌幅检测（仅限新开仓）
        now = time.time()
        cutoff_24h = now - 86400
        series = self._peek_price_series(symbol)
        # bisect 定位 24h 窗口起点，避免全量遍历（样本 ~34.5k 时 O(n) 拖慢热路径）
        idx24 = bisect.bisect_left(series, cutoff_24h, key=lambda x: x[0])
        prices_24h = [p for _t, p in series[idx24:]]
        # 最小时间跨度约束：曾只数样本数（5s 节流 50 秒就凑够 10 个），
        # 刚启动的新实例会把"2 分钟跌 25%"误判为 24 小时跌幅触发冷却
        # 时间跨度取自序列元组首尾 ts（序列保留 48h）——
        # 曾对 float 元素做 prices_24h[-1][0] 下标 → TypeError 风控静默失效
        # 2026-10 修复（跨度口径）：必须取 **24h 窗口自身**的首尾 ts，不能取全历史
        # 首尾（序列[0]~[-1] 覆盖 48h）——断流 23h 后恢复时窗口内只有 1-2h
        # 数据，而全历史跨度仍 ≥2h ⇒ 短窗口暴跌被误判成"24h 跌幅"触发冷却
        # （与 5min 闪崩检测的"窗口内定位"口径对齐）。
        span_ok = bool(prices_24h) and (
            len(prices_24h) >= 10
            and (series[-1][0] - series[idx24][0]) >= 2 * 3600)
        if span_ok and not closing:
            drop_24h = (prices_24h[0] - prices_24h[-1]) / prices_24h[0]
            threshold_24h = rules.get("flash_crash_24h_drop_pct", 0.25)
            if drop_24h >= threshold_24h:
                # P1-BUGFIX：同闪崩分支，保留小数冷却时长（int() 会把 <1 分钟截成 0）
                cooldown_min = self._arm_flash_cooldown(rules)
                log.warning("[risk] 24小时跌幅 %.1f%% >= %.0f%%，触发冷却", drop_24h * 100, threshold_24h * 100)
                await self._notify_safe(
                    "风控熔断：24小时跌幅",
                    f"24h 跌幅 {drop_24h:.1%} ≥ {threshold_24h:.0%}，触发 {cooldown_min} 分钟冷却")
                return f"24小时跌幅 {drop_24h:.1%}，触发 {cooldown_min} 分钟冷却"
        return None
