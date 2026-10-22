"""可插拔策略基类。用户自定义策略继承 Strategy 并实现 on_candle 即可。"""
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

log = logging.getLogger(__name__)


def strategy_ma_periods(strategy) -> tuple[int, int]:
    """从策略参数推导 MA 快/慢线周期（回测引擎与实时行情中枢共用，保证同口径）。

    仅对声明了 fast_period/slow_period 参数的策略（目前为 dual_ma）生效；
    其余策略（factor_signal/grid/price_action 等）读 ma_fast/ma_slow 时保持
    默认 10/30 —— 与 factor 库中 bias_10/bias_30 的口径一致。
    """
    p = getattr(strategy, "params", None) or {}
    fast = p.get("fast_period")
    slow = p.get("slow_period")
    if fast is None or slow is None:
        return 10, 30
    try:
        return max(1, int(float(fast))), max(1, int(float(slow)))
    except (TypeError, ValueError):
        return 10, 30


@dataclass
class Signal:
    symbol: str
    side: str                       # buy / sell
    size_pct: float = 0.5
    qty: Optional[float] = None
    order_type: str = "market"
    limit_price: Optional[float] = None
    reason: str = ""
    strategy: str = ""
    # 信号置信度（0.0~1.0，默认 1.0 兼容旧策略）。DRL 策略用策略分布熵倒数/方差
    # 填充，供元策略/多策略合成加权使用。旧策略不设置则视为满置信。
    confidence: float = 1.0


_TRUE_TOKENS = frozenset({"true", "t", "yes", "y", "on", "1"})
_FALSE_TOKENS = frozenset({"false", "f", "no", "n", "off", "0", "none", "null", ""})


def _parse_bool(v: Any) -> Optional[bool]:
    """把 AI/前端/DB 送来的各种"布尔表示"解析成 bool；无法识别返回 None（不猜）。

    ⚠️ 不能用 `bool(v)`：`bool("false") is True`、`bool("0") is True`、`bool("no") is True`
    —— 实测（.optim/bughunt/round3/lab/probe_param_sanity.py）AI 用 JSON 字符串表达
    `"short_enabled": "false"` 时会被**反向打开**，策略随即在现货语义下尝试开空。
    """
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        if f != f:          # NaN
            return None
        return f != 0.0
    if isinstance(v, str):
        s = v.strip().lower()
        if s in _TRUE_TOKENS:
            return True
        if s in _FALSE_TOKENS:
            return False
        return None
    return None


class Strategy(ABC):
    name: str = "base"
    description: str = ""
    param_schema: dict[str, dict[str, Any]] = {}
    default_params: dict[str, Any] = {}
    # 跨字段约束（schema 的逐字段 min/max 之外那一层）：(小值字段, 大值字段, 说明)。
    # 声明式——基类统一执行，子类只声明关系，避免每个策略各写一份校验。
    param_constraints: tuple[tuple[str, str, str], ...] = ()

    def __init__(self) -> None:
        self.params: dict[str, Any] = dict(self.default_params)
        # AI/API 送来的参数被丢弃、被纠正、无法解析时的可读记录（B5：不许静默失败）。
        # 只增不抛：调用方仍拿到"实际生效的参数"，但能知道差了多少。
        self.param_warnings: list[str] = []
        # 立即初始化内部状态：曾仅依赖引擎/回测流程显式调用 reset()，
        # 工厂创建（make_rl_strategy/register_dynamic）后直接 on_candle 会 AttributeError
        self.reset()

    def update_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """热更新参数（含 AI 优化结果），按 schema 校验类型与范围，返回实际生效参数。

        2026-10 审计修复（R3）——三处"静默"缺陷（B5 红线：不许静默失败）：
          1. 未知/错拼键此前直接 `continue` 丢弃：AI 以为"已按我的旋钮调好"，
             实际跑的是默认值，而界面上展示的还是它写的 logic 文案
             （实测 `{"fast_ma":10,"slow_ma":30}` 无异常无日志地被丢弃）。
          2. `bool` 类型用 `bool(v)` 强转 ⇒ 字符串 "false"/"0"/"no" 全变成 True（见 `_parse_bool`）。
          3. `except (TypeError, ValueError)` 漏掉 `OverflowError`：`{"fast_period": inf}`
             会**抛出未捕获异常**（`cannot convert float infinity to integer`），
             把整条设计链路打断。
        另外补上 schema 之外的**跨字段语义校验**（`param_constraints`）：此前
        `{"fast_period":120,"slow_period":5}`（快线比慢线长 24 倍 = 均线交叉语义反转）
        被原样接受，且因为反向参数恰好也可能高频成交，密度门拦不住它。
        """
        schema = self.param_schema
        if getattr(self, "param_warnings", None) is None:
            self.param_warnings = []
        for k, v in params.items():
            if k not in schema:
                self.param_warnings.append(f"未知参数 {k!r} 被忽略（不在 {self.name} 的 schema 内）")
                log.warning("[strategy] %s 收到未知参数 %r（已忽略，实际未生效）", self.name, k)
                continue
            spec = schema[k]
            try:
                t = spec.get("type")
                if t == "int":
                    v = int(round(float(v)))
                elif t == "float":
                    v = float(v)
                elif t == "bool":
                    parsed = _parse_bool(v)
                    if parsed is None:
                        self.param_warnings.append(
                            f"参数 {k!r} 的布尔值 {v!r} 无法识别，已保留原值 {self.params.get(k)!r}")
                        log.warning("[strategy] %s 参数 %r 的布尔值 %r 无法识别（保留原值）",
                                    self.name, k, v)
                        continue
                    v = parsed
                elif t == "str":
                    choices = spec.get("choices") or []
                    if choices and str(v) not in choices:
                        self.param_warnings.append(
                            f"参数 {k!r} 的取值 {v!r} 不在允许集合 {choices}（已忽略）")
                        # 2026-10-22：原先只记 param_warnings、**不打日志** ⇒ 用户设错值
                        # （例：ai_trader 的 mode 传 "ai_light"，而合法值是
                        # light/trend/grid/martin）时**界面无任何提示**，实际跑的是默认值。
                        # 这正是仓库自己定义的 B5 红线「不许静默失败」的漏网分支
                        # （未知键分支有 log.warning，choices 分支没有）。补齐。
                        log.warning(
                            "[strategy] %s 参数 %r 的取值 %r 不在允许集合 %s（已忽略，实际未生效）",
                            self.name, k, v, choices)
                        continue
                    v = str(v)
                if t == "float" and v != v:      # NaN：钳制会把它悄悄留在参数里
                    self.param_warnings.append(f"参数 {k!r} 为 NaN，已忽略")
                    continue
                lo, hi = spec.get("min"), spec.get("max")
                raw = v
                if lo is not None:
                    v = max(lo, v)
                if hi is not None:
                    v = min(hi, v)
                if v != raw:
                    self.param_warnings.append(f"参数 {k!r} 的取值 {raw!r} 越界，已钳制为 {v!r}")
                self.params[k] = v
            except (TypeError, ValueError, ArithmeticError) as e:
                # ArithmeticError 覆盖 OverflowError：inf 传入 int 字段会在这里被拦下，
                # 而不是冒泡出去打断整条设计流程
                self.param_warnings.append(f"参数 {k!r} 的值 {v!r} 无法解析（{e}），已保留原值")
                log.warning("[strategy] %s 参数 %r 的值 %r 无法解析：%s", self.name, k, v, e)
                continue
        self._apply_param_constraints()
        return dict(self.params)

    def _separate_equal(self, small_k: str, big_k: str, a: Any, b: Any):
        """等值顺序约束的纠正：把 `big_k` 抬到 `small_k + 1`（或反过来降一格）。

        返回纠正后的 `(small 值, big 值)`；无法按 schema 纠正时返回 None。
        仅对**整数值**参数生效（周期/根数这类离散参数才有"下一格"的语义）；
        浮点比值没有天然的下一格，硬凑一个 epsilon 只会制造新的魔法数，
        故交给密度门兜底（见 `_apply_param_constraints` 的告警分支）。
        注意：本方法在 `update_params` 的 clamp **之后**执行，故边界要自己守。
        """
        try:
            va, vb = float(a), float(b)
        except (TypeError, ValueError):
            return None
        if not (va.is_integer() and vb.is_integer()):
            return None
        schema = getattr(self, "param_schema", None) or {}
        big_max = (schema.get(big_k) or {}).get("max")
        small_min = (schema.get(small_k) or {}).get("min")
        if big_max is None or va + 1 <= float(big_max):
            return int(va), int(va) + 1
        if small_min is None or vb - 1 >= float(small_min):
            return int(vb) - 1, int(vb)
        return None

    def _apply_param_constraints(self) -> None:
        """执行跨字段约束：违反时**纠正并记录**（不静默改写、也不让坏参数流下去）。

        约束语义是 `small_k` **严格小于** `big_k`（如"快线周期必须小于慢线周期"）。
        顺序类约束被违反时唯一合理的修法是取反，故一律用"交换"纠正；
        纠正结果写进 `param_warnings`，界面/接口可如实展示，调用方也能据此让 AI 重新设计。

        R3（本轮）：**等值也算违反**。此前实现是 `if float(a) <= float(b): continue`，
        把等值当成合法 —— 而 `fast == slow` 时两条均线恒相同、永不交叉 ⇒ 策略**永不出信号**。
        实测密度门：`fast=slow=20` → **0 笔**（被拒），`fast=20/slow=21` → 54 笔（通过）。
        AI 很容易给出"两条都填 20"这种配置，白烧一整轮设计。等值时交换是无操作，
        故改为按 schema 抬/降一格（`_separate_equal`）；连这个也做不到时
        **只告警不改写**，让密度门兜底而不是硬凑一个值。
        """
        for small_k, big_k, desc in self.param_constraints:
            a, b = self.params.get(small_k), self.params.get(big_k)
            if a is None or b is None:
                continue
            try:
                fa, fb = float(a), float(b)
            except (TypeError, ValueError):
                continue
            if fa < fb:
                continue
            if fa > fb:
                self.params[small_k], self.params[big_k] = b, a
                new_a, new_b = b, a
            else:
                pair = self._separate_equal(small_k, big_k, a, b)
                if pair is None:
                    msg = (f"{desc}：收到 {small_k}={a!r}/{big_k}={b!r} **两者相等**，"
                           f"该配置永不产生信号，且无法按 schema 自动纠正"
                           f"（请给出更小的 {small_k} 或更大的 {big_k}）")
                    if msg not in self.param_warnings:
                        self.param_warnings.append(msg)
                    log.warning("[strategy] %s %s", self.name, msg)
                    continue
                new_a, new_b = pair
                self.params[small_k], self.params[big_k] = pair
            self.param_warnings.append(
                f"{desc}：收到 {small_k}={a!r}/{big_k}={b!r}，已自动纠正为 "
                f"{small_k}={new_a!r}/{big_k}={new_b!r}")
            log.warning("[strategy] %s 参数违反语义约束（%s）：%s=%r/%s=%r → 已纠正为 %s=%r/%s=%r",
                        self.name, desc, small_k, a, big_k, b, small_k, new_a, big_k, new_b)


    def reset(self) -> None:
        """回测/重启时重置内部状态。"""
        pass

    @abstractmethod
    def on_candle(self, ctx: dict[str, Any]) -> Optional[Signal]:
        """处理一根新K线，返回信号（可空）。"""

    def on_fill(self, symbol: str, side: str, price: float) -> None:
        """成交回调（用于记录入场价等状态）。"""

    def protective_levels(self, ctx: dict[str, Any]) -> Optional[dict]:
        """返回当前持仓的触价保护位：{"stop": 价格, "take_profit": 价格} 或 None。

        P0-1 intrabar 止损/止盈建模：回测撮合内核拿到该保护位后，会用K线的
        high/low 判断盘中是否触及并在触价位成交（而非仅收盘价判断），
        使回测/纸面/实盘的止损口径一致（实盘 protective stop 本就是触价单）。
        默认返回 None（策略内部自行处理止损止盈，回测维持旧行为）。
        """
        return None
