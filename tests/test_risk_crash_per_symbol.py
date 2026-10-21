"""B-13 回归：闪崩保护的价格序列必须**按标的隔离**。

缺陷（修复前 engine/risk.py:96 / 408-422 / 424-436）：
    `_price_history` 是一条**全局单序列**，`_add_price_sample(price)` 不区分标的。
    多标的（`engine_symbols: [BTC/USDT, ETH/USDT]`）的价位交替入样，
    BTC 60000 与 ETH 3000 混在同一条序列里 → 5min 涨跌幅、24h 跌幅、
    已实现波动全部被污染 → 误判"闪崩" → 触发约 30 分钟熔断锁，多标的一起停机。

修复：`_price_history_by_symbol: dict[symbol, list]`，每条序列各自 48h 保留 +
5s 节流（与旧单序列口径一致）；闪崩/24h 跌幅/已实现波动只读本标的的序列。
阈值、窗口、冷却时长与公有方法签名不变。

本文件覆盖：
1. 单标的闪崩仍能触发（行为不变）
2. 两个标的价位交替喂入时**不得**误判闪崩（修复核心；并验证这套数据确实
   足以让旧"合并单序列"逻辑误触发，避免测试变成空转）
3. 熔断锁定/解除的时长语义不变（含平仓豁免、自定义小数分钟）
4. 24h 跌幅同样按标的隔离
5. 每标的价格序列的保留期/内存上限口径不变
"""
import asyncio
import bisect
import time

from engine.risk import RiskManager
from strategies.base import Signal


class FakeDB:
    """内存 KV，模拟 Database 的 kv 接口（无需真 SQLite）。"""

    def __init__(self):
        self.kv = {}

    async def kv_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value, is_secret=False):
        self.kv[key] = value

    async def kv_json_get(self, key, default=None):
        import json
        raw = self.kv.get(key)
        if raw is None:
            return default
        return json.loads(raw)

    async def kv_json_set(self, key, value):
        import json
        self.kv[key] = json.dumps(value, ensure_ascii=False)


def make_rm() -> RiskManager:
    return RiskManager(FakeDB())


def seed(rm: RiskManager, symbol: str, points: list[tuple[float, float]]) -> None:
    """把 (ts, price) 直接写入该标的的价格序列（测试构造历史用）。

    `_price_series` 是价格样本的单一真源入口（B-13），按标的分桶。
    """
    series = rm._price_series(symbol)
    series.clear()
    series.extend(points)


def ramp(end_ts: float, span_sec: float, n: int, start: float, end: float):
    """生成 n 个样本：时间 [end_ts-span_sec, end_ts]，价格 start → end 线性。"""
    return [(end_ts - span_sec + span_sec * i / max(n - 1, 1),
             start + (end - start) * i / max(n - 1, 1)) for i in range(n)]


def buy(symbol: str, qty: float = 0.2) -> Signal:
    return Signal(symbol, "buy", qty=qty)


# ---------------- 1) 单标的闪崩仍触发（行为不变） ----------------

def test_single_symbol_flash_crash_still_triggers():
    """单标的 5 分钟跌 16% ≥ 阈值 10%：仍须判闪崩（修复不改判定语义）。"""
    rm = make_rm()
    now = time.time()
    seed(rm, "BTC/USDT", ramp(now - 60, 240, 5, 100.0, 100.0))

    reason = rm._check_flash_crash({"flash_crash_5min_drop_pct": 0.10})
    assert reason is None, f"注入新价前不应判闪崩（序列末值仍是 100）: {reason}"

    async def run():
        return await rm.check(buy("BTC/USDT"), 84.0, 10_000.0, 0.0, 0.0, [], None)

    ok, why = asyncio.run(run())
    assert not ok, "单标的 5 分钟跌 16% 应判闪崩并拦截"
    assert "闪崩检测" in why, f"原因应含 闪崩检测，实际: {why}"
    assert rm._flash_cooldown_until > time.time(), "应武装闪崩冷却"

    # 阈值以下不误报（84 → 96 只跌 4%）
    rm2 = make_rm()
    seed(rm2, "BTC/USDT", ramp(time.time() - 60, 240, 5, 100.0, 100.0))

    async def run2():
        return await rm2.check(buy("BTC/USDT"), 96.0, 10_000.0, 0.0, 0.0, [], None)

    ok2, why2 = asyncio.run(run2())
    assert ok2, f"5 分钟跌 4% 不应触发闪崩，实际: {why2}"
    assert rm2._flash_cooldown_until <= time.time(), "不应武装冷却"


# ---------------- 2) 多标的交替喂入不得误判（修复核心） ----------------

def _interleaved_prices(now: float):
    """两个标的价位交替（BTC ~60000 / ETH ~3000），时间交错在同一 5 分钟窗口内。"""
    btc = [60000.0] * 5
    eth = [3000.0] * 5
    btc_pts, eth_pts = [], []
    for i in range(5):
        t = now - 300 + i * 60
        btc_pts.append((t, btc[i]))
        eth_pts.append((t + 1.0, eth[i]))      # 两个标的的样本紧邻（旧实现里就是这种交替）
    return btc_pts, eth_pts


def test_interleaved_symbols_do_not_falsely_trigger_crash():
    """BTC 60000 与 ETH 3000 交替入样：两个标的都不得判闪崩（修复核心）。"""
    rm = make_rm()
    now = time.time()
    btc_pts, eth_pts = _interleaved_prices(now)
    seed(rm, "BTC/USDT", btc_pts)
    seed(rm, "ETH/USDT", eth_pts)

    assert rm._check_flash_crash({}, "BTC/USDT") is None
    assert rm._check_flash_crash({}, "ETH/USDT") is None

    async def run():
        # 依次喂入两个标的的当前价（各推进一次 check）
        r1 = await rm.check(buy("BTC/USDT", 0.001), 60000.0, 10_000.0, 0.0, 0.0, [], None)
        r2 = await rm.check(buy("ETH/USDT"), 3000.0, 10_000.0, 0.0, 0.0, [], None)
        return r1, r2

    (ok1, why1), (ok2, why2) = asyncio.run(run())
    assert ok1, f"BTC 自身价格平稳，不得被判闪崩，实际: {why1}"
    assert ok2, f"ETH 自身价格平稳，不得被判闪崩，实际: {why2}"
    assert rm._flash_cooldown_until <= time.time(), "不得因此武装闪崩冷却"


def test_merged_single_series_would_have_falsely_triggered():
    """对照：同样的数据若按旧实现合并成**一条**序列，必然误判闪崩（防空转断言）。

    证明上面的用例对缺陷是敏感的——修复前 `_add_price_sample` 只认 price，
    60000 与 3000 相邻 ⇒ 计算出 -95% 的"跌幅"。
    """
    now = time.time()
    btc_pts, eth_pts = _interleaved_prices(now)
    merged = sorted(btc_pts + eth_pts, key=lambda x: x[0])
    cutoff_5m = now - 300
    idx = bisect.bisect_right(merged, cutoff_5m, key=lambda x: x[0])
    assert 0 < idx < len(merged)
    drop = (merged[idx - 1][1] - merged[-1][1]) / merged[idx - 1][1]
    assert drop >= 0.10, (
        f"这套交替数据在合并单序列下应产生 ≥10% 的假跌幅（实际 {drop:.1%}），"
        "否则本文件的隔离用例测不出缺陷")


# ---------------- 3) 熔断锁定/解除的时长语义不变 ----------------

def test_flash_cooldown_duration_and_release_semantics():
    """锁定时长 = flash_cooldown_minutes（默认 30 分钟）；冷却中拦新开仓、放行平仓。"""
    rm = make_rm()
    now = time.time()
    seed(rm, "BTC/USDT", ramp(now - 60, 240, 5, 100.0, 100.0))

    async def crash():
        return await rm.check(buy("BTC/USDT"), 84.0, 10_000.0, 0.0, 0.0, [], None)

    ok, why = asyncio.run(crash())
    assert not ok and "闪崩检测" in why, why
    lock_left = rm._flash_cooldown_until - time.time()
    assert 29 * 60 < lock_left <= 30 * 60, f"默认应锁 30 分钟，实际剩余 {lock_left:.0f}s"

    async def in_lock():
        new_open = await rm.check(buy("BTC/USDT"), 84.0, 10_000.0, 0.0, 0.0, [], None)
        # 平仓（sell 且有持仓）豁免：止损单必须能走
        closing = await rm.check(Signal("BTC/USDT", "sell", qty=0.2), 84.0, 0.0, 1_000.0,
                                 0.0, [], 100.0)
        return new_open, closing

    (ok_open, why_open), (ok_close, why_close) = asyncio.run(in_lock())
    assert not ok_open and "闪崩冷却中" in why_open, why_open
    assert ok_close, f"冷却中平仓必须放行，实际: {why_close}"

    # 解除：冷却到期后（序列已平稳，不再满足 5min 跌幅）应恢复放行
    seed(rm, "BTC/USDT", ramp(time.time() - 60, 240, 5, 84.0, 84.0))
    # 2026-10-21：冷却锁已改为按标的存储，模拟"到期"必须清两项（否则仍按字典拦截）
    rm._flash_cooldown_by_symbol.clear()
    rm._flash_cooldown_until = time.time() - 1

    async def after():
        return await rm.check(buy("BTC/USDT"), 84.0, 10_000.0, 0.0, 0.0, [], None)

    ok3, why3 = asyncio.run(after())
    assert ok3, f"冷却到期且价格平稳后应恢复交易，实际: {why3}"
    assert rm._flash_cooldown_until <= time.time()


def test_fractional_cooldown_minutes_preserved():
    """小数冷却分钟不得被截断（0.5 分钟 = 30s，不是 0s）。"""
    rm = make_rm()
    now = time.time()
    seed(rm, "BTC/USDT", ramp(now - 60, 240, 5, 100.0, 100.0))

    async def run():
        await rm.update_rules({"flash_cooldown_minutes": 0.5})
        return await rm.check(buy("BTC/USDT"), 84.0, 10_000.0, 0.0, 0.0, [], None)

    ok, why = asyncio.run(run())
    assert not ok and "0.5 分钟冷却" in why, why
    lock_left = rm._flash_cooldown_until - time.time()
    assert 25 < lock_left <= 30, f"0.5 分钟应为 30 秒，实际剩余 {lock_left:.1f}s"


# ---------------- 4) 24h 跌幅同样按标的隔离 ----------------

def test_24h_drop_guard_is_per_symbol():
    """BTC 3 小时跌 30% 触发 24h 冷却；同期走平的 ETH 不得被牵连。"""
    rm = make_rm()
    now = time.time()
    seed(rm, "BTC/USDT", ramp(now, 3 * 3600, 10, 60000.0, 42000.0))
    seed(rm, "ETH/USDT", ramp(now, 3 * 3600, 10, 3000.0, 3000.0))

    async def run():
        eth = await rm.check(buy("ETH/USDT"), 3000.0, 10_000.0, 0.0, 0.0, [], None)
        btc = await rm.check(buy("BTC/USDT", 0.1), 42000.0, 10_000.0, 0.0, 0.0, [], None)
        return eth, btc

    (ok_eth, why_eth), (ok_btc, why_btc) = asyncio.run(run())
    assert ok_eth, f"ETH 自身走平，不得因 BTC 暴跌被拦，实际: {why_eth}"
    assert not ok_btc, "BTC 3 小时跌 30% 应触发 24h 跌幅冷却"
    assert "24小时跌幅" in why_btc, f"原因应含 24小时跌幅，实际: {why_btc}"


# ---------------- 5) 保留期/内存口径不变（按标的各自 48h） ----------------

def test_price_series_pruned_per_symbol_48h():
    """每条序列各自保留 48h：过期样本被头切，且不波及其他标的。"""
    rm = make_rm()
    now = time.time()
    series = rm._price_series("BTC/USDT")
    series.append((now - 49 * 3600, 100.0))     # 超过 48h，应被裁掉
    rm._price_series("ETH/USDT").append((now - 49 * 3600, 3000.0))
    rm._price_series("ETH/USDT").append((now - 50 * 3600, 3000.0))
    eth_before = list(rm._price_series("ETH/USDT"))

    rm._add_price_sample(60000.0, "BTC/USDT")
    assert [p for _t, p in rm._price_series("BTC/USDT")] == [60000.0], \
        f"BTC 序列应只剩新样本，实际: {rm._price_series('BTC/USDT')}"
    assert rm._price_series("ETH/USDT") == eth_before, "ETH 序列不得被 BTC 采样影响"


def test_unnamed_samples_never_mix_with_symbol_series():
    """无 symbol 的旧调用（engine._on_ticker 只传 price）走独立序列，不污染标的桶。"""
    rm = make_rm()
    rm._add_price_sample(60000.0)               # 未标注
    assert rm._price_series("ETH/USDT") == [], "未标注样本不得进入 ETH 桶"
    assert rm._check_flash_crash({}, "ETH/USDT") is None

    rm._add_price_sample(3000.0, "ETH/USDT")
    assert [p for _t, p in rm._price_series("ETH/USDT")] == [3000.0]
    assert [p for _t, p in rm._price_history] == [60000.0]
