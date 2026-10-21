"""闪崩冷却锁改为按标的（2026-10-21，用户批准）。

修复前：`_flash_cooldown_until` 是**全局单闸** —— BTC 真闪崩会把 ETH 的新开仓一起
暂停 30 分钟。检测已按标的隔离（B-13），锁却是全局的，两者自相矛盾：
多标的组合里"一个标的出事，全部停摆"，且没有任何提示说明是哪个标的拖累的。
"""
import time


from engine.risk import RiskManager


class _FakeDB:
    def __init__(self):
        self.kv = {}

    async def kv_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_set(self, key, value):
        self.kv[key] = value

    async def kv_json_get(self, key, default=None):
        return self.kv.get(key, default)

    async def kv_json_set(self, key, value, is_secret=False):
        self.kv[key] = value

    async def kv_get_secret(self, key, default=""):
        return self.kv.get(key, default)


def _rm():
    return RiskManager(_FakeDB(), leverage=1.0)


def test_arm_only_locks_triggering_symbol():
    rm = _rm()
    rm._arm_flash_cooldown({"flash_cooldown_minutes": 30}, "BTC/USDT")
    assert rm._flash_until("BTC/USDT") > time.time()
    assert rm._flash_until("ETH/USDT") <= time.time(), \
        "ETH 不应被 BTC 的闪崩连带熔断（修复前全局锁会一起停摆）"


def test_guard_blocks_only_affected_symbol():
    rm = _rm()
    rm._arm_flash_cooldown({"flash_cooldown_minutes": 30}, "BTC/USDT")
    # 直接调 guard：ETH 应放行（返回 None），BTC 应被拦
    import asyncio

    async def _run():
        eth = await rm._flash_guard(False, {"flash_min_samples": 999}, "ETH/USDT")
        btc = await rm._flash_guard(False, {"flash_min_samples": 999}, "BTC/USDT")
        return eth, btc

    eth_reason, btc_reason = asyncio.run(_run())
    assert eth_reason is None
    assert btc_reason and "冷却中" in btc_reason and "BTC/USDT" in btc_reason, \
        "拦截原因必须点明是哪个标的"


def test_closing_orders_never_blocked():
    rm = _rm()
    rm._arm_flash_cooldown({"flash_cooldown_minutes": 30}, "BTC/USDT")
    import asyncio

    async def _run():
        return await rm._flash_guard(True, {"flash_min_samples": 999}, "BTC/USDT")

    assert asyncio.run(_run()) is None, "平仓必须永远豁免冷却（否则最需要平仓时平不掉）"


def test_legacy_scalar_kv_applies_to_all_symbols():
    """升级兼容：旧 KV 只有全局标量时，恢复后仍对全部标的生效（不静默吞掉熔断）。"""
    rm = _rm()
    rm._flash_cooldown_until = time.time() + 600
    rm._flash_cooldown_by_symbol["*"] = rm._flash_cooldown_until
    assert rm._flash_until("BTC/USDT") > time.time()
    assert rm._flash_until("ETH/USDT") > time.time()


def test_per_symbol_state_persisted_and_restored():
    import asyncio

    db = _FakeDB()                       # 同一份 KV 才代表"同一个 DB 的两次启动"
    rm = RiskManager(db, leverage=1.0)
    rm._arm_flash_cooldown({"flash_cooldown_minutes": 30}, "BTC/USDT")
    asyncio.run(rm.persist_state())
    raw = asyncio.run(db.kv_json_get("risk_state") or {})
    assert "flash_cooldown_by_symbol" in raw, "按标的冷却必须落库（否则重启即丢）"
    assert "BTC/USDT" in raw["flash_cooldown_by_symbol"]

    rm2 = RiskManager(db, leverage=1.0)  # 模拟重启：新实例 + 同一 KV
    asyncio.run(rm2.restore_state())
    assert rm2._flash_until("BTC/USDT") > time.time()
    assert rm2._flash_until("ETH/USDT") <= time.time(), "恢复后仍不得牵连其它标的"


def test_cooldown_status_reports_latest_expiry():
    rm = _rm()
    rm._arm_flash_cooldown({"flash_cooldown_minutes": 1}, "BTC/USDT")
    rm._arm_flash_cooldown({"flash_cooldown_minutes": 5}, "ETH/USDT")
    st = rm.cooldown_status()
    assert st["flash_remaining_sec"] > 200, "对外展示取最晚解冻（≈5 分钟）"
