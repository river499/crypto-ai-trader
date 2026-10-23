"""ccxt REST 封装：读写权限分离（public 行情 / private 交易），支持代理。"""
import logging
from typing import Any, Optional

from config.settings import ccxt_async_proxy_cfg, settings

log = logging.getLogger(__name__)


class ExchangeManager:
    """统一封装 Binance / OKX / Bybit / Bitget 等 ccxt 支持的交易所。

    - public client: 无密钥，只做行情
    - private client: 带密钥，做账户/下单/撤单
    - 自动注入本地代理（OKX / Bitget 等海外交易所网络受限时仍可连接）
    """

    def __init__(self, exchange_id: str, timeout_ms: int = 10000) -> None:
        self.exchange_id = exchange_id
        self._public: Any = None
        self._private: Any = None
        self._proxy = settings.resolved_proxy or None
        self._timeout_ms = timeout_ms

    def _client_cfg(self, **extra: Any) -> dict[str, Any]:
        cfg: dict[str, Any] = {"enableRateLimit": True, "timeout": self._timeout_ms}
        # 代理按协议分流（2026-09-27）：http/https → aiohttp_proxy；socks → socksProxy。
        # 此前一律塞 aiohttp_proxy，socks 时 aiohttp 直接报 WinError 64 ⇒ 交易所测试 502。
        cfg.update(ccxt_async_proxy_cfg(self._proxy))
        cfg.update(extra)
        return cfg

    async def start(self, api_key: str = "", secret: str = "", password: str = "",
                    load_markets: bool = True, testnet: bool = False) -> None:
        """初始化客户端。load_markets=False 用于只拉钱包/余额的场景（跳过市场加载，更快）。

        testnet=True 时对所有已建客户端调用 ccxt set_sandbox_mode(True)：
        - 实盘就绪验证（GAP-02）：在交易所 sandbox/testnet 上演练真实订单生命周期，
          不碰真实资金；
        - 不支持 sandbox 的交易所显式报错，避免"以为在沙箱实际打真单"。
        """
        import ccxt.async_support as ccxt
        if not hasattr(ccxt, self.exchange_id):
            raise ValueError(f"不支持的交易所: {self.exchange_id}")
        self._public = getattr(ccxt, self.exchange_id)(self._client_cfg())
        if testnet:
            try:
                self._public.set_sandbox_mode(True)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"{self.exchange_id} 不支持 testnet/sandbox: {e}") from e
        if load_markets:
            await self._public.load_markets()
        log.info("[%s] public client 就绪%s%s", self.exchange_id,
                 f"（代理 {self._proxy}）" if self._proxy else "",
                 "（testnet/sandbox）" if testnet else "")
        if api_key:
            cfg = self._client_cfg(apiKey=api_key, secret=secret)
            if password:
                cfg["password"] = password
            self._private = getattr(ccxt, self.exchange_id)(cfg)
            if testnet:
                try:
                    self._private.set_sandbox_mode(True)
                except Exception as e:  # noqa: BLE001
                    raise RuntimeError(f"{self.exchange_id} 不支持 testnet/sandbox（private）: {e}") from e
            if load_markets:
                await self._private.load_markets()
            log.info("[%s] private client 就绪（已注入密钥，绝不写日志%s）", self.exchange_id,
                     "，testnet/sandbox" if testnet else "")

    @property
    def has_private(self) -> bool:
        return self._private is not None

    async def close(self) -> None:
        for c in (self._public, self._private):
            if c is not None:
                try:
                    await c.close()
                except Exception:  # noqa: BLE001
                    pass

    # ---------- 行情（public） ----------
    async def fetch_ticker(self, symbol: str) -> dict:
        return await self._public.fetch_ticker(symbol)

    async def fetch_ohlcv(self, symbol: str, timeframe: str = "1h", since: Optional[int] = None, limit: int = 500) -> list:
        return await self._public.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)

    # ---------- 交易（private） ----------
    def _require_private(self) -> Any:
        if self._private is None:
            raise RuntimeError("未配置交易密钥（只读模式）")
        return self._private

    async def fetch_balance(self) -> dict:
        return await self._require_private().fetch_balance()

    async def create_order(self, symbol: str, otype: str, side: str, amount: float,
                           price: Optional[float] = None, params: Optional[dict] = None) -> dict:
        return await self._require_private().create_order(symbol, otype, side, amount, price, params or {})

    async def cancel_order(self, order_id: str, symbol: str) -> dict:
        return await self._require_private().cancel_order(order_id, symbol)

    async def fetch_order(self, order_id: str, symbol: str) -> dict:
        return await self._require_private().fetch_order(order_id, symbol)

    async def fetch_open_orders(self, symbol: Optional[str] = None) -> list:
        return await self._require_private().fetch_open_orders(symbol)

    async def fetch_order_book(self, symbol: str, limit: int = 20) -> dict:
        """取订单簿（诊断"挂单是否真在盘口里"时必需）。

        2026-10-23 实盘调试发现：``fetch_order`` 显示 status=open 并不代表
        订单**能被撮合**（价格不符合 tick size 时它会一直 open 但永不成交）。
        ⇒ 必须直接看订单簿里有没有自己的价位。
        """
        return await self._require_private().fetch_order_book(symbol, limit)

    async def fetch_positions(self, symbols: Optional[list] = None) -> list:
        return await self._require_private().fetch_positions(symbols)

    # ---------- 合约（swap）路由（2026-10：OKX 合约账户支持） ----------
    @staticmethod
    def to_swap_symbol(symbol: str) -> str:
        """现货 symbol (BTC/USDT) → 永续合约 symbol (BTC/USDT:USDT)。

        ccxt 约定：swap 用冒号后缀结算币（USDT-M → :USDT）。
        """
        s = symbol.strip()
        if ":" in s:
            return s  # 已是合约格式
        base, _, quote = s.partition("/")
        if not base or not quote:
            raise ValueError(f"非法 symbol: {symbol!r}")
        return f"{base}/{quote}:{quote}"

    @staticmethod
    def from_swap_symbol(symbol: str) -> str:
        """永续合约 symbol → 现货 symbol（去 :USDT 后缀）。"""
        return symbol.split(":")[0] if ":" in symbol else symbol

    async def set_leverage(self, leverage: int, symbol: str,
                           params: Optional[dict] = None) -> dict:
        """设置合约杠杆（OKX：tdMode=cross/isolated 通过 params.）

        params 可传 {"tdMode": "cross"} 或 {"tdMode": "isolated"},
        marginMode 由客户端配置（ccxt okx 也接受 marginMode）。
        """
        swap_sym = self.to_swap_symbol(symbol)
        p = dict(params or {})
        p.setdefault("tdMode", "isolated")
        return await self._require_private().set_leverage(leverage, swap_sym, p)

    async def contract_size(self, symbol: str) -> float:
        """每张合约对应的**基础币数量**（OKX BTC-USDT-SWAP=0.01，Binance=1）。

        2026-10-20 互联修复（P0 量纲）：ccxt 的 swap 下单 mount 单位是"张"，
        而本程序内部（账本/风控/保证金/强平价）一律按**基础币数量**。
        不换算会让 OKX 实际名义额只有本地的 1/contractSize（BTC 差 100 倍），
        且账本记成"张"后持仓/保证金/强平价全部失真。
        """
        swap_sym = self.to_swap_symbol(symbol)
        cache = getattr(self, "_contract_size_cache", None)
        if cache is None:
            cache = {}
            self._contract_size_cache = cache
        if swap_sym in cache:
            return cache[swap_sym]
        cs = 1.0
        mkt = None
        try:
            ex = self._require_private()
            markets = getattr(ex, "markets", None) or {}
            mkt = markets.get(swap_sym)
            if not mkt:
                try:
                    await ex.load_markets()
                    mkt = (getattr(ex, "markets", None) or {}).get(swap_sym)
                except Exception as e:  # noqa: BLE001
                    log.warning("[exchange] %s load_markets 失败（按 1 张=1 币处理）: %s", swap_sym, e)
            raw = (mkt or {}).get("contractSize")
            if isinstance(raw, (int, float)) and float(raw) > 0:
                cs = float(raw)
            else:
                log.warning("[exchange] %s 缺少 contractSize 元数据，按 1 处理（需人工核对）", swap_sym)
        except Exception as e:  # noqa: BLE001
            log.warning("[exchange] 读取 %s contractSize 失败（按 1）: %s", swap_sym, e)
        cache[swap_sym] = cs
        return cs

    async def base_to_contracts(self, symbol: str, amount_base: float) -> float:
        """基础币数量 → 张数（交易所精度对齐；不足最小单位返回 0）。"""
        cs = await self.contract_size(symbol)
        contracts = float(amount_base) / cs if cs > 0 else float(amount_base)
        swap_sym = self.to_swap_symbol(symbol)
        try:
            contracts = float(self._require_private().amount_to_precision(swap_sym, contracts))
        except Exception:  # noqa: BLE001
            contracts = round(contracts, 8)
        return max(contracts, 0.0)

    async def create_contract_order(self, symbol: str, otype: str, side: str,
                                    amount: float, price: Optional[float] = None,
                                    reduce_only: bool = False,
                                    params: Optional[dict] = None) -> dict:
        """合约下单（swap symbol + tdMode + 可选 reduceOnly 平仓单）。

        - symbol 自动转 swap 格式（BTC/USDT → BTC/USDT:USDT）
        - params 默认注入 tdMode（isolated）；reduce_only=True 时加 reduceOnly
        - 与既有 create_order 分离：现货路径不受影响
        """
        swap_sym = self.to_swap_symbol(symbol)
        p = dict(params or {})
        p.setdefault("tdMode", "isolated")
        if reduce_only:
            p.setdefault("reduceOnly", True)
        # 2026-10-20 量纲修复：内部单位=基础币，交易所单位=张
        contracts = await self.base_to_contracts(symbol, amount)
        if contracts <= 0:
            log.error("[exchange] 合约下单张数不足最小单位，已拒绝：%s base=%s", symbol, amount)
            return {}
        ex = self._require_private()
        order = await ex.create_order(swap_sym, otype, side, contracts, price, p)
        # 回写为基础币数量，保证调用方账本/风控口径不变（否则 _live_signed 记成张）
        if isinstance(order, dict):
            order.setdefault("amount_contracts", contracts)
            order["amount"] = float(amount)
        return order

    async def fetch_contract_balance(self, params: Optional[dict] = None) -> dict:
        """合约账户余额（OKX 需 instType=SWAP 区分现货/合约权益）。"""
        p = dict(params or {})
        # OKX：fetch_balance 默认返回现货；合约要传 instType 或通过统一接口
        if self.exchange_id == "okx":
            try:
                return await self._require_private().private_get_account_balance(p)
            except Exception:  # noqa: BLE001  # 回退统一 fetch_balance
                pass
        return await self.fetch_balance()

    async def fetch_algo_open_orders(self, symbol: Optional[str] = None) -> list:
        """条件单/算法单（OKX 的 trigger/conditional/oco 等）——ccxt 统一 `fetch_open_orders`
        **不包含**它们（实测：OKX 兜底止损挂单成功但 `fetch_open_orders` 返回 0 条）。

        影响：`ProtectiveStopManager.adopt()` 重启收养、`_reconcile_once()` 对账都会
        误判“止损单不存在” → 重复挂单/裸奔窗口。此方法把 algo 挂单补进可见范围。

        其他交易所无对应实现时返回 []（不影响既有路径）。
        """
        if self.exchange_id != "okx" or self._private is None:
            return []
        out: list = []
        for ot in ("trigger", "conditional", "oco"):
            try:
                r = await self._private.private_get_trade_orders_algo_pending(
                    {"instType": "SPOT", "ordType": ot})
            except Exception as e:  # noqa: BLE001  # 单个 ordType 不支持不影响其它
                # 2026-10-19 P1 修复：升为 warning —— 静默失败会让收养/对账误判
                # "无存量止损" → 重启后重复挂单（双重卖出）。
                log.warning("[%s] algo 挂单查询失败 ordType=%s: %s", self.exchange_id, ot, e)
                continue
            for it in (r or {}).get("data") or []:
                inst = str(it.get("instId") or "")
                sym = inst.replace("-", "/") if inst else ""
                if symbol and sym and sym != symbol:
                    continue
                out.append({
                    "id": str(it.get("algoId") or ""),
                    "clientOrderId": it.get("algoClOrdId") or it.get("clOrdId") or "",
                    "symbol": sym, "side": it.get("side"),
                    "amount": float(it.get("sz") or 0.0), "remaining": float(it.get("sz") or 0.0),
                    "status": "open", "type": "trigger",
                    "triggerPrice": it.get("slTriggerPx") or it.get("triggerPx") or "",
                    "info": it,
                })
        return out

    # ---------- 市场规格（下单前精度截断 / 最小名义额校验用） ----------
    def _spec_client(self) -> Any:
        client = self._private or self._public
        if client is None:
            raise RuntimeError("交易所客户端未初始化")
        return client

    def market(self, symbol: str) -> dict:
        """ccxt 市场规格（含 precision/limits）；未 load_markets 或未知 symbol 会抛错。"""
        return self._spec_client().market(symbol)

    def amount_to_precision(self, symbol: str, amount: float) -> str:
        return self._spec_client().amount_to_precision(symbol, amount)

    def price_to_precision(self, symbol: str, price: float) -> str:
        return self._spec_client().price_to_precision(symbol, price)
