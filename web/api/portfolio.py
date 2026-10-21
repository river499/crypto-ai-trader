"""钱包余额与持仓。

- 纸面模式：返回本地模拟账户
- 实盘模式：即使引擎未启动，也动态连接交易所 API 返回真实钱包数据
"""
import asyncio
import logging

from fastapi import APIRouter, Depends

from config.settings import settings
from web.deps import get_db, get_engine

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])

# 实盘钱包缓存（5 秒）：避免前端轮询时反复连交易所
_live_cache: dict = {"ts": 0.0, "data": None}
_live_cache_lock = asyncio.Lock()

# 2026-10 占用优化专项：**失败也要负缓存**。
# 原实现只缓存成功结果，前端仪表盘每 5s 轮询 /portfolio/summary，交易所不可达
# （无代理/被墙/节点抖动）时每次都要重做 socket 探测（~1s）+ 瞬时错误退避重试
# （0.6s）——实测单次 1.6~4.3s，等于持续 5s 一次的无效网络与 CPU 开销、日志刷屏。
# 负缓存 15s：把探测频率从 12 次/分降到 4 次/分；同时不至于长期掩盖网络恢复
# （错误横幅本就在展示，恢复后 ≤15s 自动转正常）。成功仍沿用 5s（原行为）。
_LIVE_OK_TTL = 5.0
_LIVE_ERR_TTL = 15.0

# 瞬时网络错误的重试退避（秒）。测试置 0；实测节点首连偶发 Host unreachable。
_RETRY_BACKOFF = 0.6

_NET_ERR_MARKERS = ("timeout", "unreachable", "connection", "proxy", "network",
                    "ssleof", "reset", "temporarily", "host down", "eof")


# ---------------------------------------------------------------------------
# B-14（2026-10-21）：summary 与引擎/风控**同一口径**
#
# 历史问题（本文件的实盘分支 + engine/portfolio.py 的展示口径）：
#   ① 实盘持仓从交易所**现货余额**推出来——做空时 base total 恒为 0 ⇒ 整个空头
#      在资产页/浮亏里消失（同一时刻风控却按 order_manager 的带符号账本判空头）；
#   ② `unrealized_pnl` 在实盘分支恒为 0（`avg_price=0` 硬编码）；
#   ③ 纸面分支的成本基准用 `PaperAccount.avg_price()`——该函数只看多头 FIFO `lots`，
#      空头的成本恒为 0.0 ⇒ 浮盈被算成 `(price-0)*qty = -市值`（实测：0.1 BTC 空头
#      在 45000 时应为 +500，旧口径给出 -4500）；
#   ④ equity 出现过三套式子：风控 `cash+position_value`（engine/risk.py:584）、
#      实盘引擎 `报价币total+带符号市值`（engine/trading_engine.py:908）、
#      本文件实盘分支 `USDT余额+现货市值`（portfolio.py:220）。
#
# 现在的口径（全部复用引擎既有函数/账本，不新增公式）：
#   持仓 = 引擎账本（纸面 PaperAccount.positions，实盘 order_manager._position_book），
#           **带符号**（空头 qty<0、side="short"）；
#   成本 = FIFO 剩余 lots 的真实均价（纸面走 avg_entry()，空头看 short_lots）；
#   权益 = cash + Σ(qty × 最新价)（纸面直接调 PaperAccount.positions_value()，与
#          engine/risk.py:584、engine/trading_engine.py:858 同式）。
# ---------------------------------------------------------------------------

def _engine_symbols(engine) -> list[str]:
    """引擎当前跟踪的标的（主标的在前；单标的场景 = [symbol]）。"""
    symbols = [s for s in (getattr(engine, "symbols", None) or []) if s]
    if symbols:
        return list(dict.fromkeys(symbols))
    sym = str(getattr(engine, "symbol", "") or "")
    return [sym] if sym else []


def _engine_ledger(engine) -> dict[str, tuple[float, float]]:
    """引擎持仓账本 → {symbol: (带符号数量, FIFO 成本均价)}（空头数量为负）。

    纸面：`PaperAccount.positions` + `avg_entry()`（空头取 short_lots 的加权成本）。
    实盘：`order_manager._position_book()`（本地带符号账本 + FIFO 成本队列）。

    这两处正是引擎做风控/止损/回测对账时用的同一份事实源；交易所现货余额看不到
    空头，所以展示层必须叠加这份账本，而不是自己去猜。
    """
    ledger: dict[str, tuple[float, float]] = {}
    pf = getattr(engine, "portfolio", None)
    if pf is None:
        return ledger
    acct = getattr(pf, "paper_account", None) if getattr(pf, "paper", False) else None
    if acct is not None:
        for sym, pos in (getattr(acct, "positions", None) or {}).items():
            qty = float(pos.get("qty") or 0.0)
            if abs(qty) <= 1e-12:
                continue
            ledger[sym] = (qty, float(acct.avg_entry(sym) or 0.0))
        return ledger
    om = getattr(engine, "order_manager", None)
    book = getattr(om, "_position_book", None) if om is not None else None
    if not callable(book):
        return ledger
    for sym in _engine_symbols(engine):
        try:
            qty, entry = book(sym)
        except Exception as e:  # noqa: BLE001  账本异常不得拖垮资产接口
            log.debug("[portfolio] 读取 %s 引擎持仓失败: %s", sym, e)
            continue
        qty = float(qty or 0.0)
        if abs(qty) <= 1e-12:
            continue
        ledger[sym] = (qty, float(entry or 0.0))
    return ledger


def _engine_last_prices(engine) -> dict[str, float]:
    """引擎侧最近一次喂入的行情（portfolio.update_prices 维护）。"""
    pf = getattr(engine, "portfolio", None)
    raw = getattr(pf, "_last_prices", None) if pf is not None else None
    out: dict[str, float] = {}
    for sym, price in dict(raw or {}).items():
        try:
            px = float(price or 0.0)
        except (TypeError, ValueError):
            continue
        if px > 0:
            out[sym] = px
    return out


def _position_row(symbol: str, qty: float, cost: float, price: float) -> dict:
    """单条持仓（带符号）：空头 qty<0 且 side="short"；浮盈按真实成本算。

    成本缺失（<=0，例如外部持仓未能回填）时浮盈给 0，而不是 `(price-0)*qty`
    ——后者正是旧口径把空头浮盈算成 -市值 的根因。
    """
    qty = float(qty or 0.0)
    cost = float(cost or 0.0)
    price = float(price or 0.0) or cost
    pnl = (price - cost) * qty if cost > 0 else 0.0
    return {
        "symbol": symbol,
        "qty": round(qty, 8),
        "side": "short" if qty < 0 else "long",
        "avg_price": round(cost, 6),
        "last_price": round(price, 6),
        "value": round(qty * price, 4),
        "unrealized_pnl": round(pnl, 4),
    }


def _merge_engine_positions(result: dict, engine) -> dict:
    """实盘：把引擎带符号账本叠回交易所现货视角（空头/浮亏不再消失）。

    只替换/补齐**持仓行**，不改 cash；equity 仍是 `cash + Σ(qty×最新价)`——
    与实盘引擎自己的权益口径（报价币 total + 带符号持仓市值）同式。
    行情优先取交易所侧 last_price，其次引擎最近喂价，最后回落到成本价。
    """
    if not isinstance(result, dict) or result.get("cash") is None:
        return result
    ledger = _engine_ledger(engine)
    if not ledger:
        return result
    last = _engine_last_prices(engine)
    rows: dict[str, dict] = {}
    for row in result.get("positions") or []:
        sym = row.get("symbol")
        if sym:
            rows[sym] = dict(row)
    for sym, (qty, cost) in ledger.items():
        old = rows.get(sym) or {}
        try:
            price = float(old.get("last_price") or 0.0)
        except (TypeError, ValueError):
            price = 0.0
        price = price or last.get(sym) or cost
        new = _position_row(sym, qty, cost, price)
        # 交易所侧独有字段（free/used 等）保留，数量/成本/估值/方向以账本为准
        rows[sym] = {**{k: v for k, v in old.items() if k not in new}, **new}
    positions = list(rows.values())
    try:
        positions_value = sum(float(p.get("value") or 0.0) for p in positions)
        cash = float(result.get("cash") or 0.0)
    except (TypeError, ValueError):
        return result
    out = dict(result)
    out["positions"] = positions
    out["positions_value"] = round(positions_value, 4)
    out["equity"] = round(cash + positions_value, 4)
    return out


def _engine_view(engine, snap: dict | None) -> dict:
    """纸面/引擎快照 → summary 口径（空头计入、浮盈按真实均价、权益同源风控）。

    仅当引擎持有纸面账户时重建持仓行（引擎快照本身的成本基准对空头是错的）；
    实盘快照直接走 `_merge_engine_positions` 叠加带符号账本。
    """
    snap = dict(snap or {})
    pf = getattr(engine, "portfolio", None)
    acct = getattr(pf, "paper_account", None) if getattr(pf, "paper", False) else None
    if acct is None:
        # 引擎无纸面账户（实盘）：只叠加带符号账本，钱包口径仍以交易所为准
        return _merge_engine_positions(snap, engine)
    ledger = _engine_ledger(engine)
    last = _engine_last_prices(engine)
    for row in snap.get("positions") or []:      # 引擎刚算过的价可兜底
        sym = row.get("symbol")
        if sym and sym not in last:
            try:
                px = float(row.get("last_price") or 0.0)
            except (TypeError, ValueError):
                px = 0.0
            if px > 0:
                last[sym] = px
    prices: dict[str, float] = {}
    positions: list[dict] = []
    for sym, (qty, cost) in ledger.items():
        price = last.get(sym) or cost
        prices[sym] = price
        positions.append(_position_row(sym, qty, cost, price))
    # 复用引擎自己的估值函数（空头为负市值）与权益式子（= engine/risk.py:584）
    positions_value = acct.positions_value(prices)
    cash = float(acct.cash or 0.0)
    equity = cash + positions_value
    return {"equity": round(equity, 4), "cash": round(cash, 4),
            "positions_value": round(positions_value, 4), "positions": positions,
            "source": "engine_paper"}


def _is_transient_net_error(err: str, exc_name: str) -> bool:
    """判断异常是否为瞬时网络类（值得重试）；认证/参数类错误不重试。"""
    low = (err or "").lower()
    if any(m in low for m in _NET_ERR_MARKERS):
        return True
    return any(k in exc_name for k in (
        "NetworkError", "RequestTimeout", "ConnectionError", "ProxyError",
        "SSLError", "TimeoutError", "ExchangeNotAvailable"))


@router.get("/summary")
async def summary(db=Depends(get_db), engine=Depends(get_engine)):
    try:
        # 实盘模式优先：从 KV 读 mode + 配置
        mode = await db.kv_get("trading_mode", "paper")
        if mode == "live":
            cfg = await db.kv_json_get("live_trading_config") or {}
            exchange_id = cfg.get("exchange", "binance")
            api_key = await db.kv_get_secret(f"exchange_{exchange_id}_api_key") or ""
            secret = await db.kv_get_secret(f"exchange_{exchange_id}_secret") or ""
            password = await db.kv_get_secret(f"exchange_{exchange_id}_password") or ""
            if not api_key or not secret:
                # 未配置密钥但实盘模式：给出提示
                return {"equity": None, "cash": None, "positions_value": None,
                        "positions": [], "error": f"实盘模式需要配置 {exchange_id} 的 API Key/Secret"}
            # 5 秒缓存（成功）+ 15 秒负缓存（失败）：避免前端轮询反复连交易所
            import time
            now = time.time()
            async with _live_cache_lock:
                cached = _live_cache["data"]
                if cached is not None:
                    ttl = _LIVE_ERR_TTL if cached.get("error") else _LIVE_OK_TTL
                    if now - _live_cache["ts"] < ttl:
                        # 缓存只存"交易所原始视角"，账本叠加在缓存之外做（零网络开销）
                        return _merge_engine_positions(cached, engine)
                result = await _fetch_live_balance(exchange_id, api_key, secret, password)
                _live_cache.update({"ts": now, "data": result})
                return _merge_engine_positions(result, engine)
        # 纸面模式：引擎内部快照（只读不落库，落库由引擎 15s 快照循环负责）
        # B-14：再统一到引擎口径——空头（负持仓）必须出现、浮盈按 FIFO 真实均价、
        # 权益用引擎/风控同一式子（见 _engine_view 上方说明）。
        return _engine_view(engine, await engine.portfolio.snapshot(persist=False))
    except Exception as e:  # noqa: BLE001
        log.exception("[portfolio] 获取资产失败")
        return {"equity": None, "cash": None, "positions_value": None,
                "positions": [], "error": f"获取资产失败: {e}"}


async def _fetch_live_balance(exchange_id: str, api_key: str, secret: str, password: str) -> dict:
    """从交易所 API 拉取真实钱包数据，折算 USDT 展示。

    先做 socket 层快速可达性探测（~1s），连不通立即返回友好提示；
    之后才发起真正的钱包请求（总时长限制）。

    2026-09-28：加一次**瞬时网络错误重试**——实测重启后首次经节点拉取偶发
    `Host unreachable`（节点首连未热），而失败结果还会被 5 秒缓存 ⇒ 用户重启后
    第一眼必然看到红条「无网络」。认证类错误不重试（避免 4xx 拖成两倍时延）。
    """
    from exchange.manager import ExchangeManager
    # socket 层探测：快速判断交易所网络是否可达（避免 aiohttp 长阻塞）
    if not await _socket_probe(exchange_id):
        proxy = settings.resolved_proxy or ""
        if proxy:
            # 走代理时探测的是代理端口 ⇒ 失败=代理本身没起来，提示指向内置加速
            hint = f"本地代理 {proxy} 不可达，请到「系统设置 → 网络加速」检查"
        else:
            hint = (f"{exchange_id} 直连不可达，可在「系统设置 → 网络加速」配置代理"
                    "（或开启 FlClash/Clash）")
        log.warning("[portfolio] 实盘交易所探测失败: %s", hint)
        return {"equity": None, "cash": None, "positions_value": None,
                "positions": [],
                "error": hint}

    for attempt in range(2):
        mgr = ExchangeManager(exchange_id, timeout_ms=5000)
        try:
            return await asyncio.wait_for(
                _do_fetch(mgr, api_key, secret, password), timeout=8.0)
        except asyncio.TimeoutError:
            log.warning("[portfolio] 实盘钱包拉取超时")
            return {"equity": None, "cash": None, "positions_value": None,
                    "positions": [],
                    "error": "实盘钱包拉取超时（请到「系统设置 → 网络加速」确认代理生效）"}
        except Exception as e:  # noqa: BLE001
            err = str(e)
            transient = _is_transient_net_error(err, type(e).__name__)
            if transient and attempt == 0:
                log.warning("[portfolio] 第1次拉取瞬时失败（%s），%.1fs 后重试",
                            err[:80], _RETRY_BACKOFF)
                await asyncio.sleep(_RETRY_BACKOFF)
                continue                      # finally 会先关掉本轮的 mgr
            hint = ("网络受限，请到「系统设置 → 网络加速」确认代理生效" if transient
                    else f"拉取失败: {err[:120]}")
            log.warning("[portfolio] 实盘钱包拉取失败: %s", err)
            return {"equity": None, "cash": None, "positions_value": None,
                    "positions": [], "error": hint}
        finally:
            try:
                await mgr.close()
            except Exception:  # noqa: BLE001
                pass
    # 防御性兜底：两轮瞬时失败都会在 attempt==1 落到上面的 return，正常到不了这里
    return {"equity": None, "cash": None, "positions_value": None,
            "positions": [], "error": "实盘钱包拉取失败（重试后仍不可达）"}


_HOST_MAP = {
    "binance": ("data-api.binance.vision", 443),
    "okx": ("www.okx.com", 443),
    "bybit": ("api.bybit.com", 443),
    "bitget": ("api.bitget.com", 443),
}


async def _socket_probe(exchange_id: str) -> bool:
    """用 socket 快速探测可达性（~1s 超时）。

    2026-09-28 修复：应用配置了代理（系统设置 → 网络加速）时，流量**走代理而非直连**。
    原实现裸连 exchange host:443 —— 被墙网络必然超时 ⇒ 探测恒 False ⇒ 实盘仪表盘
    误报「okx 网络不可达」，而真正走代理的钱包请求**根本没被发起**
    （同机实测：直连 www.okx.com:443 超时 1521ms；经 socks5h 代理 500~900ms 通）。

    改为：有代理 → 探**代理 host:port**（1s 快失败的价值保留：代理挂了照样立刻报）；
    无代理 → 维持原直连探测。代理串解析不出 host/port 时不拦截，交给真实请求报具体错误。
    """
    proxy = settings.resolved_proxy or ""
    if proxy:
        from urllib.parse import urlsplit
        try:
            parts = urlsplit(proxy)
            host, port = parts.hostname, parts.port
        except ValueError:
            return True
        if not host or not port:
            return True
    else:
        host, port = _HOST_MAP.get(exchange_id, (f"api.{exchange_id}.com", 443))
    loop = asyncio.get_event_loop()
    try:
        await asyncio.wait_for(loop.run_in_executor(None, _socket_connect, host, port),
                               timeout=1.2)
        return True
    except Exception:  # noqa: BLE001
        return False


def _socket_connect(host: str, port: int) -> None:
    import socket
    s = socket.create_connection((host, port), timeout=1.0)
    s.close()


async def _do_fetch(mgr, api_key: str, secret: str, password: str) -> dict:
    """连接交易所并拉取钱包。close 由调用方负责。

    跳过 load_markets：钱包拉取不需要完整市场信息，显著减少耗时与失败点。
    通过 PortfolioManager.fetch_live_balance 复用引擎侧同一余额口径。
    """
    from engine.portfolio import PortfolioManager
    await mgr.start(api_key, secret, password, load_markets=False)
    # 用临时 PortfolioManager 包装 mgr，复用 fetch_live_balance 的缓存与异常处理
    pm = PortfolioManager(None, None, False, None, mgr)
    bal = await pm.fetch_live_balance(api_key, secret, password)
    positions = []
    cash = 0.0
    positions_value = 0.0
    total = bal.get("total", {})
    for asset, qty in total.items():
        if not qty:
            continue
        qty = float(qty)
        if asset == "USDT":
            # 计价币：只计现金，不进持仓（对齐 engine/portfolio.py:56-59 口径；
            # 曾同时追加 positions 条目并计入 positions_value → equity 双计虚高一份 USDT）
            cash += qty
            continue
        symbol = f"{asset}/USDT"
        price = await _safe_price(mgr, symbol)
        if not price:
            continue
        value = qty * price
        positions_value += value
        positions.append({
            "symbol": symbol, "qty": round(qty, 8), "avg_price": 0.0,
            "last_price": round(price, 6), "value": round(value, 4), "unrealized_pnl": 0.0,
        })
    equity = cash + positions_value
    return {"equity": round(equity, 4), "cash": round(cash, 4),
            "positions_value": round(positions_value, 4), "positions": positions,
            "source": "live_exchange"}


async def _safe_price(mgr, symbol: str) -> float | None:
    try:
        t = await mgr.fetch_ticker(symbol)
        return float(t.get("last") or 0.0) or None
    except Exception:  # noqa: BLE001
        return None
