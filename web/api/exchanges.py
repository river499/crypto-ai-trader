"""交易所密钥管理：读写权限分离配置，Key 加密存储，支持界面修改与连接测试。"""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from config.settings import settings
from core.database import Database
from core.security import mask
from web.deps import get_db

router = APIRouter(prefix="/api/exchanges", tags=["exchanges"])


class ExchangeCredIn(BaseModel):
    exchange: str
    api_key: str = ""
    secret: str = ""
    password: str = ""
    read_only: bool = False   # 预留：仅填 Key 时自动只读


@router.get("/settings")
async def get_exchange_settings(db: Database = Depends(get_db)):
    out = {}
    for ex in ("binance", "okx", "bybit", "bitget"):
        key = await db.kv_get_secret(f"exchange_{ex}_api_key") or ""
        out[ex] = {
            "has_api_key": bool(key),
            "api_key_masked": mask(key),
            "has_secret": bool(await db.kv_get_secret(f"exchange_{ex}_secret")),
            "has_password": bool(await db.kv_get_secret(f"exchange_{ex}_password")),
        }
    return out


@router.put("/settings")
async def save_exchange_settings(body: ExchangeCredIn, db: Database = Depends(get_db)):
    prefix = f"exchange_{body.exchange}"
    if body.api_key:
        await db.kv_set(f"{prefix}_api_key", body.api_key, is_secret=True)
    if body.secret:
        await db.kv_set(f"{prefix}_secret", body.secret, is_secret=True)
    if body.password:
        await db.kv_set(f"{prefix}_password", body.password, is_secret=True)
    return {"ok": True, "message": f"{body.exchange} 密钥已加密保存"}


@router.post("/test")
async def test_exchange(body: ExchangeCredIn, db: Database = Depends(get_db)):
    from exchange.manager import ExchangeManager
    api_key = body.api_key or await db.kv_get_secret(f"exchange_{body.exchange}_api_key") or ""
    secret = body.secret or await db.kv_get_secret(f"exchange_{body.exchange}_secret") or ""
    password = body.password or await db.kv_get_secret(f"exchange_{body.exchange}_password") or ""
    if not api_key or not secret:
        raise HTTPException(status_code=400, detail="缺少 API Key / Secret")
    mgr = ExchangeManager(body.exchange)
    proxy = settings.resolved_proxy or ""
    try:
        await mgr.start(api_key, secret, password)
        bal = await mgr.fetch_balance()
        total = bal.get("total", {})
        non_zero = {k: v for k, v in total.items() if v}
        return {"ok": True, "message": "连接成功", "assets": non_zero,
                "proxy": proxy or None}
    except Exception as e:  # noqa: BLE001
        # 网络类错误：给用户明确提示（OKX/Bitget/Bybit 海外交易所通常需要本地代理）
        err = str(e)
        etype = type(e).__name__
        is_network = any(k in etype for k in (
            "RequestTimeout", "ConnectionError", "ConnectTimeout", "ReadTimeout",
            "TransportError", "NetworkError", "DDoSProtection", "ExchangeNotAvailable",
        ))
        if body.exchange in ("okx", "bitget", "bybit") and is_network:
            hint = ("；已自动使用本地代理 " + proxy) if proxy else "；未检测到可用本地代理（FlClash/Clash 默认 7890 端口）"
            raise HTTPException(
                status_code=502,
                detail=f"连接失败（网络受限）{hint}。请确认：① FlClash/V2Ray 代理已开启并处于连接状态 ② 代理端口与 .env 的 PROXY_URL 一致 ③ 交易所服务器可达。原始错误: {err}",
            )
        raise HTTPException(status_code=502, detail=f"连接失败: {err}")
    finally:
        # close 失败不得掩盖真正的错误（否则清晰的 4xx/5xx 提示被吞成 500）
        try:
            await mgr.close()
        except Exception:  # noqa: BLE001
            pass


class ContractIn(BaseModel):
    exchange: str = "okx"
    symbol: str = "BTC/USDT"
    testnet: bool = True          # 安全默认：只允许 testnet 演练（防误打真单）
    leverage: Optional[int] = None   # 提供时设置杠杆（cross/isolated）

    class Config:
        extra = "allow"  # 容忍前端多传字段


async def _load_creds(db: Database, exchange: str, *, testnet: bool) -> tuple[str, str, str]:
    """读取交易所凭据。

    **testnet=True 时优先用独立的模拟盘密钥槽**（`exchange_<ex>_testnet_api_key` 等），
    没有则回落到实盘槽。

    为什么需要独立槽（2026-10-22 实测）：交易所的 API Key **与所请求的环境绑定** ——
    实盘 key 跑 testnet 会返回 `APIKey does not match current environment` (50101)。
    此前只有一套凭据槽 ⇒ 想做模拟盘实测就必须覆盖实盘 key（危险且不便）。
    独立槽让"模拟盘演练"与"实盘交易"两套凭据并存、互不干扰。
    """
    kinds = ("api_key", "secret", "password")
    out = []
    for kind in kinds:
        val = ""
        if testnet:
            val = await db.kv_get_secret(f"exchange_{exchange}_testnet_{kind}") or ""
        if not val:
            val = await db.kv_get_secret(f"exchange_{exchange}_{kind}") or ""
        out.append(val)
    return out[0], out[1], out[2]


class MakerProbeIn(BaseModel):
    """限价 maker 成交实测探针的请求体。

    ⚠️ **只允许 testnet**：本端点会在交易所**挂真实订单**（虽在沙箱内），
    因此**不提供** testnet=False 的开关 —— 不给"误打真单"留任何入口。
    """

    exchange: str = "okx"
    symbol: str = "BTC/USDT"
    side: str = "buy"                 # buy / sell
    offset_pct: float = 0.005         # 距盘口距离（0.005 = 0.5%）
    wait_sec: float = 20.0            # 最长观察秒数
    amount: float = 0.0001            # 极小数量（默认 0.0001 BTC）

    class Config:
        extra = "forbid"


class TestnetCredsIn(BaseModel):
    """模拟盘凭据（与实盘凭据**并存**，互不覆盖）。"""

    exchange: str = "okx"
    api_key: str = ""
    secret: str = ""
    password: str = ""

    class Config:
        extra = "forbid"


@router.get("/testnet-credentials")
async def get_testnet_credentials(db: Database = Depends(get_db)):
    """读取各交易所**模拟盘凭据的配置状态**（只返回有/无，绝不返回密钥）。"""
    out = {}
    for ex in ("binance", "okx", "bybit", "bitget"):
        prefix = f"exchange_{ex}_testnet"
        key = await db.kv_get_secret(f"{prefix}_api_key") or ""
        sec = await db.kv_get_secret(f"{prefix}_secret") or ""
        out[ex] = {"has_api_key": bool(key), "has_secret": bool(sec)}
    return out


@router.post("/testnet-credentials")
async def save_testnet_credentials(body: TestnetCredsIn, db: Database = Depends(get_db)):
    """保存**模拟盘**凭据到独立槽位（`exchange_<ex>_testnet_*`）。

    为什么需要独立槽：交易所 API Key **与所请求环境绑定** ——
    实盘 key 跑 testnet 会返回 `APIKey does not match current environment` (50101)
    （2026-10-22 实测）。此前只有一套凭据槽 ⇒ 做模拟盘实测就得覆盖实盘 key。

    存了之后 `POST /api/exchanges/maker-probe` 会**自动优先使用模拟盘凭据**。
    """
    if not body.api_key or not body.secret:
        raise HTTPException(status_code=400, detail="api_key 与 secret 均必填")
    prefix = f"exchange_{body.exchange}_testnet"
    await db.kv_set(f"{prefix}_api_key", body.api_key, is_secret=True)
    await db.kv_set(f"{prefix}_secret", body.secret, is_secret=True)
    if body.password:
        await db.kv_set(f"{prefix}_password", body.password, is_secret=True)
    return {"ok": True, "exchange": body.exchange, "saved": ["api_key", "secret"]
            + (["password"] if body.password else [])}


@router.get("/key-environment")
async def key_environment(exchange: str = "okx", db: Database = Depends(get_db)):
    """**密钥环境自检**：这组凭据是实盘还是模拟盘？（只读，仅 fetch_balance）

    排障价值：testnet 报 50101 时，一眼看出是"密钥环境不对"而不是网络/代码问题。
    """
    from exchange.key_env import detect_key_environment
    api_key, secret, password = await _load_creds(db, exchange, testnet=False)
    if not api_key or not secret:
        raise HTTPException(status_code=400, detail="缺少 API Key / Secret")
    out = await detect_key_environment(exchange, api_key, secret, password)
    return {"ok": True, **out}


@router.get("/maker-probe/precheck")
async def maker_probe_precheck(exchange: str = "okx", symbol: str = "BTC/USDT",
                                db: Database = Depends(get_db)):
    """**实测前置条件自检**（只读：fetch_balance + fetch_ticker + 交易对规格）。

    为什么需要：实测要**真的挂单**，交易所有最小下单量/最小金额约束。
    余额不够时探测会被拒单 ⇒ 与其在探测时失败，不如先告诉用户
    "还差多少 USDT"。这个端点不挂单、不动钱。
    """
    from exchange.manager import ExchangeManager

    api_key, secret, password = await _load_creds(db, exchange, testnet=True)
    if not api_key or not secret:
        raise HTTPException(status_code=400, detail="缺少 API Key / Secret")
    mgr = ExchangeManager(exchange)
    try:
        # start() 本身也会失败（代理不可达 / 密钥环境不符 / 不支持沙箱）⇒ 必须单独捕获，
        # 否则原始异常逃出去，FastAPI 统一变成 500（丢掉 50101 这类可读提示）。
        try:
            await mgr.start(api_key, secret, password, load_markets=True, testnet=True)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=502,
                                detail=f"交易所连接失败（testnet 需模拟盘 key + 可用代理线路）: "
                                       f"{str(e)[:200]}")
        try:
            bal = await mgr.fetch_balance()
            free = (bal.get("free") or {}).get("USDT") or 0.0
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=502,
                                detail=f"余额读取失败（testnet 需模拟盘 key）: {str(e)[:150]}")
        try:
            tk = await mgr.fetch_ticker(symbol)
            bid = float(tk.get("bid") or 0)
            ask = float(tk.get("ask") or 0)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"行情读取失败: {str(e)[:150]}")
        mkt = getattr(mgr._private, "markets", None) or {}
        info = (mkt.get(symbol) or {}).get("limits") or {}
        min_amt = float((info.get("amount") or {}).get("min") or 0)
        min_cost = float((info.get("cost") or {}).get("min") or 0)
        need_amt = max(min_amt, (min_cost / bid) if bid else 0.0)
        need_usdt = need_amt * bid
        return {
            "ok": True,
            "exchange": exchange,
            "symbol": symbol,
            "free_usdt": round(free, 6),
            "bid": bid,
            "ask": ask,
            "min_amount": min_amt,
            "min_cost": min_cost,
            "need_usdt": round(need_usdt, 6),
            "sufficient": bool(bid and free >= need_usdt),
            "shortfall_usdt": round(max(0.0, need_usdt - free), 6),
            "hint": ("余额足够，可直接跑实测" if (bid and free >= need_usdt) else
                     f"余额不足：需 {need_usdt:.4f} USDT，可用 {free:.4f} USDT，"
                     f"差 {max(0.0, need_usdt - free):.4f} USDT"),
        }
    finally:
        # close 失败**不得掩盖**真正的错误（此前 50101 的清晰提示被吞成 500）
        try:
            await mgr.close()
        except Exception:  # noqa: BLE001
            pass


@router.post("/maker-probe")
async def maker_probe(body: MakerProbeIn, db: Database = Depends(get_db)):
    """**实测**限价单的 maker 成交情况（仅 testnet 沙箱）。

    用途（2026-10-22 item 2）：研究已证"限价挂单与市价收益无差异"，其价值
    只在**省手续费**（maker 0.02% vs taker 0.05%）—— 但那依赖"限价单真的以
    maker 身份成交"这一前提。回测里 `fill_quality.maker_share` 只是**内核
    假定它是 maker**；本端点给出**实测值**（是否成交、成交比例、耗时）。

    安全设计：
    - **恒为 testnet**（模型里没有 testnet 字段，无法传实盘）；
    - 数量上限 0.01（防止误设大单）；
    - 探针内部**保证撤单**（未成交必撤）。
    """
    from engine.maker_probe import MakerFillProber
    from exchange.manager import ExchangeManager

    side = str(body.side).strip().lower()
    if side not in ("buy", "sell"):
        raise HTTPException(status_code=400, detail=f"side 非法：只允许 buy/sell，收到 {body.side!r}")
    if not (0.0 < float(body.offset_pct) <= 0.2):
        raise HTTPException(status_code=400, detail=f"offset_pct 非法：需在 (0, 0.2]，收到 {body.offset_pct!r}")
    if not (0.0 < float(body.wait_sec) <= 120.0):
        raise HTTPException(status_code=400, detail=f"wait_sec 非法：需在 (0, 120]，收到 {body.wait_sec!r}")
    amount = float(body.amount)
    if not (0.0 < amount <= 0.01):
        raise HTTPException(status_code=400, detail=f"amount 非法：需在 (0, 0.01]，收到 {body.amount!r}")

    api_key, secret, password = await _load_creds(db, body.exchange, testnet=True)
    if not api_key or not secret:
        raise HTTPException(status_code=400, detail="缺少 API Key / Secret")

    mgr = ExchangeManager(body.exchange)
    try:
        # 恒为 testnet=True：绝不打真单
        # start() 失败（代理不可达 / 密钥环境不符）⇒ 给出可读 502，而不是 500
        try:
            await mgr.start(api_key, secret, password, testnet=True)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=502,
                                detail=f"交易所连接失败（testnet 需模拟盘 key + 可用代理线路）: "
                                       f"{str(e)[:200]}")
        prober = MakerFillProber(mgr)
        r = await prober.probe(body.symbol, side=side,
                               offset_pct=float(body.offset_pct),
                               wait_sec=float(body.wait_sec), amount=amount)
        return {"ok": True, "testnet": True, "exchange": body.exchange, **r.to_dict()}
    except Exception as e:  # noqa: BLE001
        err = str(e)
        raise HTTPException(status_code=502,
                            detail=f"maker 成交探测失败（testnet 需 OKX 模拟盘专用 key 且网络可达）: {err[:200]}")
    finally:
        # close 失败不得掩盖真正的错误（否则清晰的 4xx/5xx 提示被吞成 500）
        try:
            await mgr.close()
        except Exception:  # noqa: BLE001
            pass


@router.post("/contract/query")
async def test_contract_query(body: ContractIn, db: Database = Depends(get_db)):
    """合约路由只读演练：查询 swap 持仓/设置杠杆（默认 testnet，防误碰真单）。

    安全设计：testnet=False 需显式传（生产 key 场景需用户明确同意）；下单
    （create_contract_order）不在本 endpoint 暴露——动钱路径留给策略引擎，
    本层只做基建验收：symbol 换算 + set_leverage + fetch_positions 连通。
    """
    from exchange.manager import ExchangeManager
    api_key, secret, password = await _load_creds(db, body.exchange, testnet=body.testnet)
    if not api_key or not secret:
        raise HTTPException(status_code=400, detail="缺少 API Key / Secret")
    mgr = ExchangeManager(body.exchange)
    try:
        await mgr.start(api_key, secret, password, testnet=body.testnet)
        swap_sym = ExchangeManager.to_swap_symbol(body.symbol)
        out = {"swap_symbol": swap_sym,
               "market_type": "swap", "testnet": body.testnet}
        if body.leverage is not None:
            lev = await mgr.set_leverage(int(body.leverage), body.symbol)
            out["leverage_set"] = int(body.leverage)
            out["leverage_raw"] = lev if isinstance(lev, dict) else str(lev)
        else:
            out["leverage_set"] = None
        try:
            pos = await mgr.fetch_positions([swap_sym])
            out["positions"] = [
                {k: p.get(k) for k in ("symbol", "contracts", "side",
                                       "notional", "unrealizedPnl", "leverage")}
                for p in pos if p.get("symbol")
            ] or []
        except Exception as e:  # noqa: BLE001
            out["positions_error"] = str(e)[:200]
        return {"ok": True, **out}
    except Exception as e:  # noqa: BLE001
        err = str(e)
        hint = "（testnet 需 OKX 模拟盘专用 key）" if body.testnet else "（生产 key 需显式 testnet=False）"
        raise HTTPException(status_code=502, detail=f"合约路由验证失败{hint}: {err}")
    finally:
        # close 失败不得掩盖真正的错误（否则清晰的 4xx/5xx 提示被吞成 500）
        try:
            await mgr.close()
        except Exception:  # noqa: BLE001
            pass
