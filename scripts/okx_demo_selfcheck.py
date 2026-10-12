"""OKX 模拟盘自检（实盘前对账）：行情 → 权限 → 费率 → 合约规格 → 下单/查单/撤单闭环。

为什么需要：回测用的是**假设值**（maker 0.02% / taker 0.05%、滑点 0.05%、持仓方向语义），
实盘前必须用真实接口逐项核对，否则"回测赚钱、实盘亏钱"的第一因就是口径不一致。

安全设计（默认保守）：
- **默认就走模拟盘**（`x-simulated-trading: 1`），不触真实资金；
- 真实盘需显式 `--live --yes-live` 双重确认；
- 下单为**远离盘口的限价单**（不会成交），验证完立即撤单；
- 密钥只从 DB KV（`exchange_okx_api_key/_secret/_password`）或环境变量读取，**全程不打印**。

用法：
    python scripts/okx_demo_selfcheck.py                     # 模拟盘自检（含下单闭环）
    python scripts/okx_demo_selfcheck.py --dry-run           # 只读检查，不下单
    python scripts/okx_demo_selfcheck.py --symbol ETH/USDT:USDT
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import ccxt_async_proxy_cfg, settings   # noqa: E402

# 回测口径（对照基准）：OKX 用户实测合约档 maker 0.02% / taker 0.05%
BACKTEST_MAKER = 0.0002
BACKTEST_TAKER = 0.0005

_RESULTS: list[tuple[str, str, str]] = []


def record(name: str, status: str, detail: str = "") -> None:
    _RESULTS.append((name, status, detail))
    line = f"[{status:<4}] {name}" + (f" — {detail}" if detail else "")
    print(line.encode("ascii", "replace").decode(), flush=True)


def mask(s: str, keep: int = 3) -> str:
    s = str(s or "")
    return (s[:keep] + "***") if len(s) > keep else "***"


async def load_credentials(demo: bool = True) -> tuple[str, str, str]:
    """优先 DB KV（程序存储位置），退回环境变量。

    2026-10 实测：**OKX 模拟盘与实盘 API key 不通用**（用实盘 key 打模拟盘头会返回
    `50101 APIKey does not match current environment`）。故模拟盘优先读专用 key：
    DB `exchange_okx_demo_api_key/_secret/_password` 或环境 `OKX_DEMO_API_KEY/SECRET/PASSWORD`。
    """
    if demo:
        key = os.getenv("OKX_DEMO_API_KEY", "")
        sec = os.getenv("OKX_DEMO_SECRET", "")
        pwd = os.getenv("OKX_DEMO_PASSWORD", "")
        if key and sec and pwd:
            return key, sec, pwd
    key = os.getenv("OKX_API_KEY", "")
    sec = os.getenv("OKX_SECRET", "")
    pwd = os.getenv("OKX_PASSWORD", "")
    if key and sec and pwd:
        return key, sec, pwd
    try:
        from core.database import Database
        db = Database(getattr(settings, "database_url", None) or "sqlite+aiosqlite:///data/trader.db")
        try:
            await db.init()
        except Exception:  # noqa: BLE001
            pass
        if demo:
            key = await db.kv_get_secret("exchange_okx_demo_api_key") or key
            sec = await db.kv_get_secret("exchange_okx_demo_secret") or sec
            pwd = await db.kv_get_secret("exchange_okx_demo_password") or pwd
        key = await db.kv_get_secret("exchange_okx_api_key") or key
        sec = await db.kv_get_secret("exchange_okx_secret") or sec
        pwd = await db.kv_get_secret("exchange_okx_password") or pwd
        close = getattr(db, "close", None)
        if close:
            try:
                await close()
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 读取 DB 凭据失败: {type(e).__name__}", flush=True)
    return key, sec, pwd


def build_exchange(key: str, sec: str, pwd: str, *, demo: bool, proxy: str | None):
    import ccxt.async_support as ccxt
    cfg = {"apiKey": key, "secret": sec, "password": pwd,
           "enableRateLimit": True, "timeout": 20000}
    cfg.update(ccxt_async_proxy_cfg(proxy if proxy is not None else settings.proxy_url))
    ex = ccxt.okx(cfg)
    if demo:
        ex.set_sandbox_mode(True)
    return ex


async def _retry(coro_factory, times: int = 2, delay: float = 1.5):
    """轻量重试：本地加速器（hysteria/QUIC）重连时会瞬断首个请求（实测 fetch_time 偶发失败）。"""
    last: Exception | None = None
    for i in range(times):
        try:
            return await coro_factory()
        except Exception as e:  # noqa: BLE001
            last = e
            if i + 1 < times:
                await asyncio.sleep(delay)
    raise last if last else RuntimeError("retry failed")


async def check_public(ex, symbol: str) -> None:
    try:
        t = await _retry(lambda: ex.fetch_time())
        record("public/fetch_time", "PASS", f"server_ts={t}")
    except Exception as e:  # noqa: BLE001
        record("public/fetch_time", "FAIL", f"{type(e).__name__}: {str(e)[:70]}")
    try:
        o = await _retry(lambda: ex.fetch_ohlcv(symbol, "4h", limit=3))
        record("public/fetch_ohlcv(4h)", "PASS" if o else "FAIL", f"bars={len(o)}")
    except Exception as e:  # noqa: BLE001
        record("public/fetch_ohlcv(4h)", "FAIL", f"{type(e).__name__}: {str(e)[:70]}")


async def check_account(ex) -> dict:
    info: dict = {}
    try:
        r = await ex.privateGetAccountConfig()
        d = (r.get("data") or [{}])[0]
        info = {"perm": d.get("perm"), "acctLv": d.get("acctLv"),
                "posMode": d.get("posMode"), "uid": mask(str(d.get("uid") or ""), 4)}
        record("private/account_config", "PASS",
               f"perm={info['perm']} acctLv={info['acctLv']} posMode={info['posMode']} uid={info['uid']}")
    except Exception as e:  # noqa: BLE001
        record("private/account_config", "FAIL", f"{type(e).__name__}: {str(e)[:80]}")
    try:
        bal = await ex.fetch_balance()
        tot = {k: v for k, v in (bal.get("total") or {}).items() if v}
        info["balance"] = tot
        record("private/fetch_balance", "PASS", f"USDT={tot.get('USDT')} coins={len(tot)}")
    except Exception as e:  # noqa: BLE001
        record("private/fetch_balance", "FAIL", f"{type(e).__name__}: {str(e)[:80]}")
    return info


async def check_fee_and_spec(ex, symbol: str) -> dict:
    spec: dict = {}
    try:
        ex.load_markets()
        m = ex.market(symbol)
        spec = {"contractSize": m.get("contractSize"), "min_amount": (m.get("limits") or {}).get("amount", {}).get("min"),
                "amount_step": (m.get("precision") or {}).get("amount"),
                "price_tick": (m.get("precision") or {}).get("price"),
                "type": m.get("type"), "linear": m.get("linear")}
        try:
            _t = await ex.fetch_ticker(symbol)
            _px = float(_t.get("last") or _t.get("close") or 0)
        except Exception:  # noqa: BLE001
            _px = 0.0
        _min_notional = (float(spec["contractSize"] or 0) * float(spec["min_amount"] or 0) * _px)
        spec["min_notional"] = _min_notional
        record("market/spec", "PASS",
               f"contractSize={spec['contractSize']} minSz={spec['min_amount']} "
               f"lotSz={spec['amount_step']} tickSz={spec['price_tick']} "
               f"最小名义≈{_min_notional:.2f} USDT")
    except Exception as e:  # noqa: BLE001
        record("market/spec", "FAIL", f"{type(e).__name__}: {str(e)[:70]}")
    try:
        fee = await ex.fetch_trading_fee(symbol)
        maker, taker = fee.get("maker"), fee.get("taker")
        spec["maker"], spec["taker"] = maker, taker
        ok = (maker is not None and taker is not None
              and abs(float(maker) - BACKTEST_MAKER) < 1e-6
              and abs(float(taker) - BACKTEST_TAKER) < 1e-6)
        record("trade/fee(对账)", "PASS" if ok else "WARN",
               f"实测 maker={maker} taker={taker} vs 回测假设 "
               f"maker={BACKTEST_MAKER} taker={BACKTEST_TAKER}")
    except Exception as e:  # noqa: BLE001
        record("trade/fee(对账)", "SKIP", f"{type(e).__name__}: {str(e)[:70]}")
    return spec


async def check_order_cycle(ex, symbol: str, pos_mode: str, dry_run: bool) -> None:
    if dry_run:
        record("order/cycle", "SKIP", "dry-run（未下单）")
        return
    try:
        ex.load_markets()
        m = ex.market(symbol)
        ob = await ex.fetch_order_book(symbol, 5)
        bid = float(ob["bids"][0][0]) if ob.get("bids") else 0.0
        if not bid:
            record("order/cycle", "SKIP", "无盘口数据")
            return
        min_sz = float(((m.get("limits") or {}).get("amount") or {}).get("min") or 1)
        amount = float(ex.amount_to_precision(symbol, min_sz))
        price = float(ex.price_to_precision(symbol, bid * 0.90))   # 远离盘口，不会成交
        params: dict = {}
        if m.get("contract") and str(pos_mode) == "long_short_mode":
            params["posSide"] = "long"        # 双向持仓必须显式给方向
        order = await ex.create_order(symbol, "limit", "buy", amount, price, params)
        oid = order.get("id")
        record("order/create", "PASS", f"id={mask(str(oid))} {amount}@{price} posSide={params.get('posSide')}")
        try:
            opens = await ex.fetch_open_orders(symbol)
            found = any(str(o.get("id")) == str(oid) for o in opens)
            record("order/fetch_open", "PASS" if found else "WARN",
                   f"挂单数={len(opens)} 含本单={found}")
        except Exception as e:  # noqa: BLE001
            record("order/fetch_open", "FAIL", f"{type(e).__name__}: {str(e)[:70]}")
        try:
            await ex.cancel_order(oid, symbol)
            record("order/cancel", "PASS", "已撤单")
        except Exception as e:  # noqa: BLE001
            record("order/cancel", "FAIL", f"{type(e).__name__}: {str(e)[:70]} ← 必须人工检查挂单！")
    except Exception as e:  # noqa: BLE001
        msg = str(e)[:110]
        status = "SKIP" if ("insufficient" in msg.lower() or "51008" in msg or "51119" in msg) else "FAIL"
        hint = "（模拟盘资金不足 → 到 OKX 模拟交易页领取模拟资金后重跑）" if status == "SKIP" else ""
        if "50101" in msg:
            hint = ("（模拟盘需**专用 key**：OKX→模拟交易→API 创建；或改用 "
                    "`--live --yes-live --dry-run` 做真实环境只读对账）")
        record("order/cycle", status, f"{type(e).__name__}: {msg}{hint}")


async def save_demo_creds(args) -> int:
    """把**模拟盘专用** key 存入 DB KV（`exchange_okx_demo_*`）。

    OKX 模拟盘与实盘 key 不通用（实测 50101），故单独存放；交互模式用 getpass 不回显，
    密钥不落 shell 历史、不出现在任何输出里（只回显长度与前缀）。
    """
    import getpass
    if args.demo_key:
        key, sec, pwd = args.demo_key, args.demo_secret, args.demo_pass
    else:
        key = getpass.getpass("模拟盘 API key（不回显）: ").strip()
        sec = getpass.getpass("模拟盘 secret（不回显）: ").strip()
        pwd = getpass.getpass("模拟盘 passphrase（不回显）: ").strip()
    if not (key and sec and pwd):
        record("save_demo_creds", "FAIL", "三项都必须填写")
        return 1
    try:
        from core.database import Database
        db = Database(getattr(settings, "database_url", None) or "sqlite+aiosqlite:///data/trader.db")
        try:
            await db.init()
        except Exception:  # noqa: BLE001
            pass
        await db.kv_set("exchange_okx_demo_api_key", key, is_secret=True)
        await db.kv_set("exchange_okx_demo_secret", sec, is_secret=True)
        await db.kv_set("exchange_okx_demo_password", pwd, is_secret=True)
        back = await db.kv_get_secret("exchange_okx_demo_api_key") or ""
        close = getattr(db, "close", None)
        if close:
            try:
                await close()
            except Exception:  # noqa: BLE001
                pass
        record("save_demo_creds", "PASS" if back == key else "FAIL",
               f"已存入 DB KV key={mask(key)} len={len(key)}（回读{'一致' if back == key else '不一致'}）")
    except Exception as e:  # noqa: BLE001
        record("save_demo_creds", "FAIL", f"{type(e).__name__}: {str(e)[:80]}")
        return 1
    print("\n下一步：确认已在 OKX 模拟交易页领取模拟资金，然后运行 "
          "python scripts/okx_demo_selfcheck.py（模拟盘闭环）。", flush=True)
    return 0


async def main() -> int:
    ap = argparse.ArgumentParser(description="OKX 模拟盘自检（实盘前对账）")
    ap.add_argument("--symbol", default="BTC/USDT:USDT")
    ap.add_argument("--live", action="store_true", help="真实盘（危险：会用真实资金）")
    ap.add_argument("--yes-live", action="store_true", help="与 --live 同时给出才允许真实盘")
    ap.add_argument("--dry-run", action="store_true", help="只读检查，不下单")
    ap.add_argument("--proxy", default=None, help="覆盖代理 URL（默认取 settings.proxy_url）")
    ap.add_argument("--save-demo-creds", action="store_true",
                    help="交互式录入模拟盘 key（getpass 不回显）存入 DB KV 后退出")
    ap.add_argument("--demo-key", default="", help="非交互录入：模拟盘 API key（会留 shell 历史，慎用）")
    ap.add_argument("--demo-secret", default="", help="非交互录入：模拟盘 secret")
    ap.add_argument("--demo-pass", default="", help="非交互录入：模拟盘 passphrase")
    args = ap.parse_args()

    if args.save_demo_creds or args.demo_key:
        return await save_demo_creds(args)

    demo = not (args.live and args.yes_live)
    if not demo:
        print("!! 真实盘模式：将使用真实资金下单（远离盘口限价单，验证后立即撤单）", flush=True)
    key, sec, pwd = await load_credentials(demo)
    if not (key and sec and pwd):
        record("credentials", "FAIL", "缺 key/secret/passphrase（DB KV 或 OKX_API_KEY/OKX_SECRET/OKX_PASSWORD）")
        return 1
    record("credentials", "PASS", f"key={mask(key)} len={len(key)} 模式={'模拟盘' if demo else '真实盘'}")

    ex = build_exchange(key, sec, pwd, demo=demo, proxy=args.proxy)
    try:
        await check_public(ex, args.symbol)
        info = await check_account(ex)
        spec = await check_fee_and_spec(ex, args.symbol)
        await check_order_cycle(ex, args.symbol, str(info.get("posMode") or ""), args.dry_run)
    finally:
        await ex.close()

    print("\n===== 汇总 =====", flush=True)
    for name, status, detail in _RESULTS:
        print(f"{status:<4} {name}".encode("ascii", "replace").decode(), flush=True)
    fails = [r for r in _RESULTS if r[1] == "FAIL"]
    warns = [r for r in _RESULTS if r[1] in ("WARN", "SKIP")]
    print(f"\nPASS={sum(1 for r in _RESULTS if r[1] == 'PASS')} WARN/SKIP={len(warns)} FAIL={len(fails)}",
          flush=True)
    print(f"对账要点：合约规格 {spec.get('contractSize')} / minSz {spec.get('min_amount')} / "
          f"posMode={info.get('posMode')}", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
