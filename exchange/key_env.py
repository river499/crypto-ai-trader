"""交易所密钥的**环境自检**：判断这组 key 是实盘还是模拟盘。

为什么需要（2026-10-22 实测）：项目里只有**实盘** OKX key，
拿它跑 testnet 会得到 `APIKey does not match current environment` (50101) ——
不是网络问题，也不是代码问题，而是**密钥归属环境不对**。
有了这个自检，UI/日志能直接说清"你的 key 是实盘，跑模拟盘需要另一套"。

判定方式（只读，**不动钱、不下单**）：
- testnet=True  → fetch_balance 成功 ⇒ 模拟盘 key
- testnet=False → fetch_balance 成功 ⇒ 实盘 key
- 两边都失败     ⇒ key 无效/网络不可达（错误信息里带 50101 即可判定为"环境不符"）
"""
from __future__ import annotations

import re
from typing import Any

#: OKX 专用：密钥与所请求的环境不匹配
_ENV_MISMATCH_CODE = "50101"
#: 通用：签名/权限类错误关键词
_PERM_PATTERNS = (
    "APIKey does not match current environment",
    "invalid api key",
    "invalid passphrase",
    "signature",
    "permission",
)


def classify_error(err: Any) -> str:
    """把异常归类：env_mismatch / invalid / network / other。"""
    msg = str(err or "").lower()
    if _ENV_MISMATCH_CODE in msg or "does not match current environment" in msg:
        return "env_mismatch"
    if any(p in msg for p in _PERM_PATTERNS):
        return "invalid"
    if any(p in msg for p in ("timeout", "timed out", "connect", "proxy",
                              "network", "unreachable", "connection")):
        return "network"
    return "other"


async def detect_key_environment(exchange_id: str, api_key: str, secret: str,
                                 password: str = "", *, timeout_ms: int = 25000) -> dict:
    """探测这组密钥属于**实盘**还是**模拟盘**（只读：仅 fetch_balance）。

    实现要点：每次探测都**新建** ExchangeManager 并用不同的 testnet 值 start，
    因为 `start()` 会重建 ccxt 客户端（set_sandbox_mode 只能在建客户端时生效）。
    用完即 close，不留连接。

    返回：
        {"environment": "testnet"|"live"|"both"|"unknown",
         "live_ok": bool, "testnet_ok": bool,
         "detail": str, "hint": str}
    """
    from exchange.manager import ExchangeManager

    live_ok = testnet_ok = False
    live_err = testnet_err = ""
    for testnet in (True, False):
        mgr = ExchangeManager(exchange_id, timeout_ms=timeout_ms)
        try:
            await mgr.start(api_key, secret, password, load_markets=False, testnet=testnet)
            await mgr.fetch_balance()
            if testnet:
                testnet_ok = True
            else:
                live_ok = True
        except Exception as e:  # noqa: BLE001
            msg = redact(str(e))
            if testnet:
                testnet_err = msg
            else:
                live_err = msg
        finally:
            try:
                await mgr.close()
            except Exception:  # noqa: BLE001
                pass
    out = summarize_probe(live_ok, testnet_ok, live_err, testnet_err)
    out["exchange"] = exchange_id
    return out


def summarize_probe(live_ok: bool, testnet_ok: bool, live_err: str = "",
                     testnet_err: str = "") -> dict:
    """把两次探测结果汇总成可读的结论（纯函数，便于测试）。"""
    if testnet_ok and not live_ok:
        env = "testnet"
        hint = "这组密钥是**模拟盘**密钥，可用于 testnet 演练（不碰真钱）。"
    elif live_ok and not testnet_ok:
        env = "live"
        hint = ("这组密钥是**实盘**密钥。跑 testnet 会报 "
                "'APIKey does not match current environment' (50101)；"
                "要做模拟盘实测需另配一套 OKX 模拟盘 key。")
    elif live_ok and testnet_ok:
        env = "both"
        hint = "两种环境都能鉴权（少见，可能是同一组通用 key）。"
    else:
        env = "unknown"
        cls = classify_error(live_err or testnet_err)
        hint = {
            "env_mismatch": "密钥与请求的环境不匹配（50101）。",
            "invalid": "密钥本身无效或权限不足。",
            "network": "网络/代理不可达（不是密钥问题）。",
            "other": "无法判定（见 detail）。",
        }.get(cls, "无法判定。")
    return {
        "environment": env,
        "live_ok": bool(live_ok),
        "testnet_ok": bool(testnet_ok),
        "detail": (live_err or testnet_err or "")[:200],
        "hint": hint,
    }


def redact(text: str) -> str:
    """把错误里的密钥片段打码（防日志泄露）。"""
    s = str(text or "")
    s = re.sub(r"(?i)(api[-_]?key|secret|passphrase)[\"'\s:=]+[A-Za-z0-9\-_]{8,}",
               r"\1=***", s)
    return s
