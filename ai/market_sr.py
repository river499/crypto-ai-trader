"""AI 行情分析的大一级周期支撑/阻力（2026-10）。

需求：AI 行情分析要包含 **当前周期 + 大周期** 的支撑压力位置。
- 当前周期：引擎快照 `indicators.sr`（既有，`ai/prompts._sr_pa_block` 渲染）。
- 大周期：本模块 —— 另拉一级大周期 K 线（`backtest.data_loader.higher_timeframe`：
  5m→15m、1h→2h、1d→3d…）→ `indicators.technical.sr_from_ohlcv` → `snap["htf"]`
  → 提示词【大周期关键位】块。

为什么独立成模块（自审核 P2-1/P2-2）：
- 手动 `/ai/analyze` 与引擎**自动定时**分析两条通道都要带大周期，共用同一实现；
- 结果按 (symbol, 周期, 大周期) 做进程内 TTL 缓存 —— 同一根 K 线内重复点击/定时
  轮询不再每次发网络请求（否则缓存"秒回"会被一次 htf 拉取吃掉）。
- 数据源回退（自审核 P2-3）：优先引擎的 Binance .vision 直连；失败/不足时回退到
  **引擎所用交易所**的 `load_klines_cached`（okx 合约等币安取不到的标的也能有大周期）。

失败语义：任何异常/数据不足都只记日志、**不阻断分析**（大周期是增强而非必需）。
"""
import asyncio
import logging
import time

from backtest.data_loader import higher_timeframe, load_klines_cached
from indicators.technical import SR_LOOKBACK, SR_WINDOW, sr_from_ohlcv

log = logging.getLogger("ai.market_sr")

_HTF_FETCH_LIMIT = 200          # 大周期拉取根数（够识别近期摆动高低点）
_HTF_MIN_BARS = 2 * SR_WINDOW   # 与 sr_from_ohlcv 的满数据门槛同源（自审核 P3-3）
_HTF_CACHE_TTL = 90.0           # 与 /ai/analyze 结果缓存同量级
_HTF_CACHE_MAX = 64
_HTF_CACHE: dict[tuple, tuple[float, dict]] = {}


def clear_htf_cache() -> None:
    """清空大周期缓存（测试/运维用）。"""
    _HTF_CACHE.clear()


def _cache_get(key: tuple) -> dict | None:
    item = _HTF_CACHE.get(key)
    if not item:
        return None
    ts, val = item
    if time.time() - ts > _HTF_CACHE_TTL:
        return None
    return val


def _cache_put(key: tuple, val: dict) -> None:
    _HTF_CACHE[key] = (time.time(), val)
    if len(_HTF_CACHE) > _HTF_CACHE_MAX:
        oldest = min(_HTF_CACHE, key=lambda k: _HTF_CACHE[k][0])
        _HTF_CACHE.pop(oldest, None)


async def _fetch_htf_ohlcv(engine, symbol: str, htf: str, timeout: float) -> tuple[list, str]:
    """拉大周期 K 线：优先 Binance .vision，失败/不足回退到引擎交易所。

    返回 (ohlcv, source)：source ∈ {"vision", "exchange:<id>"}，供结果可观测
    （阶段四：解读结果需带数据源）。任一通道失败均返回 ([], "")。
    """
    try:
        ohlcv = await asyncio.wait_for(
            engine._fetch_vision_ohlcv(limit=_HTF_FETCH_LIMIT, symbol=symbol, timeframe=htf),
            timeout=timeout)
        if ohlcv and len(ohlcv) >= _HTF_MIN_BARS:
            return [list(c) for c in ohlcv], "vision"
    except Exception as e:  # noqa: BLE001
        log.debug("[ai] 大周期 .vision 拉取失败(%s) %s %s", type(e).__name__, symbol, htf)
    # 回退：按引擎实际交易所拉（okx/bybit 等，或币安取不到的合约标的）。
    # 无 exchange_id / 就是 binance 时不回退——.vision 已是币安路径，重复拉没意义。
    ex = str(getattr(engine, "exchange_id", "") or "")
    if not ex or ex == "binance":
        return [], ""
    try:
        df = await asyncio.wait_for(
            load_klines_cached(ex, symbol, htf, limit=_HTF_FETCH_LIMIT,
                               include_unclosed=True),
            timeout=timeout)
        if df is not None and len(df) >= _HTF_MIN_BARS:
            return ([[int(ts.timestamp() * 1000), float(r["open"]), float(r["high"]),
                      float(r["low"]), float(r["close"]), float(r["volume"])]
                     for ts, r in df.iterrows()],
                    f"exchange:{ex}")
    except Exception as e:  # noqa: BLE001
        log.debug("[ai] 大周期回退拉取失败(%s) %s %s", type(e).__name__, ex, htf)
    return [], ""


async def attach_htf_sr(engine, snap: dict, timeout: float = 15.0) -> None:
    """给快照附加**大一级周期**支撑/阻力：snap["htf"] = {timeframe,bars,last_ts,sr,source}。

    命中 TTL 缓存时**不发网络**（自审核 P2-1）；失败/不足静默降级（不阻断分析）。
    """
    sym = str(snap.get("symbol") or "")
    tf = str(snap.get("timeframe") or "")
    if not sym or not tf:
        return
    htf = higher_timeframe(tf)
    if htf == tf:      # 已是最大周期：没有更高一级可看
        return
    key = (sym, tf, htf)
    cached = _cache_get(key)
    if cached is not None:
        snap["htf"] = dict(cached)
        return
    ohlcv, source = await _fetch_htf_ohlcv(engine, sym, htf, timeout)
    if not ohlcv:
        log.warning("[ai] 大周期(%s) %s 数据不可用，分析不含大周期关键位", htf, sym)
        return
    # 口径一致性（阶段四）：当前周期的 S/R 是在 SR_LOOKBACK=120 根的滑动窗口上算的
    # （hub._compute_sr_pa(buf[-120:]) 与两套回测引擎同源）。此前大周期把拉到的全部
    # 200 根直接喂给 sr_from_ohlcv ⇒ 两个周期的关键位"方法同名、窗口不同"，
    # 模型会以为两边是同口径。这里把大周期也用同一 lookback 窗口截断后再算。
    sr_ohlcv = ohlcv[-SR_LOOKBACK:]
    htf_payload = {
        "timeframe": htf,
        "bars": len(ohlcv),
        "sr_bars": len(sr_ohlcv),
        "last_ts": int(ohlcv[-1][0]),
        "source": source,          # 阶段四可观测：vision / exchange:<id>
        "sr": sr_from_ohlcv(sr_ohlcv),
    }
    snap["htf"] = htf_payload
    _cache_put(key, htf_payload)
    sr = htf_payload["sr"] or {}
    log.info("[ai] 大周期关键位已附加: %s %s（取%d根/S/R窗口%d根，支撑=%s 阻力=%s，源=%s）",
             sym, htf, len(ohlcv), len(sr_ohlcv), sr.get("support"), sr.get("resistance"), source)
