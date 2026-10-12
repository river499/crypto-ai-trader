"""K线本地持久化：SQLite 存储，供回测/DRL训练/因子分析本地优先读取。

设计：
- 独立 SQLite 文件 data/klines.db（与 trader.db 分离，高频写入互不干扰）
- 复合主键 (exchange, symbol, timeframe, ts) + WITHOUT ROWID，天然去重
- INSERT OR REPLACE：未收盘K线重复拉取时按时间戳覆盖
- 线程局部连接：多线程安全；大量写入可走 asyncio.to_thread

2026-10-11（c 修复：脏尾防护）：
- **默认不返回也不写入未收盘 K**（`close_time > now`）。未收盘那根的 OHLCV 随时在变，
  当成"已完成 K"用会让训练/回测/因子分析吃到错值。生产实测：本地 15m 最近一周
  有 15 个 4h 桶与币安原生不符（open 一致、close/volume 偏小），根因就是"增量写入时
  那根还没收盘、之后又因新鲜度判定不再回写"。
- 需要盘中那根的场景（实时行情回退轮询、K 线图展示）显式传 `include_unclosed=True`。
- 读取侧多取一根再剔除 ⇒ `limit=n` 仍返回最新 n 根**已收盘** K（正常数据零改动）。
"""
import logging
import sqlite3
import threading
import time
from typing import Optional

import pandas as pd

from config.settings import ROOT

log = logging.getLogger(__name__)

DB_PATH = ROOT / "data" / "klines.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS klines (
  exchange  TEXT NOT NULL,
  symbol    TEXT NOT NULL,
  timeframe TEXT NOT NULL,
  ts        INTEGER NOT NULL,
  open      REAL NOT NULL,
  high      REAL NOT NULL,
  low       REAL NOT NULL,
  close     REAL NOT NULL,
  volume    REAL NOT NULL,
  PRIMARY KEY (exchange, symbol, timeframe, ts)
) WITHOUT ROWID
"""

_local = threading.local()


def timeframe_ms(timeframe: str) -> int:
    """周期毫秒数（单一真源：backtest.data_loader.timeframe_seconds；惰性导入避免环）。"""
    from backtest.data_loader import timeframe_seconds
    return int(timeframe_seconds(timeframe)) * 1000


def is_bar_closed(ts_ms: int, timeframe: str, now_ms: Optional[float] = None) -> bool:
    """该根 K 是否已收盘：`ts + 周期 <= now`（边界上视为已收盘）。"""
    now = time.time() * 1000 if now_ms is None else float(now_ms)
    return (int(ts_ms) + timeframe_ms(timeframe)) <= now


def drop_unclosed(rows: list, timeframe: str,
                  now_ms: Optional[float] = None) -> tuple[list, int]:
    """剔除未收盘 K，返回 (已收盘 rows, 剔除根数)。"""
    if not rows:
        return rows, 0
    now = time.time() * 1000 if now_ms is None else float(now_ms)
    keep = [r for r in rows if is_bar_closed(r[0], timeframe, now)]
    return keep, len(rows) - len(keep)


def _conn() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH), timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(_SCHEMA)
        conn.commit()
        _local.conn = conn
    return conn


def save_rows(exchange: str, symbol: str, timeframe: str, rows: list,
              include_unclosed: bool = False) -> int:
    """写入K线（覆盖同时间戳），rows=[[ts,o,h,l,c,v],...]，返回写入条数。

    默认**丢掉未收盘那根**（脏尾的源头）：它随时会变，写进去后若不再回写就会长期
    留一个错值。需要实时那根的路径显式传 include_unclosed=True。
    """
    if not rows:
        return 0
    if not include_unclosed:
        rows, dropped = drop_unclosed(rows, timeframe)
        if dropped:
            log.debug("[klines] 写入跳过未收盘 K %d 根（%s %s %s）",
                      dropped, exchange, symbol, timeframe)
        if not rows:
            return 0
    conn = _conn()
    data = [(exchange, symbol, timeframe, int(r[0]), float(r[1]), float(r[2]),
             float(r[3]), float(r[4]), float(r[5])) for r in rows]
    conn.executemany(
        "INSERT OR REPLACE INTO klines VALUES (?,?,?,?,?,?,?,?,?)", data)
    conn.commit()
    return len(data)


def load_rows(exchange: str, symbol: str, timeframe: str,
              limit: int = 0, start_ms: Optional[int] = None,
              end_ms: Optional[int] = None,
              include_unclosed: bool = False) -> list:
    """读取K线（升序）。limit>0 取最新 limit 根（默认只算**已收盘** K）。

    默认剔除未收盘那根：读取时多取一根再剔，因此正常（全已收盘）数据下
    `limit=n` 仍精确返回 n 根，行为与旧版逐位一致。
    """
    sql = "SELECT ts,open,high,low,close,volume FROM klines WHERE exchange=? AND symbol=? AND timeframe=?"
    args: list = [exchange, symbol, timeframe]
    if start_ms is not None:
        sql += " AND ts>=?"
        args.append(int(start_ms))
    if end_ms is not None:
        sql += " AND ts<=?"
        args.append(int(end_ms))
    # 取末尾 n 根：必须先 DESC 再 LIMIT（把 DESC 拼在子查询括号外会被 SQLite 静默
    # 忽略，等价于 ASC LIMIT n —— 取回的是最早 n 根，且末尾时间戳随数据追加不动）
    tail = bool(limit and limit > 0)
    if tail:
        sql += " ORDER BY ts DESC LIMIT ?"
        # 多取一根：未收盘那根会被剔除，保证仍返回 limit 根已收盘 K
        args.append(int(limit) + (0 if include_unclosed else 1))
    else:
        sql += " ORDER BY ts"
    cur = _conn().execute(sql, args)
    rows = [list(r) for r in cur.fetchall()]
    if not include_unclosed:
        rows, dropped = drop_unclosed(rows, timeframe)
        if dropped:
            log.debug("[klines] 读取剔除未收盘 K %d 根（%s %s %s）",
                      dropped, exchange, symbol, timeframe)
    if tail:
        rows = rows[:int(limit)]
        rows.reverse()  # 调用方（指标/回测/增量门）一律假定升序
    return rows


def coverage(exchange: str, symbol: str, timeframe: str) -> dict:
    """本地覆盖情况：{count, min_ts, max_ts}（无数据 count=0）。"""
    cur = _conn().execute(
        "SELECT COUNT(*), MIN(ts), MAX(ts) FROM klines WHERE exchange=? AND symbol=? AND timeframe=?",
        (exchange, symbol, timeframe))
    n, lo, hi = cur.fetchone()
    return {"count": int(n or 0), "min_ts": lo, "max_ts": hi}


def delete_range(exchange: str, symbol: str, timeframe: str,
                 start_ms: int, end_ms: int) -> int:
    """删除区间内K线（历史重下时清旧数据），返回删除条数。"""
    conn = _conn()
    cur = conn.execute(
        "DELETE FROM klines WHERE exchange=? AND symbol=? AND timeframe=? AND ts>=? AND ts<=?",
        (exchange, symbol, timeframe, int(start_ms), int(end_ms)))
    conn.commit()
    return cur.rowcount


def load_df(exchange: str, symbol: str, timeframe: str,
            limit: int = 0, start_ms: Optional[int] = None,
            end_ms: Optional[int] = None,
            include_unclosed: bool = False) -> pd.DataFrame:
    """读取为 DataFrame（与 data_loader._to_df 同构：DatetimeIndex + float 列）。

    默认只含**已收盘** K（见模块 docstring 的 c 修复说明）。
    """
    rows = load_rows(exchange, symbol, timeframe, limit=limit,
                     start_ms=start_ms, end_ms=end_ms,
                     include_unclosed=include_unclosed)
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp").astype(float)


def all_series() -> list[dict]:
    """本地已有的全部K线序列清单（前端数据管理展示用）。"""
    cur = _conn().execute(
        "SELECT exchange, symbol, timeframe, COUNT(*), MIN(ts), MAX(ts) "
        "FROM klines GROUP BY exchange, symbol, timeframe ORDER BY symbol")
    out = []
    for ex, sym, tf, n, lo, hi in cur.fetchall():
        out.append({"exchange": ex, "symbol": sym, "timeframe": tf,
                    "count": int(n),
                    "start": pd.to_datetime(lo, unit="ms", utc=True).isoformat() if lo else None,
                    "end": pd.to_datetime(hi, unit="ms", utc=True).isoformat() if hi else None})
    return out
