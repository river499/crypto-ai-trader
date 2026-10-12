"""c 修复（2026-10-11）：K 线脏尾防护。

背景（实测）：本地 `data/klines.db` 的 15m 最近一周有 15 个 4h 桶与币安原生不符
（open 一致、close/volume 偏小）；用原生覆盖尾部后，重采样 4h 与原生 4h **逐桶完全
相等（0/1812）** ⇒ 重采样管线没问题，脏的是**缓存尾**（未收盘那根被写入后长期不回写）。

本文件守住的四条：
  1. **绝不返回/写入未收盘 K**（`close_time > now`）——离线也成立，所有取数路径共用；
  2. **尾部一致性检测**：能联网时比对尾部 N 根，不一致就用原生覆盖（不是丢弃整段）并告警；
  3. **离线兜底**：网络不可用时至少执行第 1 条 + 告警，不抛错、不静默；
  4. **正常数据零改动**：全已收盘且尾部一致时，行数/取值/是否写库都与旧行为完全一致。
"""
import asyncio
import logging
import threading
import time

import pytest

import backtest.data_loader as bdl
import backtest.kline_store as ks

_TF = "15m"
_STEP = 900_000  # 15m


@pytest.fixture
def store(tmp_path, monkeypatch):
    """库指到临时文件 + 清线程局部连接 + 清尾部校验节流状态（不碰生产 klines.db）。"""
    monkeypatch.setattr(ks, "DB_PATH", tmp_path / "klines.db")
    monkeypatch.setattr(ks, "_local", threading.local())
    monkeypatch.setattr(bdl, "_TAIL_CHECKED", {})
    return ks


def _bar(ts: int, close: float = 100.0, vol: float = 10.0) -> list:
    return [int(ts), close - 1.0, close + 1.0, close - 2.0, close, vol]


def _bar_floor() -> int:
    """当前未收盘那根的起始时间戳。"""
    return (int(time.time() * 1000) // _STEP) * _STEP


def _rows(n_closed: int, forming: bool = False, close0: float = 100.0):
    """n_closed 根已收盘 + （可选）1 根未收盘；返回 (rows, 未收盘 ts 或 None)。"""
    floor = _bar_floor()
    rows = [_bar(floor - (n_closed - i) * _STEP, close0 + i) for i in range(n_closed)]
    forming_ts = None
    if forming:
        forming_ts = floor
        rows.append(_bar(floor, close0 + n_closed))
    return rows, forming_ts


def _fake_fetch(rows):
    async def _f(symbol, timeframe, since_ms, limit, end_ms=None):  # noqa: ARG001
        return [list(r) for r in rows]
    return _f


# ---------------- 1) 未收盘 K 一律不返回/不写入 ----------------

def test_is_bar_closed_boundary():
    now = 1_800_000_000_000
    assert ks.is_bar_closed(now - _STEP, _TF, now) is True            # 刚好收盘
    assert ks.is_bar_closed(now - _STEP + 1, _TF, now) is False       # 差 1ms
    assert ks.is_bar_closed(now - 2 * _STEP, _TF, now) is True
    assert ks.is_bar_closed(now - 3_599_000, "1h", now) is False
    assert ks.is_bar_closed(now - 3_600_000, "1h", now) is True


def test_load_rows_drops_unclosed_last_bar(store):
    rows, forming_ts = _rows(5, forming=True)
    store.save_rows("binance", "BTC/USDT", _TF, rows, include_unclosed=True)  # 造旧式脏尾
    got = store.load_rows("binance", "BTC/USDT", _TF)
    assert [r[0] for r in got] == [r[0] for r in rows[:-1]]
    assert forming_ts not in [r[0] for r in got]


def test_load_df_drops_unclosed_and_keeps_limit(store):
    rows, forming_ts = _rows(10, forming=True)
    store.save_rows("binance", "BTC/USDT", _TF, rows, include_unclosed=True)
    df = store.load_df("binance", "BTC/USDT", _TF, limit=5)
    assert len(df) == 5
    assert int(df.index[-1].timestamp() * 1000) == rows[9][0]      # 最新"已收盘"那根
    assert forming_ts not in [int(t.timestamp() * 1000) for t in df.index]


def test_save_rows_refuses_unclosed_by_default(store):
    rows, forming_ts = _rows(5, forming=True)
    written = store.save_rows("binance", "BTC/USDT", _TF, rows)
    assert written == 5
    assert store.coverage("binance", "BTC/USDT", _TF)["count"] == 5
    assert [r[0] for r in store.load_rows("binance", "BTC/USDT", _TF)] == \
        [r[0] for r in rows[:-1]]
    assert forming_ts is not None


def test_include_unclosed_optin_is_the_escape_hatch(store):
    """实时行情/图表路径需要盘中那根时可显式取回（默认关）。"""
    rows, forming_ts = _rows(3, forming=True)
    store.save_rows("binance", "BTC/USDT", _TF, rows, include_unclosed=True)
    raw = store.load_rows("binance", "BTC/USDT", _TF, include_unclosed=True)
    assert [r[0] for r in raw] == [r[0] for r in rows]
    assert raw[-1][0] == forming_ts


# ---------------- 4) 正常（全已收盘）数据零改动 ----------------

def test_closed_data_behaviour_unchanged(store):
    rows, _ = _rows(20, forming=False)
    store.save_rows("binance", "BTC/USDT", _TF, rows)
    assert store.coverage("binance", "BTC/USDT", _TF)["count"] == 20
    got = store.load_rows("binance", "BTC/USDT", _TF, limit=7)
    assert [r[0] for r in got] == [r[0] for r in rows[-7:]]     # 最新 7 根，升序
    assert len(store.load_rows("binance", "BTC/USDT", _TF)) == 20
    assert len(store.load_df("binance", "BTC/USDT", _TF, limit=1000)) == 20


def test_load_from_exchange_filters_unclosed(store, monkeypatch):
    rows, forming_ts = _rows(5, forming=True)
    monkeypatch.setattr(bdl, "_fetch_binance_public", _fake_fetch(rows))
    df = asyncio.run(bdl.load_from_exchange("binance", "BTC/USDT", _TF, limit=10))
    assert len(df) == 5                                    # 未收盘那根不返回
    assert store.coverage("binance", "BTC/USDT", _TF)["count"] == 5   # 也不入库
    assert forming_ts is not None


# ---------------- 2) 尾部一致性检测 + 覆盖（可见告警） ----------------

def test_refresh_tail_overwrites_only_mismatching(store, monkeypatch, caplog):
    rows, _ = _rows(6, close0=100.0)
    store.save_rows("binance", "BTC/USDT", _TF, rows)
    native = [list(r) for r in rows[-5:]]                  # 原生尾部（正确值）
    for r in native[-3:]:                                  # 后 3 根本地是脏的
        r[4] = float(r[4]) + 7.0                           # close 偏小 7
        r[5] = float(r[5]) * 0.5                           # volume 偏小一半
    store.save_rows("binance", "BTC/USDT", _TF, native)    # 用脏值覆盖（模拟历史脏尾）
    clean_native = [list(r) for r in rows[-5:]]
    monkeypatch.setattr(bdl, "_fetch_binance_public", _fake_fetch(clean_native))

    with caplog.at_level(logging.WARNING, logger="backtest.data_loader"):
        res = asyncio.run(bdl.refresh_tail_if_needed("binance", "BTC/USDT", _TF,
                                                     tail=5, force=True))
    assert res == {"checked": 5, "mismatch": 3, "refreshed": 3,
                   "missing_in_local": 0, "skipped": ""}
    after = {int(r[0]): r for r in store.load_rows("binance", "BTC/USDT", _TF)}
    for r in clean_native:
        assert after[int(r[0])][1:] == pytest.approx(r[1:])   # 已用原生覆盖
    assert after[int(rows[0][0])][1:] == pytest.approx(rows[0][1:])  # 段外未动
    assert any("尾部一致性刷新" in rec.getMessage() for rec in caplog.records), \
        "刷新必须可见（warning），不能静默"


def test_refresh_tail_clean_data_writes_nothing(store, monkeypatch):
    rows, _ = _rows(5, close0=100.0)
    store.save_rows("binance", "BTC/USDT", _TF, rows)
    monkeypatch.setattr(bdl, "_fetch_binance_public", _fake_fetch(rows))
    calls = []
    orig = store.save_rows

    def spy(*a, **k):
        calls.append(a)
        return orig(*a, **k)

    monkeypatch.setattr(store, "save_rows", spy)
    res = asyncio.run(bdl.refresh_tail_if_needed("binance", "BTC/USDT", _TF,
                                                 tail=5, force=True))
    assert res["mismatch"] == 0 and res["refreshed"] == 0
    assert calls == [], "一致的数据不得被改写"


def test_refresh_tail_dry_run_reports_without_writing(store, monkeypatch, caplog):
    rows, _ = _rows(5, close0=100.0)
    store.save_rows("binance", "BTC/USDT", _TF, rows)
    bad = [list(r) for r in rows]
    bad[-1][4] = float(bad[-1][4]) + 5.0
    store.save_rows("binance", "BTC/USDT", _TF, bad)
    monkeypatch.setattr(bdl, "_fetch_binance_public", _fake_fetch(rows))
    with caplog.at_level(logging.WARNING, logger="backtest.data_loader"):
        res = asyncio.run(bdl.refresh_tail_if_needed("binance", "BTC/USDT", _TF,
                                                     tail=5, force=True, dry_run=True))
    assert res["mismatch"] == 1 and res["refreshed"] == 0
    still_bad = {int(r[0]): r for r in store.load_rows("binance", "BTC/USDT", _TF)}
    assert still_bad[int(bad[-1][0])][4] == pytest.approx(bad[-1][4])   # 未写库
    assert any("dry_run" in rec.getMessage() for rec in caplog.records)


# ---------------- 3) 离线兜底：告警不抛错 ----------------

def test_refresh_tail_offline_warns_and_returns(store, monkeypatch, caplog):
    rows, _ = _rows(5)
    store.save_rows("binance", "BTC/USDT", _TF, rows)

    async def boom(*a, **k):  # noqa: ARG001
        raise ConnectionError("no network")

    monkeypatch.setattr(bdl, "_fetch_binance_public", boom)
    with caplog.at_level(logging.WARNING, logger="backtest.data_loader"):
        res = asyncio.run(bdl.refresh_tail_if_needed("binance", "BTC/USDT", _TF,
                                                     tail=5, force=True))
    assert "ConnectionError" in res["skipped"] and res["refreshed"] == 0
    assert any("尾部一致性校验失败" in rec.getMessage() for rec in caplog.records)
    assert store.coverage("binance", "BTC/USDT", _TF)["count"] == 5   # 数据未动


def test_refresh_tail_non_binance_skipped(store):
    res = asyncio.run(bdl.refresh_tail_if_needed("okx", "BTC/USDT", _TF, force=True))
    assert "非 binance" in res["skipped"]


def test_refresh_tail_throttled(store, monkeypatch):
    rows, _ = _rows(5)
    store.save_rows("binance", "BTC/USDT", _TF, rows)
    n = {"call": 0}

    async def counting(symbol, timeframe, since_ms, limit, end_ms=None):  # noqa: ARG001
        n["call"] += 1
        return [list(r) for r in rows]

    monkeypatch.setattr(bdl, "_fetch_binance_public", counting)
    asyncio.run(bdl.refresh_tail_if_needed("binance", "BTC/USDT", _TF, tail=5, force=True))
    second = asyncio.run(bdl.refresh_tail_if_needed("binance", "BTC/USDT", _TF, tail=5))
    assert n["call"] == 1 and "节流" in second["skipped"]


# ---------------- 端到端：训练取数入口同时做两件事 ----------------

def test_load_klines_cached_refreshes_tail_and_drops_unclosed(store, monkeypatch, caplog):
    """训练/回测共用入口：脏尾被刷新 + 未收盘那根不进 df。"""
    rows, forming_ts = _rows(20, forming=True, close0=50.0)
    store.save_rows("binance", "BTC/USDT", _TF, rows, include_unclosed=True)
    dirty = [list(r) for r in rows]
    for r in dirty[-3:]:                     # 尾部 3 根（含未收盘那根）值被弄脏
        r[4] = float(r[4]) - 3.0
    store.save_rows("binance", "BTC/USDT", _TF, dirty, include_unclosed=True)
    clean = [list(r) for r in rows[-5:]]
    monkeypatch.setattr(bdl, "_fetch_binance_public", _fake_fetch(clean))

    with caplog.at_level(logging.WARNING, logger="backtest.data_loader"):
        df = asyncio.run(bdl.load_klines_cached("binance", "BTC/USDT", _TF, limit=10))

    assert len(df) == 10                                        # 已收盘的最新 10 根
    assert forming_ts not in [int(t.timestamp() * 1000) for t in df.index]
    after = {int(r[0]): r for r in store.load_rows("binance", "BTC/USDT", _TF)}
    for r in clean[:-1]:                                        # 已收盘的两根脏值被修复
        assert after[int(r[0])][4] == pytest.approx(r[4])
    assert any("尾部一致性刷新" in rec.getMessage() for rec in caplog.records)
