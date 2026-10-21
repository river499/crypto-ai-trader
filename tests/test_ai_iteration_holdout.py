"""Round 3 回归：迭代提示词不得泄漏留出段（R3-18）+ 时间戳分辨率陷阱。

背景：验证门用「留出段」裁决迭代候选，因此喂给 AI 的快照**必须只含选优段**。
原实现只在"快照长度 == 校验窗长度"时截断，而生产上快照只有最近 ~120 根、
校验窗 800 根 ⇒ 截断从未生效，实测 **120/120 根全部落在留出段内**（AI 对着留出集设计）。
"""
from __future__ import annotations

import pandas as pd
import pytest

from ai.iteration import (_ITER_IS_FRACTION, _cut_by_offset, _df_to_candles,
                          _prompt_snap_truncated)
from backtest.data_loader import generate_demo

FULL_N = 800


def _full_df(n: int = FULL_N) -> pd.DataFrame:
    return generate_demo(n=n, start_price=100.0, timeframe="1h", seed=42)


def _split(df: pd.DataFrame):
    n_is = int(len(df) * _ITER_IS_FRACTION)
    return df.iloc[:n_is], df.iloc[n_is:], n_is


def _boundary_ms(df: pd.DataFrame, n_is: int) -> int:
    return int(df.index[n_is].timestamp() * 1000)


def test_df_to_candles_timestamps_are_milliseconds():
    """pandas 3.x 的 DatetimeIndex 可能是 ms/us/ns 分辨率：不能用 astype('int64')//1e6。

    （本仓库 `backtest/data_loader.py::_parse_ts` 的注释警告过同一件事。）
    """
    df = _full_df(50)
    candles = _df_to_candles(df, 10)
    assert len(candles) == 10
    expected = int(df.index[-1].timestamp() * 1000)
    assert candles[-1][0] == expected
    # 2020 年之后的毫秒时间戳必然是 13 位（1e12~2e12）；踩了纳秒假设会得到 ~1e6
    assert 10 ** 12 < candles[-1][0] < 10 ** 13


def test_snapshot_entirely_in_holdout_is_rebuilt_from_is_tail():
    """生产形态：快照=最近 120 根，全部位于留出段 → 必须改用选优段尾部重建。"""
    df = _full_df()
    is_df, _oos, n_is = _split(df)
    boundary = _boundary_ms(df, n_is)

    snap = {"symbol": "BTC/USDT", "timeframe": "1h", "price": float(df["close"].iloc[-1]),
            "candles": _df_to_candles(df, 120)}
    # 前置：确认这份快照确实整体落在留出段（否则用例失去意义）
    assert all(c[0] >= boundary for c in snap["candles"])

    out = _prompt_snap_truncated(snap, df, is_df)
    cut = out["candles"]
    assert cut, "不能因为'快照全在留出段'就放弃截断"
    assert all(c[0] < boundary for c in cut), "不得把留出段K线喂给 AI"
    assert len(cut) <= 150


def test_snapshot_equal_to_validation_window_keeps_only_is():
    df = _full_df()
    is_df, _oos, n_is = _split(df)
    boundary = _boundary_ms(df, n_is)
    snap = {"symbol": "BTC/USDT", "timeframe": "1h", "candles": _df_to_candles(df)}
    cut = _prompt_snap_truncated(snap, df, is_df)["candles"]
    assert len(cut) == n_is
    assert all(c[0] < boundary for c in cut)


def test_truncation_works_without_timestamps():
    """索引不是时间（无 .timestamp）时按算术偏移切分，不回归成"放弃截断"。"""
    df = _full_df()
    _is_df, _oos, n_is = _split(df)
    flat = pd.DataFrame({c: [1.0] * FULL_N
                         for c in ("open", "high", "low", "close", "volume")})
    snap = {"symbol": "BTC/USDT", "timeframe": "1h",
            "candles": [[i, 1.0, 1.0, 1.0, 1.0, 1.0] for i in range(FULL_N)]}
    out = _prompt_snap_truncated(snap, flat, flat.iloc[:n_is])
    assert len(out["candles"]) == n_is


@pytest.mark.parametrize("full_len,is_len,n_candles,want", [
    # 语义：快照是**全窗口的后缀**，其起点下标 = full_len - n_candles；
    # 落在选优段内的根数 = max(0, is_len - 起点下标)
    (800, 480, 800, 480),    # 快照==全窗口（起点 0）
    (800, 480, 120, 0),      # 快照=最后 120 根（起点 680 > 480）→ 0，由上层用选优段尾部重建
    (800, 480, 400, 80),     # 起点 400 → 选优段还剩 80 根
    (800, 480, 480, 160),    # 起点 320 → 可见 320..479 = 160 根
    # 异常输入（快照比窗口还长，调用方本会用 `len(candles) <= len(full_df)` 拦住）：
    # 起点按 0 处理 ⇒ 取前 is_len 根，不越界、不抛异常
    (800, 480, 1000, 480),
])
def test_cut_by_offset_arithmetic(full_len, is_len, n_candles, want):
    candles = [[i, 1, 1, 1, 1, 1] for i in range(n_candles)]
    assert len(_cut_by_offset(candles, full_len, is_len)) == want
