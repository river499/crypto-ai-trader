"""只读加载 `backtest.kline_store`，**绕过 `backtest/__init__.py`**。

为什么需要：`backtest/__init__.py` 会 import `engine`，而并行会话当时正把
`backtest/engine.py` 改到一半（`NameError: name 'Any' is not defined`）。
本研究的红线是"不碰生产代码"，所以不去修它，改为按文件直接加载
`kline_store`（它只依赖标准库 + `config.settings`）。

同时提供**独立重写**的 `resample_1h_to_4h`：不调用本模块的生产函数，
逐桶用 OHLCV 聚合规则重算，用于与生产结果比对（防"我调用的实现本身有 bug"）。
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
_KS = None


def find_root(start: Path) -> Path:
    """位置无关 ROOT：向上找含 .git 的目录（禁用 parents[N]）。"""
    p = start.resolve()
    for cand in [p, *p.parents]:
        if (cand / ".git").exists():
            return cand
    raise RuntimeError(f"未找到含 .git 的根目录（从 {start} 向上）")


def load_kline_store(root: Path):
    """按文件加载 kline_store（先注册包命名空间，兼容其相对 import）。"""
    global _KS
    if _KS is not None:
        return _KS
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if "backtest" not in sys.modules:
        pkg = types.ModuleType("backtest")
        pkg.__path__ = [str(root / "backtest")]
        pkg.__package__ = "backtest"
        sys.modules["backtest"] = pkg
    spec = importlib.util.spec_from_file_location(
        "backtest.kline_store", root / "backtest" / "kline_store.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 backtest/kline_store.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["backtest.kline_store"] = mod
    spec.loader.exec_module(mod)
    _KS = mod
    return mod


def resample_1h_to_4h_independent(h1: pd.DataFrame) -> pd.DataFrame:
    """**独立实现**的 1h→4h 重采样（不调用生产函数，用于交叉比对）。

    规则与生产一致：桶 = ts.floor('4h')，label=left/closed=left；
    只保留桶内恰好 4 根 1h 的桶；时间戳先去重。
    实现上走显式循环 + 手工聚合，与 pandas .agg 路径不同源。
    """
    h = h1[~h1.index.duplicated(keep="first")]
    ts = h.index
    b = ts.floor("4h")
    rows = []
    # 预取 numpy 视图，避免逐行 .loc
    o = h["open"].to_numpy(float)
    hi = h["high"].to_numpy(float)
    lo = h["low"].to_numpy(float)
    c = h["close"].to_numpy(float)
    v = h["volume"].to_numpy(float)
    # 用 factorize 分组（不依赖 groupby 内部实现）
    codes, uniq = pd.factorize(b, sort=True)
    order = np.argsort(codes, kind="stable")
    codes_s = codes[order]
    bounds = np.searchsorted(codes_s, np.arange(len(uniq) + 1))
    for gi, t in enumerate(uniq):
        sel = order[bounds[gi]:bounds[gi + 1]]
        if sel.size != 4:
            continue
        sel = np.sort(sel)                     # 桶内按时间升序
        rows.append((t, o[sel[0]], hi[sel].max(), lo[sel].min(), c[sel[-1]],
                     v[sel].sum(), int(sel.size)))
    out = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close",
                                      "volume", "n_1h"]).set_index("ts")
    return out
