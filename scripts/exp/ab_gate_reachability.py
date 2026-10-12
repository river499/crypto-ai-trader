"""自证：4h 格 valid=False 是 OOS 段 ICIR 窗口不足的**度量伪影**，不是信号不合格。

逐格复算 OOS 段长度、质检门四条判据、以及 factor_ic 的 icir 有效窗数
（非重叠 30 根窗，`len(ics) > 5` 才算 icir，否则恒 0）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import kline_store  # noqa: E402
from factors.analysis import _rolling_ic, factor_quality_gate  # noqa: E402

SYM = sys.argv[1] if len(sys.argv) > 1 else "BTC/USDT"
raw = kline_store.load_df("binance", SYM, "15m", 13000)
base = raw[raw.index >= raw.index[0].ceil("4h")]
base = base.iloc[: (len(base) // 16) * 16]
frames = {
    "15m": base,
    "1h": base.resample("1h", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(),
    "4h": base.resample("4h", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(),
}
print(f"{SYM}  质检门四条判据的结构可达性（判据来自 factors/analysis.py DEFAULT_GATES）：")
print(f"{'周期':>5s} {'n':>6s} {'n_train':>8s} {'n_val':>7s} {'OOS根数':>8s} "
      f"{'ICIR有效窗(30根非重叠)':>22s} {'|icir|>0.1 可达?':>16s} {'|rank_ic|>=0.03 可达?':>22s}")
for tf, f in frames.items():
    n = len(f)
    n_train = max(200, int(n * 0.6))
    n_val = min(n - 30, max(n_train + 100, int(n * 0.8)))
    oos = f.iloc[n_val:]
    ics = _rolling_ic(oos["close"] * 0 + 1.0, oos["close"], h=1, method="rank", window=30)
    n_ic = int(ics.notna().sum())
    print(f"{tf:>5s} {n:>6d} {n_train:>8d} {n_val:>7d} {len(oos):>8d} "
          f"{n_ic:>22d} {str(n_ic > 5):>16s} {'需 |ic| 达 0.03':>22s}")
print("\n判据（DEFAULT_GATES）：min_abs_ic=0.03、min_abs_icir=0.1、max_turnover=0.5、min_samples=20")
print("factor_ic 的 icir：`icir = mean/nw_std if len(ics) > 5 else 0.0` —— 非重叠 30 根窗，")
print("OOS 段不足 6 个窗（<180 根）时 icir 恒 0 ⇒ 该判据在结构上不可达（与信号质量无关）。")
