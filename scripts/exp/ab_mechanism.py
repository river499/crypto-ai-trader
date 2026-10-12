"""机制量化：各周期的 σ(fwd)/根、分段天数、gross 与 cost 的周期关系。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".optim"))

from ab_tf_cost import load_base, resample  # noqa: E402
from factors.analysis import forward_returns  # noqa: E402

HOURS = {"15m": 0.25, "1h": 1.0, "4h": 4.0}
base, _ = load_base()
for tf in ("15m", "1h", "4h"):
    f = resample(base, tf)
    fwd = forward_returns(f["close"], 1).dropna()
    bars = len(f)
    n_train = max(200, int(bars * 0.6))
    n_val = min(bars - 30, max(n_train + 100, int(bars * 0.8)))
    val_bars, oos_bars = n_val - n_train, bars - n_val
    h = HOURS[tf]
    print(f"{tf}: bars={bars} sigma(fwd)={fwd.std():.3e} |fwd|med={fwd.abs().median():.3e} "
          f"train={n_train}({n_train*h/24:.0f}天) val={val_bars}({val_bars*h/24:.0f}天) "
          f"oos={oos_bars}({oos_bars*h/24:.0f}天) 总跨度={bars*h/24:.0f}天")
