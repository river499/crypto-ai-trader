"""一行回退的**逐位**证明：改动前实现 vs 新代码（MULTISCALE_IC_GATE=False）。

做法：`git show <改动前的提交>:factors/analysis.py` 取出旧实现（只依赖 numpy/pandas，可独立
导入；提交号显式钉住 = d154fe7「docs+exp: 因子池能力扫描…ICIR 窗长口径问题」，
即本次度量修复的父提交），在同一批输入上逐键比对 factor_quality_gate / factor_ic 的输出
（生产标签路径 = 默认 fwd）。**钉住提交号而非 HEAD**，才能在修复被提交后重复复跑。
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sqlite3
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp" / "pool"))

from backtest import kline_store                                    # noqa: E402
import factors.analysis as new                                      # noqa: E402
from factors.engine import compute_factor_matrix                    # noqa: E402
BASE_COMMIT = os.environ.get("GATE_MS_BASE_COMMIT", "d154fe7")
SRC = subprocess.run(["git", "show", f"{BASE_COMMIT}:factors/analysis.py"], cwd=ROOT,
                     capture_output=True, text=True, encoding="utf-8",
                     check=True).stdout
LEG = ROOT / ".optim" / "_legacy_analysis_head.py"
LEG.write_text(SRC, encoding="utf-8")
spec = importlib.util.spec_from_file_location("legacy_analysis_head", LEG)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
print(f"HEAD 版已载入（{len(SRC)} 字节）；旧版有 fwd 参数？"
      f"{'fwd' in old.factor_quality_gate.__code__.co_varnames}")

uri = "file:" + str(ROOT / "data" / "klines.db").replace("\\", "/") + "?mode=ro"
kline_store._local.conn = sqlite3.connect(uri, uri=True)
df = kline_store.load_df("binance", "BTC/USDT", "4h")
mat_all = compute_factor_matrix(df)
cols = list(mat_all.columns)

new.MULTISCALE_IC_GATE = False
diffs: list[str] = []
n_cmp = 0
for n in (400, 1200, 2400, len(df)):
    sl = slice(len(df) - n, len(df))
    close = df["close"].iloc[sl]
    for c in cols:
        f = mat_all[c].iloc[sl]
        a = old.factor_quality_gate(f, close, h=1)
        b = new.factor_quality_gate(f, close, h=1)
        n_cmp += 1
        if set(a) != set(b):
            diffs.append(f"[keys] n={n} {c}: {sorted(set(a) ^ set(b))}")
            continue
        bad = [k for k in a if a[k] != b[k]]
        if bad:
            diffs.append(f"[vals] n={n} {c}: {[(k, a[k], b[k]) for k in bad][:3]}")
        ia = old.factor_ic(f, close, h=1)
        ib = new.factor_ic(f, close, h=1)
        bad2 = [k for k in ia if ia[k] != ib[k]]
        if bad2:
            diffs.append(f"[ic ] n={n} {c}: {[(k, ia[k], ib[k]) for k in bad2][:3]}")
new.MULTISCALE_IC_GATE = True

print(f"逐位比对 {n_cmp} 个 (n, 因子) 组合（factor_quality_gate 全部键 + factor_ic 全部键）")
print(f"不一致：{len(diffs)}")
for d in diffs[:10]:
    print("  " + d)
(ROOT / ".optim" / "_gate_ms_revert_proof.json").write_text(
    json.dumps({"compared": n_cmp, "mismatch": diffs, "keys": sorted(
        old.factor_quality_gate(mat_all[cols[0]].iloc[-400:], df["close"].iloc[-400:], h=1))},
        ensure_ascii=False, indent=1), encoding="utf-8")
print("→ .optim/_gate_ms_revert_proof.json")
