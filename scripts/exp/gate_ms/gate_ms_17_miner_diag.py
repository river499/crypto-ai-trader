"""诊断 2：真实 train_factor_miner 一轮（合成夹具）在新/旧门下的 report 差异。"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import factors.analysis as fa                                       # noqa: E402
from drl.factor_miner import train_factor_miner                     # noqa: E402
from tests.test_drl_optimizations import _directional_fixture       # noqa: E402

df, mat, _ics = _directional_fixture(n=600)
cfg = {"episodes": 4, "n_episodes": 2, "ppo_epochs": 1, "mini_batch_size": 8,
       "max_steps": 2, "ic_window": 30, "seed": 5, "fitness_mode": "net",
       "cost_per_turn": 0.002, "net_fitness_scale": 500.0,
       "round_no": 5, "symbol": "BTC/USDT", "timeframe": "4h"}

for on in (False, True):
    fa.MULTISCALE_IC_GATE = on
    with tempfile.TemporaryDirectory() as td:
        c = dict(cfg, trials_ledger_path=str(Path(td) / "trials.jsonl"))
        res = train_factor_miner(df, mat=mat, cfg=c)
    rep = res["report"]
    print(f"\n[{'新门' if on else '旧门'}] selected={res['selected_factors']} "
          f"weights={ {k: round(v, 3) for k, v in res['weights'].items()} }")
    print("   report = " + json.dumps({k: v for k, v in rep.items() if k != "ic_scales"},
                                      ensure_ascii=False))
    if "ic_scales" in rep:
        print("   ic_scales = " + json.dumps(rep["ic_scales"], ensure_ascii=False))
fa.MULTISCALE_IC_GATE = True
