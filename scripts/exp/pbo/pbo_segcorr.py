# -*- coding: utf-8 -*-
"""PBO 第 3 步：**跨配方共同变动**检验（决定 PBO 能否按"0.5 ⇔ 无信息"解读）。

问题：PBO 的分布中心只有在"各配方收益互相独立"时才等于 0.5。若同一时段各配方
收益同向（共同行情 / 共同成本结构），任何配方的段画像都被"哪一段行情好"驱动，
PBO 会天然低于 0.5 —— 这时 PBO 小并不等于"选择有信息"。

做法：算"每列与子段共同成分的跨段相关"，并用逐列循环移位构造 null；
再算剔除共同成分后的 demeaned PBO 作对照。结果合并进 pbo_results.json。
"""
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

from pbo_cscv import segment_correlation_test  # noqa: E402
import pbo_run  # noqa: E402


def main():
    rows = pbo_run.load_rounds()
    res = {"S_list": pbo_run.S_LIST, "n_perm": 200, "by_symbol_cost": {}}
    for symbol in ("BTC/USDT", "ETH/USDT"):
        for cost in pbo_run.COST_RUNS:
            R, names, meta = pbo_run.build_panel(symbol, rows, "eq", cost,
                                                 *pbo_run.build_mat(symbol))
            rec = {"n_combos": int(R.shape[1]), "T": int(R.shape[0]), "by_S": {}}
            for S in pbo_run.S_LIST:
                t = segment_correlation_test(R, S, n_perm=200)
                rec["by_S"][str(S)] = t
                print("[%s cost=%s S=%-2d] 平均跨配方相关=%.3f (null 均值 %.3f, "
                      "p95 %.3f)  段共同成分 std=%.3e | PBO raw=%.4f demeaned=%.4f" % (
                          symbol, cost, S, t["avg_corr_true"], t["null_corr_mean"],
                          t["null_corr_p95"], t["seg_common_std"],
                          t["pbo_raw"], t["pbo_demeaned"]))
            res["by_symbol_cost"]["%s|%s" % (symbol, cost)] = rec
    (OUT / "pbo_segcorr.json").write_text(
        json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("\n已写 pbo_segcorr.json")


if __name__ == "__main__":
    main()
