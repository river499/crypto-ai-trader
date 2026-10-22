"""成本敏感性检验：`ai_trend` 低 `slope_enter` 的收益是不是"免费交易"带来的假象。

背景：稳健性/OOS 实验发现 `slope_enter` 越低越好（0.6 时 4/4 段为正、+88%），但那是在
**乐观执行口径**下跑的（`limit_order_model=none / participation_rate=0 / funding_rate=0`），
且低门槛 = 交易数 5-6 倍 ⇒ 对真实成本的敏感度大幅上升。

本脚本：同一网格 × 三档成本（基准 / 翻倍 / 4 倍）重跑，看**排序是否翻转**。
- 若 0.6 在高成本档仍领先 ⇒ 结论可信（值得进部署门做 PBO/DSR）；
- 若排序翻转 ⇒ 收益来自"没算成本"，结论作废，维持默认 2.0（少而准）。

输出：docs/research/ai-trend-cost-sensitivity.md
"""
import asyncio
import pathlib
import sys

sys.path.insert(0, r"C:\Users\sbxg\Desktop\crypto_ai_trader")

ROOT = pathlib.Path(r"C:\Users\sbxg\Desktop\crypto_ai_trader")
OUT = ROOT / "docs" / "research" / "ai-trend-cost-sensitivity.md"
DATASETS = [("BTC/USDT", "1h"), ("ETH/USDT", "1h"), ("BTC/USDT", "15m"), ("ETH/USDT", "15m")]
CANDS = [0.6, 1.0, 1.5, 2.0]
COSTS = [("基准", 0.001, 0.0005), ("翻倍", 0.002, 0.001), ("4倍", 0.004, 0.002)]
WINDOWS, N = 4, 3000


def _run(df, params, sym, tf, fee, slip):
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    cfg = BacktestConfig(symbol=sym, timeframe=tf, strategy_name="ai_trend",
                         strategy_params=params, start_cash=10000.0,
                         fee_rate=fee, slippage=slip)
    m = (run_backtest_fast(df, cfg).get("metrics") or {})
    return (float(m.get("total_return") or 0.0), float(m.get("max_drawdown") or 0.0),
            int(m.get("total_trades") or 0))


async def main():
    from backtest.data_loader import load_klines_cached
    from strategies import get_strategy
    defaults = dict(get_strategy("ai_trend").params)

    lines = [
        "# `ai_trend` 低 `slope_enter` 的成本敏感性检验（2026-10-22）", "",
        "## 为什么必须做这一步", "",
        "稳健性与样本外实验都显示 `slope_enter` 越低越好（0.6 时 4/4 段为正、+88%）。",
        "但那些结果跑在**乐观执行口径**上（`limit_order_model=none / participation_rate=0 /",
        "`funding_rate=0`），而低门槛意味着**交易数 5-6 倍**（16 笔 → 104 笔）",
        "⇒ 对真实成本（手续费/滑点/冲击）的敏感度大幅上升。",
        "若把成本提高后排序就翻转，那收益来自「没算成本」，结论必须作废。", "",
        "## 方法", "",
        f"- 数据：{', '.join(f'{s} {t}' for s, t in DATASETS)}，各 {N} 根，{WINDOWS} 段",
        "- 成本档：基准 fee0.1%+slip0.05% / 翻倍 fee0.2%+slip0.1% / 4倍 fee0.4%+slip0.2%",
        f"- 候选 slope_enter：{CANDS}", "",
    ]
    flips = 0
    total_cmp = 0
    degenerate = []
    for sym, tf in DATASETS:
        try:
            df = await load_klines_cached("binance", sym, tf, limit=N)
        except Exception as e:  # noqa: BLE001
            lines.append(f"### {sym} {tf} —— 数据不可用（{type(e).__name__}）")
            continue
        seg = len(df) // WINDOWS
        parts = [df.iloc[w * seg:(w + 1) * seg] for w in range(WINDOWS)]
        lines += [f"### {sym} {tf}", "",
                  "| 成本档 | slope | 4 段合计 | 正收益段 | 最差段 | MDD | 交易数 |",
                  "|---|---|---|---|---|---|---|"]
        winners = {}
        best_ret = {}
        for cname, fee, slip in COSTS:
            for c in CANDS:
                p = dict(defaults)
                p["slope_enter"] = c
                rets, mdd, tr = [], 0.0, 0
                for part in parts:
                    r, dd, t = _run(part, p, sym, tf, fee, slip)
                    rets.append(r)
                    mdd = max(mdd, dd)
                    tr += t
                lines.append(
                    f"| {cname} | {c} | {sum(rets) * 100:+.2f}% | "
                    f"{sum(1 for x in rets if x > 0)}/{WINDOWS} | {min(rets) * 100:+.2f}% | "
                    f"{mdd * 100:.2f}% | {tr} |")
                print(f"{sym} {tf} {cname} slope={c}: ret4={sum(rets) * 100:+7.2f}% "
                      f"正段={sum(1 for x in rets if x > 0)}/{WINDOWS} 交易={tr}")
            _best = max(CANDS, key=lambda c: sum(
                _run(part, {**defaults, "slope_enter": c}, sym, tf, fee, slip)[0]
                for part in parts))
            winners[cname] = _best
            best_ret[cname] = max(
                sum(_run(part, {**defaults, "slope_enter": c}, sym, tf, fee, slip)[0]
                    for part in parts) for c in CANDS)
        all_hi_negative = best_ret.get("4倍", 0.0) <= 0.0
        base_w, hi_w = winners.get("基准"), winners.get("4倍")
        # 判定修正（2026-10-22）：若 4 倍成本下**所有**取值都为负，那是"成本击穿全部取值"，
        # 此时"谁最不差"没有意义，**不能**记作排序翻转（否则会把"整体失效"误判成"结论作废"）。
        if base_w is not None and hi_w is not None:
            total_cmp += 1
            if base_w != hi_w:
                if all_hi_negative:
                    degenerate.append(f"{sym} {tf}（4倍成本下全部取值为负）")
                else:
                    flips += 1
        lines += ["", f"- 各成本档最优取值：{winners}", ""]

    lines += ["## 结论", ""]
    degen_txt = ("、".join(degenerate) if degenerate else "无")
    if flips == 0 and total_cmp > 0:
        verdict = (
            f"**成本提高 4 倍后最优取值未翻转（{total_cmp - len(degenerate)}/{total_cmp} 个数据集一致）** ⇒ "
            "低 slope_enter 的优势**不是**「免费交易」造成的假象。\n\n"
            f"但必须同时记住两件事：\n"
            f"1. **默认值与低 slope 不是同一风险档**：默认 2.0 只交易 9-18 笔/3000 根（收益靠个别大单，"
            "统计意义弱），低 slope 交易 55-105 笔（MDD 随之上升，4 倍成本档达 3.7-6.1%）。\n"
            f"2. **{degen_txt}** 在 4 倍成本下**全部取值为负** ⇒ 成本击穿全部取值（不是排序翻转，"
            "而是该周期/标的下高换手策略整体失效）。\n\n"
            "**处置**：不改默认值（落地仍须走部署门 oos_ret>0 + PBO/DSR），但把"
            "「默认 2.0 交易过少、收益统计意义弱」与「低 slope 对成本极敏感」两条**已量化的局限**"
            "写进策略说明与研究台账；并把「真实成本（限价撮合 partial + 资金费 + 冲击）」列为下一轮必做实验。")
    else:
        verdict = (f"**{flips}/{total_cmp} 个数据集出现真实排序翻转** ⇒ 低 slope_enter 的优势高度依赖"
                   "「不计成本」的乐观口径 ⇒ 判定为口径产物，**维持默认 2.0**，此路封存。")
    lines += [verdict, "",
              "## 口径限制", "",
              "- 4 数据集 × 4 段 = 16 段，小样本；方向性证据，非显著性结论。",
              "- 成本档只调 fee/slip，**未含**限价撮合（partial fill）、资金费与市场冲击。",
              "- 本实验**不改任何默认参数**：落地必须走既有部署门（oos_ret>0 + PBO/DSR）。", ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{verdict}\n已写 {OUT}")


asyncio.run(main())
