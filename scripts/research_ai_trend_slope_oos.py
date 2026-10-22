"""样本外验证：`ai_trend` 的 `slope_enter` 候选值是否站得住（2026-10-22）。

背景：稳健性扫描（`scripts/research_ai_trend_robustness.py`）在
**BTC/USDT 1h 的 4 段样本上**发现 `slope_enter=1.5` 明显更好（+21.54%、4/4 段为正）。
但那个取值是**在同一批数据上挑出来的** ⇒ 存在选择偏差，不能直接改默认值。

本脚本做**样本外检验**：换标的、换周期（ETH/USDT 1h、BTC/USDT 15m、ETH/USDT 15m），
看 `slope_enter=1.5` 是否仍然不劣于默认 2.0。
- 若 OOS 上仍占优或持平 ⇒ 值得进入"部署门"流程（走 oos_ret>0 + PBO/DSR），而不是直接改默认值；
- 若 OOS 上明显劣化 ⇒ 判定为**过拟合**，维持默认 2.0，并把这条写进结项结论。

输出：docs/research/ai-trend-slope-oos.md
"""
import asyncio
import pathlib
import statistics
import sys

sys.path.insert(0, r"C:\Users\sbxg\Desktop\crypto_ai_trader")

ROOT = pathlib.Path(r"C:\Users\sbxg\Desktop\crypto_ai_trader")
OUT = ROOT / "docs" / "research" / "ai-trend-slope-oos.md"
DATASETS = [("ETH/USDT", "1h"), ("BTC/USDT", "15m"), ("ETH/USDT", "15m")]
CANDIDATES = [1.25, 1.5, 1.75, 2.0, 2.5]
WINDOWS = 4
N = 3000


def _run(df, params, sym, tf):
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    cfg = BacktestConfig(symbol=sym, timeframe=tf, strategy_name="ai_trend",
                         strategy_params=params, start_cash=10000.0,
                         fee_rate=0.001, slippage=0.0005)
    r = run_backtest_fast(df, cfg)
    m = r.get("metrics") or {}
    return (float(m.get("total_return") or 0.0),
            float(m.get("max_drawdown") or 0.0),
            int(m.get("total_trades") or 0))


async def main():
    from backtest.data_loader import load_klines_cached
    from strategies import get_strategy

    defaults = dict(get_strategy("ai_trend").params)
    lines = [
        "# `ai_trend` 的 `slope_enter`：样本外验证（2026-10-22）", "",
        "## 为什么需要这一步", "",
        "稳健性扫描在 **BTC/USDT 1h 的 4 段样本上**发现 `slope_enter=1.5` 显著更好",
        "（+21.54% vs 默认 2.0 的 +7.04%，且 4/4 段为正）。但该取值是在**同一批数据上**",
        "选出来的 ⇒ 存在**选择偏差**，不能据此改默认值。", "",
        "## 方法", "",
        f"- 样本外数据：{', '.join(f'{s} {t}' for s, t in DATASETS)}，各 {N} 根，切 {WINDOWS} 段",
        "- 成本：fee 0.1% + 滑点 0.05%",
        f"- 候选 slope_enter：{CANDIDATES}（其余参数取默认）",
        "- 判据：每个数据集上 **正收益段数** 与 **4 段合计**", "",
    ]
    summary = []
    for sym, tf in DATASETS:
        try:
            df = await load_klines_cached("binance", sym, tf, limit=N)
        except Exception as e:  # noqa: BLE001
            lines.append(f"### {sym} {tf} —— 数据不可用（{type(e).__name__}），跳过")
            continue
        n = len(df)
        seg = n // WINDOWS
        parts = [df.iloc[w * seg:(w + 1) * seg] for w in range(WINDOWS)]
        lines += [f"### {sym} {tf}（{n} 根，{WINDOWS}×{seg}）", "",
                  "| slope_enter | 4 段合计 | 正收益段 | 最差段 | 中位 | MDD | 交易数 |",
                  "|---|---|---|---|---|---|---|"]
        row_res = {}
        for c in CANDIDATES:
            p = dict(defaults)
            p["slope_enter"] = c
            rets, mdd, trades = [], 0.0, 0
            for part in parts:
                r, dd, t = _run(part, p, sym, tf)
                rets.append(r)
                mdd = max(mdd, dd)
                trades += t
            row_res[c] = (sum(rets), sum(1 for x in rets if x > 0), min(rets),
                          statistics.median(rets), mdd, trades)
            mark = "  ← 默认" if abs(c - float(defaults.get("slope_enter"))) < 1e-9 else ""
            print(f"{sym} {tf} slope={c}: ret4={sum(rets) * 100:+7.2f}%  "
                  f"正段={sum(1 for x in rets if x > 0)}/{WINDOWS}  "
                  f"最差={min(rets) * 100:+6.2f}%{mark}")
            lines.append(
                f"| {c}{mark} | {sum(rets) * 100:+.2f}% | "
                f"{sum(1 for x in rets if x > 0)}/{WINDOWS} | {min(rets) * 100:+.2f}% | "
                f"{statistics.median(rets) * 100:+.2f}% | {mdd * 100:.2f}% | {trades} |")
        lines.append("")
        summary.append((sym, tf, row_res))

    # 汇总判定
    lines += ["## 汇总判定", "",
              "| 数据集 | slope=1.5 合计 | 默认(2.0) 合计 | 差 | 1.5 正段 | 2.0 正段 |",
              "|---|---|---|---|---|---|"]
    wins = ties = losses = 0
    for sym, tf, rr in summary:
        if 1.5 not in rr or 2.0 not in rr:
            continue
        a, b = rr[1.5], rr[2.0]
        d = (a[0] - b[0]) * 100
        if d > 0.5:
            wins += 1
        elif d < -0.5:
            losses += 1
        else:
            ties += 1
        lines.append(f"| {sym} {tf} | {a[0] * 100:+.2f}% | {b[0] * 100:+.2f}% | "
                     f"{d:+.2f}pp | {a[1]}/{WINDOWS} | {b[1]}/{WINDOWS} |")
    lines += ["", f"**样本外：1.5 胜 {wins} / 平 {ties} / 负 {losses}**", ""]
    if wins >= max(1, losses) and wins > 0:
        verdict = ("`slope_enter=1.5` 在样本外**不劣于**默认 → 值得进入部署门流程"
                   "（oos_ret>0 + PBO/DSR），**不是直接改默认值**。")
    else:
        verdict = ("`slope_enter=1.5` 在样本外**劣化** → 判定为过拟合，"
                   "维持默认 2.0，此路封存（与因子挖掘封存结论同向）。")
    lines += ["## 结论", "", verdict, "",
              "## 口径限制", "",
              "- 3 个样本外数据集 × 4 段 = 12 段，仍属小样本；方向性证据，非显著性结论。",
              "- 乐观执行口径（`limit_order_model=none`），真实成交会更差。",
              "- **本实验不改变任何默认参数**：候选值要落地必须走既有部署门"
              "（oos_ret>0 + PBO/DSR 体检），否则就是拿回测当结论。", ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n{verdict}\n已写 {OUT}")


asyncio.run(main())
