"""研究实验：**"自动选模式"到底值多少钱？**（2026-10-22）

问题：`ai_trader` 的 `auto` 模式按趋势强度/带宽在四个子策略间切换。
它比"固定用一个子策略"更好吗？离"事后最优"还差多少？
（"事后最优"= 每段事后看哪个子策略赚最多，是不可实现的上界，用来量化剩余空间。）

方法（真实历史数据，含真实成本）：
- 数据：binance BTC/USDT 1h，3000 根（本地 klines 库，本地优先）
- 成本：fee 0.1% + 滑点 0.05%（与实盘口径一致）
- 切成 4 段连续窗口（各 750 根），每段分别跑：4 个固定子策略 + `ai_trader(auto)`
- 派生指标：
  * `regret` = 该段最优子策略收益 - auto 收益（每段"选错模式"的代价）
  * `oracle_gap` = 4 段 oracle 合计 - auto 合计（理论可改善空间）
  * `vs_best_single` = auto 合计 - 全程最佳单一子策略合计（现实基线对比）

输出：docs/research/mode-selection-value.md（表格 + 结论；本脚本入库可复现）
"""
import asyncio
import pathlib
import sys

sys.path.insert(0, r"C:\Users\sbxg\Desktop\crypto_ai_trader")

SYM, TF, N, WINDOWS = "BTC/USDT", "1h", 3000, 4
MODES = ["ai_light", "ai_trend", "ai_grid", "ai_martin"]
OUT = pathlib.Path(r"C:\Users\sbxg\Desktop\crypto_ai_trader\docs\research\mode-selection-value.md")


def _run(df, name, sym, tf):
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    cfg = BacktestConfig(symbol=sym, timeframe=tf, strategy_name=name,
                         start_cash=10000.0, fee_rate=0.001, slippage=0.0005)
    r = run_backtest_fast(df, cfg)
    m = r.get("metrics") or {}
    return (float(m.get("total_return") or 0.0), float(m.get("max_drawdown") or 0.0),
            int(m.get("total_trades") or 0))


async def main():
    from backtest.data_loader import load_klines_cached

    df = await load_klines_cached("binance", SYM, TF, limit=N)
    n = len(df)
    seg = n // WINDOWS
    print(f"data={SYM} {TF} bars={n} segments={WINDOWS}×{seg} "
          f"cost=fee0.1%+slip0.05%\n")

    rows = []
    auto_total = 0.0
    oracle_total = 0.0
    per_mode_total = {m: 0.0 for m in MODES}

    for w in range(WINDOWS):
        part = df.iloc[w * seg:(w + 1) * seg]
        res = {}
        for m in MODES:
            res[m] = _run(part, m, SYM, TF)
            per_mode_total[m] += res[m][0]
        auto = _run(part, "ai_trader", SYM, TF)
        auto_total += auto[0]
        best_mode = max(MODES, key=lambda k: res[k][0])
        best_ret = res[best_mode][0]
        oracle_total += best_ret
        rows.append({"w": w + 1, "res": res, "auto": auto, "best": best_mode,
                     "best_ret": best_ret, "regret": best_ret - auto[0]})
        print(f"窗口{w + 1}: " + " ".join(
            f"{m}={res[m][0] * 100:+.2f}%" for m in MODES) +
            f" | auto={auto[0] * 100:+.2f}% | 最优={best_mode}({best_ret * 100:+.2f}%) "
            f"regret={(best_ret - auto[0]) * 100:+.2f}pp")

    best_single = max(MODES, key=lambda k: per_mode_total[k])
    best_single_ret = per_mode_total[best_single]

    print("\n=== 汇总（4 段合计，各段资金独立 10000）===")
    for m in MODES:
        print(f"  固定 {m:10} {per_mode_total[m] * 100:+7.2f}%")
    print(f"  固定最优单策略 {best_single:10} {best_single_ret * 100:+7.2f}%")
    print(f"  ai_trader(auto)           {auto_total * 100:+7.2f}%")
    print(f"  oracle（事后最优，上界）   {oracle_total * 100:+7.2f}%")
    print(f"\n  auto - 最佳单策略 = {(auto_total - best_single_ret) * 100:+.2f}pp")
    print(f"  oracle - auto     = {(oracle_total - auto_total) * 100:+.2f}pp（剩余可改善空间）")
    avg_regret = sum(r["regret"] for r in rows) / len(rows)
    print(f"  平均每段 regret   = {avg_regret * 100:+.2f}pp（选错模式的平均代价）")
    print(f"  auto 命中当段最优的段数 = {sum(1 for r in rows if abs(r['regret']) < 1e-12)}/{len(rows)}")

    # ---- 落盘 ----
    lines = [
        "# “自动选模式”的价值检验（2026-10-22）", "",
        f"- 数据：binance {SYM} {TF}，{n} 根，切 {WINDOWS} 段 × {seg} 根",
        "- 成本：fee 0.1% + 滑点 0.05%（与实盘口径一致）",
        "- 说明：`oracle` = 每段事后挑最优子策略（**不可实现的上界**，用于量化剩余空间）", "",
        "| 窗口 | " + " | ".join(MODES) + " | auto | 当段最优 | regret |",
        "|---|" + "---|" * (len(MODES) + 3),
    ]
    for r in rows:
        lines.append(f"| {r['w']} | " + " | ".join(
            f"{r['res'][m][0] * 100:+.2f}%" for m in MODES) +
            f" | {r['auto'][0] * 100:+.2f}% | {r['best']}({r['best_ret'] * 100:+.2f}%) "
            f"| {r['regret'] * 100:+.2f}pp |")
    lines += ["", "| 口径 | 合计收益 |", "|---|---|"]
    for m in MODES:
        lines.append(f"| 固定 {m} | {per_mode_total[m] * 100:+.2f}% |")
    lines += [
        f"| **固定最优单策略（{best_single}）** | {best_single_ret * 100:+.2f}% |",
        f"| **ai_trader(auto)** | {auto_total * 100:+.2f}% |",
        f"| oracle（事后最优·上界） | {oracle_total * 100:+.2f}% |",
        "",
        f"- auto - 最佳单策略 = **{(auto_total - best_single_ret) * 100:+.2f}pp**",
        f"- oracle - auto = **{(oracle_total - auto_total) * 100:+.2f}pp**（剩余可改善空间）",
        f"- 平均每段 regret = **{(sum(r['regret'] for r in rows) / len(rows)) * 100:+.2f}pp**",
        "",
        "## 怎么读这张表",
        "- `regret` 小 ⇒ 规则选模式在当下行情里没有选错；大 ⇒ 切换规则在亏钱。",
        "- `oracle - auto` 是**模式选择**这条路的理论上限。若它本身很小，说明继续优化切换规则收益有限，",
        "  应把精力放在单策略质量上（与 2026-10-13 因子挖掘封存结论同向）。",
        "- 结论仅基于单标的单周期 4 段样本，**不构成统计显著性**，是方向性证据。",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n已写 {OUT}")


asyncio.run(main())
