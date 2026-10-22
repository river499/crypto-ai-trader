"""研究实验：`ai_trend` 参数**稳健性**扫描（2026-10-22）。

目的不是"找最优参数"（那是过拟合），而是回答一个工程问题：
**默认参数周围是否存在"平台期"**？
- 有平台（一大片参数都赚钱、且各段都不崩）⇒ 参数稳健，可以固化；
- 只有单点赚钱（换个值就翻负）⇒ 参数脆弱，回测的"好结果"多半是运气。

方法（真实历史数据 + 真实成本）：
- 数据：binance BTC/USDT 1h，3000 根，切 4 段（各 750 根）
- 成本：fee 0.1% + 滑点 0.05%
- 扫描：逐参数单变量网格（其余参数取默认）
- 指标（每组参数）：
  * `ret4` = 4 段收益合计
  * `pos_win` = 4 段中盈利的段数（稳健性核心：不能只靠一段赚）
  * `worst` = 最差单段收益（尾部风险）
  * `median` = 段收益中位数
- 判定：默认参数若处在"正收益段数 ≥3 且收益不处于平台边缘"，记为稳健。

输出：docs/research/ai-trend-robustness.md
"""
import asyncio
import pathlib
import statistics
import sys

sys.path.insert(0, r"C:\Users\sbxg\Desktop\crypto_ai_trader")

ROOT = pathlib.Path(r"C:\Users\sbxg\Desktop\crypto_ai_trader")
SYM, TF, N, WINDOWS = "BTC/USDT", "1h", 3000, 4
OUT = ROOT / "docs" / "research" / "ai-trend-robustness.md"

# 单变量网格：默认值在中间，两侧各取两点
GRID = {
    "slope_enter": [1.5, 2.0, 2.5, 3.0, 3.5],
    "atr_mult": [1.5, 2.0, 2.5, 3.0, 3.5],
    "stop_pct": [0.04, 0.05, 0.06, 0.08, 0.10],
    "cooldown_bars": [4, 6, 8, 12, 16],
}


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

    df = await load_klines_cached("binance", SYM, TF, limit=N)
    n = len(df)
    seg = n // WINDOWS
    parts = [df.iloc[w * seg:(w + 1) * seg] for w in range(WINDOWS)]
    defaults = dict(get_strategy("ai_trend").params)
    print(f"data={SYM} {TF} bars={n} segments={WINDOWS}x{seg}")
    print("defaults:", {k: defaults.get(k) for k in GRID})
    print()

    def evaluate(params):
        rets = []
        worst_dd = 0.0
        trades = 0
        for part in parts:
            r, dd, t = _run(part, params, SYM, TF)
            rets.append(r)
            worst_dd = max(worst_dd, dd)
            trades += t
        return {"rets": rets, "ret4": sum(rets),
                "pos_win": sum(1 for x in rets if x > 0),
                "worst": min(rets), "median": statistics.median(rets),
                "mdd": worst_dd, "trades": trades}

    base = evaluate({})
    print(f"默认参数: ret4={base['ret4'] * 100:+.2f}%  段收益="
          f"{[round(x * 100, 2) for x in base['rets']]}  正收益段={base['pos_win']}/4")
    print()

    lines = [
        "# `ai_trend` 参数稳健性扫描（2026-10-22）", "",
        f"- 数据：binance {SYM} {TF}，{n} 根，切 {WINDOWS} 段 × {seg} 根",
        "- 成本：fee 0.1% + 滑点 0.05%（与实盘口径一致）",
        "- 目的：**不是找最优参数**，而是看默认参数周围有没有**平台期**",
        "  （只有单点赚钱 = 脆弱；一大片都赚 = 稳健）", "",
        f"- 默认参数表现：4 段合计 **{base['ret4'] * 100:+.2f}%**，"
        f"正收益段 **{base['pos_win']}/4**，最差段 {base['worst'] * 100:+.2f}%，"
        f"最大回撤 {base['mdd'] * 100:.2f}%，交易 {base['trades']} 笔", "",
    ]

    verdicts = []
    for param, values in GRID.items():
        rows = []
        for v in values:
            p = dict(defaults)
            p[param] = v
            m = evaluate(p)
            is_def = (defaults.get(param) == v)
            rows.append((v, m, is_def))
            mark = "  ← 默认" if is_def else ""
            print(f"{param}={v}: ret4={m['ret4'] * 100:+7.2f}%  "
                  f"正段={m['pos_win']}/4  最差段={m['worst'] * 100:+6.2f}%  "
                  f"中位={m['median'] * 100:+6.2f}%  MDD={m['mdd'] * 100:5.2f}%{mark}")
        best = max(rows, key=lambda r: r[1]["ret4"])
        pos_vals = [r[1]["ret4"] for r in rows if r[1]["pos_win"] >= 3]
        plateau = len(pos_vals)
        def_row = next((r for r in rows if r[2]), None)
        edge = None
        if def_row is not None and plateau >= 2:
            ok_vals = [r[0] for r in rows if r[1]["pos_win"] >= 3]
            edge = ("平台中央" if min(ok_vals) < def_row[0] < max(ok_vals)
                    else "平台边缘")
        verdicts.append((param, def_row, best, plateau, edge))
        print()

        lines += [f"## `{param}`", "",
                  "| 值 | 4 段合计 | 正收益段 | 最差段 | 段收益中位 | 最大回撤 | 交易数 |",
                  "|---|---|---|---|---|---|---|"]
        for v, m, is_def in rows:
            star = "**（默认）**" if is_def else ""
            lines.append(
                f"| {v}{star} | {m['ret4'] * 100:+.2f}% | {m['pos_win']}/4 | "
                f"{m['worst'] * 100:+.2f}% | {m['median'] * 100:+.2f}% | "
                f"{m['mdd'] * 100:.2f}% | {m['trades']} |")
        lines += ["", f"- 该参数在\"正收益段 ≥3\"的取值数：**{plateau}/{len(values)}**"
                  f"（≥2 视为存在平台期）"]
        if edge:
            lines.append(f"- 默认值 {def_row[0]} 位于**{edge}**")
        lines.append(f"- 该参数最优取值：{best[0]}（{best[1]['ret4'] * 100:+.2f}%）")
        lines.append("")

    lines += ["## 汇总判定", "",
              "| 参数 | 默认值表现 | 存在平台期 | 默认值位置 |", "|---|---|---|---|"]
    for param, def_row, best, plateau, edge in verdicts:
        dm = f"{def_row[1]['ret4'] * 100:+.2f}%（正段 {def_row[1]['pos_win']}/4）"
        lines.append(f"| `{param}` | {dm} | {'是' if plateau >= 2 else '否'}"
                     f"（{plateau} 个取值达标） | {edge or '—'} |")
    lines += ["", "## 怎么读这张表", "",
              "- **正收益段数**比合计收益更重要：4 段里只靠 1 段赚钱 ⇒ 脆弱，"
              "实盘换个月份就可能翻负。",
              "- **默认值位于平台边缘** ⇒ 该参数没选好，值得往平台中央调；"
              "**位于平台中央** ⇒ 已是稳健区间，无需继续调参。",
              "- 若某参数完全没有平台（达标取值 0-1 个），说明该策略对该参数敏感，"
              "结论应回到「减小自由度」而不是「继续优化」。",
              "", "## 口径限制", "",
              "- 单标的单周期、4 段样本、乐观执行口径（`limit_order_model=none`）"
              "⇒ 方向性证据，非显著性结论。",
              "- 参数网格是**人工选定**的离散取值，不代表连续参数空间的全貌。",
              ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n已写 {OUT}")


asyncio.run(main())
