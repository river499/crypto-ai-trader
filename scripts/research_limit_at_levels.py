"""实验：限价单「挂支撑/阻力位」是否真的优于市价（2026-10-22 item 2）。

对比三档（同一策略、同一数据、同一成本）：
- 市价（基线）
- 让价限价：现价 ± offset（2026-10-22 已证明是**净损失**）
- **关键位限价**：买单挂最近支撑下方 / 卖单挂最近阻力上方（被动成交）

回测口径：maker/taker 分费率 + `limit_order_model=partial`（按 bar 内可成交区间比例成交）。

输出：docs/research/limit-at-levels.md
"""
import asyncio
import pathlib
import statistics
import sys

sys.path.insert(0, r"C:\Users\sbxg\Desktop\crypto_ai_trader")

ROOT = pathlib.Path(r"C:\Users\sbxg\Desktop\crypto_ai_trader")
OUT = ROOT / "docs" / "research" / "limit-at-levels.md"
DATASETS = [("BTC/USDT", "1h"), ("ETH/USDT", "1h"), ("BTC/USDT", "15m")]
MODES = ["light", "trend", "grid", "martin"]
WINDOWS, N = 4, 3000
COSTS = dict(maker_fee_rate=0.0002, taker_fee_rate=0.0005)


def _run(df, params, sym, tf, over):
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    kw = dict(symbol=sym, timeframe=tf, strategy_name="ai_trader",
              strategy_params=params, start_cash=10000.0,
              fee_rate=0.0005, slippage=0.0005)
    kw.update(over)
    m = (run_backtest_fast(df, BacktestConfig(**kw)).get("metrics") or {})
    return (float(m.get("total_return") or 0.0),
            float(m.get("max_drawdown") or 0.0),
            int(m.get("total_trades") or 0))


async def main():
    from backtest.data_loader import load_klines_cached

    lines = [
        "# 限价单「挂支撑/阻力位」是否优于市价（2026-10-22）", "",
        "## 背景", "",
        "上一轮实验（`docs/research/limit-and-contract-cost.md`）证明：",
        "「现价 ± 让价」的限价是**净损失**（趋势策略 BTC1h：市价 +6.69% → 0.05% +1.31%）。",
        "原因是让价限价等于**主动放弃入场**（价格不回踩就永远不成交）。", "",
        "本实验检验真正有价值的用法：**把限价挂在支撑/阻力位**（被动等回踩）。", "",
        "## 方法", "",
        "- 三档对照：市价 / 让价限价(0.1%) / **关键位限价**",
        "- 关键位限价：买单挂**最近支撑下方**、卖单挂**最近阻力上方**（外侧一个 tick）",
        "- 无有效 S/R ⇒ 保持市价（不乱挂）",
        "- 成本：maker 0.02% + taker 0.05%，`limit_order_model=partial`（按 bar 内可成交区间比例成交）",
        f"- 数据：{', '.join(f'{s} {t}' for s, t in DATASETS)}，各 {N} 根，切 {WINDOWS} 段", "",
        "| 数据集 | 模式 | 口径 | 4 段合计 | 正收益段 | 最差段 | MDD | 交易数 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    summary = {}

    for sym, tf in DATASETS:
        try:
            df = await load_klines_cached("binance", sym, tf, limit=N)
        except Exception as e:  # noqa: BLE001
            lines.append(f"| {sym} {tf} | - | 数据不可用（{type(e).__name__}） | | | | | |")
            continue
        seg = len(df) // WINDOWS
        parts = [df.iloc[w * seg:(w + 1) * seg] for w in range(WINDOWS)]
        for mode in MODES:
            variants = [
                ("市价", {"mode": mode}, dict(limit_order_model="none")),
                ("让价0.1%", {"mode": mode, "limit_offset_pct": 0.001},
                 dict(limit_order_model="partial")),
                ("关键位", {"mode": mode, "limit_at_levels": 1},
                 dict(limit_order_model="partial")),
            ]
            for label, params, extra in variants:
                over = dict(COSTS)
                over.update(extra)
                rets, mdd, tr = [], 0.0, 0
                for part in parts:
                    r, dd, t = _run(part, params, sym, tf, over)
                    rets.append(r)
                    mdd = max(mdd, dd)
                    tr += t
                key = (sym, tf, mode, label)
                summary[key] = (sum(rets), tr)
                lines.append(
                    f"| {sym} {tf} | {mode} | {label} | {sum(rets) * 100:+.2f}% | "
                    f"{sum(1 for x in rets if x > 0)}/{WINDOWS} | {min(rets) * 100:+.2f}% | "
                    f"{mdd * 100:.2f}% | {tr} |")
                print(f"{sym} {tf} {mode} [{label}] ret4={sum(rets) * 100:+7.2f}% "
                      f"pos={sum(1 for x in rets if x > 0)}/{WINDOWS} trades={tr}")

    # ---- 小结：关键位 vs 市价 ----
    lines += ["", "## 小结", ""]
    d_ret, d_trd, wins, losses, ties = [], [], 0, 0, 0
    for sym, tf in DATASETS:
        for mode in MODES:
            mk = summary.get((sym, tf, mode, "市价"))
            lv = summary.get((sym, tf, mode, "关键位"))
            if not mk or not lv:
                continue
            d = lv[0] - mk[0]
            d_ret.append(d)
            d_trd.append(lv[1] - mk[1])
            if d > 0.005:
                wins += 1
            elif d < -0.005:
                losses += 1
            else:
                ties += 1
    if d_ret:
        lines += [
            f"- 关键位 vs 市价：平均收益变化 **{statistics.mean(d_ret) * 100:+.2f}pp**、"
            f"平均交易数变化 **{statistics.mean(d_trd):+.1f} 笔**（{len(d_ret)} 组）",
            f"- 胜 {wins} / 平 {ties} / 负 {losses}",
            "",
            "| 数据集 | 模式 | 市价 | 关键位 | 差 | 市价笔数 | 关键位笔数 |",
            "|---|---|---|---|---|---|---|",
        ]
        for sym, tf in DATASETS:
            for mode in MODES:
                mk = summary.get((sym, tf, mode, "市价"))
                lv = summary.get((sym, tf, mode, "关键位"))
                if not mk or not lv:
                    continue
                lines.append(f"| {sym} {tf} | {mode} | {mk[0] * 100:+.2f}% | "
                             f"{lv[0] * 100:+.2f}% | {(lv[0] - mk[0]) * 100:+.2f}pp | "
                             f"{mk[1]} | {lv[1]} |")
        verdict = ("**关键位限价优于市价** ⇒ 可以作为默认的挂单方式"
                   if wins > losses else
                   "**关键位限价并不优于市价** ⇒ 保持市价默认（挂单只是省手续费的幻觉）")
        lines += ["", "## 结论", "", verdict, "",
                  "## 口径限制", "",
                  "- 关键位来自 `support_resistance`（摆动点聚类），回测里按 bar 逐根计算，"
                  "**无未来函数**（只用当根及之前数据）；",
                  "- `partial` 成交比例按 bar 内价格区间线性假设，非真实订单簿；",
                  "- 关键位距现价超过 2% 时放弃挂单（保持市价）—— 这会**剔除**部分难成交的行情，"
                  "实盘中该部分会继续追价 ⇒ 实盘表现可能略差于此回测；",
                  "- 单标的、4 段样本 ⇒ 方向性证据，非显著性结论。",
                  "- **本实验不改变任何默认参数**（限价默认仍关闭）。", ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n已写 {OUT}")


asyncio.run(main())
