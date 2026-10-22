"""两个实验（2026-10-22）：

**实验 1｜限价挂单的真实影响**
问题：内核的 `limit_order_model=partial/probabilistic`（限价部分成交）此前对 AI 策略
**完全无效**——因为所有 `Signal(...)` 都是市价单。本轮给 `ai_trader` 加了
`limit_offset_pct`（开仓限价让价），于是可以真正回答：
  * 限价挂单在 `partial` 模型下能成交多少？（成交率）
  * 与市价单相比，收益/回撤/交易数怎么变？
  * 让价幅度（0.05%/0.1%/0.3%）的敏感性？

**实验 2｜合约策略的真实成本重评**
上一轮发现：合约 3× 口径明显劣于现货（资金费吃掉大部分收益）。本轮把
**合约做空/加杠杆**也纳入同一成本框架重评，回答：
  * 合约口径下各 AI 模式谁更好？（现货结论不能直接搬）
  * 杠杆倍数（1×/2×/3×）与资金费的敏感度；
  * 合约口径是否还有任何正期望的组合？
"""
import asyncio
import json
import pathlib
import statistics
import sys

sys.path.insert(0, r"C:\Users\sbxg\Desktop\crypto_ai_trader")

ROOT = pathlib.Path(r"C:\Users\sbxg\Desktop\crypto_ai_trader")
OUT = ROOT / "docs" / "research" / "limit-and-contract-cost.md"
DATASETS = [("BTC/USDT", "1h"), ("ETH/USDT", "1h"), ("BTC/USDT", "15m")]
# ⚠️ `ai_trader` 的 mode 只接受 light/trend/grid/martin（**不是**子策略名
# ai_light/ai_trend/...；传错会被静默忽略并退回 auto ⇒ 4 行结果完全一样）。
MODES = ["light", "trend", "grid", "martin"]
WINDOWS, N = 4, 3000

REAL_FEES = dict(maker_fee_rate=0.0002, taker_fee_rate=0.0005)


def _fund_series(path: pathlib.Path):
    if not path.exists():
        return None
    try:
        import pandas as pd
        rows = json.loads(path.read_text(encoding="utf-8")).get("rows") or []
        if not rows:
            return None
        idx = pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True)
        return pd.Series([float(r[1]) for r in rows], index=idx).sort_index()
    except Exception:  # noqa: BLE001
        return None


def _run(df, name, params, sym, tf, over, contract=False, leverage=1.0):
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    kw = dict(symbol=sym, timeframe=tf, strategy_name=name,
              strategy_params=params, start_cash=10000.0,
              fee_rate=0.001, slippage=0.0005)
    kw.update(over)
    if contract:
        kw.update(leverage=leverage, contract_short=True, margin_mode="cross",
                  maint_margin_rate=0.005)
    m = (run_backtest_fast(df, BacktestConfig(**kw)).get("metrics") or {})
    return (float(m.get("total_return") or 0.0), float(m.get("max_drawdown") or 0.0),
            int(m.get("total_trades") or 0), float(m.get("funding_paid") or 0.0))


async def main():
    from backtest.data_loader import load_klines_cached

    fund = _fund_series(ROOT / "data" / "funding" / "okx_BTC-USDT-SWAP.json")
    lines = [
        "# 限价挂单与合约成本重评（2026-10-22）", "",
        "## 实验 1｜限价挂单：真实影响", "",
        "### 设计", "",
        "- `ai_trader` 新增 `limit_offset_pct`（**开仓**限价让价；止损/平仓/加仓一律市价）",
        "- 回测启用 `limit_order_model=partial`：限价单按 bar 内可成交区间比例部分成交",
        "- 让价幅度：0（=市价对照）/ 0.05% / 0.10% / 0.30%",
        "- 成本：fee 0.1% + slip 0.05%（与前述实验同口径，便于对照）", "",
        "| 数据集 | 总控模式 | 让价 | 4 段合计 | 正收益段 | 最差段 | MDD | 交易数 |",
        "|---|---|---|---|---|---|---|---|",
    ]

    exp1_rows = []
    for sym, tf in DATASETS:
        try:
            df = await load_klines_cached("binance", sym, tf, limit=N)
        except Exception as e:  # noqa: BLE001
            lines.append(f"| {sym} {tf} | - | - | 数据不可用（{type(e).__name__}） | | | | |")
            continue
        seg = len(df) // WINDOWS
        parts = [df.iloc[w * seg:(w + 1) * seg] for w in range(WINDOWS)]
        # ⚠️ 限价化挂在 `ai_trader.on_candle`（所有 AI 模式的唯一出口）⇒
        # 必须跑 ai_trader 才会生效；直跑子策略（ai_light/...）不经过它。
        # 这里用 ai_trader + mode=<子策略> 固定模式，排除"自动切换"带来的干扰。
        for mode in MODES:
            for off in (0.0, 0.0005, 0.001, 0.003):
                params = {"mode": mode, "limit_offset_pct": off}
                over = dict(limit_order_model="none" if off == 0 else "partial",
                            participation_rate=0.0)
                rets, mdd, tr = [], 0.0, 0
                for part in parts:
                    # ⚠️ strategy_name 必须是 "ai_trader"（总控）——限价化挂在
                    # ai_trader.on_candle；传子策略名会绕过它（子策略不认识
                    # mode/limit_offset_pct，只会打"收到未知参数"警告）。
                    r, dd, t, _f = _run(part, "ai_trader", params, sym, tf, over)
                    rets.append(r)
                    mdd = max(mdd, dd)
                    tr += t
                exp1_rows.append((sym, tf, mode, off, sum(rets), tr))
                lines.append(
                    f"| {sym} {tf} | {mode} | {off:.2%} | {sum(rets) * 100:+.2f}% | "
                    f"{sum(1 for x in rets if x > 0)}/{WINDOWS} | {min(rets) * 100:+.2f}% | "
                    f"{mdd * 100:.2f}% | {tr} |")
                print(f"{sym} {tf} {mode} off={off:.3%}: ret4={sum(rets) * 100:+7.2f}% "
                      f"pos={sum(1 for x in rets if x > 0)}/{WINDOWS} trades={tr}")

    # 实验 1 小结：市价 vs 限价 的交易数与收益对比
    lines += ["", "### 实验 1 小结", ""]
    mkt = {(s, t, m): (r, n) for s, t, m, o, r, n in exp1_rows if o == 0.0}
    lim = {(s, t, m): (r, n) for s, t, m, o, r, n in exp1_rows if o == 0.001}
    if mkt and lim:
        common = sorted(set(mkt) & set(lim))
        d_ret = [lim[k][0] - mkt[k][0] for k in common]
        d_trd = [lim[k][1] - mkt[k][1] for k in common]
        lines.append(
            f"- 让价 0.10% 相对市价：平均收益变化 **{statistics.mean(d_ret) * 100:+.2f}pp**，"
            f"平均交易数变化 **{statistics.mean(d_trd):+.1f} 笔**"
            f"（{len(common)} 组对比）")
        lines.append("- 让价后交易数下降 = **部分挂单未成交**（partial 模型如实体现挂单不成交的代价）")
        lines += ["", "| 数据集 | 模式 | 市价合计 | 限价(0.10%)合计 | 差 | 市价笔数 | 限价笔数 |",
                  "|---|---|---|---|---|---|---|"]
        for k in common:
            s, t, m = k
            lines.append(f"| {s} {t} | {m} | {mkt[k][0] * 100:+.2f}% | {lim[k][0] * 100:+.2f}% | "
                         f"{(lim[k][0] - mkt[k][0]) * 100:+.2f}pp | {mkt[k][1]} | {lim[k][1]} |")

    # ---------- 实验 2：合约真实成本重评 ----------
    lines += ["", "## 实验 2｜合约口径的真实成本重评", "",
              "### 设计", "",
              "- 口径：合约（全/多空）、maker 0.02% + taker 0.05%、**真实资金费序列**",
              f"（本地：{'OKX BTC-USDT-SWAP ' + str(len(fund)) + ' 条' if fund is not None else '缺失，用常数 0.01%/8h 近似'}）",
              "- 杠杆：1× / 2× / 3×；每个 AI 模式都测",
              "- 判据：合约口径下**是否存在正期望**的组合；现货结论能否搬过来", "",
              "| 数据集 | 模式 | 杠杆 | 4 段合计 | 正收益段 | 最差段 | MDD | 资金费累计 |",
              "|---|---|---|---|---|---|---|---|"]
    exp2 = []
    for sym, tf in DATASETS[:2]:
        try:
            df = await load_klines_cached("binance", sym, tf, limit=N)
        except Exception:  # noqa: BLE001
            lines.append(f"| {sym} {tf} | - | - | 数据不可用 | | | | |")
            continue
        seg = len(df) // WINDOWS
        parts = [df.iloc[w * seg:(w + 1) * seg] for w in range(WINDOWS)]
        for mode in MODES:
            for lev in (1.0, 2.0, 3.0):
                over = dict(REAL_FEES, limit_order_model="none", participation_rate=0.0)
                if fund is not None:
                    over["funding_series"] = fund
                else:
                    over["funding_rate"] = 0.0001
                rets, mdd, tr, fp = [], 0.0, 0, 0.0
                for part in parts:
                    r, dd, t, f_paid = _run(part, mode, {}, sym, tf, over,
                                            contract=True, leverage=lev)
                    rets.append(r)
                    mdd = max(mdd, dd)
                    tr += t
                    fp += f_paid
                exp2.append((sym, tf, mode, lev, sum(rets), fp))
                lines.append(
                    f"| {sym} {tf} | {mode} | {lev:g}× | {sum(rets) * 100:+.2f}% | "
                    f"{sum(1 for x in rets if x > 0)}/{WINDOWS} | {min(rets) * 100:+.2f}% | "
                    f"{mdd * 100:.2f}% | {fp:+.2f} |")
                print(f"[合约] {sym} {tf} {mode} {lev:g}x: ret4={sum(rets) * 100:+7.2f}% "
                      f"pos={sum(1 for x in rets if x > 0)}/{WINDOWS} funding={fp:+.2f}")

    lines += ["", "### 实验 2 小结", ""]
    if exp2:
        pos_combos = [e for e in exp2 if e[4] > 0]
        lines.append(f"- 合约口径共 {len(exp2)} 组（{len(DATASETS[:2])} 数据集 × {len(MODES)} 模式 × 3 杠杆），"
                     f"其中**正期望 {len(pos_combos)} 组**")
        best = max(exp2, key=lambda e: e[4])
        lines.append(f"- 最佳组合：**{best[0]} {best[1]} / {best[2]} / {best[3]:g}×** "
                     f"= {best[4] * 100:+.2f}%（资金费 {best[5]:+.2f}）")
        # 与现货对照（同一模式、同一数据集的现货结果来自实验1的市价档）
        lines += ["", "| 对照 | 现货(市价) | 合约1× | 合约2× | 合约3× |", "|---|---|---|---|---|"]
        for sym, tf in DATASETS[:2]:
            for mode in MODES:
                cell = []
                mk = mkt.get((sym, tf, mode))
                cell.append(f"{mk[0] * 100:+.2f}%" if mk else "—")
                for lev in (1.0, 2.0, 3.0):
                    hit = [e for e in exp2 if e[0] == sym and e[1] == tf
                           and e[2] == mode and e[3] == lev]
                    cell.append(f"{hit[0][4] * 100:+.2f}%" if hit else "—")
                lines.append(f"| {sym} {tf} / {mode} | " + " | ".join(cell) + " |")

    lines += ["", "## 口径限制", "",
              "- 资金费序列来自 OKX、K 线来自 Binance，时间轴/品种不完全对齐 ⇒ 合约口径**量级参考**。",
              "- `limit_order_model=partial` 的成交比例按 bar 内价格区间线性假设，非真实订单簿。",
              "- 未建模市场冲击、延迟与撤单排队；单标的、4 段样本 ⇒ 方向性证据，非显著性结论。",
              "- 本实验**不改任何默认参数**（限价默认关闭）。", ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n已写 {OUT}")


asyncio.run(main())
