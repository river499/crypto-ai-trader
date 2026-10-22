"""真实成本实验：用**内核已实现但默认关闭**的成本模型重跑策略结论（2026-10-22）。

背景：所有回测默认走乐观口径（`limit_order_model=none` / `participation_rate=0`
/ `funding_rate=0`），内核自己在日志里就提醒"回测收益可能高于实盘"。
而内核**已经实现**了三项真实成本模型，只是默认关闭：
- `participation_rate`：每根K线成交量参与上限（流动性约束）
- `limit_order_model=partial/probabilistic`：限价单部分成交（仅对限价单生效）
- `maker_fee_rate` / `taker_fee_rate`：maker/taker 分费率
- `funding_rate` / `funding_series`：资金费（**仅合约口径**，8h 结算，正=多头付）

本实验回答：**把真实成本打开后，先前的研究结论还成立吗？**
1. `ai_trend` 的 `slope_enter` 结论（低 slope 更优）是否被真实成本推翻？
2. `ai_trader(auto)` vs 固定 `ai_trend` 的结论（auto 无增量）是否变化？
3. 现货 vs 合约（杠杆 + 资金费）口径差多少？

输出：docs/research/realistic-cost-experiment.md
"""
import asyncio
import json
import pathlib
import sys

sys.path.insert(0, r"C:\Users\sbxg\Desktop\crypto_ai_trader")

ROOT = pathlib.Path(r"C:\Users\sbxg\Desktop\crypto_ai_trader")
OUT = ROOT / "docs" / "research" / "realistic-cost-experiment.md"
DATASETS = [("BTC/USDT", "1h"), ("ETH/USDT", "1h"), ("BTC/USDT", "15m")]
WINDOWS, N = 4, 3000

# 成本档：名字 -> BacktestConfig 覆盖
PROFILES = [
    ("乐观(现行默认)", dict(limit_order_model="none", participation_rate=0.0,
                          maker_fee_rate=None, taker_fee_rate=None)),
    ("真实费率", dict(limit_order_model="none", participation_rate=0.0,
                     maker_fee_rate=0.0002, taker_fee_rate=0.0005)),
    ("真实费率+流动性10%", dict(limit_order_model="none", participation_rate=0.10,
                              maker_fee_rate=0.0002, taker_fee_rate=0.0005)),
    ("真实费率+流动性5%", dict(limit_order_model="none", participation_rate=0.05,
                             maker_fee_rate=0.0002, taker_fee_rate=0.0005)),
]


def _fund_series(path: pathlib.Path):
    """OKX 资金费文件 -> pandas Series（index=UTC 结算时间, value=费率）。

    内核 `backtest/_matching.py` 的消费方式：按 bar 时间 reindex + ffill
    （所以**必须**是 DatetimeIndex 的 Series；传 list 会被忽略 ⇒ 资金费静默为 0）。
    文件没有就返回 None（如实降级为常数费率并标注）。
    """
    if not path.exists():
        return None
    try:
        import pandas as pd
        obj = json.loads(path.read_text(encoding="utf-8"))
        rows = obj.get("rows") or []
        if not rows:
            return None
        idx = pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True)
        vals = [float(r[1]) for r in rows]
        s = pd.Series(vals, index=idx).sort_index()
        return s
    except Exception:  # noqa: BLE001
        return None


def _run(df, name, params, sym, tf, over, contract=False):
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    kw = dict(symbol=sym, timeframe=tf, strategy_name=name,
              strategy_params=params, start_cash=10000.0,
              fee_rate=0.001, slippage=0.0005)
    kw.update(over)
    if contract:
        kw.update(leverage=3.0, contract_short=True, margin_mode="cross",
                  maint_margin_rate=0.005)
    cfg = BacktestConfig(**kw)
    m = (run_backtest_fast(df, cfg).get("metrics") or {})
    return (float(m.get("total_return") or 0.0), float(m.get("max_drawdown") or 0.0),
            int(m.get("total_trades") or 0), float(m.get("funding_paid") or 0.0))


async def main():
    from backtest.data_loader import load_klines_cached
    from strategies import get_strategy

    defaults = dict(get_strategy("ai_trend").params)
    slopes = [0.6, 1.0, 1.5, 2.0]

    lines = [
        "# 真实成本实验：把内核已实现但默认关闭的成本模型打开（2026-10-22）", "",
        "## 为什么要做", "",
        "此前**所有**回测都跑在乐观口径上（`limit_order_model=none` / `participation_rate=0`",
        "/ 常数费率 0.1% / 无资金费），内核自己在日志里就提醒「回测收益可能高于实盘」。",
        "内核其实**已经实现**了限价部分成交、成交量参与率、maker/taker 分费率、资金费——",
        "只是默认关闭。本实验把它们打开，看**先前的研究结论是否还成立**。", "",
        "## 成本档", "",
        "| 档 | 口径 |", "|---|---|",
        "| 乐观(现行默认) | fee 0.1% + slip 0.05%，不限流动性，无 maker/taker 区分 |",
        "| 真实费率 | maker 0.02% / taker 0.05%（OKX 永续典型档），不限流动性 |",
        "| 真实费率+流动性10% | 另加：每根K线成交量参与上限 10% |",
        "| 真实费率+流动性5% | 另加：每根K线成交量参与上限 5% |",
        "",
        "## 实验 A：`ai_trend` 的 `slope_enter` 结论是否被真实成本推翻", "",
    ]

    lines += ["| 数据集 | 成本档 | " + " | ".join(f"slope={s}" for s in slopes) + " | 最优 |",
              "|---|---|" + "---|" * (len(slopes) + 1)]
    order_changes = 0
    cmp_total = 0
    for sym, tf in DATASETS:
        try:
            df = await load_klines_cached("binance", sym, tf, limit=N)
        except Exception as e:  # noqa: BLE001
            lines.append(f"| {sym} {tf} | 数据不可用（{type(e).__name__}） | | | | |")
            continue
        seg = len(df) // WINDOWS
        parts = [df.iloc[w * seg:(w + 1) * seg] for w in range(WINDOWS)]
        winners = {}
        for pname, over in PROFILES:
            row = []
            for s in slopes:
                p = dict(defaults)
                p["slope_enter"] = s
                rets, mdd, tr = [], 0.0, 0
                for part in parts:
                    r, dd, t, _f = _run(part, "ai_trend", p, sym, tf, over)
                    rets.append(r)
                    mdd = max(mdd, dd)
                    tr += t
                row.append((s, sum(rets), sum(1 for x in rets if x > 0), min(rets), mdd, tr))
            best = max(row, key=lambda x: x[1])[0]
            winners[pname] = best
            print(f"{sym} {tf} [{pname}] " + " ".join(
                f"s={s}:{tot * 100:+6.2f}%({pw}/4)" for s, tot, pw, _w, _m, _t in row) +
                f" | best={best}")
            lines.append(
                f"| {sym} {tf} | {pname} | " +
                " | ".join(f"{tot * 100:+.2f}%（{pw}/4）" for _s, tot, pw, _w, _m, _t in row) +
                f" | **{best}** |")
        base_w = winners.get("乐观(现行默认)")
        real_w = winners.get("真实费率+流动性10%")
        if base_w is not None and real_w is not None:
            cmp_total += 1
            if base_w != real_w:
                order_changes += 1
        lines.append("")

    lines += ["**结论 A**：" + (
        f"加入真实费率与流动性约束后，{cmp_total - order_changes}/{cmp_total} 个数据集的最优取值**未变**"
        f"（变化 {order_changes} 个）⇒ 先前「低 slope_enter 更优」的结论**不是成本假象**。"
        if order_changes == 0 else
        f"{order_changes}/{cmp_total} 个数据集的最优取值**发生变化** ⇒ 低 slope_enter 的优势部分来自"
        f"乐观口径，结论需要打折。"), "",
        "## 实验 B：`ai_trader(auto)` vs 固定 `ai_trend`（auto 是否有增量）", ""]

    lines += ["| 数据集 | 成本档 | ai_trend | ai_trader(auto) | 差 |", "|---|---|---|---|---|"]
    for sym, tf in DATASETS:
        try:
            df = await load_klines_cached("binance", sym, tf, limit=N)
        except Exception:  # noqa: BLE001
            lines.append(f"| {sym} {tf} | 数据不可用 | | | |")
            continue
        seg = len(df) // WINDOWS
        parts = [df.iloc[w * seg:(w + 1) * seg] for w in range(WINDOWS)]
        for pname, over in PROFILES:
            res = {}
            for nm in ("ai_trend", "ai_trader"):
                rets = []
                for part in parts:
                    r, _dd, _t, _f = _run(part, nm, dict(defaults), sym, tf, over)
                    rets.append(r)
                res[nm] = sum(rets)
            d = (res["ai_trader"] - res["ai_trend"]) * 100
            lines.append(f"| {sym} {tf} | {pname} | {res['ai_trend'] * 100:+.2f}% | "
                         f"{res['ai_trader'] * 100:+.2f}% | {d:+.2f}pp |")
            print(f"{sym} {tf} [{pname}] trend={res['ai_trend'] * 100:+.2f}% "
                  f"auto={res['ai_trader'] * 100:+.2f}% ({d:+.2f}pp)")

    lines += ["", "## 实验 C：现货 vs 合约（3× 杠杆 + 真实资金费）", ""]
    fund = _fund_series(ROOT / "data" / "funding" / "okx_BTC-USDT-SWAP.json")
    lines.append(f"- 本地真实资金费序列："
                 f"{'有（OKX BTC-USDT-SWAP，' + str(len(fund)) + ' 条，UTC 索引）' if fund is not None else '无'}"
                 f"；缺失时用常数费率近似并标注")
    lines += ["", "| 数据集 | 成本档 | 现货口径 | 合约3×口径 | 资金费累计 |", "|---|---|---|---|---|"]
    for sym, tf in DATASETS[:2]:
        try:
            df = await load_klines_cached("binance", sym, tf, limit=N)
        except Exception:  # noqa: BLE001
            lines.append(f"| {sym} {tf} | 数据不可用 | | | |")
            continue
        seg = len(df) // WINDOWS
        parts = [df.iloc[w * seg:(w + 1) * seg] for w in range(WINDOWS)]
        for pname, over in PROFILES[:2]:
            spot = sum(_run(part, "ai_trend", dict(defaults), sym, tf, over)[0] for part in parts)
            fund_paid = 0.0
            c_ret = 0.0
            over_c = dict(over)
            if fund is not None:
                over_c["funding_series"] = fund
            else:
                over_c["funding_rate"] = 0.0001
            for part in parts:
                r, _dd, _t, fp = _run(part, "ai_trend", dict(defaults), sym, tf,
                                       over_c, contract=True)
                c_ret += r
                fund_paid += fp
            lines.append(f"| {sym} {tf} | {pname} | {spot * 100:+.2f}% | "
                         f"{c_ret * 100:+.2f}% | {fund_paid:+.2f} |")
            print(f"{sym} {tf} [{pname}] spot={spot * 100:+.2f}% "
                  f"contract3x={c_ret * 100:+.2f}% funding_paid={fund_paid:+.2f}")
    lines += ["", "## 口径限制", "",
              "- 合约口径的回测需要 K 线与资金费**时间轴对齐**；本地资金费序列来自 OKX、",
              "  而 K 线来自 Binance，时间戳与品种不完全一致 ⇒ 合约口径结论仅作量级参考。",
              "- `limit_order_model=partial` 只对**限价单**生效；AI 策略发市价单 ⇒ 本实验未覆盖。",
              "- 参与率约束按 K 线成交量近似真实深度，未建模订单簿冲击与撤单延迟。",
              "- 单标的、单周期、4 段样本 ⇒ 方向性证据，非显著性结论。", ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n已写 {OUT}")


asyncio.run(main())
