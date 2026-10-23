"""合约口径 AI 交易方案评估器（2026-10-22）。

**为什么需要它**（研究结论驱动）：
- 2026-10-22 的真实成本实验发现：**合约口径下策略排序与现货相反**
  （ETH/USDT 1h：ai_martin 3× **+14.19%**、资金费 **-9.20（收取）**；
  ai_grid 3× **-12.71%**）。多空双向策略能**收取**资金费，单边策略被吃掉。
- ⇒ **现货口径的结论不能外推到合约**；合约方案必须**单独按真实成本评估**。
- 本模块就是那个"评估器"：给定行情与 AI 策略组合，在**合约语义**
  （可做空 + 杠杆 + 保证金 + 资金费）下按**真实成本**（maker/taker 分费率 +
  真实资金费序列）跑多窗口回测，并套用**部署门槛**，给出"能不能上、该上哪个"的结论。

**设计原则**（沿用项目既有纪律）：
- **诚实拒绝**：没有组合通过门槛时，返回 `recommendation=None` + `reason`，
  绝不"挑一个最好的"来充数（这是研究结论能落地的关键）。
- **成本默认真实**：maker/taker 用 `settings.exchange_contract_*`；
  资金费用**真实序列**（本地 OKX 数据），缺失时降级为常数费率并**显式标注**。
- **门槛可解释**：每个门槛的通过/失败原因都写进 `gates` 字段，不给黑箱分数。

用法：
    from engine.contract_ai_plan import evaluate_contract_modes
    rep = await evaluate_contract_modes(df, symbol="BTC/USDT", timeframe="1h")
    rep["recommendation"]   # {"mode": "martin", "leverage": 2.0, ...} 或 None
    rep["gates"]            # 每个组合的门槛明细
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Optional

ROOT = pathlib.Path(__file__).resolve().parent.parent

# AI 总控支持的模式（与 strategies/ai_trading.py::_MAP 一致）
AI_MODES = ("light", "trend", "grid", "martin")

# 合约口径下更可能成立的方向性提示（研究结论：双向能收资金费）
_TWO_SIDED_MODES = ("light", "martin")


@dataclass
class DeploymentGate:
    """单条部署门槛。"""
    name: str
    passed: bool
    detail: str


@dataclass
class ModeResult:
    """某个 (模式, 杠杆) 组合的评估结果。"""
    mode: str
    leverage: float
    ret_total: float = 0.0
    seg_returns: list[float] = field(default_factory=list)
    positive_segments: int = 0
    worst_segment: float = 0.0
    max_drawdown: float = 0.0
    trades: int = 0
    funding_paid: float = 0.0
    #: 锚定滚动前推的样本外结果（2026-10-22 新增，见 `_walk_forward`）
    oos: dict = field(default_factory=dict)
    #: 限价（maker）执行口径（2026-10-23 新增）；0 = 市价口径
    limit_offset_pct: float = 0.0
    queue_penalty: float = 0.0
    gates: list[DeploymentGate] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.gates) and all(g.passed for g in self.gates)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "leverage": self.leverage,
            "limit_offset_pct": self.limit_offset_pct,
            "queue_penalty": self.queue_penalty,
            "passed": self.passed,
            "ret_total": round(self.ret_total, 6),
            "seg_returns": [round(x, 6) for x in self.seg_returns],
            "positive_segments": self.positive_segments,
            "segments": len(self.seg_returns),
            "worst_segment": round(self.worst_segment, 6),
            "max_drawdown": round(self.max_drawdown, 6),
            "trades": self.trades,
            "funding_paid": round(self.funding_paid, 4),
            "oos": self.oos,
            "gates": [{"name": g.name, "passed": g.passed, "detail": g.detail}
                      for g in self.gates],
        }


def load_funding_series(path: Optional[pathlib.Path] = None) -> Optional[Any]:
    """读取本地真实资金费序列（pandas Series，UTC DatetimeIndex）。

    内核 `backtest/_matching.py` 的消费方式：按 bar 时间 reindex + ffill ⇒
    **必须**是 DatetimeIndex 的 Series（传 list 会被忽略 ⇒ 资金费静默为 0）。
    没有数据时返回 None（调用方降级为常数费率并显式标注）。
    """
    path = path or (ROOT / "data" / "funding" / "okx_BTC-USDT-SWAP.json")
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


def _contract_costs() -> tuple[float, float, float]:
    """(maker, taker, 常数资金费) —— 取 settings 的合约费率档。"""
    try:
        from config import settings
        return (float(settings.exchange_contract_maker_fee),
                float(settings.exchange_contract_taker_fee),
                float(settings.exchange_contract_funding_rate))
    except Exception:  # noqa: BLE001
        return (0.0002, 0.0005, 0.00000313)


def _run_contract(df, mode: str, leverage: float, symbol: str, timeframe: str,
                  funding, const_funding: float,
                  limit_offset_pct: float = 0.0,
                  queue_penalty: float = 0.0,
                  limit_order_model: str = "partial",
                  ) -> tuple[float, float, int, float]:
    """跑一次合约口径回测，返回 (收益, MDD, 交易数, 资金费累计)。

    `limit_offset_pct > 0` ⇒ **限价（maker）执行口径**：开仓挂限价单，
    未成交自动撤单（引擎 `_matching.py` 的 partial 模型）。
    `queue_penalty` 惩罚"价格碰到就成交"的乐观假设（真实队列更慢），
    **需 testnet 实测标定**（见 docs/research/contract-limit-execution.md §4）。

    默认 `limit_offset_pct=0` ⇒ 市价口径，行为与本函数的历史版本**逐位一致**。
    """
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    maker, taker, _ = _contract_costs()
    params: dict[str, Any] = {"mode": mode}
    if limit_offset_pct > 0:
        params["limit_offset_pct"] = float(limit_offset_pct)
    kw: dict[str, Any] = dict(
        symbol=symbol, timeframe=timeframe, strategy_name="ai_trader",
        strategy_params=params, start_cash=10000.0,
        fee_rate=taker, slippage=0.0005,
        maker_fee_rate=maker, taker_fee_rate=taker,
        leverage=leverage, contract_short=True, margin_mode="cross",
        maint_margin_rate=0.005,
    )
    if limit_offset_pct > 0:
        kw["limit_order_model"] = limit_order_model
        kw["participation_rate"] = 0.1
        kw["queue_penalty"] = float(queue_penalty)
    if funding is not None:
        kw["funding_series"] = funding
    else:
        kw["funding_rate"] = const_funding
    m = (run_backtest_fast(df, BacktestConfig(**kw)).get("metrics") or {})
    return (float(m.get("total_return") or 0.0),
            float(m.get("max_drawdown") or 0.0),
            int(m.get("total_trades") or 0),
            float(m.get("funding_paid") or 0.0))


def _split(df, windows: int) -> list:
    seg = len(df) // windows
    return [df.iloc[i * seg:(i + 1) * seg] for i in range(windows)]


def _walk_forward(df, mode: str, leverage: float, symbol: str, timeframe: str,
                  funding, const_funding: float, folds: int = 5,
                  min_train_frac: float = 0.3,
                  limit_offset_pct: float = 0.0,
                  queue_penalty: float = 0.0,
                  limit_order_model: str = "partial") -> dict:
    """**锚定滚动前推**（anchored walk-forward）—— 真正的样本外证据。

    为什么必须做（2026-10-22 实测）：
    `_split` 的 N 段是**同一条市场路径的相邻切片**，在趋势行情里会**一起为正**
    ⇒ "4/4 段为正"可能只是**窗口挑选**的假象。
    实测 ETH/USDT martin@3×：连续分段 +14.03%（4/4 为正），
    但**同一区间**做锚定前推只有 2/5 折为正、合计 **-3.75%**；
    把区间拉长到全部历史更是 0/4 为正、**-53.12%**。

    本函数：每折在 [0, t) 上训练、在 [t, t+len) 上**验证**（该段从未参与
    该折的任何选择）⇒ 给出的是样本外表现，而非回看历史。
    """
    n = len(df)
    if n < 400 or folds < 2:
        return {"ok": False, "reason": "数据不足", "folds": []}
    start = int(n * min_train_frac)
    flen = max(1, (n - start) // folds)
    rows: list[dict] = []
    for i in range(folds):
        t_end = start + i * flen
        v_end = min(n, t_end + flen)
        if t_end < 200 or v_end - t_end < 50:
            break
        tr = _run_contract(df.iloc[:t_end], mode, leverage, symbol, timeframe,
                           funding, const_funding, limit_offset_pct,
                           queue_penalty, limit_order_model)
        te = _run_contract(df.iloc[t_end:v_end], mode, leverage, symbol, timeframe,
                           funding, const_funding, limit_offset_pct,
                           queue_penalty, limit_order_model)
        rows.append({"fold": i + 1,
                     "train_return": round(tr[0], 6),
                     "test_return": round(te[0], 6),
                     "test_dd": round(te[1], 6),
                     "test_trades": te[2],
                     "test_funding": round(te[3], 4)})
    if not rows:
        return {"ok": False, "reason": "可用折数不足", "folds": []}
    pos = sum(1 for r in rows if r["test_return"] > 0)
    total = sum(r["test_return"] for r in rows)
    trades = sum(r["test_trades"] for r in rows)
    max_dd = max(r["test_dd"] for r in rows)
    fund = sum(max(r["test_funding"], 0.0) for r in rows) / 100.0
    return {
        "ok": True,
        "folds": rows,
        "positive_folds": pos,
        "n_folds": len(rows),
        "total_return": round(total, 6),
        "total_trades": trades,
        "max_drawdown": round(max_dd, 6),
        "funding_share": round(fund / max(abs(total), 1e-9), 4),
    }


def _gates(res: ModeResult, min_positive_segments: int, max_dd: float,
           min_trades: int, funding_share_max: float = 0.5,
           min_total_return: float = 0.02) -> None:
    """套用部署门槛（每条都写明原因）。"""
    segs = len(res.seg_returns)
    # ⚠️ 单位统一：funding_paid 是**百分比**（如 4.99 = 付出 4.99%），
    # ret_total 是**小数**（0.0492）。2026-10-22 初版直接比较二者 ⇒
    # 门槛恒失败（拿 4.99 比 0.0492）⇒ 所有组合被误判为不合格。
    fund_dec = res.funding_paid / 100.0
    ret_dec = res.ret_total
    # 资金费占收益的比重：资金费吃掉大部分收益时，策略本质是"押资金费方向"，
    # 一旦费率回归（多空费率会翻符号）就由盈转亏 ⇒ 属于脆弱结构。
    # 资金费为**收取**（负数）时是加分项，不计入占用额度。
    paid = max(fund_dec, 0.0)              # 只算"付出"的资金费
    share = paid / max(abs(ret_dec), 1e-9)
    res.gates = [
        DeploymentGate(
            "positive_segments",
            res.positive_segments >= min_positive_segments and segs > 0,
            f"{res.positive_segments}/{segs} 段为正（门槛 ≥{min_positive_segments}）"
            "—— 不能只靠一两段行情赚钱"),
        DeploymentGate(
            "max_drawdown", res.max_drawdown <= max_dd,
            f"最大回撤 {res.max_drawdown * 100:.2f}%（门槛 ≤{max_dd * 100:.2f}%）"),
        DeploymentGate(
            "sample_size", res.trades >= min_trades,
            f"交易 {res.trades} 笔（门槛 ≥{min_trades}）—— 笔数太少则统计无意义"),
        DeploymentGate(
            "min_return", res.ret_total >= min_total_return,
            f"4 段合计 {res.ret_total * 100:+.2f}%（门槛 ≥{min_total_return * 100:+.2f}%）"
            "—— 收益太薄，扣掉实盘滑点与统计误差后不成立"),
        DeploymentGate(
            "funding_share",
            share <= funding_share_max,
            f"资金费付出占收益 {share * 100:.0f}%（门槛 ≤{funding_share_max * 100:.0f}%）；"
            f"累计 {res.funding_paid:+.2f}%、收益 {res.ret_total * 100:+.2f}%"
            "—— 资金费吃掉大部分收益 ⇒ 费率回归就由盈转亏"),
    ]
    # 2026-10-22：新增**样本外**门槛 —— 连续分段的 N 段不是独立样本
    # （同一条路径的相邻切片，趋势市里会一起为正）⇒ 必须有样本外证据。
    oos = res.oos or {}
    if oos.get("ok"):
        need_folds = max(2, (oos["n_folds"] + 1) // 2)   # 过半折为正
        oos_ok = (oos["positive_folds"] >= need_folds
                  and oos["total_return"] > 0
                  and oos["max_drawdown"] <= max_dd
                  and oos["total_trades"] >= 8)
        res.gates.append(DeploymentGate(
            "oos_walk_forward",
            oos_ok,
            f"样本外(锚定前推) {oos['positive_folds']}/{oos['n_folds']} 折为正"
            f"（门槛 ≥{need_folds}）、合计 {oos['total_return'] * 100:+.2f}%"
            f"（门槛 >0）、MDD {oos['max_drawdown'] * 100:.2f}%"
            f"（门槛 ≤{max_dd * 100:.2f}%）、{oos['total_trades']} 笔"
            "—— 连续分段的正段不是独立样本，必须有样本外证据"))
    else:
        res.gates.append(DeploymentGate(
            "oos_walk_forward", False,
            f"样本外(锚定前推) 无法评估：{oos.get('reason', '数据不足')}"
            "—— 无样本外证据 ⇒ 不得判定为可部署"))


async def evaluate_contract_modes(
    df,
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    modes: tuple[str, ...] = AI_MODES,
    leverages: tuple[float, ...] = (1.0, 2.0, 3.0),
    windows: int = 4,
    min_positive_segments: int = 3,
    max_drawdown: float = 0.10,
    min_trades: int = 8,
    funding_share_max: float = 0.5,
    min_total_return: float = 0.02,
    use_real_funding: bool = True,
    oos_folds: int = 5,
    limit_offsets: tuple[float, ...] = (0.0,),
    queue_penalty: float = 0.0,
    limit_order_model: str = "partial",
) -> dict:
    """在**合约口径 + 真实成本**下评估各 AI 模式，给出部署建议。

    返回：
        {"recommendation": {...} | None, "results": [...], "costs": {...},
         "reason": str, "funding_source": "real_series"|"constant"}
    """
    funding = load_funding_series() if use_real_funding else None
    maker, taker, const_funding = _contract_costs()
    parts = _split(df, windows)
    results: list[ModeResult] = []

    for mode in modes:
        for lev in leverages:
            for off in limit_offsets:
                res = ModeResult(mode=mode, leverage=lev,
                                 limit_offset_pct=off,
                                 queue_penalty=queue_penalty)
                for part in parts:
                    r, dd, t, fp = _run_contract(
                        part, mode, lev, symbol, timeframe, funding,
                        const_funding, off, queue_penalty, limit_order_model)
                    res.seg_returns.append(r)
                    res.max_drawdown = max(res.max_drawdown, dd)
                    res.trades += t
                    res.funding_paid += fp
                res.ret_total = sum(res.seg_returns)
                res.positive_segments = sum(
                    1 for x in res.seg_returns if x > 0)
                res.worst_segment = (min(res.seg_returns)
                                     if res.seg_returns else 0.0)
                # 2026-10-22：样本外验证（锚定滚动前推）—— 连续分段的正段不是独立样本
                res.oos = _walk_forward(
                    df, mode, lev, symbol, timeframe, funding, const_funding,
                    folds=oos_folds, limit_offset_pct=off,
                    queue_penalty=queue_penalty,
                    limit_order_model=limit_order_model) if oos_folds else {
                    "ok": False, "reason": "未启用样本外验证"}
                _gates(res, min_positive_segments, max_drawdown, min_trades,
                       funding_share_max, min_total_return)
                results.append(res)

    passed = [r for r in results if r.passed]
    recommendation = None
    reason = ""
    if passed:
        best = max(passed, key=lambda r: r.ret_total)
        recommendation = {
            "mode": best.mode,
            "leverage": best.leverage,
            "limit_offset_pct": best.limit_offset_pct,
            "queue_penalty": best.queue_penalty,
            "ret_total": round(best.ret_total, 6),
            "positive_segments": f"{best.positive_segments}/{len(best.seg_returns)}",
            "max_drawdown": round(best.max_drawdown, 6),
            "funding_paid": round(best.funding_paid, 4),
            "funding_share": round(
                max(best.funding_paid, 0.0) / 100.0 / max(abs(best.ret_total), 1e-9), 4),
            "two_sided": best.mode in _TWO_SIDED_MODES,
        }
        reason = (f"合约口径下 {best.mode} @{best.leverage:g}× 通过全部部署门槛"
                  f"（{best.positive_segments}/{len(best.seg_returns)} 段为正，"
                  f"合计 {best.ret_total * 100:+.2f}%）")
    else:
        best_any = max(results, key=lambda r: r.ret_total) if results else None
        detail = ""
        if best_any is not None:
            failed = [g.name for g in best_any.gates if not g.passed]
            detail = (f"最优组合 {best_any.mode} @{best_any.leverage:g}× "
                      f"（{best_any.ret_total * 100:+.2f}%）未过门槛：{', '.join(failed)}")
        reason = ("没有任何 (模式, 杠杆) 组合通过合约口径的真实成本部署门槛 ⇒ "
                  "**不建议启用合约 AI 交易**。" + detail)

    return {
        "recommendation": recommendation,
        "reason": reason,
        "results": [r.to_dict() for r in results],
        "costs": {"maker_fee": maker, "taker_fee": taker,
                  "slippage": 0.0005,
                  "constant_funding_rate": const_funding},
        "funding_source": "real_series" if funding is not None else "constant",
        "windows": windows,
        "gates_config": {
            "min_positive_segments": min_positive_segments,
            "max_drawdown": max_drawdown,
            "min_trades": min_trades,
            "funding_share_max": funding_share_max,
            "min_total_return": min_total_return,
            "oos_folds": oos_folds,
            "limit_offsets": list(limit_offsets),
            "queue_penalty": queue_penalty,
            "limit_order_model": limit_order_model,
        },
        "symbol": symbol,
        "timeframe": timeframe,
        "note": ("合约口径结论**不能**外推到现货；现货结论同样不能外推到合约"
                 "（研究：docs/research/limit-and-contract-cost.md）"),
    }
