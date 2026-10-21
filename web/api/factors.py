"""量化因子系统 API：因子库 / 因子计算与IC分析 / AI因子实验室（挖掘·分级验证·登记表·入池）/ 模型因子。

数据源与回测一致：demo（演示数据）/ csv / exchange（交易所历史K线）。
因子计算纯向量化（pandas/numpy），支持 GPU 后端（与 fast_engine 对齐）。
"""
import asyncio
import logging
import math
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from core.database import Database
from web.deps import get_db, get_engine

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/factors", tags=["factors"])

# limit 封顶：防止任意大值触发超长 CPU 计算，冻结事件循环（已认证 DoS）
_LIMIT_CAP = 5000

# 2026-10-19 P1 修复：factor_lab_registry 是"读-改-写"的 KV 列表，并发 /mine、
# /lab/decide 之间会互相覆盖（丢登记行 ⇒ 多重检验分母缩小 ⇒ 假置信）。
# 所有写入方共用同一把锁做"锁内重读+合并+写回"。
_lab_registry_lock = asyncio.Lock()


class FactorComputeIn(BaseModel):
    data_source: str = "exchange"
    csv_path: str = ""
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = Field(default=1000, ge=100, le=_LIMIT_CAP)
    horizon: int = 1          # 未来几期收益做 IC
    use_gpu: bool = False


class FactorMineIn(BaseModel):
    data_source: str = "exchange"
    csv_path: str = ""
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = Field(default=1000, ge=100, le=_LIMIT_CAP)
    horizon: int = 1
    use_gpu: bool = False
    auto_register: bool = True   # 自动把 escalate（入池候选）注册进因子库
    cross_symbols: str = ""      # 逗号分隔的跨品种验证交易对，如 "ETH/USDT,BNB/USDT"
    # L1 模板内复用：并入模板库候选（大赛已验证机制的加密适配，窗口按 timeframe 换算）
    include_templates: bool = True
    # 调仓/持有周期（天）：加密 7×24，按 timeframe 换算成 bar（IC 视界 = 持有期 bar 数）
    hold_days: float = Field(default=1.0, gt=0, le=30)
    # 多模型投票/集成挖掘：指定参与投票的模型档案 id（ai/profile.py 的档案）；
    # 空 = 单模型（按当前路由）。多模型时各档案并发各出候选 → 合并去重 + 共识标注。
    profile_ids: list[str] = []


class FactorSynthIn(BaseModel):
    data_source: str = "exchange"
    csv_path: str = ""
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = Field(default=1000, ge=100, le=_LIMIT_CAP)
    horizon: int = 1
    weights: dict = {}           # {factor_key: weight}，空则 IC 加权自动合成
    top_n: int = 8
    method: str = "ic"           # ic=固定 IC 加权 / dynamic=滚动 IC 动态权重（AlphaForge 式，无前视）
    ic_window: int = 120         # dynamic 模式的滚动 IC 窗口
    use_gpu: bool = False


async def _load_df(body):
    """按数据源加载 OHLCV DataFrame（async：exchange 源直接 await；demo/csv 的 pandas 解析放后台线程）。"""
    from backtest.data_loader import generate_demo, load_csv, load_klines_cached
    if body.data_source == "demo":
        return await asyncio.to_thread(generate_demo, timeframe=body.timeframe)
    if body.data_source == "csv":
        if not body.csv_path:
            raise HTTPException(status_code=400, detail="CSV 数据源需要 csv_path")
        from web.deps import resolve_data_path
        try:
            path = str(resolve_data_path(body.csv_path))
        except ValueError as e:
            # 与 backtest._load_csv_guarded 同口径：非法路径是**可读的输入错误** → 400。
            # 此前 ValueError 直接冒出端点 → 5 个 /api/factors/* 端点（compute/mine/
            # usage/synthesize/model-factor）对任何越界 csv_path 一律 HTTP 500。
            raise HTTPException(status_code=400, detail=str(e))
        try:
            return await asyncio.to_thread(load_csv, path)
        except ValueError as e:
            # CSV 缺列/格式问题同样属输入错误（不是服务器错误）
            raise HTTPException(status_code=400, detail=f"CSV 解析失败：{str(e)[:160]}")
    if body.data_source == "exchange":
        # 2026-10 量化研究可用性修复：exchange 拉取失败必须给出可行动提示
        # （此前失败静默返回空/异常，页面只有空表，用户不知是缺 Key 还是网络）
        try:
            df = await load_klines_cached(body.exchange, body.symbol,
                                          body.timeframe, limit=body.limit)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(
                status_code=502,
                detail=f"交易所数据拉取失败：{str(e)[:160]}。请检查 config/config.yaml "
                       "中对应交易所的 API Key/代理是否就绪，或在本页切换 demo / CSV 数据源。")
        if df is None or len(df) == 0:
            raise HTTPException(
                status_code=400,
                detail=f"交易所返回空数据（{body.exchange} {body.symbol} "
                       f"{body.timeframe} 无K线）。请检查 symbol/timeframe 是否有效，"
                       "或切换 demo / CSV 数据源。")
        return df
    raise HTTPException(status_code=400, detail="未知数据源")


@router.get("/library")
async def factor_library():
    """内置因子库列表（含类别/说明/参数/活跃状态/IC衰变）。"""
    from factors.library import list_factors, get_factor_status
    factors = []
    for f in list_factors():
        meta = f.meta()
        status = get_factor_status(f.key)
        meta["alive"] = status.get("alive", True)
        meta["ic_decay"] = status.get("ic_decay", {})
        factors.append(meta)
    return {"factors": factors}


@router.get("/ic-history")
async def factor_ic_history():
    """所有已注册因子的滚动 IC 历史队列（IC 衰变监控用）。"""
    from factors.library import list_factors, get_factor_status
    rows = []
    for f in list_factors():
        status = get_factor_status(f.key)
        rows.append({
            "key": f.key,
            "name": f.name,
            "alive": status.get("alive", True),
            "rolling_ic": status.get("ic_decay", {}).get("rolling_ic", []),
            "rolling_icir": status.get("ic_decay", {}).get("rolling_icir", 0.0),
            "last_updated": status.get("ic_decay", {}).get("last_updated", None),
            "auto_offline": status.get("ic_decay", {}).get("auto_offline", False),
            "auto_online": status.get("ic_decay", {}).get("auto_online", False),
        })
    return {"factors": rows}


@router.get("/custom")
async def list_custom_factors(db: Database = Depends(get_db)):
    """列出 AI 挖掘/用户合成的自定义因子（持久化于 KV）。"""
    custom = await db.kv_json_get("factor_custom", {})
    return {"factors": [{"name": k, **v} for k, v in custom.items()]}


@router.post("/compute")
async def compute_factors(body: FactorComputeIn):
    """计算因子矩阵 + IC/分组收益/相关性分析。"""
    df = await _load_df(body)
    try:
        # CPU 密集的因子矩阵/IC/分组/相关性全部放后台线程，避免冻结事件循环
        mat, ic_table, groups, corr, redundant = await asyncio.to_thread(
            _compute_pipeline, df, body.horizon)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    _note = "" if body.data_source == "exchange" else (
        "演示合成数据，仅供流程演示，不可作为实盘依据" if body.data_source == "demo"
        else "CSV 数据，口径取决于文件内容")
    return {
        "ok": True,
        "data_source": body.data_source if hasattr(body, "data_source") else "",
        "data_note": _note,
        "n_candles": len(df),
        "n_factors": len(mat.columns),
        "factors": list(mat.columns),
        "ic_table": ic_table,
        "group_returns": groups,
        "correlation": {"columns": list(corr.columns),
                        "matrix": corr.round(4).values.tolist()}
                        if not corr.empty else {"columns": [], "matrix": []},
        "redundant_pairs": redundant[:20],
        "meta": [{"key": k, "name": _factor_name(k)} for k in mat.columns],
    }


@router.post("/usage")
async def factor_usage(body: FactorComputeIn):
    """因子使用场景：当前因子信号（多空/中性）+ 可落地的因子择时策略回测。

    让因子从"分析图表"变成"可直接交易的信号"：
    1. 每个因子的当前信号（z-score 阈值判断超买超卖/动量方向）
    2. 用最高 IC 因子生成 factor_signal 策略并回测，给出可执行方案
    """
    from factors.analysis import factor_ic_table
    from factors.engine import compute_factor_matrix
    from factors.library import get_factor
    df = await _load_df(body)
    try:
        mat = await asyncio.to_thread(compute_factor_matrix, df)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    close = df["close"]
    # IC 表计算是 CPU 密集（26 因子 × 全量相关 + 滚动 IC + Newey-West），
    # 与上方 compute_factor_matrix 一样放后台线程，避免阻塞事件循环
    ic_table = await asyncio.to_thread(factor_ic_table, mat, close, h=body.horizon, method="rank")
    latest = df.iloc[-1]

    # 每个因子的当前信号：z-score 方法
    def _signals():
        out = []
        for row in ic_table[:15]:
            key = row["key"]
            f = get_factor(key)
            if f is None:
                continue
            s = f.series(df)
            if s.notna().sum() < 20:
                continue
            last_val = float(s.iloc[-1])
            mu, sd = float(s.mean()), float(s.std())
            z = (last_val - mu) / (sd + 1e-12)
            # 信号判断：z-score **结合 IC 方向**（因子预测方向 = sign(rank_ic)×sign(z)）。
            # 2026-10-19 P1 修复：此前只看 z（超买→卖出/超卖→买入），忽略 rank_ic 符号
            # —— 正 IC 动量因子高值本应买入却被建议卖出，推荐方向与系统自身 IC 相反；
            # 负 IC 修正分支也因此成了死代码（label 恒为超买/超卖 ⇒ mode 恒 reversal）。
            ic_dir = 1 if row["rank_ic"] >= 0 else -1
            pred = z * ic_dir
            label = "超买" if z > 1.2 else ("超卖" if z < -1.2 else "区间")
            if pred > 1.2:
                sig = "买入"
            elif pred < -1.2:
                sig = "卖出"
            else:
                sig = "中性"
            out.append({
                "key": key, "name": f.name, "category": f.category,
                "value": round(last_val, 6), "zscore": round(z, 3),
                "signal": sig, "label": label,
                "rank_ic": row["rank_ic"], "ic_dir": ic_dir,
            })
        return out
    signals = await asyncio.to_thread(_signals)

    # 用最佳方向因子生成因子择时策略并回测（使用场景：可直接用）
    best = next((s for s in signals if s["signal"] != "中性"), None)
    strategy_spec = None
    backtest = None
    if best:
        factor_map = {
            "mom_5": "mom_ma10", "mom_10": "mom_ma10", "mom_20": "mom_ma30",
            "roc_1": "mom_ma10", "macd_hist_pct": "macd_hist", "rsi_14": "rsi_osc",
            "vol_ratio": "vol_break", "bb_pos": "bb_pos",
        }
        fs = factor_map.get(best["key"], "macd_hist")
        # 推荐策略方向：2026-10-19 P1 修复 —— 由 **IC 方向**决定（负 IC ⇒ reversal 低买高卖，
        # 正 IC ⇒ trend 顺势）；均值回归类因子本身即反转语义，固定 reversal。
        mode = "reversal" if best.get("ic_dir", 1) < 0 else "trend"
        if best["category"] in ("mean_reversion",):
            mode = "reversal"
        params = {"factor": fs, "mode": mode, "buy_threshold": 0.0, "sell_threshold": 0.0,
                  "stop_loss_pct": 0.03, "take_profit_pct": 0.06, "size_pct": 0.5}
        if fs == "rsi_osc":
            params["buy_threshold"] = 30.0
            params["sell_threshold"] = 70.0
        if fs == "bb_pos":
            params["mode"] = "reversal"
            params["buy_threshold"] = 0.2
            params["sell_threshold"] = 0.8
        from backtest.engine import BacktestConfig
        from backtest.fast_engine import run_backtest_fast
        bc = BacktestConfig(symbol=body.symbol, timeframe=body.timeframe,
                            strategy_name="factor_signal", strategy_params=params,
                            start_cash=10000.0, fee_rate=0.001)
        try:
            # 完整回测放后台线程，避免冻结事件循环
            r = await asyncio.to_thread(run_backtest_fast, df, bc)
            m = r["metrics"]
            backtest = {
                "strategy": "factor_signal", "params": params,
                "total_return": m["total_return"], "sharpe": m["sharpe"],
                "max_drawdown": m["max_drawdown"], "win_rate": m["win_rate"],
                "total_trades": m["total_trades"],
            }
            strategy_spec = {"name": "factor_signal", "params": params, "based_on": best["key"],
                             # 2026-10 产出可落地性：推荐方案自带回测绩效摘要，
                             # 页面可在部署按钮旁直接展示"预期收益/夏普/回撤"
                             "backtest_summary": {
                                 "total_return": m["total_return"], "sharpe": m["sharpe"],
                                 "max_drawdown": m["max_drawdown"],
                                 "win_rate": m["win_rate"], "total_trades": m["total_trades"],
                                 "timeframe": body.timeframe, "symbol": body.symbol,
                             }}
        except Exception:  # noqa: BLE001
            pass

    _note = "" if body.data_source == "exchange" else (
        "演示合成数据，仅供流程演示，不可作为实盘依据" if body.data_source == "demo"
        else "CSV 数据，口径取决于文件内容")
    return {"ok": True, "signals": signals,
            "recommended": strategy_spec, "backtest": backtest,
            "data_source": body.data_source if hasattr(body, "data_source") else "",
            "data_note": _note,
            "latest": {"close": float(latest["close"]), "ts": str(latest.name)}}


# ============ mine_factors 私有步骤（零行为变化重构，2026-10） ============
# 把 283 行的"拉面板"函数按阶段拆成可读/可单测的小函数；行为完全不变，
# tests/test_factor_lab_api.py 全部用例作回归背书（拆完跑绿才允许合入）。
# 2026-10-15 修复：@router.post("/mine") 曾误贴在本注释后的 _lab_feedback 上，
# 导致 /api/factors/mine 被注册成接收 list 的假端点（OpenAPI 请求体 type=array
# "Rows"），真实 mine_factors 从未对外暴露——前端"跑一轮"一直 422。
# 装饰器已移到 mine_factors 定义处。

def _lab_feedback(rows: list[dict]) -> list[dict]:
    """AI 自进化反馈：登记表 → 提示词两栏（有效可深化 / 已证伪别再来）。"""
    fb = [r for r in rows if r.get("expression")]
    return [
        {"name": r.get("name", "?"), "expression": r.get("expression", ""),
         "rank_ic": r.get("rank_ic"), "icir": r.get("icir"), "falsified": True,
         "reason": (r.get("reason") or "")[:100]}
        for r in [x for x in fb if x.get("status") in ("falsified", "abandon", "abandoned")][-6:]
    ] + [
        {"name": r.get("name", "?"), "expression": r.get("expression", ""),
         "rank_ic": r.get("rank_ic"), "icir": r.get("icir"), "falsified": False}
        for r in [x for x in fb if x.get("status") in ("escalate", "pooled")][-4:]
    ]


def _mine_market_desc(df, timeframe: str) -> str:
    """加密口径市场特征：周期=bar，波动率按 bars/天 日化；动量按 1 天折算根数。"""
    from factors.lab import bars_per_day
    close = df["close"]
    ret = close.pct_change().dropna()
    bpd = bars_per_day(timeframe)                 # 每天多少根（7×24）
    n_mom = max(2, int(round(bpd)))               # 近 1 天动量所需根数
    # 短数据降级为整段区间收益（曾直接 iloc[-21] → 短数据 IndexError → HTTP 500）
    if len(close) >= n_mom + 1:
        mom_desc = f"近 1 天动量({n_mom} 根): {(close.iloc[-1] / close.iloc[-n_mom - 1] - 1) * 100:.1f}%"
    else:
        mom_desc = f"近 1 天动量({n_mom} 根): 数据不足，跳过"
    return (
        f"数据量: {len(df)} 根K线, 周期: {timeframe}（加密 7×24，约 {bpd:.0f} 根/天）\n"
        f"区间收益: {(close.iloc[-1] / close.iloc[0] - 1) * 100:.1f}%, "
        f"单根波动率: {ret.std() * 100:.2f}%（日化 ≈ {ret.std() * (bpd ** 0.5) * 100:.2f}%）\n"
        f"{mom_desc}"
    )


def _mine_prompts(prev_feedback: list[dict], market_desc: str, existing: list[dict]) -> list[dict]:
    from factors.mining import mine_prompt_system, mine_prompt_user
    return [
        {"role": "system", "content": mine_prompt_system(prev_feedback)},
        {"role": "user", "content": mine_prompt_user(market_desc, existing)},
    ]


async def _load_mine_cross_data(body) -> tuple[Optional[dict], list[str]]:
    """跨品种验证数据（仅 exchange 源；单个品种失败降级不阻塞）。"""
    if not (body.cross_symbols.strip() and body.data_source == "exchange"):
        return None, []
    from backtest.data_loader import load_klines_cached
    cross_data: Optional[dict] = {}
    used: list[str] = []
    for sym in [s.strip() for s in body.cross_symbols.split(",") if s.strip()]:
        try:
            df_c = await load_klines_cached(body.exchange, sym, body.timeframe, limit=body.limit)
            if len(df_c) >= 200:
                cross_data[sym] = df_c
                used.append(sym)
        except Exception as e:  # noqa: BLE001
            log.warning("[factors] 跨品种 %s 拉取失败: %s", sym, e)
    return cross_data, used


async def _multi_model_mine(engine, db, prompts: list[dict], profile_ids: list[str]):
    """多模型投票/集成挖掘：N 档案并发出候选 → 归一化去重 → 共识标注。

    返回 (candidates, per_model, consensus)；单档案失败只记 per_model[i].error。
    """
    from ai import profile as _ap
    from factors.lab import normalize_expression
    from factors.mining import parse_ai_factors
    _reg = await _ap.load_registry(db, {
        "provider": await db.kv_get("ai_provider") or "openai",
        "base_url": await db.kv_get("ai_base_url") or "",
        "model": await db.kv_get("ai_model") or "",
    })
    for pid in profile_ids:
        if pid not in _reg["by_id"]:
            raise HTTPException(status_code=400,
                                detail=f"模型档案 {pid} 不存在（请先在「AI 服务」页创建）")
    replies = await asyncio.gather(*[
        engine.ai_client.chat_json_validated(prompts, feature="factor_mine",
                                             ctx={}, profile_id=pid)
        for pid in profile_ids], return_exceptions=True)
    per_model: list[dict] = []
    raw: list[dict] = []
    for pid, reply in zip(profile_ids, replies):
        nm = _reg["by_id"][pid].get("name") or pid
        if isinstance(reply, BaseException):
            per_model.append({"profile_id": pid, "profile_name": nm, "n": 0,
                              "error": str(reply)[:120]})
            log.warning("[factors] 多模型挖掘：档案 %s(%s) 失败：%s", pid, nm, reply)
            continue
        if not isinstance(reply, dict):
            per_model.append({"profile_id": pid, "profile_name": nm, "n": 0,
                              "error": "返回结构异常"})
            continue
        parsed = parse_ai_factors(reply)
        per_model.append({"profile_id": pid, "profile_name": nm, "n": len(parsed)})
        for c in parsed:
            c["model_sources"] = [pid]
            raw.append(c)
    # 按归一化表达式合并：同表达式被多个模型提出 → votes=提出它的模型数
    merged: dict[str, dict] = {}
    for c in raw:
        key = normalize_expression(c.get("expression", "")) or c.get("expression", "")
        if not key:
            continue
        if key in merged:
            prev = merged[key]
            srcs = sorted(set(prev.get("model_sources", []) + c.get("model_sources", [])))
            merged[key] = {**prev, "votes": len(srcs), "model_sources": srcs}
        else:
            merged[key] = {**c, "votes": 1}
    candidates = list(merged.values())
    consensus = [{"name": c.get("name"), "votes": c.get("votes", 1),
                  "models": c.get("model_sources", [])}
                 for c in candidates if c.get("votes", 1) >= 2]
    return candidates, per_model, consensus


def _run_lab_pipeline(candidates: list[dict], df, body: FactorMineIn,
                      registry_exprs, reference_exprs, reference_series,
                      verified_templates, cross_data, run_horizon: int, cost_rt: float,
                      max_template_bars=None):
    """L0–L3 分级验证（含 L1 模板复用）+ 程序进化变异（仅对过关候选，省算力）。

    同步函数（CPU 密集），由调用方 to_thread 执行。
    """
    from factors.lab import run_pipeline
    from factors.mining import evolve_factors
    graded = run_pipeline(candidates, df, registry_exprs=registry_exprs,
                          include_templates=body.include_templates,
                          cross_validate_data=cross_data,
                          reference_exprs=reference_exprs,
                          reference_series=reference_series,
                          verified_templates=verified_templates,
                          timeframe=body.timeframe, hold_days=body.hold_days,
                          cost_round_trip=cost_rt,
                          max_template_bars=max_template_bars)
    seeds = [g for g in graded
             if g.get("status") in ("escalate", "marginal") and g.get("expression")]
    variants: list = []
    if seeds:
        # 窗口参数进化变异（遗传编程式，纯计算）——变体同样过一遍分级验证
        ev = evolve_factors([{**s, "valid": True} for s in seeds], df,
                            h=run_horizon, gates=None)
        raw_variants = [e for e in ev if e.get("evolved_from")]
        if raw_variants:
            variants = run_pipeline(raw_variants, df, registry_exprs=registry_exprs,
                                    include_templates=False,
                                    cross_validate_data=cross_data,
                                    reference_exprs=reference_exprs,
                                    reference_series=reference_series,
                                    verified_templates=verified_templates,
                                    timeframe=body.timeframe, hold_days=body.hold_days,
                                    cost_round_trip=cost_rt)
    return graded, variants


@router.post("/mine")
async def mine_factors(body: FactorMineIn, engine=Depends(get_engine),
                       db: Database = Depends(get_db)):
    """AI因子实验室 · 挖掘并跑分级验证管线（大赛成熟体系 + 加密原生口径）。

    一轮 = 一个实验室轮次：
      L0 预检（沙箱合法 + 登记表去重）→ L1 模板内复用 / L2 新模板（短窗 probe + 全区间）
      → L3 证伪（调仓换手过高未平滑 / 短窗 regime 塌陷 / 未做暴露中性化 / 净额为负）
    加密口径：7×24×365，周期按 timeframe 换算 bar，持有期 = hold_days 天，
    IC 视界 = 持有期 bar 数，成本 = 加密 taker 双边 + 滑点。
    判定三选一（escalate / orthogonalize / abandon），全部落登记表（多重检验分母）；
    仅 escalate（分级 + 净额双过关）才自动注册进因子库。
    """
    from factors.analysis import factor_ic_table
    from factors.engine import compute_factor_matrix
    from factors.mining import parse_ai_factors
    from ai.client import AICallError, AINotConfigured

    df = await _load_df(body)
    # 加密周期换算：持有期（天）× 每日 bar 数 = IC 视界 / 调仓间隔（bar）
    # （2026-10 提到函数顶部：给 AI 参考的"现有因子 IC 表"此前用 h=body.horizon(=1)，
    #  与分级验证的持有期视界不一致 → AI 拿到的信息与判定口径错位）
    from config.settings import settings
    from factors.lab import build_templates, rebalance_bars, template_max_bars
    run_horizon = rebalance_bars(body.timeframe, body.hold_days)
    cost_rt = float(getattr(settings, "factor_cost_per_turn", 0.002) or 0.002)
    try:
        mat = await asyncio.to_thread(compute_factor_matrix, df)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 现有因子 IC 表现（给 AI 参考，避免重复）——视界 = 持有期 bar 数（同判定口径）；
    # CPU 密集，放后台线程
    ic_table = await asyncio.to_thread(factor_ic_table, mat, df["close"], h=run_horizon, method="rank")
    existing = [{"name": r["key"], "rank_ic": r["rank_ic"]} for r in ic_table[:12]]

    # 登记表快照（取 AI 反馈一次，全程复用，避免两次 KV 读不一致）
    lab_registry = await db.kv_json_get("factor_lab_registry", [])
    if not isinstance(lab_registry, list):
        lab_registry = []

    prompts = _mine_prompts(_lab_feedback(lab_registry),
                            _mine_market_desc(df, body.timeframe), existing)

    # 多模型投票/集成挖掘：N 个档案并发各出候选 → 合并去重 + 共识标注
    profile_ids = [str(p).strip().lower() for p in (body.profile_ids or []) if str(p).strip()]
    if profile_ids:
        candidates, per_model, consensus = await _multi_model_mine(engine, db, prompts, profile_ids)
        if not candidates:
            raise HTTPException(status_code=400, detail="多模型挖掘未产出合法候选（各档案均失败或返回空）")
        used_model_sources = True
    else:
        try:
            reply = await engine.ai_client.chat_json_validated(prompts, feature="factor_mine", ctx={})
        except AINotConfigured as e:
            raise HTTPException(status_code=400, detail=str(e))
        except AICallError as e:
            raise HTTPException(status_code=502, detail=str(e))
        candidates = parse_ai_factors(reply)
        if not candidates:
            raise HTTPException(status_code=400, detail="AI 未生成合法因子表达式，请重试")
        per_model, consensus, used_model_sources = [], [], False

    cross_data, cross_symbols_used = await _load_mine_cross_data(body)

    # 登记表（多重检验分母）：本轮编号 + 已测表达式集合（L0 去重依据）
    registry = lab_registry if isinstance(lab_registry, list) else []
    registry_exprs = {str(r.get("expr_norm") or r.get("expression") or "")
                      for r in registry if r.get("expression")}
    # 2026-10 修复：中性化变体按**逻辑键**（来源+暴露）去重——β 常量嵌入使
    # 变体 expr_norm 随数据增长漂移，同源变体跨轮必须被 L0 拦截（防止登记表分母膨胀）。
    for r in registry:
        if r.get("neutralized_from") and r.get("neutralized_exposure"):
            registry_exprs.add(f"neutralized:{r['neutralized_from']}:{r['neutralized_exposure']}")
    # 现役池（escalate/pooled）表达式：冗余度检查（体系离线闭环 rho≤0.7 → 正交化）
    reference_exprs = [str(r.get("expression")) for r in registry
                       if r.get("expression") and r.get("status") in ("escalate", "pooled")]
    # 已通过验证的模板**族**（其变体才走 L1 一次定论；模板首见仍走 L2 全验）
    verified_templates = {str(r.get("template_id")) for r in registry
                          if r.get("template_id") and r.get("status") in ("escalate", "pooled")}
    # 冗余参照池默认含**内置因子库**（26 因子矩阵已在上面算好，零额外成本）
    reference_series = {f"内置:{c}": mat[c] for c in mat.columns}
    round_no = max([int(r.get("round") or 0) for r in registry], default=0) + 1

    # 数据长度守卫（2026-10）：模板最大窗口（7 天 @tf）> 数据长度 → 模板求值全 NaN。
    # 这里在管线**外部**预判并跳过（run_pipeline 收到 max_template_bars 后不再
    # 测这些模板），同时把跳过清单带回给前端展示"跳过 N 个模板（数据不足）"。
    # 用 build_templates 而非 template_candidates：后者是候选 dict（键是
    # expression），template_max_bars 需要模板 dict 的 expr 键。
    template_skip: list[dict] = []
    if body.include_templates:
        for t in build_templates(body.timeframe):
            need = template_max_bars(t)
            if need > len(df):
                template_skip.append({"name": t["name"], "need_bars": need,
                                      "have_bars": len(df),
                                      "reason": f"模板窗口 {need} 根 > 数据 {len(df)} 根"
                                                f"（{body.timeframe}），求值将全 NaN"})
    max_template_bars = len(df) if body.include_templates else None

    graded, variants = await asyncio.to_thread(
        _run_lab_pipeline, candidates, df, body, registry_exprs, reference_exprs,
        reference_series, verified_templates, cross_data, run_horizon, cost_rt,
        max_template_bars)
    results = graded + variants
    results.sort(key=lambda r: -abs(r.get("rank_ic") or 0.0))
    n_evolved = len(variants)
    escalate = [r for r in results if r.get("status") == "escalate"]

    # 登记表落库：全候选（含证伪——分母必须完整，否则多重检验失效）
    from factors.lab import multiple_testing_threshold, registry_row, status_counts
    new_rows = [registry_row(r, round_no=round_no,
                             source="template" if r.get("from_template") else "ai_mined")
                for r in results
                if r.get("gate_violations") != ["L0 重复候选"]]
    # 2026-10-19 P1 修复：锁内重读+合并（并发 /mine 时不再互相覆盖丢登记行）
    async with _lab_registry_lock:
        _reg = await db.kv_json_get("factor_lab_registry", [])
        if not isinstance(_reg, list):
            _reg = []
        _reg.extend(new_rows)
        await db.kv_json_set("factor_lab_registry", _reg)
    registry = _reg

    # 自动注册：escalate（分级+净额双过关）**且过项目单一真源发布门**才落因子库。
    # deploy_valid 是**可交易方向**上的发布判据（lab 对负 IC 候选是反向采用的）。
    publishable = [r for r in escalate if r.get("deploy_valid")]
    blocked = [{"name": r.get("name"), "reason": (r.get("deploy_reason") or "")[:160],
                "t_hac": r.get("t_hac"), "evidence": r.get("evidence_text", "")}
               for r in escalate if not r.get("deploy_valid")]
    registered: list[str] = []
    register_conflicts: list[dict] = []
    if body.auto_register and publishable:
        from factors.lab import normalize_expression as _norm_expr
        custom = await db.kv_json_get("factor_custom", {})
        for r in publishable[:12]:
            # 2026-10 修复：同名不同表达式的自动注册不得静默覆盖旧入库项——
            # 旧因子保留，新候选记入 register_conflicts（登记表行仍独立留存）。
            old = custom.get(r["name"])
            if old and _norm_expr(str(old.get("expression") or "")) != _norm_expr(str(r["expression"])):
                register_conflicts.append({"name": r.get("name"),
                                           "reason": f"同名因子已注册且表达式不同（{old.get('expression','')[:40]}…），"
                                                     "未覆盖；请用「入池决策」手动处理"})
                continue
            custom[r["name"]] = {
                "title": r.get("title", r["name"]),
                "category": r.get("category", "momentum"),
                "expression": r["expression"],
                "logic": r.get("logic", ""),
                "expected_behavior": r.get("expected_behavior", ""),
                "rank_ic": r.get("rank_ic"),
                "icir": r.get("icir"),
                # 方向决策必须随因子落库：lab 对负 IC 候选是**反向采用**的，丢 direction
                # 部署时按默认 trend 正向交易 = 与已验证方向相反。
                "direction": r.get("direction", 1),
                "source": "lab_escalated",
                "lab_stage": r.get("stage"),
                "lab_verdict": r.get("verdict"),
                "template_id": (r.get("template") or {}).get("id"),
                "net_excess": (r.get("net") or {}).get("net_excess"),
                "turnover": (r.get("net") or {}).get("turnover"),
                "created_at": _now(),
            }
            registered.append(r["name"])
        await db.kv_json_set("factor_custom", custom)

    return {"ok": True, "round": round_no,
            "candidates": results, "valid": escalate,
            "n_ai": len(candidates), "n_evolved": n_evolved,
            "n_template": sum(1 for r in results if r.get("from_template")),
            "status_counts": status_counts(results),
            "escalate": [r["name"] for r in escalate],
            "registered": registered,
            "register_conflicts": register_conflicts,
            # escalate 但被发布门拦下（未入库）的候选名：前端/调用方据此解释"为何没入库"
            "publish_blocked": blocked,
            # 数据长度不足被跳过的模板（2026-10）：前端据此展示"跳过 N 个模板"
            "template_skip": template_skip,
            "registry_total": len(registry),
            "p_threshold": multiple_testing_threshold(len(registry)),
            "cost_round_trip": cost_rt,
            "timeframe": body.timeframe, "hold_days": body.hold_days,
            "hold_bars": run_horizon,
            "cross_validate_symbols": cross_symbols_used,
            # 多模型投票/集成挖掘（profile_ids 非空时）：各模型产出数 + 共识候选
            "multi_model": used_model_sources,
            "n_models": len(profile_ids),
            "per_model": per_model,
            "consensus": consensus,
            "n_consensus": len(consensus)}


@router.get("/lab/registry")
async def lab_registry(timeframe: str = "1h", hold_days: float = 1.0,
                       db: Database = Depends(get_db)):
    """AI因子实验室登记表：全部候选审计（多重检验分母）+ 加密体系配置。

    大赛 research-registry 的本地化：每候选一行（表达式/机制/分级/判定/净额/轮次），
    前端据此显示累计候选数 N 与多重检验阈值 p<0.05/N。
    体系参数按**加密口径**返回：timeframe → bars/年、持有期 → 调仓 bar 数（7×24×365）。
    """
    # 2026-10 修复：hold_days 此前无界，inf/nan 会在 rebalance_bars 的 int(round(...))
    # 处抛 OverflowError/ValueError → HTTP 500（POST 兄弟 FactorMineIn 早有 Field(gt=0, le=30)）。
    # 用**端点内校验**而不是 Query(...) 默认值：本文件的测试风格是直接调用端点函数
    # （tests/test_factor_lab_api.py），Query 默认值在直接调用时会变成 FieldInfo 对象，
    # 反而把 float() 打崩。口径与同文件 synthesize/model-factor 的内联校验一致。
    if not math.isfinite(hold_days) or not 0 < hold_days <= 30:
        raise HTTPException(status_code=400, detail="hold_days 须为 (0, 30] 内的有限数值")
    from config.settings import settings
    from factors.lab import (build_templates, lab_config, mt_t_crit,
                             multiple_testing_threshold)
    cost_rt = float(getattr(settings, "factor_cost_per_turn", 0.002) or 0.002)
    rows = await db.kv_json_get("factor_lab_registry", [])
    if not isinstance(rows, list):
        rows = []
    rounds = sorted({int(r.get("round") or 0) for r in rows})
    status_counts: dict = {}
    for r in rows:
        st = str(r.get("status") or "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1
    return {
        "rows": rows,
        "total": len(rows),
        "rounds": rounds,
        "last_round": rounds[-1] if rounds else 0,
        "status_counts": status_counts,
        "p_threshold": multiple_testing_threshold(len(rows)),
        # 多重检验阈值对应的 |t| 参考值（解释 N 的含义；硬门槛仍是发布门 MIN_ABS_T_HAC=6.0）
        "mt_t_crit": mt_t_crit(len(rows)),
        "hard_t_crit": 6.0,
        "templates": [{"id": t["id"], "name": t["name"], "origin": t["origin"],
                       "expr": t["expr"], "category": t["category"],
                       "logic": t["logic"]} for t in build_templates(timeframe)],
        "verified_templates": sorted({str(r.get("template_id")) for r in rows
                                      if r.get("template_id")
                                      and r.get("status") in ("escalate", "pooled")}),
        "config": lab_config(timeframe, hold_days, cost_round_trip=cost_rt),
    }


class LabDecideIn(BaseModel):
    names: list[str] = []
    row_keys: list[str] = []   # 登记表**行身份**（名称#轮次）：同名跨轮不再互相串
    decision: str = "pool"     # pool=入池（注册进因子库） / abandon=放弃（登记表标注）


@router.post("/lab/decide")
async def lab_decide(body: LabDecideIn, db: Database = Depends(get_db)):
    """入池决策（体系 pool-entry-checklist 的本地化）：把登记表里的候选落池或放弃。

    pool：注册进自定义因子库（source=lab_pooled），登记表状态改为 pooled；
    abandon：只改登记表状态为 abandoned（保留审计，不重复测）。
    定位优先用 `row_keys`（`名称#轮次`，精确到行）；只给 names 时按名称匹配（兼容旧调用）。
    """
    rows = await db.kv_json_get("factor_lab_registry", [])
    if not isinstance(rows, list):
        rows = []
    keys = {k for k in body.row_keys if k}
    names = {n for n in body.names if n}
    if not keys and not names:
        raise HTTPException(status_code=400, detail="未指定候选（row_keys 或 names）")
    if body.decision not in ("pool", "abandon"):
        raise HTTPException(status_code=400, detail="decision 须为 pool 或 abandon")

    # 2026-10 修复：**row_keys 非空时忽略 names**——两者并存时此前 _match 为 OR，
    # 会同时命中 row_key 指向的行与同名的其它轮次（同名跨轮是独立候选），
    # 实测会把旧轮入池、row_key 指向的目标行被 refused，与调用意图相反。
    # row_keys 是精确定位（前端始终传它）；names 仅作无 row_keys 时的兼容兜底。
    use_keys = bool(keys)
    use_names = bool(names) and not use_keys

    def _match(r: dict) -> bool:
        if use_keys:
            return r.get("row_key") in keys
        return r.get("name") in names

    hit = [r for r in rows if _match(r)]
    if not hit:
        raise HTTPException(status_code=404, detail="登记表中未找到指定候选")

    def _key(r: dict) -> str:
        return str(r.get("row_key") or f"{r.get('name','')}#{r.get('round') or 0}")

    # 2026-10 修复：按 name 匹配时，同名跨轮（row_key 不同）会全部命中，
    # factor_custom 按 name 落键 → 后写覆盖先写，静默丢因子。给出可读歧义提示，
    # 要求用 row_key 精确定位（前端始终传 row_key；仅旧调用才用 name）。
    if use_names:
        name_counts: dict[str, int] = {}
        for r in hit:
            name_counts[str(r.get("name") or "")] = name_counts.get(str(r.get("name") or ""), 0) + 1
        ambiguous = [nm for nm, c in name_counts.items() if c > 1]
        if ambiguous:
            raise HTTPException(
                status_code=400,
                detail=f"名称 {ambiguous} 在登记表存在多个轮次（row_key 不同），"
                       "请改用 row_keys 精确定位（同名跨轮是独立候选，不能按 name 一次处理）")

    pooled: list[str] = []
    _registered_keys: set[str] = set()
    # 入池与 auto_register 同一纪律：必须过项目单一真源发布门。登记表的 deploy_valid
    # 是**可交易方向**上的结论（lab 对负 IC 候选反向采用）。历史行没有该键
    # → 视为未过门（需重跑一轮拿到判定），不会静默放行；被拒原因随返回值回前端。
    refused = [{"name": r.get("name"), "row_key": _key(r),
                "reason": (r.get("publish_block_reason") or r.get("reason") or "")[:160]}
               for r in hit if r.get("expression") and not r.get("deploy_valid")]
    if body.decision == "pool":
        from factors.lab import normalize_expression as _norm_expr
        custom = await db.kv_json_get("factor_custom", {})
        for r in hit:
            if not r.get("expression") or not r.get("deploy_valid"):
                continue
            # 2026-10 修复：同名不同表达式的因子不得静默覆盖旧入库项——
            # 先写者保留，后写者记入 refused 并给出可读原因（登记表行仍独立留存）。
            old = custom.get(r["name"])
            if old and _norm_expr(str(old.get("expression") or "")) != _norm_expr(str(r["expression"])):
                refused.append({"name": r.get("name"), "row_key": _key(r),
                                "reason": f"同名因子已入池且表达式不同（{old.get('expression','')[:40]}…），"
                                          "先放弃旧行或改用不同名称，避免覆盖"})
                continue
            custom[r["name"]] = {
                "title": r.get("title") or r["name"],
                "category": r.get("category", "momentum"),
                "expression": r["expression"],
                "logic": r.get("logic", ""),
                "rank_ic": r.get("rank_ic"),
                "icir": r.get("icir"),
                "direction": r.get("direction", 1),   # 同 mine_factors：方向决策随因子落库
                "turnover": r.get("turnover"),
                "net_excess": r.get("net_excess"),
                "oos_rank_ic": r.get("oos_rank_ic"),
                "t_hac": r.get("t_hac"),
                "source": "lab_pooled",
                "lab_stage": r.get("stage"),
                "lab_verdict": r.get("verdict"),
                "template_id": r.get("template_id"),
                "row_key": _key(r),
                "created_at": _now(),
            }
            pooled.append(r["name"])
            _registered_keys.add(_key(r))
        await db.kv_json_set("factor_custom", custom)

    new_status = "pooled" if body.decision == "pool" else "abandoned"
    # 2026-10 修复：用**真正写入 factor_custom 的行**（row_key）标 pooled，
    # 不再按 name 反查——同名跨轮时按 name == pooled 会把被拒绝/被覆盖的行也标成 pooled。
    pooled_keys = {_key(r) for r in hit if _key(r) in _registered_keys} if body.decision == "pool" else set()
    # 2026-10 修复（放弃同步清理因子库）：abandon = "不再可用、保留审计"。
    # 此前只改登记表状态，factor_custom 里的 lab_pooled 条目仍可回测/部署/被
    # 前端列出，与"放弃"语义矛盾。此处同步移除**由本实验室入池**的对应条目
    # （source=lab_pooled 且 row_key 命中；同名其它来源/轮次的因子不受影响）。
    abandoned_custom_keys: list[str] = []
    if body.decision == "abandon":
        custom = await db.kv_json_get("factor_custom", {})
        hit_keys = {_key(r) for r in hit}
        for name, entry in list(custom.items()):
            if str(entry.get("source") or "") != "lab_pooled":
                continue
            if str(entry.get("row_key") or "") in hit_keys:
                del custom[name]
                abandoned_custom_keys.append(name)
        # 2026-10：只有真的删了条目才回写 KV（无 lab_pooled 条目时不动 factor_custom）
        if abandoned_custom_keys:
            await db.kv_json_set("factor_custom", custom)

    for r in rows:
        if not _match(r):
            continue
        # pool 决策下只有**真正入池**的才标 pooled；被发布门拦下/重复入池被拒的保留原状态
        if body.decision == "pool" and _key(r) not in pooled_keys:
            continue
        r["status"] = new_status
        r["decided_at"] = _now()
    # 2026-10-19 P1 修复：锁内重读+重放决策，避免并发 /mine 的新增行被本写入覆盖
    async with _lab_registry_lock:
        _rows = await db.kv_json_get("factor_lab_registry", [])
        if not isinstance(_rows, list):
            _rows = []
        for r in _rows:
            if not _match(r):
                continue
            if body.decision == "pool" and _key(r) not in pooled_keys:
                continue
            r["status"] = new_status
            r["decided_at"] = _now()
        await db.kv_json_set("factor_lab_registry", _rows)
    return {"ok": True, "decision": body.decision, "count": len(hit),
            "names": [r["name"] for r in hit], "pooled": pooled,
            "refused": refused,
            # 放弃时同步从因子库移除的条目（来源=本实验室入池）
            "removed_from_library": abandoned_custom_keys}


class LabDeployIn(BaseModel):
    row_key: str = ""            # 登记表行身份（名称#轮次），优先级高于 name
    name: str = ""
    data_source: str = "exchange"
    csv_path: str = ""
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = Field(default=1000, ge=100, le=_LIMIT_CAP)
    start_cash: float = 10000.0


@router.post("/lab/deploy")
async def lab_deploy(body: LabDeployIn, db: Database = Depends(get_db)):
    """实验室 → 交易/回测的**最后一公里**：把登记表候选变成 factor_signal 参数并回测一次。

    背景：池化因子此前只写进 factor_custom KV，而 `factors/` 包从不读它、前端也不调
    `/factors/custom` → "入池"是死路（因子可见但既不能回测也不能交易）。本端点把它接上
    `factor_signal(factor="custom", expression=…)`（策略侧早已支持沙箱表达式）。

    **方向映射**：lab 对负 IC 候选是反向采用的（direction=-1），而策略 custom 分支不读
    direction → 直接部署会把因子做反。这里显式映射为 `mode="reversal"`。
    """
    rows = await db.kv_json_get("factor_lab_registry", [])
    if not isinstance(rows, list):
        rows = []
    key = (body.row_key or "").strip()
    nm = (body.name or "").strip()
    row = next((r for r in rows
                if (key and str(r.get("row_key") or "") == key)
                or (nm and str(r.get("name") or "") == nm)), None)
    if row is None:
        raise HTTPException(status_code=404, detail="登记表中未找到该候选（先跑一轮，或用 row_key 精确定位）")
    expr = str(row.get("expression") or "").strip()
    if not expr:
        raise HTTPException(status_code=400, detail="该候选没有表达式，无法部署")
    direction = int(row.get("direction") or 1)
    mode = "reversal" if direction < 0 else "trend"

    from config.settings import settings
    cost_rt = float(getattr(settings, "factor_cost_per_turn", 0.002) or 0.002)
    params = {
        "factor": "custom",
        "expression": expr,
        "mode": mode,                 # 方向映射：负 IC → reversal（做多低值/做空高值）
        "buy_threshold": 0.0,
        "sell_threshold": 0.0,
        "stop_loss_pct": 0.03,
        "take_profit_pct": 0.06,
        "size_pct": 0.5,
    }

    df = await _load_df(body)
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast
    bc = BacktestConfig(symbol=body.symbol, timeframe=body.timeframe,
                        strategy_name="factor_signal", strategy_params=params,
                        start_cash=body.start_cash, fee_rate=max(cost_rt / 2.0, 0.0))
    backtest = None
    try:
        r = await asyncio.to_thread(run_backtest_fast, df, bc)
        m = r["metrics"]
        backtest = {"total_return": m["total_return"], "sharpe": m["sharpe"],
                    "max_drawdown": m["max_drawdown"], "win_rate": m["win_rate"],
                    "total_trades": m["total_trades"]}
    except Exception as e:  # noqa: BLE001
        log.warning("[factors] lab deploy 回测失败: %s", e)
        raise HTTPException(status_code=502, detail=f"回测执行失败：{str(e)[:160]}")

    return {"ok": True, "row_key": row.get("row_key"), "name": row.get("name"),
            "expression": expr, "direction": direction, "mode": mode,
            "params": params, "backtest": backtest,
            "lab": {"status": row.get("status"), "stage": row.get("stage"),
                    "net_excess": row.get("net_excess"), "turnover": row.get("turnover"),
                    "oos_rank_ic": row.get("oos_rank_ic"), "t_hac": row.get("t_hac")},
            "note": "「部署为策略」= 前端用本返回的 params 调 /trading/strategies/select + params"}


class LabPoolSimIn(BaseModel):
    data_source: str = "exchange"
    csv_path: str = ""
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = Field(default=1200, ge=100, le=_LIMIT_CAP)
    hold_days: float = 1.0


@router.post("/lab/pool-sim")
async def lab_pool_sim(body: LabPoolSimIn, db: Database = Depends(get_db)):
    """入池组合模拟（体系离线闭环）：池内因子等权合成 → 组合 IC/换手/成本/净额 + 相关性体检。

    单因子过关 ≠ 组合过关：冗余的多个因子等于"一个因子 + 多份成本"。
    """
    from config.settings import settings
    from factors.lab import pool_simulation
    if not math.isfinite(body.hold_days) or not 0 < body.hold_days <= 30:
        raise HTTPException(status_code=400, detail="hold_days 须为 (0, 30] 内的有限数值")
    rows = await db.kv_json_get("factor_lab_registry", [])
    if not isinstance(rows, list):
        rows = []
    df = await _load_df(body)
    cost_rt = float(getattr(settings, "factor_cost_per_turn", 0.002) or 0.002)
    try:
        res = await asyncio.to_thread(pool_simulation, rows, df,
                                      body.timeframe, body.hold_days, cost_rt)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return res


@router.post("/synthesize")
async def synthesize(body: FactorSynthIn, db: Database = Depends(get_db)):
    """因子合成：IC 加权 / 动态滚动权重合成组合因子，返回权重与暴露度。"""
    from factors.analysis import factor_exposure
    from factors.engine import compute_factor_matrix
    from factors.mining import composite_factor, dynamic_composite, ic_weighted_composite
    df = await _load_df(body)
    if body.method == "dynamic" and not 30 <= body.ic_window <= 500:
        raise HTTPException(status_code=400, detail="ic_window 须在 30-500 之间")
    try:
        mat = await asyncio.to_thread(compute_factor_matrix, df)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    close = df["close"]

    # 合成 + 暴露度 + IC（CPU 密集，放后台线程）
    def _synth_pipeline():
        if body.weights:
            combo = composite_factor(mat, body.weights, method="manual")
            weights = body.weights
            selected = [{"key": k, "weight": v} for k, v in body.weights.items()]
            method_used = "manual"
        elif body.method == "dynamic":
            # 动态权重：滚动 IC 实时调权（因子衰减自动降权），无前视
            result = dynamic_composite(mat, close, h=body.horizon,
                                       ic_window=body.ic_window, top_n=body.top_n)
            combo = result["composite"]
            weights = result["weight_history"].iloc[-1].to_dict()
            selected = [{"key": k, "weight": round(float(v), 4), "dynamic": True}
                        for k, v in weights.items() if abs(v) > 1e-6]
            method_used = "dynamic"
        else:
            result = ic_weighted_composite(mat, close, h=body.horizon, top_n=body.top_n)
            combo = result["composite"]
            weights = result["weights"]
            selected = result["selected"]
            method_used = "ic"
        exposure = factor_exposure(weights, mat)
        combo_ic = _ic_of(combo, close, body.horizon)
        return combo, weights, selected, method_used, exposure, combo_ic

    try:
        combo, weights, selected, method_used, exposure, combo_ic = await asyncio.to_thread(_synth_pipeline)
    except ValueError as e:
        # 合成门槛未达（样本不足 / 无因子过 IC 门槛）是可读的输入问题，不是服务器错误：
        # 此前 ValueError 直接冒出端点 → HTTP 500（n≤600 时必然触发）。
        raise HTTPException(status_code=400, detail=str(e))

    return {"ok": True, "method": method_used, "weights": weights, "selected": selected,
            "exposure": exposure, "composite_ic": combo_ic,
            "n_samples": int(combo.notna().sum())}


class ModelFactorIn(BaseModel):
    data_source: str = "exchange"
    csv_path: str = ""
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = Field(default=1000, ge=100, le=_LIMIT_CAP)
    horizon: int = 1                 # 预测未来几期收益
    hidden: list[int] = [32, 32]     # MLP 隐藏层
    epochs: int = 200
    lr: float = 0.002
    l2: float = 0.0001               # L2 正则（weight decay）
    patience: int = 25               # val 早停耐心值
    seed: int = 42
    auto_register: bool = True       # 通过安检后注册到自定义因子库


@router.post("/model-factor")
async def train_model_factor(body: ModelFactorIn, db: Database = Depends(get_db)):
    """监督学习因子（Qlib model-as-factor 范式）：MLP 预测未来收益，模型输出作为因子。

    防过拟合：train/val/OOS 严格时间切分 + 早停 + L2；安检判定段 = val（模型从未训练过），
    OOS 只报告不参与选择。CPU 训练放到后台线程（to_thread），避免阻塞事件循环。
    """
    # 参数边界（防 DoS/异常配置）
    if not 1 <= body.horizon <= 30:
        raise HTTPException(status_code=400, detail="horizon 须在 1-30 之间")
    if not 1 <= body.epochs <= 2000:
        raise HTTPException(status_code=400, detail="epochs 须在 1-2000 之间")
    if not 0 < body.lr < 1:
        raise HTTPException(status_code=400, detail="lr 须在 (0,1) 之间")
    if not 0 <= body.l2 < 1:
        raise HTTPException(status_code=400, detail="l2 须在 [0,1) 之间")
    if not 1 <= len(body.hidden) <= 4 or any(not 4 <= x <= 512 for x in body.hidden):
        raise HTTPException(status_code=400, detail="hidden 须为 1-4 层，每层 4-512 维")

    from factors.model_factor import fit_model_factor

    df = await _load_df(body)
    try:
        # CPU 密集训练放后台线程，避免冻结事件循环（回测/交易事件不受影响）
        result = await asyncio.to_thread(
            fit_model_factor, df,
            h=body.horizon, hidden=tuple(body.hidden),
            epochs=body.epochs, lr=body.lr, l2=body.l2,
            patience=body.patience, seed=body.seed)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    report = result["report"]
    # 通过安检后注册到自定义因子库（source=model_factor，同名重训以最新为准）
    registered = False
    if body.auto_register and report["valid"]:
        name = f"model_factor_h{body.horizon}"
        custom = await db.kv_json_get("factor_custom", {})
        val_gate = report["segments"]["val"]
        custom[name] = {
            "title": f"模型因子(h={body.horizon})",
            "category": "momentum",
            "expression": f"<model_factor h={body.horizon} hidden={list(body.hidden)} seed={body.seed}>",
            "logic": "MLP 在 13 维价量特征上预测未来收益，模型输出即因子（model-as-factor）",
            "rank_ic": val_gate.get("rank_ic"),
            "icir": val_gate.get("icir"),
            "turnover": val_gate.get("turnover"),
            "fitness": val_gate.get("fitness"),
            "oos_rank_ic": (report["segments"].get("oos") or {}).get("rank_ic"),
            "source": "model_factor",
            "meta": result["meta"],
            "created_at": _now(),
        }
        await db.kv_json_set("factor_custom", custom)
        registered = True

    return {"ok": True, "valid": report["valid"], "reason": report["reason"],
            "segments": report["segments"], "decay": report["decay"],
            "meta": result["meta"], "registered": registered}


def _ic_of(series, close, h):
    from factors.analysis import factor_ic
    r = factor_ic(series, close, h=h, method="rank")
    return {"rank_ic": r["rank_ic"], "icir": r["icir"]}


def _factor_name(key: str) -> str:
    try:
        from factors.library import get_factor
        f = get_factor(key)
        return f.name if f else key
    except Exception:  # noqa: BLE001
        return key


def _now() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _compute_pipeline(df, horizon: int):
    """因子矩阵 + IC 表 + 分组收益 + 相关性 + 冗余对（同步，供 to_thread 调用）。"""
    from factors.analysis import (factor_correlation, factor_group_returns,
                                  factor_ic_table, find_redundant)
    from factors.engine import compute_factor_matrix
    mat = compute_factor_matrix(df)
    close = df["close"]
    ic_table = factor_ic_table(mat, close, h=horizon, method="rank")
    groups = factor_group_returns(mat, close, h=horizon)
    corr = factor_correlation(mat)
    redundant = find_redundant(mat, threshold=0.85)
    return mat, ic_table, groups, corr, redundant
