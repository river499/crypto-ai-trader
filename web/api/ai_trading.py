"""AI 交易板块 API（2026-10-19）。

板块定位：用户在四套确定性 AI 策略里选一套（或让总控自动切换），AI 的作用是
**选模式 + 调参数**，执行走确定性策略与统一风控/撮合链路——可回测、可复现。

⚠️ 口径说明（2026-10-19 自省）：本模块的"AI 决策"只在 `/decide` 里询问一次
AI 分析（失败则确定性降级），**没有后台循环自动接管**；`/takeover` 只是切换
策略并落 KV。"全权接管"是产品措辞，不等于"AI 逐笔下单"。

端点：
- GET  /api/ai-trading/catalog   板块目录（4 套策略 + 元策略 + 卖点/风险提示/默认参数）
- GET  /api/ai-trading/state     当前接管状态（是否启用、当前策略、模式、AI 决策留痕）
- POST /api/ai-trading/takeover  开/关 AI 接管（开启时可指定 mode）
- POST /api/ai-trading/backtest  用**真实历史行情**模拟某策略（返回收益/回撤/成交）
- POST /api/ai-trading/decide    让 AI 决策一次：分析行情→选模式→应用参数（可 dry_run）

红线：不改任何既有 API 契约；KV 仅新增 `ai_trading_state` 一个键。
"""
import asyncio
import logging
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from web.deps import get_db, get_engine

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/ai-trading", tags=["ai-trading"])

_KV_KEY = "ai_trading_state"

# 板块目录：卖点/风控说明直接来自策略 docstring 与实现（诚实展示，不夸大）
_CATALOG = [
    {
        "name": "ai_light", "title": "轻度进取型", "tag": "震荡区间",
        "desc": "以震荡区间为核心：多空两侧按档距分批建仓，达到止盈水平整仓平仓；"
                "区间破位用动态止损一次性离场，不做越跌越买的抗单。",
        "risk": "震荡转趋势时靠破位止损保护；档距必须小于止损，否则每档都会被扫。"
                "止损后进入冷却，避免单边下跌里反复回补。",
        "recommend_tf": ["15m", "1h"],
        # 2026-10-22 研究披露：auto 模式在真实数据上**未证明增量**（见研究记录）
    },
    {
        "name": "ai_trend", "title": "趋势 AI", "tag": "趋势跟随",
        "desc": "均线多头排列 + 趋势强度(MA快-MA慢)/ATR 达标 + 价格在快线上方才入场；"
                "ATR 吊灯止损只上移不回退，浮盈金字塔加仓，强反转才离场。",
        "risk": "震荡市会被反复止损（已用强度门槛+冷却抑制）；建议 1h 以上周期。"
                "做空需引擎启用合约（contract_short），现货只做多。",
        "recommend_tf": ["1h", "4h"],
    },
    {
        "name": "ai_grid", "title": "网格 AI", "tag": "动态止损网格",
        "desc": "网格间距随 ATR 自适应，越跌买得越少（库存感知）；价格破位或持仓回撤"
                "超限时**动态止损离场并重置网格**，把单边行情的最坏损失限制在止损幅度内。",
        "risk": "止损只限制单轮亏损，不能消除亏损；单边行情里会反复止损离场"
                "（这是设计目标：宁可少赚也不抗单）。",
        "recommend_tf": ["15m", "1h"],
    },
    {
        "name": "ai_martin", "title": "AI 马丁", "tag": "分批倍投",
        "desc": "RSI 超卖分批倍投，但有三道刹车：强逆势禁止加仓、总敞口上限、"
                "自首单起回撤熔断——针对马丁类策略最常见的爆仓点。",
        "risk": "熔断只限制单轮回撤；连续下跌会反复入场，倍投系数与最大加仓次数决定尾部风险，"
                "默认偏保守（1.3×/2 次）。",
        "recommend_tf": ["1h", "4h"],
    },
    {
        "name": "ai_trader", "title": "AI 总控（自动切换）", "tag": "自动切换",
        "desc": "按趋势强度与带宽自动在四套策略间切换（仅空仓时切）；AI 可指定固定模式，"
                "并可用统一 stop_pct/tp_pct/size_pct 覆盖子策略参数。",
        "risk": "auto 切换是确定性规则（不是大模型逐笔决策）；极端行情下可能频繁换挡，"
                "AI 可锁定单一模式规避。",
        "recommend_tf": ["1h"],
        # 2026-10-22 研究披露：auto 切换在 4 段真实数据上**未证明增量**
        # （劣于固定 ai_trend −2.98pp、0/4 命中当段最优；详见 docs/research/mode-selection-value.md）
        "research_note": "自动切换在 2026-10-22 的 4 段真实数据上劣于固定 ai_trend（−2.98pp，0/4 命中最优）；启用前请先看「AI 结论留痕」的一致率与可比样本数",
    },
]


class TakeoverIn(BaseModel):
    enabled: bool
    mode: str = "auto"          # auto|light|trend|grid|martin
    symbol: str = ""
    timeframe: str = ""


class BacktestIn(BaseModel):
    name: str = "ai_trader"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = 3000
    params: dict[str, Any] = Field(default_factory=dict)
    start_cash: float = 10000.0
    data_source: str = "exchange"


class DecideIn(BaseModel):
    symbol: str = ""
    timeframe: str = ""
    dry_run: bool = True


def _catalog_with_params(engine) -> list[dict]:
    from strategies import get_strategy
    out = []
    for item in _CATALOG:
        d = dict(item)
        try:
            st = get_strategy(item["name"])
            d["default_params"] = dict(st.params)
            d["param_schema"] = {k: dict(v) for k, v in (st.param_schema or {}).items()}
            d["description"] = st.description or d["desc"]
        except Exception:  # noqa: BLE001
            d["default_params"], d["param_schema"] = {}, {}
        out.append(d)
    try:
        d = {"current": engine.strategy.name,
             "params": dict(engine.strategy.params)}
    except Exception:  # noqa: BLE001
        d = {"current": "", "params": {}}
    return [{"strategies": out, **d}]


async def _apply_engine_params(engine, params: dict) -> dict:
    """把参数应用到当前策略。

    优先 `apply_strategy_params(name, params)`：它**带策略名校验**，并发切换策略时
    不会把 ai_trader 的 `mode` 写到别的策略上（`update_strategy_params` 作用于
    "当前策略"，两个 await 之间被别的请求切走就会改错对象）。
    老引擎/测试替身没有该方法时退回旧入口。
    """
    fn = getattr(engine, "apply_strategy_params", None)
    if callable(fn):
        return await fn("ai_trader", dict(params))
    fn = getattr(engine, "update_strategy_params", None)
    if callable(fn):
        return await fn(dict(params))
    return {}


@router.get("/catalog")
async def catalog(engine=Depends(get_engine)):
    return _catalog_with_params(engine)[0]


@router.get("/state")
async def state(db=Depends(get_db), engine=Depends(get_engine)):
    st = await db.kv_json_get(_KV_KEY, {})
    if not isinstance(st, dict):
        st = {}
    try:
        current = engine.strategy.name
        params = dict(engine.strategy.params)
        running = bool(getattr(engine, "running", False))
    except Exception:  # noqa: BLE001
        current, params, running = "", {}, False
    return {"state": st, "current_strategy": current,
            "current_params": params, "engine_running": running}


@router.get("/analysis")
async def analysis_state(engine=Depends(get_engine)):
    """AI 分析结论的消费端状态（2026-10-22，BACKLOG C-03）。

    此前 `AI_ANALYSIS` 零订阅：AI 分析完的结论既不落库也不可回看，前端更看不到。
    现在返回「最新结论 + AI 与规则口径的一致率 + 最近样本」——这是回答
    "AI 到底有没有增量"的最小数据面（样本积累后可做显著性检验）。
    """
    link = getattr(engine, "ai_linkage", None)
    if link is None:
        return {"available": False, "reason": "引擎未启动或版本不支持 AI 分析消费端"}
    return {"available": True, **link.state()}


@router.post("/takeover")
async def takeover(body: TakeoverIn, db=Depends(get_db), engine=Depends(get_engine)):
    """开启/关闭 AI 接管。

    开启 = 切到 ai_trader 元策略（或用户指定的固定子模式），成功后把开关落到 KV。
    ⚠️ 关闭只关"接管标记"，**不会自动切回上一个策略**（返回 warnings 明示），
    因为旧策略名可能已被删除/参数已变，静默切回风险更大。

    2026-10-19 自省修复：
    - KV 曾在切换**之前**写 enabled=True：切换失败时 `/state` 显示已接管、引擎却
      还是旧策略。现在先切换、成功才落库。
    - `await ... if hasattr(...) else None` 这种表达式语法上能跑（(await X) if c else None），
      但结果被丢弃、可读性差，改为显式分支。
    - 参数应用走 `apply_strategy_params`（带 name 校验），避免并发切换改错策略。
    """
    mode = str(body.mode or "auto").strip().lower()
    if mode not in ("auto", "light", "trend", "grid", "martin"):
        raise HTTPException(status_code=400, detail=f"非法模式: {body.mode!r}")
    old = await db.kv_json_get(_KV_KEY, {})
    if not isinstance(old, dict):
        old = {}
    st = dict(old)
    try:
        current = engine.strategy.name
    except Exception:  # noqa: BLE001
        current = ""
    applied: dict = {}
    warnings: list[str] = []
    if body.enabled:
        try:
            applied = await engine.select_strategy("ai_trader")
        except Exception as e:  # noqa: BLE001
            log.warning("[ai-trading] 接管切换到 ai_trader 失败: %s", e)
            raise HTTPException(status_code=400, detail=f"切换策略失败: {e}")
        if current and current != "ai_trader":
            st["prev_strategy"] = current
        try:
            st["params_applied"] = await _apply_engine_params(engine, {"mode": mode})
        except Exception as e:  # noqa: BLE001
            st["params_error"] = str(e)[:200]
            warnings.append(f"已切到 ai_trader，但 mode={mode} 未应用：{str(e)[:120]}")
        st.update({"enabled": True, "mode": mode, "applied": applied,
                   "updated_at": int(time.time())})
    else:
        st.update({"enabled": False, "mode": mode, "updated_at": int(time.time())})
        if current == "ai_trader":
            warnings.append("已关闭接管标记，但引擎仍运行 ai_trader（本接口不自动切回旧策略）")
    effective_symbol = str(getattr(engine, "symbol", "") or "")
    effective_timeframe = str(getattr(engine, "timeframe", "") or "")
    if body.symbol:
        st["symbol"] = body.symbol
        if effective_symbol and body.symbol != effective_symbol:
            warnings.append(f"引擎当前标的为 {effective_symbol}，本接口不会切换标的")
    if body.timeframe:
        st["timeframe"] = body.timeframe
        if effective_timeframe and body.timeframe != effective_timeframe:
            warnings.append(f"引擎当前周期为 {effective_timeframe}，本接口不会切换周期")
    await db.kv_json_set(_KV_KEY, st)
    return {"ok": True, "state": st, "applied": applied,
            "effective_symbol": effective_symbol,
            "effective_timeframe": effective_timeframe,
            "warnings": warnings}


@router.post("/backtest")
async def backtest(body: BacktestIn, engine=Depends(get_engine)):
    """用真实历史行情模拟 AI 策略（本地 K 线优先，缺失才补拉）。"""
    if body.name not in {c["name"] for c in _CATALOG}:
        raise HTTPException(status_code=400, detail=f"未知 AI 策略: {body.name!r}")
    limit = max(300, min(int(body.limit or 3000), 20000))
    src = (engine.exchange_id or "binance") if body.data_source == "exchange" else "binance"
    try:
        from backtest.data_loader import load_klines_cached
        df = await load_klines_cached(src, body.symbol, body.timeframe, limit=limit)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"取数失败（{body.symbol} {body.timeframe}）: {e}")
    from backtest.engine import BacktestConfig
    from backtest.fast_engine import run_backtest_fast

    def _run():
        cfg = BacktestConfig(symbol=body.symbol, timeframe=body.timeframe,
                             strategy_name=body.name,
                             strategy_params=dict(body.params or {}),
                             start_cash=float(body.start_cash or 10000.0),
                             fee_rate=0.001, slippage=0.0005)
        return run_backtest_fast(df, cfg)

    r = await asyncio.to_thread(_run)
    m = r.get("metrics") or {}
    return {"ok": True, "name": body.name, "symbol": body.symbol,
            "timeframe": body.timeframe, "bars": int(len(df)),
            "data_source": body.data_source,
            "metrics": {
                "total_return": m.get("total_return"),
                "max_drawdown": m.get("max_drawdown"),
                "total_trades": m.get("total_trades"),
                "win_rate": m.get("win_rate"),
                "final_equity": m.get("final_equity"),
                "sharpe": m.get("sharpe"),
            },
            "equity_curve": (r.get("equity_curve") or [])[-300:]}


@router.post("/decide")
async def decide(body: DecideIn, db=Depends(get_db), engine=Depends(get_engine)):
    """AI 决策一次：看行情 → 选模式 → （可选）应用参数。

    - dry_run=True 只返回决策与理由，不改引擎状态；
    - AI 分析不可用时**降级**为确定性行情状态判定（返回 source=rules 并明示原因）；
    - **没有行情快照时返回 502**，不再用 price=0/空指标硬编一个模式。

    2026-10-19 自省修复：AI 分析的真实输出键是 `bias`（ai/schemas.py:20），
    此前读的是 `direction` ⇒ 真 AI 分支**永远走不到**，却因为没抛异常而把
    规则结果标成"AI 无强方向"，属于虚假归因。现在两种键都认，并用 `source`
    明确区分 AI 结论 / 规则降级。
    """
    symbol = body.symbol or getattr(engine, "symbol", "") or "BTC/USDT"
    timeframe = body.timeframe or getattr(engine, "timeframe", "") or "1h"
    snap: dict = {}
    try:
        snap = await engine._current_snapshot(symbol=symbol, timeframe=timeframe)
    except Exception as e:  # noqa: BLE001
        log.warning("[ai-trading] 取快照失败: %s", e)
    ind = (snap or {}).get("indicators") or {}

    def _f(x, d=0.0):
        try:
            v = float(x)
            return v if v == v else d
        except (TypeError, ValueError):
            return d

    price = _f((snap or {}).get("price")) or _f(ind.get("close"))
    if not snap or price <= 0:
        raise HTTPException(
            status_code=502,
            detail="行情快照不可用（引擎未运行或数据源失败），本次未做决策")

    # 指标口径与策略族共用 `_ind_vals`（单一事实源），避免 decide 与 ai_trader
    # 对 slope/bb_width 各算一套（此前带宽单位猜错、阈值也与元策略默认值不一致）。
    from strategies import get_strategy
    from strategies.ai_trading import _ind_vals
    v = _ind_vals({"price": price, "indicators": ind})
    slope, width, rsi, atr = v["slope"], v["bb_width"], v["rsi"], v["atr"]

    degraded = ""
    mode, reason, source = "", "", "rules"
    _ai_evidence = {}
    # 1) 优先用 AI 分析（bias + 置信度）挑模式，失败则确定性降级
    try:
        analyst = getattr(engine, "analyst", None)
        if analyst is not None and hasattr(analyst, "analyze"):
            res = await asyncio.wait_for(analyst.analyze(snap), timeout=12)
            res = res if isinstance(res, dict) else {}
            direction = str(res.get("bias") or res.get("direction") or "").lower()
            conf = _f(res.get("confidence"), 0.0)
            # 2026-10-20 互联修复（审计 C#A1/A2）：AI 的 regime / trade_plan / _math
            # 此前**全部丢弃**，只用 bias+confidence。现在：
            #   · regime（趋势/震荡/拐点）作为一级路由（比 bias 更贴近策略选择）；
            #   · _math 的 EV<0 时**否决 trend**（趋势策略在负期望下只会放大亏损）；
            #   · trade_plan 原样透传进决策，供上层/前端核对。
            regime = str(res.get("regime") or res.get("market_regime") or "").lower()
            plan = res.get("trade_plan") if isinstance(res.get("trade_plan"), dict) else None
            math_ = res.get("_math") if isinstance(res.get("_math"), dict) else None
            ev = _f((math_ or {}).get("expected_value_pct"), 0.0)
            source = "ai"
            _range = ("range", "震荡", "盘整", "sideways", "ranging")
            _trend = ("trend", "趋势", "单边", "trending", "breakout")
            if regime in _range and conf >= 0.4:
                mode, reason = "light", f"AI regime=震荡 置信 {conf:.2f} → 轻度进取型"
            elif regime in _trend and conf >= 0.4 and ev >= 0:
                mode, reason = "trend", f"AI regime=趋势 置信 {conf:.2f} EV {ev:+.3%} → 趋势 AI"
            elif regime in _trend and ev < 0:
                mode = "grid"
                reason = (f"AI regime=趋势 但 EV {ev:+.3%}<0 → 否决趋势，改用网格 AI")
            elif direction in ("long", "up", "bull", "多", "看多") and conf >= 0.55:
                mode, reason = ("trend", f"AI bias={direction} 置信 {conf:.2f} → 趋势 AI")
                if ev < 0:
                    mode = "grid"
                    reason = f"AI bias={direction} 但 EV {ev:+.3%}<0 → 否决趋势，改用网格 AI"
            elif direction in ("short", "down", "bear", "空", "看空") and conf >= 0.55:
                mode = "trend"
                reason = (f"AI bias={direction} 置信 {conf:.2f} → 趋势 AI"
                          "（现货仅做多侧，做空需合约）")
            else:
                # AI 明确"无强方向"：模式仍按确定性规则选，但如实标注来源
                mode = get_strategy("ai_trader")._pick(
                    {"price": price, "indicators": ind})
                reason = (f"AI bias={direction or 'n/a'} 置信 {conf:.2f} 无强方向"
                          f" → {mode}（规则选模式）")
            _ai_evidence = {"regime": regime, "confidence": round(conf, 3),
                            "ev": round(ev, 6), "trade_plan": plan}
    except Exception as e:  # noqa: BLE001
        degraded = f"AI 分析不可用（{type(e).__name__}: {str(e)[:80]}）"
        source = "rules"
    if not mode:
        # 2) 确定性降级（与 ai_trader auto 同一实现，永远可用）
        mode = get_strategy("ai_trader")._pick({"price": price, "indicators": ind})
        reason = (f"规则判定（无 AI 结论）：趋势强度 {slope:.2f}、带宽 {width:.3f}、"
                  f"RSI {rsi:.0f}" + (f"；{degraded}" if degraded else ""))

    decision = {"mode": mode, "reason": reason, "source": source,
                "degraded": degraded, "ai_evidence": _ai_evidence,
                "indicators": {"slope": round(slope, 3), "bb_width": round(width, 4),
                               "rsi": round(rsi, 1), "atr": round(atr, 2)},
                "dry_run": bool(body.dry_run), "at": int(time.time())}
    # 2026-10-22（C-03 补完）：`/decide` 是 AI 结论的**第三条出口**（另两条是
    # 引擎周期分析、/api/ai/analyze）。此前它算完就返回，不进对账台账 ⇒
    # "AI 建议过什么"与"实际成交结果"无法对齐。这里统一喂给消费端（带去重）。
    try:
        _link = getattr(engine, "ai_linkage", None)
        if _link is not None:
            _ev = _ai_evidence or {}
            await _link.record(snap, {
                "regime": _ev.get("regime"),
                "bias": locals().get("direction") or None,
                "confidence": _ev.get("confidence", 0.0),
                "trade_plan": _ev.get("trade_plan"),
                "_math": {"expected_value_pct": _ev.get("ev", 0.0)},
            }, source="decide")
    except Exception as e:  # noqa: BLE001  # 留痕失败不得影响决策返回
        log.debug("[ai] /decide 留痕失败（忽略）: %s", e)

    if not body.dry_run:
        switched = False
        try:
            await engine.select_strategy("ai_trader")
            switched = True
            await _apply_engine_params(engine, {"mode": mode})
            decision["applied"] = True
        except Exception as e:  # noqa: BLE001
            decision["applied"] = False
            decision["apply_error"] = str(e)[:200]
        old = await db.kv_json_get(_KV_KEY, {})
        st = dict(old) if isinstance(old, dict) else {}
        st.update({"mode": mode, "last_decision": decision,
                   "updated_at": int(time.time())})
        if decision["applied"] or switched:
            # 只要真的切到 ai_trader 就算接管生效；参数失败另记 params_error
            st["enabled"] = True
        if not decision["applied"]:
            st["params_error"] = decision.get("apply_error", "")
        await db.kv_json_set(_KV_KEY, st)
    return {"ok": True, "decision": decision}

@router.get("/contract-plan")
async def contract_plan(symbol: str = "BTC/USDT", timeframe: str = "1h",
                        engine=Depends(get_engine)):
    """📊 合约口径 AI 方案评估（真实成本 + 部署门槛）。

    为什么单独一个端点：2026-10-22 的研究结论是
    **合约口径下策略排序与现货相反**（多空双向能收资金费、单边策略被吃掉），
    且**现货结论不能外推到合约**。所以合约方案必须按合约语义
    （可做空 + 杠杆 + 保证金 + 资金费）与**真实成本**
    （maker/taker 分费率 + 真实资金费序列）单独评估。

    返回 `recommendation=None` 表示**没有组合通过部署门槛** ⇒ 不建议启用合约 AI 交易
    （诚实拒绝：不"挑一个最好的"充数）。
    """
    from backtest.data_loader import load_klines_cached
    from engine.contract_ai_plan import evaluate_contract_modes
    try:
        df = await load_klines_cached("binance", symbol, timeframe, limit=3000)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"行情不可用：{type(e).__name__}", "results": []}
    rep = await evaluate_contract_modes(df, symbol=symbol, timeframe=timeframe)
    return {"ok": True, **rep}
