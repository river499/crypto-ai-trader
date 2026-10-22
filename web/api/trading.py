"""交易引擎启停 / 策略选择 / 参数热更新 / 启动前就绪检查。

2026-10 新增 `GET /preflight` 与启动前强制检查：
事故复盘 —— 实盘模式开了 6 周、0 成交：账户 $1 而风控 `min_order_value_usd=10`，
每个信号都被风控拒；同时交易所私有接口因代理不可达而读不到余额。两类问题**都只在
运行中写日志**，界面无从得知（`RISK_BLOCKED` 事件当时全仓无订阅者）。现在把它们
变成启动前一次性的显式阻断项。
"""
import asyncio
import inspect
import logging
import math
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from core.database import Database
from web.deps import get_db, get_engine

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/trading", tags=["trading"])

# 私有接口探测上限：代理不可达时不能让 /preflight 挂住（宁可报"不可达"）
_PROBE_TIMEOUT = 15.0

# ---- 2026-10 全局合约配置（GET/POST /api/trading/contract） ----
_CONTRACT_KV_KEY = "contract_config"
_MARGIN_MODES = ("cross", "isolated")
# 与 core.contract.MarginSpec 同口径：[0, 0.5) —— 0.5 及以上会被单一真源判非法并
# 回落 DEFAULT_MAINT_MARGIN_RATE，若放行则"返回生效值"与实际口径不一致。
_MAX_MAINT_MARGIN_RATE = 0.5
_MAX_LEVERAGE = 100.0


class StrategyIn(BaseModel):
    name: str


class ParamsIn(BaseModel):
    params: dict


class CloseAllIn(BaseModel):
    reason: str = "manual_close_all"


class StartIn(BaseModel):
    """force=True：就绪检查有阻断项时仍强制启动（会记 WARNING + 告警留痕）。"""
    force: bool = False


class ContractConfigIn(BaseModel):
    """全局合约配置入参（2026-10 契约，见 docs/全局做空与合约交易-契约.md）。

    字段可省略：省略 = 沿用当前生效值（文档验收示例只发
    `{enabled, leverage, short_enabled}`）。NaN/inf 与越界由端点统一校验成 **400**
    （不交给 pydantic 的 422，前端只需处理一种错误码）。
    """
    enabled: Optional[bool] = None
    leverage: Optional[float] = None
    margin_mode: Optional[str] = None
    maint_margin_rate: Optional[float] = None
    short_enabled: Optional[bool] = None


def _contract_db(request: Request, db: Database | None) -> Database:
    """取 KV 写入用的库：契约要求 `request.app.state.db`，测试/DI 场景回落依赖注入。"""
    state = getattr(getattr(request, "app", None), "state", None)
    store = getattr(state, "db", None) or db
    if store is None:
        raise HTTPException(status_code=503, detail="数据库不可用，无法读写合约配置")
    return store


def _finite_float(value, field: str) -> float:
    """转有限浮点；NaN/inf/非数字一律 400（detail 带字段名）。"""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail=f"{field} 非法：必须是数字，收到 {value!r}")
    if not math.isfinite(v):
        raise HTTPException(status_code=400, detail=f"{field} 非法：必须是有限数值，收到 {value!r}")
    return v


def _contract_current_enabled(settings, kv: dict) -> bool:
    """合约总开关：KV 优先（持久化值），其次 settings 动态属性，最后按口径推导。"""
    if isinstance(kv, dict) and "enabled" in kv:
        return bool(kv["enabled"])
    if hasattr(settings, "contract_enabled"):
        return bool(getattr(settings, "contract_enabled"))
    lev = _finite_float(getattr(settings, "contract_leverage", 1.0) or 1.0, "contract_leverage")
    return bool(getattr(settings, "contract_short", False)
                or getattr(settings, "strategy_short_enabled", False)
                or lev > 1.0)


def _contract_liq_hint(spec, enabled: bool) -> dict:
    """强平提示：逐仓口径给"距强平的反向幅度"，全仓提示以账户权益为准。

    公式唯一真源在 `core.contract`（isolated 多：1/leverage - mmr；空同理），
    本函数只做展示换算，不复制保证金计算逻辑。
    """
    lev = max(float(spec.leverage), 1.0)
    mmr = float(spec.maint_margin_rate)
    move = max(1.0 / lev - mmr, 0.0)
    if not enabled or lev <= 1.0:
        return {
            "mode": spec.margin_mode,
            "leverage": lev,
            "maint_margin_rate": mmr,
            "long_liq_move_pct": None,
            "short_liq_move_pct": None,
            "text": "现货语义：未启用合约杠杆，无强平（卖出仅平多）",
        }
    if spec.margin_mode == "isolated":
        text = (f"{lev:g}x 逐仓：多头约 -{move:.2%} 触及强平，"
                f"空头约 +{move:.2%} 触及强平（未计手续费）")
    else:
        text = (f"{lev:g}x 全仓：以账户权益与维持保证金（{mmr:.2%}）比较，"
                f"强平价随权益变化；单仓近似 -{move:.2%}/+{move:.2%}，实际通常更远")
    return {
        "mode": spec.margin_mode,
        "leverage": lev,
        "maint_margin_rate": mmr,
        "long_liq_move_pct": move,
        "short_liq_move_pct": move,
        "text": text,
    }


def _contract_payload(settings, kv: dict | None) -> dict:
    """GET/POST 的统一响应体（返回**生效值**，不返回请求原值）。"""
    from core.contract import resolve_spec

    spec = resolve_spec(settings)
    # 2026-10-20：GET 的 enabled 必须以 settings 为权威（KV 只是持久化镜像），
    # 否则重启后"KV=true + settings=1x"会显示成"已开启但 1 倍"，用户一保存就把
    # KV 里的 10x 覆写成 1x。
    enabled = bool(getattr(settings, "contract_enabled", False))
    return {
        "enabled": enabled,
        "leverage": spec.leverage,
        "margin_mode": spec.margin_mode,
        "maint_margin_rate": spec.maint_margin_rate,
        "short_enabled": bool(getattr(settings, "contract_short", False)),
        "spec": {
            "leverage": spec.leverage,
            "margin_mode": spec.margin_mode,
            "maint_margin_rate": spec.maint_margin_rate,
            "is_contract": spec.is_contract,
        },
        "liq_hint": _contract_liq_hint(spec, enabled),
    }


async def _apply_engine_contract_config(engine, settings, *, enabled: bool,
                                        short_enabled: bool) -> bool:
    """把生效口径热更新到引擎（模块 D 可选实现；缺失只记日志，不阻断保存）。

    不假设 `apply_contract_config` 的签名：按方法实际接受的参数名传入，
    避免与并行开发的模块 D 在参数名上互相锁死。
    """
    method = getattr(engine, "apply_contract_config", None)
    if not callable(method):
        log.info("[contract] 引擎暂无 apply_contract_config，跳过热更新（settings+KV 已生效）")
        return False
    from core.contract import resolve_spec

    spec = resolve_spec(settings)
    kwargs = {
        "enabled": enabled,
        "leverage": spec.leverage,
        "margin_mode": spec.margin_mode,
        "maint_margin_rate": spec.maint_margin_rate,
        "short_enabled": short_enabled,
        "spec": spec,
    }
    try:
        params = inspect.signature(method).parameters
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        result = method(**kwargs)
        if inspect.isawaitable(result):
            await result
        return True
    except Exception as e:  # noqa: BLE001 热更新失败不回滚已持久化的配置（下次启动生效）
        log.warning("[contract] 引擎 apply_contract_config 失败（settings+KV 已生效）: %s", e)
        return False


@router.get("/contract")
async def get_contract_config(request: Request, db: Database = Depends(get_db)):
    """读取全局合约配置（生效值 + 规格 + 强平提示）。"""
    from config.settings import settings

    store = _contract_db(request, db)
    kv = await store.kv_json_get(_CONTRACT_KV_KEY) or {}
    return _contract_payload(settings, kv)


@router.post("/contract")
async def set_contract_config(body: ContractConfigIn, request: Request,
                              db: Database = Depends(get_db), engine=Depends(get_engine)):
    """保存全局合约配置：校验 → 写 settings → 落 KV → 合约开启时热更新引擎。

    校验失败**不写任何状态**（settings/KV 都保持原值），一律 400 且 detail 指明字段。
    """
    from config.settings import settings

    store = _contract_db(request, db)
    kv = await store.kv_json_get(_CONTRACT_KV_KEY) or {}
    current = _contract_payload(settings, kv)

    # ---- ① 校验（全部通过后才落盘） ----
    enabled = current["enabled"] if body.enabled is None else bool(body.enabled)

    leverage = current["leverage"] if body.leverage is None else _finite_float(
        body.leverage, "leverage")
    if not (1.0 <= leverage <= _MAX_LEVERAGE):
        raise HTTPException(status_code=400,
                            detail=f"leverage 非法：必须在 1~{_MAX_LEVERAGE:g} 之间，收到 {leverage!r}")

    margin_mode = (current["margin_mode"] if body.margin_mode is None
                   else str(body.margin_mode).strip().lower())
    if margin_mode not in _MARGIN_MODES:
        raise HTTPException(status_code=400,
                            detail=f"margin_mode 非法：只允许 {list(_MARGIN_MODES)}，收到 {margin_mode!r}")

    mmr = (current["maint_margin_rate"] if body.maint_margin_rate is None
           else _finite_float(body.maint_margin_rate, "maint_margin_rate"))
    if not (0.0 <= mmr < _MAX_MAINT_MARGIN_RATE):
        raise HTTPException(
            status_code=400,
            detail=(f"maint_margin_rate 非法：必须在 [0, {_MAX_MAINT_MARGIN_RATE:g}) 内"
                    f"（0.5 会被 core.contract 判非法并回落默认值），收到 {mmr!r}"))

    short_enabled = (current["short_enabled"] if body.short_enabled is None
                     else bool(body.short_enabled))

    # ---- ② 写 settings（含旧字段 strategy_short_enabled：allow_short 是 OR 语义，
    #        只关 contract_short 无法真正关闭全局做空） ----
    # 2026-10-20 互联修复（P0）：**总开关有执行权**——关闭时把杠杆/做空一起归一，
    # 否则"关了合约但 leverage=10/short=true 仍留着"，下次开启或重启就带着旧口径跑。
    settings.contract_enabled = bool(enabled)
    settings.contract_leverage = float(leverage) if enabled else 1.0
    settings.contract_margin_mode = margin_mode
    settings.contract_maint_margin_rate = mmr
    settings.contract_short = bool(short_enabled) if enabled else False
    settings.strategy_short_enabled = bool(short_enabled) if enabled else False
    leverage = settings.contract_leverage
    short_enabled = settings.contract_short

    # ---- ③ 落 KV（重启后由各模块自行恢复；本端点读写同一 key） ----
    record = {
        "enabled": enabled,
        "leverage": leverage,
        "margin_mode": margin_mode,
        "maint_margin_rate": mmr,
        "short_enabled": short_enabled,
    }
    await store.kv_json_set(_CONTRACT_KV_KEY, record)

    # ---- ④ 热更新引擎（**无论开关都要调**：关闭也必须让引擎退回 1x 现货） ----
    await _apply_engine_contract_config(engine, settings, enabled=bool(enabled),
                                        short_enabled=bool(short_enabled))

    return _contract_payload(settings, record)


async def _preflight(db: Database, engine) -> dict:
    """启动前就绪检查（只读，不改变任何状态）。

    返回 {ok, mode, checks[], blockers[], warnings[]}；
    checks 每项：{name, label, ok, detail, level}，level ∈ blocker/warning/info。
    """
    checks: list[dict] = []

    def add(name: str, label: str, ok: bool, detail: str = "",
            level: str = "blocker") -> None:
        checks.append({"name": name, "label": label, "ok": bool(ok),
                       "detail": detail, "level": level})

    mode = await db.kv_get("trading_mode", "paper")
    cfg = await db.kv_json_get("live_trading_config") or {}
    rules = await db.kv_json_get("risk_rules") or {}
    is_live = (mode == "live")

    ex_id = str(cfg.get("exchange") or getattr(engine, "exchange_id", "") or "binance")
    symbol = str(cfg.get("symbol") or getattr(engine, "symbol", "") or "BTC/USDT")
    timeframe = str(cfg.get("timeframe") or getattr(engine, "timeframe", "") or "1h")
    strat_name = str(cfg.get("strategy") or getattr(
        getattr(engine, "strategy", None), "name", "") or "")

    if getattr(engine, "running", False):
        # 2026-10-18（自审核 L6）：label 与 detail 语义此前颠倒（ok=False 却写着
        # "处于停止状态"）。label 表述"是否可操作"这一正向结论，detail 给原因。
        add("engine_idle", "引擎未在运行（可安全切换配置）", False,
            "引擎正在运行——切换模式/参数前需先停止", level="warning")

    # ① 交易所密钥（仅实盘必须）
    api_key = await db.kv_get_secret(f"exchange_{ex_id}_api_key") or ""
    secret = await db.kv_get_secret(f"exchange_{ex_id}_secret") or ""
    password = await db.kv_get_secret(f"exchange_{ex_id}_password") or ""
    if is_live:
        has_keys = bool(api_key and secret)
        add("exchange_keys", f"{ex_id} API 密钥已配置", has_keys,
            "" if has_keys else f"缺少 {ex_id} 的 API Key/Secret（实盘必需）")

    # ② 启动策略可加载（否则引擎只 warning 后静默回退默认策略）
    from strategies import get_dynamic, get_strategy, is_draft
    spec: dict = {}
    if strat_name:
        try:
            get_strategy(strat_name)
            spec = dict(get_dynamic(strat_name) or {})
            add("strategy_loadable", f"策略「{strat_name}」可加载", True,
                "" if spec else "已注册但注册表无元数据（无法校验草稿/周期）",
                level="blocker" if spec else "warning")
        except Exception as e:  # noqa: BLE001
            add("strategy_loadable", f"策略「{strat_name}」可加载", False,
                f"{type(e).__name__}: {str(e)[:160]} —— 启动时会静默回退到默认策略")
    else:
        add("strategy_loadable", "启动策略", True, "未指定策略，沿用引擎当前策略",
            level="warning")

    # ③ 草稿（未证明）策略不得实盘
    if strat_name and spec:
        reason = str(spec.get("draft_reason") or "")
        draft = bool(is_draft(strat_name))
        add("strategy_proven", "策略已通过验证（非草稿）", not draft,
            f"「{strat_name}」是草稿：{reason or '未证明（过拟合未过/样本外证据不足）'}"
            if draft else "",
            level="blocker" if is_live else "warning")

        # ④ 训练/验证周期 与 实盘周期 必须一致
        base_tf = str(spec.get("base_timeframe") or "")
        if base_tf:
            same = (base_tf == timeframe)
            add("timeframe_consistency",
                f"策略周期({base_tf}) 与实盘周期({timeframe}) 一致", same,
                "" if same else (f"策略在 {base_tf} 上训练/验证，实盘却跑 {timeframe} —— "
                                 "等于在跑未经验证的变体"),
                level="blocker" if is_live else "warning")

    # ⑤ 资金 × 仓位比例 ≥ 最小下单额（$1 × 25% < $10 这类自相矛盾）
    min_order = float(rules.get("min_order_value_usd") or 0.0)
    size_pct = 0.5
    for src in (spec.get("params") or {},
                dict(getattr(getattr(engine, "strategy", None), "params", {}) or {})):
        try:
            if src.get("size_pct") is not None:
                size_pct = float(src["size_pct"])
                break
        except (TypeError, ValueError):
            continue
    from config.settings import settings as _s
    # A-07（2026-10-21）：杠杆必须与**撮合同源**——下单 qty 放大走
    # `order_manager`（engine/order_manager.py:97）、风控下单额估算走
    # `risk.leverage`（engine/risk.py:662），两者都读 `core.contract.resolve_spec`；
    # 而 `resolve_spec` 在总开关 contract_enabled=False 时把杠杆钳成 1×。
    # 此前这里直接读 `settings.contract_leverage` ⇒ "关掉合约但留着 leverage=10"
    # 时按 10× 估算：est/need 差 10 倍，preflight 会放行实际必被拒的配置。
    from core.contract import resolve_spec
    lev = float(resolve_spec(_s).leverage)

    equity: float | None = None
    equity_src = ""
    if is_live and api_key and secret:
        # 复用 portfolio 侧**经过实战**的拉取（socket 预探测 + 代理提示 + 瞬时错误重试），
        # 而不是 engine.portfolio.fetch_live_balance —— 后者在"引擎未启动/无交易所客户端"
        # 时返回 {"total": {}}，会被误读成"可达 + 余额 $0"（本函数第一版就踩了这个坑）。
        from web.api.portfolio import _fetch_live_balance
        try:
            bal = await asyncio.wait_for(
                _fetch_live_balance(ex_id, api_key, secret, password), _PROBE_TIMEOUT * 2)
        except Exception as e:  # noqa: BLE001
            bal = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
        err = str((bal or {}).get("error") or "")
        if err:
            add("exchange_private", f"{ex_id} 私有接口可达（余额/下单）", False, err)
        else:
            # 2026-10-18（自审核 L2）：风控下单额按 **cash**（risk.py:526 order_value=
            # cash×size_pct×lev）估算，故此处优先用可用现金，与 risk 同源 ——
            # 此前用 equity（cash+持仓市值）⇒ 持仓占用现金时偏乐观，可能漏报"每单必被拒"。
            try:
                _cash = bal.get("cash")
                if _cash is not None:
                    equity = float(_cash or 0.0)
                    equity_src = "交易所可用现金"
                else:
                    equity = float(bal.get("equity") or 0.0)
                    equity_src = "交易所钱包估值"
            except (TypeError, ValueError):
                equity = 0.0
            add("exchange_private", f"{ex_id} 私有接口可达（余额/下单）", True,
                f"{equity_src} ${equity:.2f}")
    if equity is None:
        # 纸面/模拟，或实盘取不到真实余额：退化为配置里的初始资金（如实标注来源）
        try:
            equity = float(cfg.get("start_cash") or 0.0)
            equity_src = "配置初始资金"
        except (TypeError, ValueError):
            equity = 0.0

    # ⑤ 资金 ≥ 最小下单额（$1 × 25% = $0.25 < $10 这类自相矛盾）
    #    注意：余额为 0 时必须报"开不出任何仓位"，而不是因为 equity>0 不成立就跳过
    #    （旧写法 `if min_order > 0 and equity and equity > 0` 会漏掉这个最关键的情形）。
    if equity <= 0:
        add("capital_available", "账户有可交易资金", False,
            f"可用资金为 $0（{equity_src}）—— 连一笔最小下单额都开不出来，请先入金",
            level="blocker" if is_live else "warning")
    elif min_order > 0:
        est = equity * size_pct * lev
        ok = est >= min_order
        # 反推"至少需要多少资金"：按当前仓位比例与杠杆，让单笔订单金额够到最小下单额。
        # 只给结论不够用 —— 用户需要知道的是"我该入多少"，这是本检查存在的意义。
        need = min_order / (size_pct * lev) if (size_pct * lev) > 0 else float("inf")
        add("min_order_vs_capital", "资金与最小下单额自洽", ok,
            "" if ok else (
                f"账户 ${equity:.2f}（{equity_src}）× 仓位 {size_pct:.0%}"
                f" × 杠杆 {lev:g}x ≈ ${est:.2f}，"
                f"低于风控最小下单额 ${min_order:.2f} —— 每一单都会被风控拒绝"
                "（这正是此前实盘 6 周 0 成交的直接原因）。"
                f"二选一：① 入金到账户 ≥ ${need:.2f}"
                f"（按当前仓位 {size_pct:.0%} × {lev:g}x 反推）；"
                f"② 把「最小下单额」调低到 ≤ ${est:.2f}。"
                "另注：交易所自身也有最小下单量/最小名义额，入金时请留出余量"
                "（不够时引擎会告警「买单低于交易所下限，跳过」）"),
            level="blocker" if is_live else "warning")

    # ⑥ 告警通道（没有通道 = 风控拦截/下单失败不会通知你）
    nc = await db.kv_json_get("notify_config") or {}
    enabled = any(bool((v or {}).get("enabled"))
                  for v in nc.values() if isinstance(v, dict))
    add("notify_channels", "已启用告警通道（手机可收到拦截/失败）", enabled,
        "" if enabled else "未启用任何告警通道（Telegram/钉钉/邮件）—— "
                           "风控拦截与下单失败只会写日志",
        level="warning")

    # ⑦ 成交时点口径（2026-10-21）：实盘按当根收盘成交 ≠ 回测次根开盘
    from config.settings import settings as _settings
    _too = bool(getattr(_settings, "trade_on_open", True))
    add("trade_on_open", "成交时点与回测一致（次根开盘成交）", _too,
        "" if _too else "settings.trade_on_open=False：实盘按**当根收盘**成交，"
                        "而回测恒为次根开盘 —— 回测结论会被系统性高估，"
                        "建议改回 True（可在 config.yaml 显式设置）",
        level="warning")

    blockers = [c for c in checks if c["level"] == "blocker" and not c["ok"]]
    warnings = [c for c in checks if c["level"] == "warning" and not c["ok"]]
    return {"ok": not blockers, "mode": mode, "exchange": ex_id, "symbol": symbol,
            "timeframe": timeframe, "strategy": strat_name,
            "checks": checks, "blockers": blockers, "warnings": warnings}


@router.get("/preflight")
async def preflight(db: Database = Depends(get_db), engine=Depends(get_engine)):
    """启动前就绪检查：把"启动后必然失败"的矛盾在启动前一次性摊开。"""
    return await _preflight(db, engine)


@router.post("/start")
async def start(body: StartIn | None = None, db: Database = Depends(get_db),
                engine=Depends(get_engine)):
    """启动引擎；有就绪阻断项时**拒绝启动**（除非显式 force=true）。"""
    force = bool(getattr(body, "force", False))
    pf = await _preflight(db, engine)
    if pf["blockers"]:
        summary = "；".join((b["detail"] or b["label"]) for b in pf["blockers"])
        if not force:
            raise HTTPException(status_code=400, detail={
                "message": f"启动前就绪检查未通过（{len(pf['blockers'])} 项阻断）：{summary}",
                "blockers": pf["blockers"], "checks": pf["checks"]})
        log.warning("[engine] 用户强制启动，绕过 %d 项就绪阻断：%s",
                    len(pf["blockers"]), summary)
        try:
            engine.monitor.alert(
                "CRITICAL", "start_forced",
                "强制启动（存在未解决的就绪阻断）：" + summary, key="start_forced")
        except Exception:  # noqa: BLE001
            pass
    await engine.start()
    return {"ok": True, "status": engine.status(), "preflight": pf}


@router.post("/stop")
async def stop(engine=Depends(get_engine)):
    await engine.stop()
    return {"ok": True, "status": engine.status()}


@router.post("/close-all")
async def close_all(body: CloseAllIn, engine=Depends(get_engine)):
    """一键清仓（GAP-05）：引擎运行时按当前持仓市价卖出，绕开风控新开仓限制。

    注意：停引擎≠清仓；本接口必须在引擎运行时调用，用于人工紧急离场。
    """
    if not engine.running:
        raise HTTPException(status_code=400, detail="引擎未运行，无法平仓（停引擎≠清仓）")
    return await engine.close_all_positions(body.reason)


@router.get("/status")
async def status(db: Database = Depends(get_db), engine=Depends(get_engine)):
    """引擎状态。**未启动时用 KV 里已武装的配置覆盖展示口径**。

    2026-10 逻辑修复（实测取证）：`engine.status()` 在未启动时返回引擎**构造默认值**
    （config.yaml 的 paper/binance/BTC-USDT/1h/dual_ma），而 KV 里实际武装的是
    live/okx/ETH-USDT/5m/evolve_combo_ETH_USDT —— 两个接口各说各话，仪表盘因此显示
    "纸面·币安·BTC·1h·dual_ma"，而用户一点启动跑的就是**实盘·OKX·ETH·5m·evolve_combo**。
    这类"展示与真实不一致"在交易软件里等于误导下单。未运行时只读 KV 覆盖展示字段
    （不改引擎对象，start() 仍按 _load_live_config 加载）。
    """
    st = engine.status()
    if not st.get("running"):
        try:
            mode = await db.kv_get("trading_mode", "paper")
            # 与 engine._load_live_config 口径**逐位对齐**：交易所/标的/周期/策略在
            # **所有模式**下都取 live_trading_config（paper_trading_config 只含
            # 资金/费率/滑点/成交时点，没有标的信息）。曾误按模式选配置源 → 纸面
            # 模式会显示 binance/BTC/1h 而引擎实际跑 live 配置里的 okx/ETH/5m。
            cfg = await db.kv_json_get("live_trading_config") or {}
            st["mode"] = mode
            st["pending_config"] = True   # 提示：这是"将要用"的配置，尚未生效
            for k in ("exchange", "symbol", "timeframe", "strategy"):
                if cfg.get(k):
                    st[k] = cfg[k]
            # 2026-10-18（自审核 M4）：补上与 _load_live_config 逐位对齐的两个字段
            # ——paper（引擎按 mode∈(paper,simulated) 判定）与 symbols（多标的列表，
            # 引擎会按它建每个标的独立策略实例）。
            st["paper"] = mode in ("paper", "simulated")
            if cfg.get("symbols"):
                st["symbols"] = cfg["symbols"]
        except Exception as e:  # noqa: BLE001  展示层兜底，绝不影响状态接口可用性
            log.debug("[trading] 未启动状态合并 KV 配置失败（忽略）: %s", e)
    return st


@router.get("/alerts")
async def alerts(engine=Depends(get_engine)):
    """运行告警摘要（GAP-07 运维）：最近告警 + 分类计数 + CRITICAL 数。

    数据源：engine.monitor（断链/下单响应丢失/无保护持仓/风控冷却/总线降级 +
    2026-10 起的**风控拦截**与**下单失败/低于交易所下限跳过**）。
    完整历史见 data/logs/alerts.log（结构化 JSON，可被运维采集）。
    """
    mon = getattr(engine, "monitor", None)
    if mon is None:
        return {"counts": {}, "recent": [], "critical_recent": 0}
    return mon.summary()


@router.get("/strategies")
async def strategies(engine=Depends(get_engine)):
    # 内置 + 动态全量返回：回测/实盘下拉与「一键应用内置策略」流程都依赖本列表。
    # 曾过滤掉内置策略——回测页下拉里根本没有默认值 dual_ma，且应用内置策略后
    # loadStrategy 找不到 current，会静默跳到列表第一个其它策略。
    out = engine.list_strategies()
    # 当前策略用实例的实际参数（热更新后的），而不是默认参数
    for s in out:
        if s["name"] == engine.strategy.name:
            s["current_params"] = dict(engine.strategy.params)
            s["default_params"] = dict(engine.strategy.params)
    return {"current": engine.strategy.name, "strategies": out}


@router.post("/strategies/select")
async def select_strategy(body: StrategyIn, engine=Depends(get_engine),
                          db=Depends(get_db)):
    try:
        result = await engine.select_strategy(body.name)
        # 2026-10-22（A-06，P1）：手动选策略 = **退出 AI 全权接管**。
        # 此前不清 `ai_trading_state` ⇒ 面板仍显示"AI 已接管"，且重启时
        # `_restore_contract_and_ai_state` 会把策略强制切回 ai_trader，
        # 用户的手动选择被静默覆盖（preflight 检查 A、实际跑 B）。
        cleared = False
        try:
            st = await db.kv_json_get("ai_trading_state", {}) or {}
            if isinstance(st, dict) and (st.get("enabled") or not st.get("manual_override")):
                st.update({"enabled": False, "mode": "manual", "manual_override": True,
                           "manual_strategy": body.name, "updated_at": int(time.time())})
                await db.kv_json_set("ai_trading_state", st)
                cleared = True
        except Exception as e:  # noqa: BLE001  # 清状态失败不阻断切换，但必须可见
            log.warning("[api] 清除 AI 接管状态失败（策略已切换）: %s", e)
        return {"ok": True, **result, "ai_takeover_cleared": cleared}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.put("/strategies/params")
async def update_params(body: ParamsIn, engine=Depends(get_engine)):
    return {"ok": True, **await engine.update_strategy_params(body.params)}
