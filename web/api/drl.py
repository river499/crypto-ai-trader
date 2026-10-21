"""深度强化学习 API：训练动态自适应策略智能体 / 进度推送 / 模型管理。

训练在后台线程执行（与回测一致），进度写入内存缓存供前端轮询。
训练产物（智能体权重）保存为 JSON 到 data/models/，可一键应用为当前策略。
"""
import asyncio
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from core.database import Database
from web.deps import get_db, get_engine, resolve_data_path
from web.api.tasks_cache import mark_done, prune_task_cache

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/drl", tags=["drl"])

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "models"
PROGRESS_LOCK = threading.Lock()
_TRAINING: dict[int, dict] = {}

# P2-3：DRL 训练类后台任务（/train 线程 + /mine-factor to_thread 共用）并发上限，
# 超限 429（CPU 密集训练，无上限可无限叠加拖垮服务器）
_DRL_SEM = threading.Semaphore(2)


def _now() -> str:
    """UTC ISO 时间戳（曾引用 factors._now 造成 NameError，独立定义）。"""
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _isfinite_float(v) -> bool:
    """v 是否为有限数值（拦截 NaN/Inf/bool/字符串，防权重污染 combo_spec）。"""
    if isinstance(v, bool):
        return False
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    import math
    return math.isfinite(f)


def _model_path(name: str) -> Path:
    """模型文件路径：名称白名单清洗（防路径遍历），并限定在 data/models 目录内。"""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
        raise HTTPException(status_code=400, detail="非法模型名")
    p = (MODEL_DIR / f"{name}.json").resolve()
    if not p.is_relative_to(MODEL_DIR.resolve()):
        raise HTTPException(status_code=400, detail="非法模型路径")
    return p


def _read_model_json(path: Path) -> dict:
    """同步读取模型 JSON（供 asyncio.to_thread 调用，勿直接在协程里调用）。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class TrainIn(BaseModel):
    data_source: str = "exchange"
    csv_path: str = ""
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = Field(default=1500, ge=100, le=5000)   # 封顶防任意大值阻塞
    episodes: int = 80
    # 隐藏层维度（默认 [16,16]：装得进 TradingView Pine 脚本，训练完可导出自动
    # 交易代码）。调大（如 [64,64]）能提升模型容量但脚本超过 64KB 体积门，
    # 训练结果会明确标注"装不进 Pine"，只能软件内运行（rl_adaptive）。
    hidden: list[int] = [16, 16]
    # P1 时序网络升级：actor 骨干。默认 "mlp"（向后兼容）；
    # "gru" 用 GRU 序列编码（窗口内 K 线建模为时序，突破纯展平堆叠）。
    # GRU 无法直接导出 Pine 循环——系统自动蒸馏成 MLP 小网络导出（distill）。
    backbone: str = "mlp"
    gru_hidden: int = 32           # backbone="gru" 时的 GRU 隐层规模
    lr_actor: float = Field(default=0.004, gt=0, le=1, allow_inf_nan=False)
    lr_critic: float = Field(default=0.01, gt=0, le=1, allow_inf_nan=False)
    gamma: float = Field(default=0.99, ge=0, le=1, allow_inf_nan=False)
    vol_penalty: float = Field(default=20.0, ge=0, allow_inf_nan=False)
    # ---- 2026-10 根本性逻辑错误修复（docs/DRL训练根本性逻辑错误-诊断报告.md）----
    # 旧口径（absolute）下奖励的最优解是"永不交易"（风险项是对持仓的无条件扣分、
    # 单位与收益项差 10⁴，空仓奖励恒为 0），实测产线 501 轮里 452 轮被 OOS 门拒、
    # fitness 多为 0.0。excess=基准相对奖励：空仓在上涨行情里同样付机会成本。
    reward_mode: str = "excess"         # absolute=旧行为 | excess=基准相对（推荐）
    benchmark_position: float = 1.0     # 基准仓位（1.0=买入持有）
    risk_coef: float = 0.5              # 跟踪误差惩罚系数（bp 量级，替代 vol_penalty 的重罚）
    decision_interval: int = 4          # 每 k 根K线决策一次（1=旧行为：逐根决策，探索成本吞掉信号）
    episode_window: int = 0             # 单条 episode 时间窗长度（0=整段训练段；>0 随机年代切片）
    # 做空（动作空间 −1~+1）。默认 False：执行内核（撮合/纸面/实盘）是现货语义、
    # 无法建立负仓位——开启只用于离线实验；含做空档的模型不可部署、不导出 Pine。
    short_enabled: bool = False
    # 多 seed 中位数选模（2026-10）：>1 时训 N 个 seed、按验证段超额中位数选中一个，
    # 总墙钟 ≈ N×单 seed。固定 seed（默认 42）保证单 seed 可复现。
    seeds: int = 3
    # 2026-10 修复（与 round-1 P0-3「负费率=凭空生钱」同类，当时只补了 backtest.py）：
    # 这些字段此前是裸 float，pydantic 接受负数 / Inf / NaN。`drl/env.py` 里
    # unit_cost = fee_rate*cost_scale + slippage，负值等价于"交易倒贴钱"——
    # 实测恒价市场一次往返：fee_rate=+0.001 → 9980.02（诚实）；-0.01 → 10202.02；
    # -0.05 → 11052.63（+10.75%）；-1.0 → 90000 且不抛异常（env.py:461 除零→inf）。
    # 口径与 web/api/backtest.py 的 BacktestRequest 对齐（ge/le/allow_inf_nan=False）。
    cost_scale: float = Field(default=1.0, ge=0, le=10, allow_inf_nan=False)
    min_trade_zone: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)
    entropy_coef: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)
    start_cash: float = Field(default=10000.0, gt=0, allow_inf_nan=False)
    fee_rate: float = Field(default=0.001, ge=0, le=0.1, allow_inf_nan=False)
    seed: int = 42
    use_gpu: bool = False     # 特征预计算走 GPU（需 cupy 可用，不可用自动回退 numpy）
    model_name: str = ""      # 自定义模型名，空则自动生成
    base_model: str = ""      # 续训：可选之前训练好的模型文件路径，作为起点继续增强
    force_train: bool = False # 强制自动训练：触发早停后不中断，继续训练到用户设置轮数
    early_stop_patience: int = 0  # 早停保护：验证收益连续 N 次无改善则提前停止（0=禁用）
    # ---- 真 PPO 训练参数 ----
    n_episodes: int = 8           # 每轮收集的轨迹数（批量平均降方差）
    # P0 并行采样上量：并行收集线程数。0=自动（min(n_episodes, max(4, CPU核数))），
    # 此前硬编码 4 线程是吞吐瓶颈；显式指定（如 2）可在低配机省 CPU。
    collect_workers: int = 0
    ppo_epochs: int = 4           # PPO 多轮更新轮数（SB3 默认 10，小数据建议 3-5）
    mini_batch_size: int = 128    # PPO mini-batch 大小
    state_window: int = 1         # 状态窗口：堆叠最近 N 根K线特征（时序记忆，1=单点）
    factor_expression: str = ""   # 可选：注入因子信号列（因子表达式，如 close/ma(close,30)-1），
                                  # 部署时 rl_adaptive 必须配置同一表达式
    # ---- 可选奖励塑形（0=关闭；回撤/连亏/趋势一致性。QUANT_ADVICE 推荐默认开启，
    #     显式传 0 可关闭） ----
    reward_dd_penalty: float = 0.5       # 回撤加深惩罚系数（含 dd>12% 硬约束）
    reward_losing_penalty: float = 0.2   # 连亏惩罚（3 连亏起二次斜坡）
    reward_trend_align: float = 0.1      # 趋势一致性奖励（低波动趋势持仓同向加分）
    reward_val_gap_penalty: float = 0.5  # 过拟合衰减：训练收益>验证收益时衰减优势权重
    # P0 多标的混合训练（经验广度）：额外的交易所标的名列表（如 ["ETH/USDT"]）。
    # 训练时每个 episode 随机选一个额外标的×随机时间窗切片，网络共享；仅作为
    # 经验来源，val/OOS/部署语义仍由主标的（symbol）承担。0.5 为每条轨迹来自
    # 额外标的的概率，可由 extra_mix_ratio 调整。
    extra_symbols: list[str] = []
    extra_mix_ratio: float = 0.5
    # P1 课程学习（能力层次）：训练早期只从低难度（低波动）窗口采样，随进度
    # 逐步放开高波动段。默认关闭（采样行为与旧路径完全一致）。
    curriculum: bool = False
    curriculum_start: float = 0.3   # 课程起始难度分位（0=只采最易窗口，1=不限）
    # P2 蒸馏导出（Pine 体积门 × 网络容量的长期解）：大网络（如 [64,64]）装不进
    # TradingView Pine 脚本（64KB 体积门）时，自动蒸馏出 [16,16] 小网络供导出；
    # 软件内实盘（rl_adaptive）仍用大网络。默认开启；关闭则大网络只能软件内运行。
    distill: bool = True


def _validate_train(body: TrainIn) -> None:
    """训练参数边界校验（防 DoS/异常配置）。"""
    if not 1 <= body.episodes <= 5000:
        raise HTTPException(status_code=400, detail="episodes 须在 1-5000 之间")
    if not 1 <= len(body.hidden) <= 4 or any(not 4 <= x <= 512 for x in body.hidden):
        raise HTTPException(status_code=400, detail="hidden 须为 1-4 层，每层 4-512 维")
    if not 1 <= body.n_episodes <= 256:
        raise HTTPException(status_code=400, detail="n_episodes 须在 1-256 之间")
    if not 0 <= body.collect_workers <= 64:
        raise HTTPException(status_code=400, detail="collect_workers 须在 0-64 之间")
    if not 0.0 <= body.curriculum_start <= 1.0:
        raise HTTPException(status_code=400, detail="curriculum_start 须在 [0,1] 之间")
    if not 1 <= body.ppo_epochs <= 20:
        raise HTTPException(status_code=400, detail="ppo_epochs 须在 1-20 之间")
    if not 8 <= body.mini_batch_size <= 4096:
        raise HTTPException(status_code=400, detail="mini_batch_size 须在 8-4096 之间")
    if not 1 <= body.state_window <= 30:
        raise HTTPException(status_code=400, detail="state_window 须在 1-30 之间")
    if not 0 < body.lr_actor < 1 or not 0 < body.lr_critic < 1:
        raise HTTPException(status_code=400, detail="学习率须在 (0,1) 之间")
    if not 0 <= body.vol_penalty <= 1000:
        raise HTTPException(status_code=400, detail="vol_penalty 须在 [0,1000] 之间")
    # 2026-10 奖励口径/决策间隔边界（防把训练配成已知的退化形态）
    if body.reward_mode not in ("absolute", "excess"):
        raise HTTPException(status_code=400, detail="reward_mode 须为 absolute 或 excess")
    if not 0.0 <= body.benchmark_position <= 1.0:
        raise HTTPException(status_code=400, detail="benchmark_position 须在 [0,1] 之间")
    if not 0.0 <= body.risk_coef <= 1000.0:
        raise HTTPException(status_code=400, detail="risk_coef 须在 [0,1000] 之间")
    if not 1 <= body.decision_interval <= 1440:
        raise HTTPException(status_code=400, detail="decision_interval 须在 1-1440 之间")
    if not 0 <= body.episode_window <= 50000:
        raise HTTPException(status_code=400, detail="episode_window 须在 0-50000 之间")
    if not 1 <= body.seeds <= 8:
        raise HTTPException(status_code=400, detail="seeds 须在 1-8 之间")
    # P1 时序网络升级：backbone 白名单 + GRU 规模边界
    if body.backbone not in ("mlp", "gru"):
        raise HTTPException(status_code=400, detail="backbone 须为 mlp 或 gru")
    if not 4 <= body.gru_hidden <= 256:
        raise HTTPException(status_code=400, detail="gru_hidden 须在 4-256 之间")


class FactorMineTrainIn(BaseModel):
    """RL 因子组合挖掘训练参数（AlphaForge 式：RL 学因子选择与权重）。"""
    data_source: str = "exchange"
    csv_path: str = ""
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = 1500
    horizon: int = 1               # 预测未来几期收益
    episodes: int = 60
    n_episodes: int = 8            # 每轮收集轨迹数（因子环境轨迹短，可多收集）
    ppo_epochs: int = 4
    mini_batch_size: int = 64
    hidden: list[int] = [64, 64]
    ic_window: int = 120           # 滚动 IC 窗口（因子表现特征）
    max_steps: int = 6             # 最多选几个因子组成组合
    corr_threshold: float = 0.85   # 冗余惩罚：与已选因子相关超阈值即罚
    lr_actor: float = 0.003
    lr_critic: float = 0.006
    seed: int = 42
    auto_register: bool = True     # 通过 OOS 安检后注册到自定义因子库


@router.post("/mine-factor")
async def mine_factor_by_rl(body: FactorMineTrainIn, db: Database = Depends(get_db)):
    """RL 因子组合挖掘：PPO 训练"因子选择智能体"，产出组合因子（接入因子体系）。

    与 /train（RL 直接出策略）不同：本端点输出"选中的因子组合 + 权重 + 合成因子"，
    由因子系统消费（回测/因子信号策略），RL 只负责学因子组合（执行层另由 rl_adaptive 承担）。
    CPU 训练在后台线程（to_thread），避免阻塞事件循环。
    """
    # 参数边界
    if not 1 <= body.episodes <= 1000:
        raise HTTPException(status_code=400, detail="episodes 须在 1-1000 之间")
    if not 1 <= body.horizon <= 30:
        raise HTTPException(status_code=400, detail="horizon 须在 1-30 之间")
    if not 30 <= body.ic_window <= 500:
        raise HTTPException(status_code=400, detail="ic_window 须在 30-500 之间")
    if not 1 <= body.max_steps <= 12:
        raise HTTPException(status_code=400, detail="max_steps 须在 1-12 之间")
    if not 0.5 <= body.corr_threshold <= 1.0:
        raise HTTPException(status_code=400, detail="corr_threshold 须在 [0.5,1.0] 之间")
    if not 1 <= len(body.hidden) <= 4 or any(not 4 <= x <= 512 for x in body.hidden):
        raise HTTPException(status_code=400, detail="hidden 须为 1-4 层，每层 4-512 维")

    from drl.factor_miner import train_factor_miner
    from factors.engine import compute_factor_matrix

    df = await _load_df(body)  # async 版：exchange 源直接 await（曾用同步版嵌套 asyncio.run 必崩）
    if len(df) < 500:
        raise HTTPException(status_code=400, detail="RL 因子挖掘需要至少 500 根K线")
    # P2-3：DRL 训练类任务并发上限 2，超限 429（前端 toast 可读）
    if not _DRL_SEM.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="DRL 训练任务繁忙：最多 2 个并发训练，请稍后再试")
    try:
        mat = await asyncio.to_thread(compute_factor_matrix, df)
        cfg = {
            "episodes": body.episodes, "n_episodes": body.n_episodes,
            "ppo_epochs": body.ppo_epochs, "mini_batch_size": body.mini_batch_size,
            "hidden": tuple(body.hidden), "ic_window": body.ic_window,
            "max_steps": body.max_steps, "corr_threshold": body.corr_threshold,
            "h": body.horizon, "lr_actor": body.lr_actor, "lr_critic": body.lr_critic,
            "seed": body.seed,
        }
        result = await asyncio.to_thread(train_factor_miner, df, mat, cfg)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        _DRL_SEM.release()

    report = result["report"]
    # 通过 OOS 安检后注册到自定义因子库（source=rl_mined）
    # E-EXP（2026-09，与 evolve_engine._oos_gate_passed 同型修复）：factor_quality_gate
    # 用 |rank_ic| 判门会放行 OOS 方向反转的因子（权重按决策时点 IC 定向，负 rank_ic =
    # 实时反着做）；手动挖掘的 auto_register 同样必须要求正向 rank_ic 才入库。
    registered = False
    register_conflict = False
    _rk = report.get("rank_ic")
    _rk_ok = _rk is not None and float(_rk) > 0.0
    if body.auto_register and report.get("enabled") and report.get("valid") and _rk_ok:
        name = f"rl_factor_combo_h{body.horizon}"
        custom = await db.kv_json_get("factor_custom", {})
        # 审计 H5（1/2）：同名冲突检测——同 horizon 二次挖掘不再**静默覆盖**上次
        # 注册（此前无冲突检测，注册的"已入库"是假象且旧权重悄悄丢失）。
        if name in custom:
            register_conflict = True
            log.warning("[drl] RL 组合因子 %s 已存在（source=%s），本次不再覆盖；"
                        "如需更新请先删除旧条目", name, custom.get(name, {}).get("source"))
        else:
            # 审计 H5（2/2）：`expression` 此前写入 `"<rl_factor_combo h=...>"` ——
            # 非法占位串，FactorExecutor/沙箱无法解析（组合因子白名单变量仅 OHLCV，
            # 不含库内因子名），用户若按 factor="custom" 部署会静默不交易。
            # RL 组合因子的正确消费路径是 **combo_spec**（factor_signal._combo_factor_value，
            # 前端 applyRlCombo 已用 weights 组装），expression 对 composite 无意义：
            # 现置空并显式标记 deploy_via + expression_valid=False，
            # 任何消费方都能识别"该条目不可按 custom 表达式部署"。
            custom[name] = {
                "title": f"RL因子组合(h={body.horizon})",
                "category": "composite",
                "expression": "",
                "deploy_via": "combo_spec",       # 只能经 combo_spec 部署，不可按 custom 表达式
                "expression_valid": False,        # expression 字段对 composite 恒无效（审计 H5）
                "logic": "PPO 训练的因子选择智能体选出的组合因子（IC 加权合成，AlphaForge 式）；"
                         "部署必须在 factor_signal 用 combo_spec（weights）加载，不可用 custom 表达式",
                "rank_ic": report.get("rank_ic"),
                "icir": report.get("icir"),
                "turnover": report.get("turnover"),
                "fitness": report.get("fitness"),
                "selected_factors": result["selected_factors"],
                "weights": result["weights"],
                "source": "rl_mined",
                "meta": result["meta"],
                "created_at": _now(),
            }
            await db.kv_json_set("factor_custom", custom)
            registered = True

    return {"ok": True,
            "selected_factors": result["selected_factors"],
            "weights": result["weights"],
            "report": report,
            "registered": registered,
            "register_conflict": register_conflict,
            "meta": result["meta"]}


async def _load_df(body: TrainIn):
    """按数据源加载 OHLCV DataFrame（async：exchange 源直接 await，避免在事件循环中嵌套 asyncio.run）。"""
    from backtest.data_loader import generate_demo, load_csv, load_klines_cached
    if body.data_source == "demo":
        # 合成 K 线 + DataFrame 构造是同步 pandas 计算：放线程池
        # （/mine-factor 直接在本协程里调用本函数，同步版会占住事件循环）
        return await asyncio.to_thread(generate_demo, n=body.limit, timeframe=body.timeframe)
    if body.data_source == "csv":
        if not body.csv_path:
            raise HTTPException(status_code=400, detail="CSV 数据源需要 csv_path")
        # CSV 文件读取 + pandas 解析（大文件实测数百 ms）同样放线程池
        return await asyncio.to_thread(load_csv, str(resolve_data_path(body.csv_path)))
    if body.data_source == "exchange":
        return await load_klines_cached(body.exchange, body.symbol,
                                        body.timeframe, limit=body.limit)
    raise HTTPException(status_code=400, detail="未知数据源")


async def _load_extra_dfs(body: TrainIn) -> dict:
    """加载多标的混合训练所需的额外标的数据（尽力而为，失败跳过不阻断）。

    P0 多标的混合训练（经验广度）：与主标的同口径拉取（同一 data_source/
    timeframe/limit），返回 {symbol: df}。CSV 源无法提供多文件，返回空。
    单个标的加载失败仅警告跳过——多标的是"锦上添花"的经验来源，
    不应因单个标的失败阻断主标的训练。
    """
    extra = body.extra_symbols or []
    if not extra:
        return {}
    if body.data_source == "csv":
        log.warning("[drl] CSV 数据源不支持多标的混合训练（在主标的 CSV 上单标的训练）")
        return {}
    from backtest.data_loader import load_klines_cached
    out: dict = {}
    for sym in extra:
        sym = str(sym).strip()
        if not sym or "/" not in sym:
            log.warning("[drl] 忽略非法额外标的 %r（应为 SYMBOL/QUOTE，如 ETH/USDT）", sym)
            continue
        try:
            if body.data_source == "demo":
                from backtest.data_loader import generate_demo
                df = generate_demo(n=body.limit, timeframe=body.timeframe)
            else:
                df = await load_klines_cached(body.exchange, sym,
                                              body.timeframe, limit=body.limit)
        except Exception as e:  # noqa: BLE001
            log.warning("[drl] 额外标的 %s 数据加载失败，跳过: %s", sym, e)
            continue
        if df is None or len(df) < 300:
            log.warning("[drl] 额外标的 %s 数据不足(%s根)，跳过", sym,
                        len(df) if df is not None else 0)
            continue
        out[sym] = df
    return out


def _default_name(body: TrainIn) -> str:
    import datetime
    ts = datetime.datetime.now().strftime("%m%d_%H%M")
    base = body.model_name.strip() or f"rl_{body.data_source}_{ts}"
    # 避免覆盖已有文件
    name = base
    i = 1
    while (MODEL_DIR / f"{name}.json").exists():
        name = f"{base}_{i}"
        i += 1
    return name


@router.post("/train")
async def start_training(body: TrainIn, db=Depends(get_db), engine=Depends(get_engine)):
    """启动后台 DRL 训练，立即返回 task_id。"""
    _validate_train(body)
    # P2-3：DRL 训练类任务并发上限 2，超限 429（前端 toast 可读）
    if not _DRL_SEM.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="DRL 训练任务繁忙：最多 2 个并发训练，请稍后再试")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    task_id = _next_task_id()

    def _worker(db=db):
        async def _run():
            try:
                # worker 自建事件循环（ai.py/backtest.py 同模式）：
                # 数据加载直接 await；DB 写入经 engine._loop 调度回主循环
                df = await _load_df(body)
                cfg = body.model_dump()
                cfg["hidden"] = tuple(body.hidden)
                # P1 时序网络升级：backbone/gru_hidden 由 model_dump 自动带入（默认 mlp 向后兼容）
                if body.backbone not in ("mlp", "gru"):
                    body.backbone = "mlp"  # 防御：非法值回退（_validate 已拦，双保险）
                # 奖励塑形参数（QUANT_ADVICE 推荐默认已开启，显式传 0 可关闭）
                cfg["reward_dd_penalty"] = body.reward_dd_penalty
                cfg["reward_losing_penalty"] = body.reward_losing_penalty
                cfg["reward_trend_align"] = body.reward_trend_align
                cfg["reward_val_gap_penalty"] = body.reward_val_gap_penalty

                def on_progress(info):
                    with PROGRESS_LOCK:
                        _TRAINING[task_id] = {**_TRAINING.get(task_id, {}), **info,
                                              "running": True}
                    # 防内存膨胀：任务数超上限时清理过期已完成任务
                    prune_task_cache(_TRAINING, PROGRESS_LOCK)

                from drl import train_drl
                # P0 多标的混合训练（经验广度）：加载额外标的（尽力而为，失败跳过）
                extra_dfs = await _load_extra_dfs(body)
                if extra_dfs:
                    cfg["extra_mix_ratio"] = float(getattr(body, "extra_mix_ratio", 0.5) or 0.5)
                    log.info("[drl] 多标的混合训练: 额外经验标的 %s", list(extra_dfs))
                # 多 seed 中位数选模（2026-10）：seeds>1 时训 N 个 seed、
                # 按验证段超额中位数选中（解决"单次训练成败像抽奖"）；OOS 不参与选模。
                from drl.evolve_engine import _run_multi_seed
                _n_seeds = max(1, int(getattr(body, "seeds", 1) or 1))
                _base_seed = int(getattr(body, "seed", 42) or 42)
                result = _run_multi_seed(
                    lambda _cfg: train_drl(df, _cfg, on_progress=on_progress,
                                           extra_dfs=extra_dfs or None),
                    cfg, _n_seeds, _base_seed)[0]

                # 续训模式：保存回原模型路径（覆盖原模型），策略名沿用 rl_{原模型名}
                # 而非新建模型文件——"在原先模型上改变"。模型名需通过白名单校验。
                if body.base_model:
                    try:
                        model_path = _model_path(body.base_model.strip())
                        if not model_path.exists():
                            raise FileNotFoundError(f"基础模型不存在: {body.base_model}")
                        strategy_name = f"rl_{model_path.stem}"
                    except Exception as e:  # noqa: BLE001
                        log.warning("[drl] 续训基础模型解析失败(%s)，回退新建模型: %s", body.base_model, e)
                        model_path = MODEL_DIR / f"{_default_name(body)}.json"
                        strategy_name = None
                else:
                    model_path = MODEL_DIR / f"{_default_name(body)}.json"
                    strategy_name = None

                # 记录实际使用的后端（GPU 不可用时自动回退 numpy）
                used_backend = result.get("backend", "numpy")
                with PROGRESS_LOCK:
                    _TRAINING[task_id] = {**_TRAINING.get(task_id, {}),
                                          "backend": used_backend}
                # 2026-10 审计修复（HIGH-2）：续训 + 未过安检（OOS 硬门/含做空档）时
                # **绝不覆盖**基础模型——旧行为无条件 save() 覆盖原文件 + 照常注册，
                # 已注册策略（可能正被实盘选中）下次 reload 加载未过安检权重、旧权重
                # 永久丢失。新权重存档到 archive/，原文件保留。
                _rejected = bool(body.base_model) and bool(
                    result.get("deployment_blocked") or result.get("requires_short"))
                if _rejected:
                    _archive_dir = MODEL_DIR / "archive"
                    _archive_dir.mkdir(parents=True, exist_ok=True)
                    _rejected_path = _archive_dir / (
                        f"{model_path.stem}_rejected_{int(time.time())}.json")
                    result["agent"].save(str(_rejected_path))
                    _reject_reason = (
                        (result.get("oos_report") or {}).get("reason")
                        or ("含做空档：执行内核为现货语义、无法做空"
                            if result.get("requires_short") else "OOS 硬门拦截"))
                    with PROGRESS_LOCK:
                        _TRAINING[task_id] = mark_done({
                            **_TRAINING.get(task_id, {}),
                            "running": False, "done": True,
                            "model_name": model_path.stem,
                            "model_path": str(_rejected_path),
                            "strategy_name": strategy_name,
                            "best_ret": result["best_ret"],
                            "best_val_ret": result.get("best_val_ret"),
                            "oos_report": result.get("oos_report"),
                            "rejected": True, "reject_reason": _reject_reason,
                            "history": (result["history"][-200:]
                                        if result.get("history") else []),
                        })
                    prune_task_cache(_TRAINING, PROGRESS_LOCK)
                    return
                # 保存模型：大网络（teacher）用于软件内实盘；若训练时蒸馏了可导出的小网络
                #（distill），ACAgent.to_dict 已把蒸馏版内嵌进 distill_agent 键，
                # 导出 Pine 时 export_pine_from_model 会优先用它。
                result["agent"].save(str(model_path))

                # 附加训练元数据（OOS报告/数据范围），供后续跨行情评估对比泛化
                try:
                    with open(model_path, "r", encoding="utf-8") as f:
                        _md = json.load(f)
                    _md["train_meta"] = {
                        "data_source": body.data_source,
                        "symbol": body.symbol,
                        "timeframe": body.timeframe,
                        "limit": body.limit,
                        "episodes": body.episodes,
                        "best_ret": result["best_ret"],
                        "best_val_ret": result.get("best_val_ret"),
                        "oos_report": result.get("oos_report"),
                        # P0 多标的混合训练元数据（单标的训练时为空列表）
                        "multi_extra_names": result.get("multi_extra_names") or [],
                        "multi_mix_ratio": result.get("multi_mix_ratio", 0.0),
                        # P0 并行采样上量：实际使用的并行线程数
                        "collect_workers": result.get("collect_workers", 0),
                        # P1 课程学习：难度分层采样开关
                        "curriculum": bool(result.get("curriculum")),
                        "curriculum_start": result.get("curriculum_start", 0.0),
                        # P2 蒸馏导出（Pine 体积门解）：大网络 → 蒸馏小网络
                        "distill_used": bool(result.get("distill_used")),
                        "distill_meta": result.get("distill_meta") or {},
                        # P1 时序网络升级：actor 骨干（mlp/gru）
                        "backbone": body.backbone,
                        "gru_hidden": body.gru_hidden,
                    }
                    # 因子列标准化统计量（训练段拟合）——部署端 rl_adaptive 用同一
                    # mu/sd 标准化，否则喂原始因子值给模型，状态分布与训练完全不同
                    _md["factor_expression"] = result.get("factor_expression", "")
                    _md["factor_mu"] = float(result.get("factor_mu", 0.0))
                    _md["factor_sd"] = float(result.get("factor_sd", 1.0))
                    # 训练死区（min_trade_zone）写入模型：部署端调仓死区与训练严格一致
                    # （曾注册策略固定 buy_zone=0.02，与训练 0.05 不一致 → 部署更激进交易）
                    _md["min_trade_zone"] = float(getattr(body, "min_trade_zone", 0.05) or 0.05)
                    # 决策间隔写入模型：部署端 rl_adaptive 按同一节奏决策
                    # （曾只有 min_trade_zone 被写入，决策频率口径无处可查）
                    _md["decision_interval"] = max(1, int(getattr(body, "decision_interval", 1) or 1))
                    # 做空开关写入模型（部署端据此判断"执行层能不能做"；
                    # 动作空间本身已随 ACAgent.action_buckets 落盘）
                    _md["short_enabled"] = bool(getattr(body, "short_enabled", False))
                    # 2026-10（MED-1）：奖励/基准/滑点口径随模型根键落盘，
                    # 手动评估（_model_eval_cfg/evaluate_oos）据此重建训练同源 env
                    _md["reward_mode"] = str(getattr(body, "reward_mode", "absolute") or "absolute")
                    _md["benchmark_position"] = float(getattr(body, "benchmark_position", 1.0))
                    _md["risk_coef"] = float(getattr(body, "risk_coef", 0.5))
                    _md["slippage"] = float(getattr(body, "slippage", 0.0005))
                    with open(model_path, "w", encoding="utf-8") as f:
                        json.dump(_md, f, ensure_ascii=False)
                except Exception as e:  # noqa: BLE001
                    log.warning("[drl] 模型元数据写入失败: %s", e)

                # 注册为可用策略（按 name 注册，engine 可切换）并持久化到 DB
                from strategies.rl_adaptive import RLAdaptiveStrategy
                from strategies import register_dynamic
                if strategy_name is None:
                    strategy_name = f"rl_{model_path.stem}"
                _risk_tips = ["训练数据分布外可能失效", "建议定期用新数据重训"]
                if result.get("deployment_blocked"):
                    _oos_reason = (result.get("oos_report") or {}).get("reason") or "OOS 硬门拦截"
                    _risk_tips = [f"疑似过拟合（{_oos_reason}），不建议实盘"] + _risk_tips
                if result.get("requires_short"):
                    # 训练会做空、执行内核执行不了：必须显式告诉用户"这个模型不可实盘用"
                    _risk_tips = ["含做空档：执行内核（撮合/纸面/实盘）为现货语义、"
                                  "无法建立负仓位，不可实盘使用（仅离线实验/评估）"] + _risk_tips
                spec = {
                    "name": strategy_name,
                    "title": f"RL自适应·{body.symbol}",
                    "description": f"深度强化学习训练的策略（{body.episodes}轮，{body.data_source}数据）"
                                   + ("（续训增强）" if body.base_model else ""),
                    "logic": "MDP建模+策略梯度训练，按价量/波动率/趋势状态动态调整目标仓位",
                    "executor": "rl_adaptive",
                    "param_schema": RLAdaptiveStrategy.param_schema,
                    "params": {"model_path": str(model_path), "buy_zone": 0.02},
                    "risk_tips": _risk_tips,
                    "created_by": "drl_train",
                    "version": "",
                    "base_symbol": body.symbol,
                    "base_timeframe": body.timeframe,
                    "episodes": body.episodes,
                    "model_path": str(model_path),
                    # 神经引擎的真实 Pine（不可导出时带原因）：曾缺失 →
                    # 前端给 rl_* 策略套通用模板，图上买卖点与模型无关
                    "pine_code": result.get("pine_code") or "",
                    "pine_note": result.get("pine_note") or "",
                    # 装不进 Pine（大网络/级联因子）→ 显式标记"仅软件内运行"，
                    # 前端策略列表据此显示橙色徽标（与 evolve rl_evolve 同口径）
                    "internal_only": bool(not result.get("pine_code")
                                          and result.get("pine_note")),
                }
                register_dynamic(strategy_name, spec)
                # 持久化到 AiStrategy 表（重启后 _load_dynamic_strategies 可恢复，全部策略可见）
                # P1-1：DB 写入调度回主循环执行（连接池绑定主循环；曾 asyncio.run 跨
                # loop 复用 → 间歇性 RuntimeError，训练完成但持久化静默丢失）
                try:
                    await _persist_strategy(db, strategy_name, spec, engine)
                    log.info("[drl] 策略 %s 已持久化", strategy_name)
                except Exception as e:  # noqa: BLE001
                    log.warning("[drl] 策略持久化失败: %s", e)

                with PROGRESS_LOCK:
                    # 长训练 history 降采样：几千/万轮压缩到最多 800 点（仅展示数据，不影响模型质量）
                    _hist = result["history"]
                    _max_points = 800
                    if len(_hist) > _max_points:
                        _step = len(_hist) / _max_points
                        _hist = [_hist[int(i * _step)] for i in range(_max_points - 1)] + [_hist[-1]]
                    _TRAINING[task_id] = mark_done({
                        **_TRAINING.get(task_id, {}),
                        "running": False, "done": True,
                        "model_name": model_path.stem,
                        "model_path": str(model_path),
                        "strategy_name": strategy_name,
                        "best_ret": result["best_ret"],
                        "best_val_ret": result.get("best_val_ret"),
                        "history": _hist,
                        "history_points": len(result["history"]),
                        "elapsed_sec": result["elapsed_sec"],
                        "oos_report": result.get("oos_report"),
                        # P0 多标的混合训练元数据（前端展示"多标×N"徽标）
                        "multi_symbol": bool(result.get("multi_symbol")),
                        "multi_extra_names": result.get("multi_extra_names") or [],
                        "multi_mix_ratio": result.get("multi_mix_ratio", 0.0),
                        # P0 并行采样上量：实际使用的并行线程数（审计/徽标）
                        "collect_workers": result.get("collect_workers", 0),
                        # P1 课程学习：难度分层采样开关（前端徽标/审计）
                        "curriculum": bool(result.get("curriculum")),
                        "curriculum_start": result.get("curriculum_start", 0.0),
                        # P2 蒸馏导出（Pine 体积门解）：大网络 → 蒸馏小网络
                        "distill_used": bool(result.get("distill_used")),
                        "distill_meta": result.get("distill_meta") or {},
                        # P1 时序网络升级：actor 骨干（mlp/gru）
                        "backbone": result.get("agent", None).backbone
                        if result.get("agent") is not None else "mlp",
                        # DRL 神经引擎 Pine 自动交易代码（训练产物）
                        "pine_code": result.get("pine_code") or "",
                        "pine_note": result.get("pine_note") or "",
                    })
                prune_task_cache(_TRAINING, PROGRESS_LOCK)
            except Exception as e:  # noqa: BLE001
                log.exception("[drl] 训练失败")
                with PROGRESS_LOCK:
                    _TRAINING[task_id] = mark_done({**_TRAINING.get(task_id, {}),
                                                    "running": False, "error": str(e)})
                prune_task_cache(_TRAINING, PROGRESS_LOCK)

        # worker 专属事件循环（ai.py/backtest.py 同模式）：
        # - 数据加载/DB 调度在其上运行
        # - finally 中关闭本循环上创建的 AIClient http client（防御性清理，P1-4 配套）
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_run())
        finally:
            # P2-3：任务结束释放并发名额（无论成败）
            _DRL_SEM.release()
            # P1-4 配套（模块 C 在 ai/client.py 提供 AIClient.close_loop(loop)）：
            # 关闭并移除本 worker 循环上创建的 httpx client（曾 loop.close() 后
            # client 残留 _http_clients 且连接未关 → 每任务泄漏；训练路径本身不
            # 直接调用 AIClient，此处为防御性清理）
            if engine is not None and getattr(engine, "ai_client", None) is not None:
                try:
                    loop.run_until_complete(engine.ai_client.close_loop(loop))
                except Exception:  # noqa: BLE001
                    pass
            loop.close()

    # 审计 B5：**先写初始记录、再启线程** —— 此前先 Thread.start() 后写
    # `_TRAINING[task_id]={"running":True,...}`，快速失败路径（如非法 CSV 路径，
    # _load_df 在线程内立即抛错）可能在初始记录写入前 mark_done，随后主协程又用
    # running=True 覆盖 done 记录 ⇒ 永久 zombie 任务，前端轮询满 30 分钟才提示
    # "训练超时"，任务其实早已死亡。
    with PROGRESS_LOCK:
        _TRAINING[task_id] = {"running": True, "episode": 0, "episodes": body.episodes}
    try:
        threading.Thread(target=_worker, daemon=True).start()
    except Exception:
        _DRL_SEM.release()  # 线程启动失败不占名额
        raise
    return {"ok": True, "task_id": task_id}


@router.get("/train/{task_id}")
async def training_progress(task_id: int):
    """读取训练实时进度。"""
    with PROGRESS_LOCK:
        p = _TRAINING.get(int(task_id))
    if p is None:
        return {"found": False}
    return {"found": True, **p}


@router.get("/models")
async def list_models():
    """列出所有已训练模型。

    2026-xx 审计 H6：每条附 `hard_rejected`（OOS 硬门拦截）/`requires_short`
    （动作空间含做空档，不可实盘）标识，前端据此渲染徽标并拦截一键 use。
    """
    if not MODEL_DIR.exists():
        return {"models": []}
    models = []
    for f in sorted(MODEL_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        flags = {"hard_rejected": False, "requires_short": False, "deployment_blocked": False}
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            oos = (data.get("train_meta") or {}).get("oos_report") or {}
            flags["hard_rejected"] = bool(oos.get("hard_rejected"))
            flags["deployment_blocked"] = bool(data.get("deployment_blocked")) or bool(oos.get("hard_rejected"))
            _buckets = data.get("action_buckets")
            flags["requires_short"] = bool(data.get("short_enabled")) or bool(
                _buckets and any(float(x) < -1e-12 for x in _buckets))
        except Exception:  # noqa: BLE001  单模型文件损坏不影响列表
            pass
        models.append({
            "name": f.stem, "path": str(f), "size_kb": round(f.stat().st_size / 1024, 1),
            "created_at": _ts(f), **flags,
        })
    return {"models": models, "dir": str(MODEL_DIR)}


@router.get("/models/{name}")
async def model_detail(name: str):
    """查看模型详情（配置/维度/训练轮数）。"""
    path = _model_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"模型 {name} 不存在")
    try:
        # 模型文件可达数 MB（实测 factor_miner.json 2.2MB），读取+解析放线程池：
        # 直接在协程里 open/json.load 会占住事件循环（实测单次 ~42ms 全停摆）
        data = await asyncio.to_thread(_read_model_json, path)
        actor_dims = data.get("actor", {}).get("dims", [])
        return {
            "name": name, "path": str(path),
            "state_dim": data.get("state_dim"), "n_actions": data.get("n_actions"),
            "gamma": data.get("gamma"), "epsilon": data.get("epsilon"),
            "actor_dims": actor_dims, "created_at": _ts(path),
        }
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"模型解析失败: {e}")


@router.post("/models/{name}/use")
async def use_model(name: str, engine=Depends(get_engine), db=Depends(get_db)):
    """应用模型为当前策略（引擎运行中则热切换）。

    2026-10 审计修复（HIGH-3）：此端此前无门、不持久化——
    被 OOS/做空挡下的模型可被静默设为实盘策略且重启后注册丢失。
    现在：含做空档 → 拒绝（执行内核为现货语义，无法做空）；
    OOS 硬门拦截 → 允许但 risk_tips 明示 + 与 /train 同口径持久化到 AiStrategy。
    """
    path = _model_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"模型 {name} 不存在")
    strategy_name = f"rl_{name}"
    try:
        from strategies.rl_adaptive import RLAdaptiveStrategy
        from strategies import register_dynamic
        from drl.pine_export import export_pine_from_model
        _data = await asyncio.to_thread(_read_model_json, path)
        # 做空档模型：执行内核（撮合/纸面/实盘）为现货语义，无法建立负仓位
        _buckets = _data.get("action_buckets")
        _requires_short = bool(_data.get("short_enabled")) or bool(
            _buckets and any(float(x) < -1e-12 for x in _buckets))
        if _requires_short:
            raise HTTPException(
                status_code=400,
                detail="该模型动作空间含做空档（−1~+1），执行内核为现货语义、"
                       "无法建立负仓位，不可设为实盘策略（需先完成撮合内核做空支持）")
        pine_code, pine_note = export_pine_from_model(path, name)
        # OOS 硬门拦截：允许但明示风险（与 /api/drl/train 的 risk_tips 同口径）
        _oos = (_data.get("train_meta") or {}).get("oos_report") or {}
        _risk_tips = ["训练数据分布外可能失效", "建议定期用新数据重训"]
        if _oos.get("hard_rejected") or bool(_data.get("deployment_blocked")):
            _risk_tips = [f"疑似过拟合（{_oos.get('reason') or 'OOS 硬门拦截'}），不建议实盘"] \
                + _risk_tips
        register_dynamic(strategy_name, {
            "name": strategy_name, "title": f"RL自适应·{name}",
            "description": "深度强化学习训练的动态自适应策略",
            "logic": "MDP建模+策略梯度训练，动态调整目标仓位",
            "executor": "rl_adaptive",
            "param_schema": RLAdaptiveStrategy.param_schema,
            "params": {"model_path": str(path), "buy_zone": 0.02},
            "risk_tips": _risk_tips,
            "created_by": "drl_train", "version": "v1.0",
            "pine_code": pine_code, "pine_note": pine_note,
            # 装不进 Pine（大网络/级联因子）→ 标记"仅软件内运行"（前端徽标）
            "internal_only": bool(not pine_code and pine_note),
        })
        # 持久化到 AiStrategy（重启后 _load_dynamic_strategies 可恢复）——
        # 与 /train 同口径，曾仅内存注册、重启即丢。
        try:
            await _persist_strategy(db, strategy_name, {
                "name": strategy_name, "title": f"RL自适应·{name}",
                "description": "深度强化学习训练的动态自适应策略",
                "logic": "MDP建模+策略梯度训练，动态调整目标仓位",
                "executor": "rl_adaptive",
                "param_schema": RLAdaptiveStrategy.param_schema,
                "params": {"model_path": str(path), "buy_zone": 0.02},
                "risk_tips": _risk_tips,
                "created_by": "drl_train", "version": "v1.0",
                "pine_code": pine_code, "pine_note": pine_note,
                "internal_only": bool(not pine_code and pine_note),
            }, engine)
            log.info("[drl] use_model 策略 %s 已持久化", strategy_name)
        except Exception as e:  # noqa: BLE001
            log.warning("[drl] use_model 策略持久化失败: %s", e)
        await engine.select_strategy(strategy_name)
        return {"ok": True, "strategy": strategy_name, "model": name}
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        log.exception("[drl] 应用模型失败")
        raise HTTPException(status_code=400, detail=f"应用模型失败: {e}")


class ComboApplyIn(BaseModel):
    """应用 RL 组合因子为 factor_signal 动态策略的请求体。"""
    weights: dict = {}          # {因子库内裸名: 权重}（如 {"adx_14": 0.3, "rsi_14": 0.7}）
    buy_threshold: float = 0.0
    sell_threshold: float = 0.0
    mode: str = "trend"         # trend | reversal（与 factor_signal.mode 同口径）


@router.post("/combo/apply")
async def apply_rl_combo(body: ComboApplyIn, engine=Depends(get_engine),
                         db=Depends(get_db)):
    """把 RL 挖掘的组合因子**持久化**为 factor_signal 动态策略（factor_signal_rl）。

    审计 B6：前端 applyRlCombo 此前走 /trading/strategies/params（内存热更新）——
    RL combo_spec 配置重启即丢（_persist_applied_params 只对动态策略落库，而
    factor_signal 是内置名、无 spec 行）。此处以**动态副本** factor_signal_rl 注册
    （沿用 import-pine 的"内置名冲突加前缀"先例），combo_spec 随 spec 落库，
    重启后仍可恢复，且与 /strategy-repo/params 的持久化口径一致。
    """
    from strategies.factor_signal import FactorSignalStrategy
    from strategies import register_dynamic
    weights = body.weights if isinstance(body.weights, dict) else {}
    weights = {str(k): float(v) for k, v in weights.items()
               if str(k).strip() and _isfinite_float(v)}
    if not weights:
        raise HTTPException(status_code=400, detail="weights 不能为空（未获得可用的组合因子）")
    if body.mode not in ("trend", "reversal"):
        raise HTTPException(status_code=400, detail="mode 须为 trend 或 reversal")

    name = "factor_signal_rl"
    params = {
        "factor": "combo",
        "mode": body.mode,
        "buy_threshold": body.buy_threshold,
        "sell_threshold": body.sell_threshold,
        "combo_spec": json.dumps(weights, ensure_ascii=False),
    }
    spec = {
        "name": name, "title": "RL 组合因子策略",
        "description": f"RL 挖掘组合因子（{len(weights)} 个因子，IC 加权）",
        "logic": "combo_spec 加权合成因子信号（factor_signal.factor=combo）",
        "executor": "factor_signal",
        "param_schema": FactorSignalStrategy.param_schema,
        "params": params,
        "risk_tips": ["组合因子由 RL 挖掘，建议定期复核其 IC 是否衰减"],
        "created_by": "drl_train", "version": "v1.0",
    }
    if not register_dynamic(name, spec):
        raise HTTPException(status_code=400, detail=f"策略 {name} 注册被拒（执行器或参数结构非法）")
    try:
        await _persist_strategy(db, name, spec, engine)
    except Exception as e:  # noqa: BLE001
        log.warning("[drl] combo 策略持久化失败: %s", e)
    await engine.select_strategy(name)
    return {"ok": True, "strategy": name, "weights": weights,
            "applied_live": engine.strategy.name == name}


@router.post("/models/{name}/evaluate")
async def evaluate_model(name: str):
    """用确定性策略评估模型在演示数据上的表现。"""
    path = _model_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"模型 {name} 不存在")
    from drl import ACAgent, evaluate_agent
    from backtest.data_loader import generate_demo
    # 从模型文件读取元数据（architecture §2.3 根键；旧模型缺省兼容），
    # 按 train_drl 同口径重建 env（state_window/因子列/min_trade_zone）——
    # 曾缺省构造，state_window>1 或含因子列模型必然维度失配 500
    try:
        _data = await asyncio.to_thread(_read_model_json, path)
        cfg = _model_eval_cfg(_data)
        # 模型加载 + 完整 episode 评估放后台线程，避免冻结事件循环
        ev = await asyncio.to_thread(
            lambda: evaluate_agent(ACAgent.load(str(path)), generate_demo(timeframe="1h"), cfg))
        return {"ok": True, **ev}
    except Exception as e:  # noqa: BLE001
        log.exception("[drl] 模型评估失败")
        raise HTTPException(status_code=400, detail=f"评估失败: {e}")


def _model_extra_factors(model_data: dict, df) -> Optional[np.ndarray]:
    """按模型文件因子元数据在评估行情上标准化因子列（P1-9）。

    无因子表达式 → None（无因子列，旧模型兼容）；长度不符由 TradingEnv 抛
    ValueError（端点层 catch 并转 400 友好错误）。
    """
    expr = str(model_data.get("factor_expression", "") or "").strip()
    if not expr:
        return None
    from factors.mining import FactorExecutor
    vals = FactorExecutor(expr).eval(df).astype(float).to_numpy(float)
    mu, sd = float(model_data.get("factor_mu", 0.0)), float(model_data.get("factor_sd", 1.0))
    vals = (vals - mu) / (sd if sd and sd > 0 else 1.0)
    return np.nan_to_num(vals, nan=0.0).reshape(-1, 1)


def _model_eval_cfg(model_data: dict) -> dict:
    """模型文件根键（architecture.md §2.3）→ evaluate_agent cfg（缺省兼容）。

    2026-10 审计修复（MED-1）：必须带全训练同源口径（decision_interval/
    reward_mode/benchmark_position/risk_coef/short_enabled，经 policy_env_kwargs
    生效）——此前只带 factor/state_window/min_trade_zone，k=8 训练的模型被按
    k=1 评估，用户端"疑似过拟合"结论由错节奏的收益算出。
    """
    return {
        "factor_expression": model_data.get("factor_expression", ""),
        "factor_mu": float(model_data.get("factor_mu", 0.0)),
        "factor_sd": float(model_data.get("factor_sd", 1.0)),
        "min_trade_zone": float(model_data.get("min_trade_zone", 0.05) or 0.05),
        "state_window": int(model_data.get("state_window", 1) or 1),
        "start_cash": 10000.0, "fee_rate": 0.001,
        "decision_interval": max(1, int(model_data.get("decision_interval", 1) or 1)),
        "reward_mode": str(model_data.get("reward_mode", "absolute") or "absolute"),
        "benchmark_position": float(model_data.get("benchmark_position", 1.0)),
        "risk_coef": float(model_data.get("risk_coef", 0.5)),
        "short_enabled": bool(model_data.get("short_enabled", False)),
    }


async def _persist_strategy(db, strategy_name: str, spec: dict, engine) -> None:
    """持久化 AI 策略到 AiStrategy 表（P1-1：跨 loop DB 写入调度回主循环）。

    SQLAlchemy 异步引擎连接池绑定 lifespan 主循环；worker 线程直接跑 session
    会跨 loop 复用连接池 → 间歇性 RuntimeError（训练完成但持久化静默丢失）。
    经 run_coroutine_threadsafe 调度回 engine._loop 执行（同 web/api/ai.py
    apply_strategy_params / backtest.py _run_on_loop 模式），阻塞等待结果。
    engine._loop 不可用（CLI/单测环境）时降级为当前循环直接执行并 log warning。
    """
    import json as _json
    from core.database import AiStrategy
    from sqlalchemy import select as _sel

    async def _persist():
        async with db.session() as s:
            row = (await s.execute(_sel(AiStrategy).where(AiStrategy.name == strategy_name))).scalar_one_or_none()
            if row:
                row.spec_json = _json.dumps(spec, ensure_ascii=False)
            else:
                s.add(AiStrategy(name=strategy_name, spec_json=_json.dumps(spec, ensure_ascii=False)))
            await s.commit()

    if engine is not None and getattr(engine, "_loop", None) is not None:
        fut = asyncio.run_coroutine_threadsafe(_persist(), engine._loop)
        fut.result(timeout=30.0)  # 阻塞等待主循环执行完成；超时/异常由调用方处理
    else:
        # 兜底：无主循环引用（CLI/单测环境），当前循环直接执行（与 ai.py 降级风格一致）
        log.warning("[drl] 无主循环引用，策略持久化降级为当前循环执行")
        await _persist()


class OosEvalIn(BaseModel):
    """跨行情 OOS 独立评估参数：换币种 / 周期 / 时间段。"""
    data_source: str = "exchange"          # demo / exchange / csv
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit: int = Field(default=500, ge=100, le=5000)   # 评估用K线数量（时间段长度）
    csv_path: str = ""
    since: str = ""                    # 可选起始时间 ISO 字符串，空则取最近 limit 根


def _equity_stats(equities: list) -> dict:
    """权益序列 → 夏普 / 最大回撤。"""
    import numpy as np
    eq = np.asarray(equities, dtype=float)
    if len(eq) < 3:
        return {"sharpe": 0.0, "max_drawdown": 0.0}
    rets = np.diff(eq) / (eq[:-1] + 1e-9)
    std = rets.std(ddof=1)
    sharpe = float(rets.mean() / std * np.sqrt(len(rets))) if std > 1e-12 else 0.0
    peak = np.maximum.accumulate(eq)
    dd = float(((peak - eq) / (peak + 1e-9)).max())
    return {"sharpe": round(sharpe, 4), "max_drawdown": round(dd, 4)}


@router.post("/models/{name}/evaluate_oos")
async def evaluate_oos(name: str, body: OosEvalIn):
    """换一段未见过的行情（不同币种/周期/时间段）评估模型泛化能力。"""
    path = _model_path(name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"模型 {name} 不存在")

    from drl import ACAgent
    from drl.env import policy_env_kwargs, run_episode, TradingEnv
    from backtest.data_loader import generate_demo, load_csv, load_klines_cached

    # 读取模型文件根键元数据（architecture §2.3：state_window/factor_expression/
    # factor_mu/factor_sd/min_trade_zone；旧模型缺省兼容）
    model_data = {}
    try:
        model_data = await asyncio.to_thread(_read_model_json, path)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"模型解析失败: {e}")
    try:
        # 反序列化权重（含 numpy 数组构造）同属 CPU 工作，与上面的文件读取一起放线程池
        # （evaluate 端点已是同口径：ACAgent.load 在 to_thread 内）
        agent = await asyncio.to_thread(ACAgent.load, str(path))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"模型解析失败: {e}")

    # 读取训练元数据（训练时的数据范围与 OOS 报告），用于对比
    train_meta = model_data.get("train_meta") or {}

    # 1) 加载评估行情（demo/csv 的 pandas 解析放后台线程；exchange 源 await）
    try:
        if body.data_source == "demo":
            df = await asyncio.to_thread(generate_demo, n=body.limit, timeframe=body.timeframe)
        elif body.data_source == "csv":
            if not body.csv_path:
                raise HTTPException(status_code=400, detail="CSV 数据源需要 csv_path")
            csv_resolved = resolve_data_path(body.csv_path)
            df = await asyncio.to_thread(load_csv, str(csv_resolved))
        else:
            # 2026-10-19 修复（回测可信度默认翻 exchange 后暴露的既有 bug）：
            # 此处曾给 load_klines_cached 传 `since=`，而该函数签名没有该参数
            # ⇒ exchange 路径一直 400（此前默认 demo 从不走到这里）。
            # 现改为：本地优先加载最近 limit 根，再按 since 做时间切片。
            df = await load_klines_cached(body.exchange, body.symbol,
                                          body.timeframe, limit=body.limit)
            if body.since:
                from datetime import datetime, timezone
                since = datetime.fromisoformat(body.since.replace("Z", "+00:00"))
                if since.tzinfo is None:
                    since = since.replace(tzinfo=timezone.utc)
                try:
                    df = df[df.index >= since]
                except TypeError:
                    # 索引无时区（异常数据）时不做切片，避免整条评估失败
                    log.warning("[drl] OOS 评估 since 切片失败（索引无时区），按全量评估")
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"行情加载失败: {e}")

    if len(df) < 30:
        raise HTTPException(status_code=400,
                            detail=f"评估行情数据过少（仅{len(df)}根），请换更长时间段或更大 limit")

    # 2) 确定性评估（贪心策略，无探索噪声；完整 episode 放后台线程）
    # P1-9：按模型元数据同口径重建 env（state_window/因子列/min_trade_zone），
    # 曾缺省构造 → state_window>1 或含因子列模型必然维度失配 500。
    # 2026-10 审计修复（MED-1）：补全训练同源口径（decision_interval/奖励模式/
    # short_enabled/slippage）——曾 k=1/slippage=0 评估 k=8/slippage=0.0005 的模型。
    try:
        _eval_cfg = _model_eval_cfg(model_data)
        # 因子表达式在整段评估行情上求值（FactorExecutor 逐根计算）属 CPU 工作，
        # 放线程池后再构造 env（与 run_episode 同为 to_thread 口径）
        _extra = await asyncio.to_thread(_model_extra_factors, model_data, df)
        env = TradingEnv(df, start_cash=10000.0, fee_rate=0.001,
                         vol_penalty=0.0, cost_scale=1.0,
                         slippage=0.0005,  # 与训练同口径（曾 0.0 低估成本）
                         min_trade_zone=_eval_cfg["min_trade_zone"],
                         extra_factors=_extra,
                         state_window=_eval_cfg["state_window"],
                         **policy_env_kwargs(_eval_cfg))
        traj = await asyncio.to_thread(run_episode, env, lambda s: agent.greedy_action(s))
    except Exception as e:  # noqa: BLE001
        log.exception("[drl] OOS 评估失败")
        raise HTTPException(status_code=400, detail=f"评估失败: {e}")
    eqs = [info.get("equity") for info in traj.get("infos", []) if info.get("equity") is not None]
    stats = _equity_stats(eqs)

    # 3) 与训练 OOS 报告对比，量化泛化衰减
    oos_report = train_meta.get("oos_report") or {}
    train_oos_ret = oos_report.get("oos_ret")
    result = {
        "ok": True,
        "eval_symbol": body.symbol if body.data_source != "csv" else (csv_resolved.name if body.data_source == "csv" else "csv"),
        "eval_timeframe": body.timeframe,
        "eval_bars": len(df),
        "data_source": body.data_source,
        "total_ret": round(float(traj["total_ret"]), 6),
        "final_equity": round(traj["final_equity"], 2),
        "final_position_ratio": round(traj["final_position_ratio"], 4),
        "sharpe": stats["sharpe"],
        "max_drawdown": stats["max_drawdown"],
        "steps": traj["steps"],
        "train_meta": train_meta,
    }
    # Buy&Hold 基准：同一段行情的"躺平收益"，超额收益 = 策略收益 - 持有收益
    try:
        bh_ret = float(df["close"].iloc[-1] / df["close"].iloc[0] - 1) if len(df) > 1 else 0.0
    except Exception:  # noqa: BLE001
        bh_ret = 0.0
    result["buy_hold_ret"] = round(bh_ret, 6)
    result["excess_ret"] = round(result["total_ret"] - bh_ret, 6)
    # 泛化对比：本段 OOS 收益 vs 训练时独立 OOS 段收益（同一模型，不同行情）
    if train_oos_ret is not None and abs(train_oos_ret) > 1e-9:
        decay = 1.0 - result["total_ret"] / train_oos_ret
        result["vs_train_oos"] = {
            "train_oos_ret": round(train_oos_ret, 6),
            "decay": round(decay, 4),
            "overfit_likely": bool(decay > 0.5),
        }
        result["verdict"] = (
            "疑似过拟合" if decay > 0.5 else
            "泛化良好" if decay <= 0.3 else "泛化一般")
    else:
        result["verdict"] = "独立行情评估（无训练 OOS 基准可对比）"
    return result


@router.post("/models/{name}/delete")
async def delete_model(name: str, db=Depends(get_db), engine=Depends(get_engine)):
    """删除已训练模型：删除模型文件 + 对应动态策略 + AiStrategy 记录。

    2026-10 谱系隔离（用户验收）：name 可为 DRL_<品种>_<周期>_<指纹> 谱系名——
    此时删除**谱系全家桶**（模型目录 best/meta/versions/base + flat + 动态策略 +
    AiStrategy 行）。用户删掉的谱系在下一轮训练时按同名谱系**自动重建训练文件**
    （从零开始训），引擎无需任何额外操作。
    """
    import os as _os
    import shutil as _shutil
    is_lineage = name.startswith("DRL_")
    path = _model_path(name)
    model_dir = MODEL_DIR / name
    if not path.exists() and not (is_lineage and model_dir.exists()):
        raise HTTPException(status_code=404, detail=f"模型 {name} 不存在")
    strategy_name = name if is_lineage else f"rl_{name}"
    # 当前正在使用该模型策略时禁止删除
    if engine.strategy.name == strategy_name:
        raise HTTPException(status_code=400, detail="该模型策略正在使用中，请先切换其他策略再删除")
    # 正在进行的谱系训练禁止删除（否则训练写盘与删除竞态）
    try:
        evo = getattr(engine, "evolve", None)
        if is_lineage and evo is not None and evo._strategy_drl_status.get("lineage_name") == name \
                and evo._strategy_drl_status.get("active"):
            raise HTTPException(status_code=409, detail="该谱系正在训练中，请稍后再删除")
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        pass
    try:
        # 1. 删除模型文件（谱系：目录 + flat；非谱系：flat）
        if is_lineage:
            if model_dir.exists():
                _shutil.rmtree(model_dir)
            if path.exists():
                _os.remove(str(path))
        else:
            _os.remove(str(path))
        # 2. 移除动态策略注册
        from strategies import remove_dynamic, dynamic_names
        if strategy_name in dynamic_names():
            remove_dynamic(strategy_name)
        # 3. 删除 AiStrategy 记录（直接 async db 操作，不新开 event loop）
        from core.database import AiStrategy
        from sqlalchemy import select
        async with db.session() as s:
            row = (await s.execute(select(AiStrategy).where(AiStrategy.name == strategy_name))).scalar_one_or_none()
            if row:
                await s.delete(row)
                await s.commit()
        log.info("[drl] 模型 %s 已删除%s", name, "（谱系全家桶）" if is_lineage else "")
        return {"ok": True, "deleted": name}
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        log.exception("[drl] 删除模型失败")
        raise HTTPException(status_code=400, detail=f"删除模型失败: {e}")


def _next_task_id() -> int:
    with PROGRESS_LOCK:
        return max(list(_TRAINING.keys()) + [0]) + 1


def _ts(path: Path) -> str:
    import datetime
    return datetime.datetime.fromtimestamp(path.stat().st_mtime).isoformat()
