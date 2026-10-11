"""RL 因子组合挖掘训练器（AlphaForge 范式的 RL 版）。

用 PPO 训练一个"因子选择智能体"：在因子池上学习"选哪些因子 + 怎么加权"，
产出组合因子（接入现有因子体系），而不是直接产出交易策略。

训练流程（与 train_drl 同构的防过拟合设计）：
- 因子表现特征取自训练段（决策信息），组合 fitness 在验证段评估（奖励）
- 训练/验证/OOS 三段时间切分，OOS 只做最终报告
- 每轮收集 n_episodes 条轨迹（不同决策时点）→ 真 PPO 多轮 mini-batch 更新
- 训练完成后 greedy 决策 → 选中因子组合 → IC 加权合成 → OOS 段安检门

输出：
- selected_factors: 选中的因子（按加入顺序）
- weights: 各因子权重（决策时点的已实现滚动 IC 方向，负 IC 反向暴露）
- composite: 组合因子序列（全量，供回测/实盘消费）
- report: OOS 段安检报告（valid/rank_ic/icir/turnover/fitness）
- position_ratio: 组合因子隐含持仓非零的样本外 bar 占比（轮次落库用，真实测量）
- decay: 样本外衰减 = 验证段 rank IC − 样本外 rank IC（落差口径；不可判定时为
  哨兵 FACTOR_DECAY_NA，绝不写 0.0 冒充"零衰减"，语义见 _factor_decay）
- oos_ret: 样本外段组合因子隐含仓位（pos=sign(combo)）的**窗口累计净收益（比例）**
  —— 与 net fitness 同一套记账（net_pnl_parts）换到 OOS 段；不可得时为哨兵
  FACTOR_OOSRET_NA（绝不写 0.0），语义与聚合方式见 _oos_net_return
"""
import copy
import logging
import random
import time
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from . import factor_env
from .agent import ACAgent
from .factor_env import FactorMiningEnv, net_pnl_parts
from factors.analysis import (_spearman, factor_quality_gate, factor_turnover,
                              forward_returns)
from factors.mining import composite_factor

log = logging.getLogger(__name__)

# 轮次 decay 的"不适用"哨兵（evolve_rounds.decay 是 FLOAT NOT NULL，写不了 NULL）。
# 为什么 -9.0 不会与真实值混淆：decay = 验证段 rank IC − 样本外 rank IC，两个
# rank IC 都落在 [-1, 1] ⇒ 真实值域恰好是 [-2, 2]，永远到不了 -9.0。
# 前端可据此把该值渲染成「—」（本哨兵只在 factor_miner 轮次出现，策略路径
# 的 decay 是 [0,1] 比例口径，两者量纲不同，标签应分别写「IC 落差」/「衰减」）。
FACTOR_DECAY_NA = -9.0

# 轮次 oos_ret 的"不适用"哨兵（列同样 FLOAT NOT NULL，写不了 NULL）。
# **可达性论证（哨兵不可能与真实值相撞）**：oos_ret 是 ±1 名义、无杠杆仓位在
# OOS 窗口上的**累计收益比例**（复利口径，见 _oos_net_return / OOS_RET_COMPOUND）。
# 逐根因子恒为 1 + pos·r − flip·cost，其中 pos·r > −1（无杠杆、单根反向跳变
# <100%）⇒ 连乘结果 ∈ (−1, +∞) ⇒ 真实值下界 −1（−100%，满仓亏光），−9.0
# （−900%）落在值域之外，**可证明不可达**。
# 双保险：_oos_net_return 对任何 ≤ −8.0 的计算值（含算术和回退分支可能产生的
# 越界值）一律判不可得并写哨兵 ⇒ 即便聚合方式被改也不会撞值。
FACTOR_OOSRET_NA = -9.0

# oos_ret 聚合方式（一行回退）：
#   True （默认）= 复利累计 Π(1+net_t) − 1 —— 有上文的"下界 −1"证明，且与策略
#                  路径同量纲（drl/env.py: total_ret = Π(1+ret_pct/100)，
#                  agent.py 的 oos_ret 即该累计值 ⇒ DRL_* 行 ∈ [−1, +∞)，
#                  实测 [−0.198, +0.090]，同一条浮窗可直接对照）。
#   False        = 算术和 Σnet_t（= N × (mean(sign·fwd) − turnover×cost)，即
#                  net fitness 每根均值 × 根数的直接外推）。注意该分支**没有**
#                  −1 下界：长仓遇单边崩塌资产时 Σpos·r 可以到 −50（P 每根腰斩
#                  ⇒ −0.5/根），⇒ 会与 −9.0 哨兵相撞；该分支因此依赖下面
#                  "≤ −8.0 判不可得"的兜底守卫（撞不出脏值，代价是极端真实值
#                  会显示成「—」）。
OOS_RET_COMPOUND = True

# 哨兵安全边界：计算值 ≤ −8.0（可能四舍五入到 −9.0 的邻域）→ 判不可得写哨兵。
_SENTINEL_SAFE_MARGIN = 1.0


def train_factor_miner(df: pd.DataFrame, mat: Optional[pd.DataFrame] = None,
                       cfg: Optional[dict] = None,
                       on_progress: Optional[Callable[[dict], None]] = None) -> dict:
    """PPO 训练因子组合挖掘智能体。

    df: 标准 OHLCV（因子矩阵从其计算；也可直接传 mat 复用已算因子）
    cfg:
        episodes: 训练轮数（默认 60）
        n_episodes: 每轮收集轨迹数（默认 8，因子环境轨迹短，可多收集）
        ppo_epochs / mini_batch_size: PPO 更新参数
        hidden: 网络隐藏层
        ic_window: 滚动 IC 窗口（默认 120）
        max_steps: 最多选几个因子（默认 6）
        h: 预测周期
        train_ratio / val_ratio: 时间切分
        corr_threshold: 冗余惩罚相关阈值
        seed
    on_progress(info): 每轮回调
    返回 {agent, history, selected_factors, weights, composite, report, meta}
    """

    t0 = time.time()
    cfg = cfg or {}
    h = max(1, int(cfg.get("h", 1)))
    ic_window = max(30, int(cfg.get("ic_window", 120)))
    max_steps = max(1, min(int(cfg.get("max_steps", 6)), 12))
    episodes = max(1, int(cfg.get("episodes", 60)))  # run24：下界钳制（0/负 → 空 history 崩溃）
    n_episodes = max(1, int(cfg.get("n_episodes", 8)))
    ppo_epochs = max(1, int(cfg.get("ppo_epochs", 4)))
    mini_batch_size = max(8, int(cfg.get("mini_batch_size", 64)))
    hidden = tuple(cfg.get("hidden", [64, 64]))
    seed_cfg = cfg.get("seed", 42)
    seed = int(seed_cfg) if seed_cfg is not None else random.randint(0, 99999)
    corr_threshold = float(cfg.get("corr_threshold", 0.85))
    train_ratio = float(cfg.get("train_ratio", 0.6))
    val_ratio = float(cfg.get("val_ratio", 0.2))
    # E-EXP：动作掩码（强制每步选新因子，组合大小恒为 max_steps）。
    # 实验证据（.optim/exp_training/sweep_factor.py + verify_factor_win.py，真实
    # BTC/ETH 1h、3 seed）：无掩码时近均匀策略贪心恒选 argmax=首动作，重复选择
    # 浪费步数、最终只选出 1~2 个因子；掩码后 OOS 秩IC 0.0088→0.0356、
    # 续训 OOS 安检门通过率 0/3→3/3，ETH 同样更优、SOL 持平。默认开启，
    # 显式 cfg action_masking=False 可关闭（旧行为）。
    action_masking = bool(cfg.get("action_masking", True))
    # E-EXP：选模时贪心 fitness 的评估点数（>1 平均多个随机决策时点，降低选模噪声）
    greedy_evals = max(1, int(cfg.get("greedy_evals", 1)))
    # E-EXP：学习率退火（与 train_drl 同口径）；默认关
    lr_anneal = bool(cfg.get("lr_anneal", False))
    lr_final_ratio = float(cfg.get("lr_final_ratio", 0.2))
    # 训练目标口径（2026-09-29 成本对齐修复）：
    #   "ic"  = 旧行为（|rank_ic| × √(1/turnover)），抽象选择质量，与真实回测收益脱节
    #   "net" = 验证段可交易净收益（方向收益 − 换手成本）× scale，对齐"扣成本后能赚多少"
    # cost_per_turn：方向翻转的双边费率（如扣 fee_rate=0.1% → 约 0.002）
    fitness_mode = str(cfg.get("fitness_mode", "ic") or "ic").lower()
    cost_per_turn = float(cfg.get("cost_per_turn", 0.0) or 0.0)
    net_fitness_scale = float(cfg.get("net_fitness_scale", 500.0) or 1.0)
    # 2026-10 口径开关（一行回退，见 factor_env.NET_FITNESS_CLIP）：
    # net_clip=True 恢复旧式 max(0, 净分)（净亏一律 0.0）。
    # 取值优先级：cfg["net_clip"] 显式值 > 模块常量 NET_FITNESS_CLIP。
    _net_clip_cfg = cfg.get("net_clip")
    net_clip = (factor_env.NET_FITNESS_CLIP if _net_clip_cfg is None
                else bool(_net_clip_cfg))
    _env_kwargs = dict(
        h=h, ic_window=ic_window, max_steps=max_steps,
        train_ratio=train_ratio, val_ratio=val_ratio,
        corr_threshold=corr_threshold,
        fitness_mode=fitness_mode, cost_per_turn=cost_per_turn,
        net_fitness_scale=net_fitness_scale, net_clip=net_clip,
        # 2026-10 架构决策（限本标挖掘）：传入主标 → env 动作空间只保留本标列，
        # 配方 100% 单标可部署（曾混入他标列导致单标部署权重丢失 combo 大亏）
        symbol=str(cfg.get("symbol", "") or ""),
    )

    # 因子矩阵（未传则从 OHLCV 计算全部内置因子）与时间切分、IC/ICIR/z 预计算
    prep = _fm_prepare_data(df, mat, h, ic_window, train_ratio, val_ratio)
    mat, close = prep["mat"], prep["close"]
    n, n_train, n_val = prep["n"], prep["n_train"], prep["n_val"]
    oos_mat = prep["oos_mat"]
    _ics_raw, _icir, _z_exp = prep["ics_raw"], prep["icir"], prep["z_exp"]

    env = FactorMiningEnv(mat, close, seed=seed, precomputed_ics=_ics_raw,
                          precomputed_icir=_icir, precomputed_z=_z_exp,
                          use_action_mask=action_masking, **_env_kwargs)
    agent = ACAgent(env.state_dim, env.n_actions, hidden=hidden,
                    lr_actor=float(cfg.get("lr_actor", 3e-3)),
                    lr_critic=float(cfg.get("lr_critic", 6e-3)),
                    gamma=float(cfg.get("gamma", 0.95)), seed=seed,
                    entropy_coef=float(cfg.get("entropy_coef", 0.05)))

    # 续训支持（与 train_drl 同口径）：base_agent 为内存 ACAgent 对象
    # （持续进化引擎用），权重必须 deepcopy——否则训练原地修改 best_agent，
    # 回退保护失效。续训只换起点，OOS 安检/回退比较等防线照常生效。
    base_agent = cfg.get("base_agent")
    if base_agent is not None:
        try:
            if base_agent.state_dim == agent.state_dim and base_agent.n_actions == agent.n_actions:
                agent.actor = copy.deepcopy(base_agent.actor)
                agent.critic = copy.deepcopy(base_agent.critic)
                log.info("[factor_miner] 已加载内存基础模型作为续训起点（state_dim=%d）",
                         agent.state_dim)
                agent.actor.lr = float(cfg.get("lr_actor", 3e-3))
                agent.critic.lr = float(cfg.get("lr_critic", 6e-3))
                agent.epsilon = 0.4
            else:
                log.warning("[factor_miner] 基础模型维度不匹配(%s vs %s)，忽略，从零训练",
                            getattr(base_agent, "state_dim", "?"), agent.state_dim)
        except Exception as e:  # noqa: BLE001
            log.warning("[factor_miner] 内存基础模型接入失败，从零训练: %s", e)
    # 单轮训练时间预算（秒）：>0 时超时提前结束（连续训练控成本）
    time_budget = float(cfg.get("time_budget", 0.0) or 0.0)

    # 训练循环（PPO 批量收集 + 多轮 mini-batch）
    history: list[dict] = []
    best_fitness = -1e9
    best_agent: Optional[ACAgent] = None
    from concurrent.futures import ThreadPoolExecutor

    def _collect_one(args: tuple) -> dict:
        ep_i, worker_i = args
        local_env = FactorMiningEnv(mat, close,
                                    seed=seed + ep_i * 1000 + worker_i,
                                    precomputed_ics=_ics_raw, precomputed_icir=_icir,
                                    precomputed_z=_z_exp,  # E3：共享预计算 z
                                    use_action_mask=action_masking,
                                    **_env_kwargs)
        # D1：独立 rng 采样（绝不共享 agent._rng，保证多线程可复现）
        local_rng = np.random.default_rng(seed + ep_i * 2000 + worker_i)
        return agent.collect_episode(local_env, rng=local_rng)

    # E-EXP：并行收集线程数（默认 4 与旧行为一致；16 核机器上 n_episodes=8
    # 只需 1 波收集，墙钟约减半——经 .optim/exp_training/bench_parallel.py 实测）
    max_workers = min(n_episodes, int(cfg.get("max_workers", 4)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        lr_actor_init = agent.actor.lr
        lr_critic_init = agent.critic.lr
        for ep in range(1, episodes + 1):
            # 时间预算：至少完成 1 轮后超时即提前收尾
            if time_budget > 0 and ep > 1 and (time.time() - t0) >= time_budget:
                log.info("[factor_miner] 单轮训练达到时间预算 %.0fs（已完成 %d 轮），提前结束",
                         time_budget, ep - 1)
                break
            # E-EXP：学习率退火（训练后期降低更新幅度，收敛更稳，与 train_drl 同口径）
            if lr_anneal:
                frac = ep / episodes
                lr_scale = lr_final_ratio + (1 - lr_final_ratio) * (1 - frac)
                agent.actor.lr = lr_actor_init * lr_scale
                agent.critic.lr = lr_critic_init * lr_scale
            trajs = list(pool.map(_collect_one, [(ep, i) for i in range(n_episodes)]))
            states = np.concatenate([t["states"] for t in trajs])
            actions = np.concatenate([t["actions"] for t in trajs])
            rewards = np.concatenate([t["rewards"] for t in trajs])
            old_log_probs = np.concatenate([t["old_log_probs"] for t in trajs])
            stats = agent.train_batch(states, actions, rewards, old_log_probs,
                                      ppo_epochs=ppo_epochs,
                                      mini_batch_size=min(mini_batch_size, len(states)),
                                      # P2-8：GAE 按 episode 分段（段末 next_val=0、gae 归零），
                                      # 消除拼接轨迹边界处的优势串扰
                                      segment_lengths=[t["steps"] for t in trajs],
                                      actor_grad_clip=float(cfg.get("actor_grad_clip", 1.0)))
            # 本批平均 fitness（从 info 汇总：collect_episode 不返回 info，
            # 用验证段确定性评估当前策略的选择质量）
            # E-EXP：greedy_evals>1 时对多个随机决策时点取平均——单点时点噪声
            # 大，选最优模型可能被"运气好的时点"误导（同样策略不同 t 的
            # fitness 可差数倍），平均后选模更稳。
            fits = [_greedy_fitness(agent, env, action_masking) for _ in range(greedy_evals)]
            fit = float(np.mean(fits))
            if fit > best_fitness:
                best_fitness = fit
                # P2：JSON 往返改为 deepcopy（to_dict→from_dict 要序列化全部权重）
                best_agent = copy.deepcopy(agent)
            row = {
                "episode": ep,
                "fitness": round(fit, 5),
                # 2026-10 接线修复：旧式 `round(max(best_fitness, 0.0), 5)` 把
                # best 也钳在 ≥0 —— ic 口径（fitness 恒 ≥0）下是空操作，但 net
                # 口径一旦输出有符号净分（净亏为负），这里会把真实 best 抹成
                # 0.0，evolve_engine 读 history[-1]["best_fitness"] 落库的曲线
                # 依旧是一条 0 平线（口径改了也看不到）。best_fitness 初值
                # -1e9 只在 episodes>=1 的第一轮之前存在，不会泄漏到返回值。
                "best_fitness": round(best_fitness, 5),
                "policy_loss": round(stats["policy_loss"], 6),
                "value_loss": round(stats["value_loss"], 6),
                "steps": int(np.mean([t["steps"] for t in trajs])),
            }
            history.append(row)
            if on_progress:
                try:
                    on_progress({
                        "episode": ep, "episodes": episodes,
                        "fitness": row["fitness"],
                        "best_fitness": row["best_fitness"],
                        "policy_loss": stats["policy_loss"],
                        "elapsed_sec": round(time.time() - t0, 1),
                    })
                except Exception as e:  # noqa: BLE001
                    log.warning("[factor_miner] 进度回调异常: %s", e)

    final_agent = best_agent or agent

    # run24：空 history 守卫（episodes=0/时间预算首轮即超时/异常时 history 可为空，
    # 调用方 evolve_engine L1313 直接 history[-1] 会 IndexError；strategy/meta 路径
    # 均有守卫，factor 路径补上）
    if not history:
        raise ValueError("RL 挖掘未产出任何训练轮次（history 为空），无法生成因子组合")

    # 最终决策：greedy 跑一个完整 episode，选因子 + 组合权重 + 组合合成
    selected, weights, combo = _fm_finalize(final_agent, env, action_masking)

    # ---- 2026-10 接线修复：落库的 position_ratio 不再是占位 0.0 ----
    # env 此刻停在最终 greedy 决策（_t/_selected = 部署配方），其验证段中间量就是
    # 该配方的经济性诊断（gross/cost/turnover/net）；position_ratio 取隐含持仓序列。
    position_ratio = _implied_position_ratio(combo, n_val)
    _val_parts = env.fitness_breakdown() or {}

    # ---- OOS 段安检（agent 从未见过，只报告） ----
    report: dict[str, Any] = {"enabled": False}
    if oos_mat is not None:
        gate = factor_quality_gate(combo.iloc[n_val:], close.iloc[n_val:], h=h)
        report = {
            "enabled": True,
            "valid": gate["valid"],
            "reason": gate["reason"],
            "rank_ic": gate["rank_ic"], "icir": gate["icir"],
            "turnover": gate["turnover"], "fitness": gate["fitness"],
            "samples": gate["samples"],
        }

    def _val_num(key: str):
        """验证段中间量（不存在/无定义的键返回 None——不写"看起来像真实数据"的 0.0）。

        ic 口径没有 gross/cost/net 三个量（它们只属于 net 口径），写成 0.0 会让
        "经济性为 0" 与 "本口径不适用" 无法区分。
        """
        v = _val_parts.get(key)
        return None if v is None else round(float(v), 10)

    # ---- 2026-10 接线修复：轮次 decay（样本外衰减）不再写占位 0.0 ----
    # 样本外衰减 = 验证段 rank IC（RL 优化所在段）− 样本外 rank IC（安检门所在段）。
    # 两段切片用 env 的权威切分（env.n_train/env.n_val，与 prep 同式同值）；
    # OOS 侧优先取安检门算出的 rank_ic —— 与 _oos_gate_passed 判的是同一个数，
    # 避免"曲线显示的衰减"和"门实际判的 IC"漂移（门没跑时才自己算）。
    val_ic = _rank_ic_of(combo.iloc[env.n_train:env.n_val],
                         close.iloc[env.n_train:env.n_val], h)
    oos_ic = (report.get("rank_ic") if report.get("enabled")
              else _rank_ic_of(combo.iloc[env.n_val:], close.iloc[env.n_val:], h))
    decay, decay_reason = _factor_decay(val_ic, oos_ic)

    # ---- 2026-10 接线修复：轮次 oos_ret（样本外净收益）不再写占位 0.0 ----
    # 与 net fitness 同一套记账（net_pnl_parts），只是换到 OOS 段并按窗口累计；
    # OOS 段 turnover/cost 用与 fitness 同源的 factor_turnover（安检门 report 里的
    # turnover 即同一函数同一切片，值一致）。
    oos_diag = _oos_net_return(combo.iloc[env.n_val:], close.iloc[env.n_val:],
                               h, cost_per_turn)
    oos_ret = float(oos_diag["value"])

    meta = {
        "algo": "ppo",
        "h": h, "ic_window": ic_window, "max_steps": max_steps,
        "n_factors": env.n_factors,
        "episodes": episodes, "n_episodes": n_episodes,
        "ppo_epochs": ppo_epochs, "mini_batch_size": mini_batch_size,
        "corr_threshold": corr_threshold,
        "action_masking": action_masking, "greedy_evals": greedy_evals,
        "lr_anneal": lr_anneal,
        "train_bars": n_train, "val_bars": n_val - n_train,
        "oos_bars": n - n_val,
        "elapsed_sec": round(time.time() - t0, 2),
        # 训练目标口径（回退/曲线诊断用：口径变了量纲就变了，供身份指纹与前端解释）
        "fitness_mode": fitness_mode, "net_clip": net_clip,
        "cost_per_turn": cost_per_turn, "net_fitness_scale": net_fitness_scale,
        # 部署配方的验证段经济性（meta 只做诊断，不参与任何判定）
        "val_turnover": _val_num("turnover"),
        "val_gross": _val_num("gross"),
        "val_cost": _val_num("cost"),
        "val_net": _val_num("net"),
        # 样本外衰减（decay 列）的口径与参照：不可判定时 decay=哨兵、reason 注明原因
        "val_rank_ic": (None if val_ic is None else round(val_ic, 6)),
        "oos_rank_ic": (None if oos_ic is None else round(float(oos_ic), 6)),
        "decay": round(decay, 4),
        "decay_basis": "rank_ic_drop",
        "decay_reason": decay_reason,
        # 样本外净收益（oos_ret 列）：口径 + 参照量 + 不可得原因
        "oos_ret": round(oos_ret, 6),
        "oos_ret_basis": oos_diag["basis"],
        "oos_ret_reason": oos_diag["reason"],
        "oos_gross": (None if oos_diag["gross"] is None
                      else round(float(oos_diag["gross"]), 10)),
        "oos_turnover": (None if oos_diag["turnover"] is None
                         else round(float(oos_diag["turnover"]), 6)),
        "position_ratio": round(position_ratio, 6),
    }
    log.info("[factor_miner] 口径=%s(clip=%s) 验证段：turnover=%.4f gross=%s cost=%s "
             "net=%s → best_fitness=%.4f；position_ratio=%.4f；decay=%s（val_ic=%s "
             "oos_ic=%s%s）；oos_ret=%s（%s；oos_gross=%s oos_turnover=%s%s）",
             fitness_mode, net_clip, float(_val_parts.get("turnover") or 0.0),
             "n/a" if meta["val_gross"] is None else f"{meta['val_gross']:.3e}",
             "n/a" if meta["val_cost"] is None else f"{meta['val_cost']:.3e}",
             "n/a" if meta["val_net"] is None else f"{meta['val_net']:.3e}",
             float(history[-1]["best_fitness"]), position_ratio,
             f"{decay:+.4f}" if not decay_reason else f"n/a({decay_reason})",
             meta["val_rank_ic"], meta["oos_rank_ic"],
             "" if not decay_reason else f"；{decay_reason}")
    return {
        "agent": final_agent,
        "history": history,
        "selected_factors": selected,
        "weights": {k: round(float(v), 4) for k, v in weights.items()},
        "composite": combo,
        "report": report,
        "meta": meta,
        # 轮次落库用（evolve_engine._log_round(position_ratio=..., decay=...,
        # oos_ret=...)）：组合因子隐含持仓的真实统计量 + 真实样本外衰减 +
        # 真实样本外净收益，替代此前"从未传入 ⇒ 一律默认 0.0"的三个占位值。
        "position_ratio": round(position_ratio, 6),
        "decay": round(decay, 4),
        "oos_ret": round(oos_ret, 6),
    }


def _per_bar_net(pos: np.ndarray, fwd: np.ndarray,
                 cost_per_bar: float) -> np.ndarray:
    """逐根净收益 net_t = pos_t·fwd_t − cost_per_bar。

    cost_per_bar 直接取 net fitness 的 `net_pnl_parts()["cost"]`（= turnover ×
    cost_per_turn，**每根**都记这份平均换手成本）——与 fitness 同一记账、逐位同源，
    不另立"按翻转根计费"的第二套口径（那会引入首根边界差、并与 fitness 漂移）。
    逐根均值因此恒等于 fitness 消费的 net（见 test_factor_oos_ret_matches_manual）。
    """
    return (np.asarray(pos, dtype=float) * np.asarray(fwd, dtype=float)
            - float(cost_per_bar))


def _oos_net_return(combo_slice: pd.Series, close_slice: pd.Series, h: int,
                    cost_per_turn: float) -> dict:
    """OOS 段隐含仓位的窗口累计净收益（**比例**，不是百分数）—— 返回诊断 dict。

    返回 ``{"value","reason","basis","gross","turnover","bars"}``：
      value   = 真实累计净收益；不可得时 = 哨兵 FACTOR_OOSRET_NA（绝不写 0.0）
      reason  = 不可得原因（空串=value 是真实值）
      basis   = "compounded"（Π(1+net_t)−1）或 "sum"（Σnet_t，回退开关）
      gross/turnover = 同一记账的每根方向收益与换手率（供前端/报告交叉核对）

    口径（与 net fitness **同一记账源 net_pnl_parts**，只是换到 OOS 段并按窗口累计）：
      pos_t = sign(combo_t)（±1 名义、无杠杆，与 fitness 的 gross 同口径）
      net_t = pos_t·fwd_t − cost（cost = turnover_oos × cost_per_turn，逐根同额）
      默认复利累计：oos_ret = Π(1 + net_t) − 1
      —— 与策略路径同量纲（drl/env.py 的 total_ret 就是连乘口径），且逐根因子 > 0
      ⇒ 值域 (−1, +∞)，这正是 FACTOR_OOSRET_NA(−9.0) 不可达的证明依据。
      回退（OOS_RET_COMPOUND=False）改算术和 Σnet_t = N × (gross − turnover×cost)：
      该分支**没有** −1 下界，靠 `_SENTINEL_SAFE_MARGIN` 兜底守卫保证哨兵仍不可达。

    不可得条件：有效样本对 <10 / 逐根净收益非有限 / 存在使无杠杆仓位单根亏光的
    反向跳变（1+net_t ≤ 0）/ 累计值越过哨兵安全边界（≤ −8.0）。
    """
    s = combo_slice.to_numpy(dtype=float)
    fwd = forward_returns(close_slice, h).to_numpy(dtype=float)
    mask = np.isfinite(s) & np.isfinite(fwd)
    bars = int(mask.sum())
    basis = "compounded" if OOS_RET_COMPOUND else "sum"
    na = {"value": FACTOR_OOSRET_NA, "basis": basis,
          "gross": None, "turnover": None, "bars": bars}
    if bars < 10:
        return {**na, "reason": f"OOS 段有效样本对不足 10（{bars}）"}
    turnover = float(factor_turnover(combo_slice))
    parts = net_pnl_parts(s, fwd, turnover, cost_per_turn)  # 与 fitness 同一记账源
    net_bar = _per_bar_net(parts["pos"], parts["fwd"], parts["cost"])
    if not np.all(np.isfinite(net_bar)):
        return {**na, "reason": "逐根净收益含非有限值"}
    if OOS_RET_COMPOUND:
        factors = 1.0 + net_bar
        if float(np.min(factors)) <= 0.0:
            return {**na, "gross": parts["gross"], "turnover": turnover,
                    "reason": "存在使无杠杆 ±1 仓位单根亏光的反向跳变（1+net≤0）"}
        value = float(np.prod(factors) - 1.0)
    else:
        # 与 net fitness 每根均值 × 根数完全一致（同一 parts["net"]，不另算）
        value = float(len(net_bar) * parts["net"])
    if not np.isfinite(value):
        return {**na, "gross": parts["gross"], "turnover": turnover,
                "reason": "累计净收益非有限值"}
    if value <= FACTOR_OOSRET_NA + _SENTINEL_SAFE_MARGIN:
        # 兜底守卫：把可能四舍五入到哨兵的计算值一律判不可得（哨兵不可达的保证）
        return {**na, "gross": parts["gross"], "turnover": turnover,
                "reason": (f"累计净收益 {value:.4f} 越过无杠杆 ±1 仓位物理下界"
                           f"（≤{FACTOR_OOSRET_NA + _SENTINEL_SAFE_MARGIN:.1f}），判不可得")}
    return {"value": value, "reason": "", "basis": basis,
            "gross": float(parts["gross"]), "turnover": turnover, "bars": bars}


def _rank_ic_of(factor_slice: pd.Series, close_slice: pd.Series,
                h: int) -> Optional[float]:
    """切片上的 rank IC（与 factor_quality_gate / factor_env ic 分支同式同舍入）。

    有效样本对 <10 返回 **None**：`_spearman` 内部对样本不足是返回 0.0 的
    （"算不出来"与"相关性真的为 0"同值），下游若把它当衰减参照就会写出一个
    看起来真实的 0.0 —— 正是本轮要消灭的"假数据"缺陷，故这里显式区分。
    """
    s = factor_slice.to_numpy(dtype=float)
    fwd = forward_returns(close_slice, h).to_numpy(dtype=float)
    mask = np.isfinite(s) & np.isfinite(fwd)
    if int(mask.sum()) < 10:
        return None
    return float(round(_spearman(s, fwd), 6))


def _factor_decay(val_rank_ic: Optional[float],
                  oos_rank_ic: Optional[float]) -> tuple[float, str]:
    """因子配方的样本外衰减：返回 ``(decay, na_reason)``（na_reason 为空串=真实值）。

    口径：**落差** = 验证段 rank IC − 样本外 rank IC（不是比例）。为什么不用比例：
    net 口径下验证段 rank IC 可以为负（权重按决策时点 IC 定向，不保证验证段正向），
    比例的参照系会失效；落差对任意两个值都有定义、且量纲就是 rank IC 本身。

    可判定条件（任一不满足 → 哨兵 FACTOR_DECAY_NA，**不写 0.0 冒充"零衰减"**）：
      1) 两个 IC 都算得出来（有效样本对 ≥10，见 _rank_ic_of）；
      2) 验证段 rank IC > 0 —— 与策略路径 `_oos_decay` 的 train<=0 保护同源：
         验证段没有正向预测力时"衰减"不可判定（否则"样本外反着做"会被算成改善）。

    值域：两个 rank IC ∈ [-1, 1] ⇒ 真实落差 ∈ [-2, 2]；哨兵 -9.0 在值域之外，
    因此"真实零落差(0.0)"与"不可判定(-9.0)"可以区分。
    """
    if val_rank_ic is None or oos_rank_ic is None:
        return FACTOR_DECAY_NA, "缺 rank IC（有效样本对不足 10 或该段未评估）"
    try:
        v = float(val_rank_ic)
        o = float(oos_rank_ic)
    except (TypeError, ValueError):
        return FACTOR_DECAY_NA, "rank IC 非数值"
    if not (np.isfinite(v) and np.isfinite(o)):
        return FACTOR_DECAY_NA, "rank IC 非有限值"
    if v <= 0:
        return FACTOR_DECAY_NA, f"验证段 rank IC 非正({v:.4f})，衰减不可判定"
    return v - o, ""


def _implied_position_ratio(combo: pd.Series, n_val: int) -> float:
    """组合因子隐含持仓比例：样本外段 pos=sign(combo) 非零的 bar 占比（0-1）。

    2026-10 取证：factor_miner 各条 _log_round 都没传 position_ratio → 落库一律
    是函数默认值 0.0（列 NOT NULL，写不了 NULL），而 net 口径的 gross 恰恰是按
    pos=sign(combo) **每根 K 线都在场**记账的——"0.0" 与事实相反，前端"仓位"
    读数因此长期显示"从不建仓"。这里按与 fitness 记账**同一持仓序列**实测占比：
    组合因子连续取值时恒为 1.0（在场），仅当合成因子恰为 0 的 bar 才不计入。

    n_val：OOS 段起点（与 _fm_prepare_data 的切分同源）；样本外不足 30 根时
    退化为全段统计（与 OOS 报告缺失时"只报告验证段"的口径一致）。
    """
    vals = np.asarray(combo.to_numpy(dtype=float), dtype=float)
    if vals.size == 0:
        return 0.0
    seg = vals[int(n_val):] if 0 < int(n_val) < vals.size else vals
    pos = np.nan_to_num(np.sign(seg), nan=0.0)
    if pos.size == 0:
        return 0.0
    return float(np.mean(np.abs(pos) > 0.0))


def _greedy_fitness(agent: ACAgent, env: FactorMiningEnv,
                    action_masking: bool = False) -> float:
    """确定性策略跑一个 episode 的最终组合 fitness（验证段评估）。"""
    state = env.reset()
    for _ in range(env.max_steps * 3 + 1):
        mask = env.valid_actions() if action_masking else None
        action = agent.greedy_action(state, mask=mask)
        state, _r, done, info = env.step(action)
        if done:
            return float(info.get("final_fitness", 0.0))
    return 0.0


def _greedy_select(agent: ACAgent, env: FactorMiningEnv,
                   action_masking: bool = False) -> dict:
    """确定性策略完整决策：返回选中因子列表（按加入顺序）。"""
    state = env.reset()
    for _ in range(env.max_steps * 3 + 1):
        mask = env.valid_actions() if action_masking else None
        action = agent.greedy_action(state, mask=mask)
        state, _r, done, info = env.step(action)
        if done:
            return info
    return {"selected": []}


def _fm_prepare_data(df: pd.DataFrame, mat, h: int, ic_window: int,
                    train_ratio: float, val_ratio: float) -> dict:
    """因子矩阵/时间切分/IC·ICIR·z 预计算——只算一次，全部 worker env 共享。

    拆分自 train_factor_miner()（原样搬移，含双重滞后修复契约注释）：
    预计算 IC 必须传「原始 _rolling_ic 输出」（env 自己会 shift(h).ffill() 对齐）；
    这里若再 shift 一次，状态特征/组合权重会比自建路径晚 1 根。返回 dict 含 n，
    调用方 meta 里 `oos_bars: n - n_val` 要用。
    """
    from factors.engine import compute_factor_matrix
    # 因子矩阵（若未传入则从 OHLCV 计算全部内置因子）
    if mat is None:
        mat = compute_factor_matrix(df)
    close = df["close"]

    # 时间切分（与 TradingEnv 的 train/val/OOS 同构）
    n = len(df)
    n_train = max(200, int(n * train_ratio))
    n_val = max(n_train + 100, int(n * (train_ratio + val_ratio)))
    n_val = min(n_val, n - 30)
    oos_df = df.iloc[n_val:]
    oos_mat = mat.iloc[n_val:] if len(oos_df) >= 60 else None

    # 并行收集：预计算一次 IC/ICIR 矩阵（避免每个 worker 重复 84ms 的 _rolling_ic）。
    # P2：提前到共享 env 构造之前——共享 env 此前漏传 precomputed_*，_greedy_fitness
    # /_greedy_select 每轮会重算 0.27s 的全列 IC 矩阵；传入后与 worker 同源同值。
    #
    # 2026-10 双重滞后修复：env 的契约是「precomputed_ics = 原始 _rolling_ic 输出」，
    # 它自己会 `.shift(h).ffill()` 对齐到 t-h（factor_env.py:114，与 precomputed_ics=None
    # 的自建路径逐位一致）。此处此前也先 shift(h).ffill() 一次再传入 → 生产路径
    # 实际 shift 两次：状态特征 ic/|ic|/icir 与组合权重比自建路径晚 1 根
    # （非泄漏，方向保守，但与文档不变式不符；实测 186/21049 个元素不同且
    # c[t]==a[t-1]，见 .optim/bughunt/r2_drl_probe_double_shift.py）。
    # 现只算原始 IC 传下去；_icir 仍基于已对齐序列（env 自建路径同式：先 shift 再算 ICIR）。
    from factors.analysis import _rolling_ic
    _ics_raw = pd.DataFrame({c: _rolling_ic(mat[c], close, h=h, method="rank", window=ic_window)
                             for c in mat.columns}, index=mat.index)
    _ics = _ics_raw.shift(h).ffill()
    _icir = _ics.rolling(ic_window * 5, min_periods=ic_window * 2).mean() / (
        _ics.rolling(ic_window * 5, min_periods=ic_window * 2).std() + 1e-12)

    # run5 E3：组合因子 expanding z 只预计算一次，全部 env 共享（此前每个
    # worker env 构造时重算 26 列 expanding mean/std——profile 中 expanding.std
    # 1692 次 cumtime 1.9s；同公式同输入，结果逐位一致）。
    _z_exp = {c: ((mat[c] - mat[c].expanding().mean())
                  / (mat[c].expanding().std() + 1e-12)).fillna(0.0)
              for c in mat.columns}
    return {"mat": mat, "close": close, "n": n,
            "n_train": n_train, "n_val": n_val, "oos_df": oos_df, "oos_mat": oos_mat,
            "ics_raw": _ics_raw, "icir": _icir, "z_exp": _z_exp}


def _fm_finalize(final_agent, env, action_masking: bool):
    """最终决策：greedy 完整 episode 选因子 + 滚动 IC 方向权重（负 IC 反向暴露）+ 组合合成。

    2026-10 限本标挖掘：weights 键是 env 过滤后的裸因子名，合成必须用 env.mat
    （行数不变、列已对齐裸名）——外部多标矩阵列名带前缀会找不到列（曾 combo 大亏）。
    """
    # ---- 最终决策：greedy 跑一个完整 episode ----
    decision = _greedy_select(final_agent, env, action_masking)
    selected = decision["selected"]
    if not selected:
        raise ValueError("RL 未选出任何因子（奖励未学出来），请调整参数或检查数据")

    # 组合权重：决策时点已实现的滚动 IC 方向（负 IC 反向暴露）
    weights: dict[str, float] = {}
    for i in selected:
        ic = env._ics.iloc[env._t, env.cols.index(i)]
        ic = 0.0 if ic != ic else ic
        weights[i] = ic if abs(ic) > 1e-6 else 0.01
    # 2026-10 限本标挖掘：weights 键是 env 过滤后的裸因子名（adx_14），
    # 外部 mat 仍是多标矩阵（列名带前缀）→ composite_factor 找不到列 → 报
    # "没有可用于合成的因子"。合成必须用 env 内部过滤后的 mat（env.mat，
    # 行数不变、列已对齐裸名），OOS 切片语义不变。
    combo = composite_factor(env.mat, weights, method="ic", z_mode="expanding")
    return selected, weights, combo
