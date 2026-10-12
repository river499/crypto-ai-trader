"""RL 因子组合挖掘环境（AlphaForge 范式的 RL 版）。

把"因子池 → 组合因子"的决策建模为序列决策 MDP：
- **状态 s_t**：候选因子池的表现特征（每个因子：滚动 IC / ICIR / 换手 / 与已选集合的最大相关 / 是否已选）
  + 已选数量 + 当前组合在验证段的 fitness
- **动作 a_t**：从候选池选择 1 个因子加入组合（n_factors 个动作），或"结束"（动作 n）
- **奖励 r_t**：选择后组合 fitness 的增量（放大）+ 冗余惩罚（与已选因子高度相关）+ 重复选择惩罚

关键设计（防过拟合 / 无前视）：
1. **时间切分**：因子表现特征取自训练段（决策信息），组合 fitness 在验证段评估
   （agent 从未在验证段上"见过"奖励以外的东西——训练/验证分离）
2. **滚动 IC 滞后**：IC 用非重叠窗口计算并 shift(h) 延迟到"已实现"才可用（与
   dynamic_composite 同一套无前视处理，杜绝用未来收益做决策）
3. **多样性内建奖励**：选择与已选集合高相关的因子得负奖励 → 学会选互补因子
4. **OOS 只报告**：训练完成后用 OOS 段（agent 从未见过）做最终安检，与
   factor_quality_gate 门槛衔接

输出：选出因子组合 + IC 加权权重 → 合成组合因子，接入现有因子体系。
"""
import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from factors.analysis import (forward_returns, _spearman, factor_turnover,
                              factor_fitness)
from factors.mining import composite_factor

log = logging.getLogger(__name__)

# net 口径是否把净分钳到 ≥0 —— 2026-10 "fitness 恒 0" 修复的**总开关（一行回退）**。
#   False（默认）= 有符号净分：净赚为正、净亏为负（排序/奖励信号完整）
#   True         = 旧行为 max(0, 净分)：净亏一律 0.0（现场 501 轮全 0 的成因）
# 现场数据（.optim/probe_net_fitness.py，真实 BTC 15m/5000 根/0.1% 费率）：
#   93 个 (因子, 决策时点) 样本里 gross > cost 的为 0 个（gross 中位 1.8e-5，
#   盈亏平衡需 2.4e-4，缺口 13×）⇒ 钳制把全部候选压成同一个 0.0。
# 覆盖优先级：显式参数 net_clip=... > 本常量 > 调用方默认。
# 注：config.yaml 里的新键会被 Settings(extra="ignore") 静默忽略，因此回退开关
# 落在代码常量上（改这一行即回退），而不是靠配置文件。
NET_FITNESS_CLIP = False

# 每因子状态特征维度：滚动IC, |滚动IC|, ICIR, 换手, 与已选最大相关, 是否已选
_FEAT_PER_FACTOR = 6


def net_pnl_parts(factor_values, fwd, turnover: float,
                  cost_per_turn: float) -> dict:
    """net 口径的**单一记账源**：逐根方向收益 gross、换手成本 cost、净收益 net。

    2026-10（轮次 oos_ret 接线）抽出的共享算式：`_composite_parts` 的 net 奖励路径
    与 `drl/factor_miner.py` 的轮次样本外净收益都从这里取数——两条链路各自写一份
    等价算式迟早漂移（曲线显示的收益与 fitness 判的分不再是同一个东西）。

    gross = mean(sign(组合因子) × fwd)：跟随因子方向的每根 K 线平均收益（±1 名义
            仓位，无杠杆；方向错则亏 fwd）
    cost  = turnover × cost_per_turn：方向翻转的换手成本（cost_per_turn 是**双边**
            费率，fee 0.1% ⇒ 0.002）
    net   = gross − cost（每根平均净收益）

    返回 {"gross","cost","net","pos","fwd"}；pos/fwd 是逐根数组，供调用方按同一
    记账做累计/分位统计（数组与标量同源，不得另行计算 sign/nan 处理）。
    数值路径与原实现逐位一致（同一批 numpy 运算、同一顺序），由
    tests/test_drl_optimizations.py::test_factor_net_fitness_matches_manual 锁定。
    """
    fwd_a = np.nan_to_num(np.asarray(fwd, dtype=float), nan=0.0)
    pos = np.nan_to_num(np.sign(np.asarray(factor_values, dtype=float)), nan=0.0)
    gross = float(np.mean(pos * fwd_a)) if len(fwd_a) else 0.0
    cost = float(turnover) * float(cost_per_turn)
    return {"gross": gross, "cost": cost, "net": gross - cost, "pos": pos, "fwd": fwd_a}


class FactorMiningEnv:
    """RL 因子组合挖掘环境（gym 风格：reset/step）。"""

    def __init__(self, mat: pd.DataFrame, close: pd.Series, h: int = 1,
                 ic_window: int = 120, max_steps: int = 6,
                 train_ratio: float = 0.6, val_ratio: float = 0.2,
                 corr_threshold: float = 0.85,
                 reward_scale: float = 100.0,
                 duplicate_penalty: float = 0.05,
                 seed: Optional[int] = None,
                 precomputed_ics: Optional[pd.DataFrame] = None,
                 precomputed_icir: Optional[pd.DataFrame] = None,
                 precomputed_z: Optional[dict[str, pd.Series]] = None,
                 use_action_mask: bool = False,
                 fitness_mode: str = "ic",
                 cost_per_turn: float = 0.0,
                 net_fitness_scale: float = 500.0,
                 net_clip: Optional[bool] = None,
                 symbol: str = "") -> None:
        # 限本标挖掘：动作空间只保留本标列（预计算 IC/ICIR/z 随 mat 同步过滤）
        mat, precomputed_ics, precomputed_icir, precomputed_z = _filter_symbol_cols(
            mat, precomputed_ics, precomputed_icir, precomputed_z, symbol)
        self.mat = mat
        self.close = close
        self.h = max(1, int(h))
        self.ic_window = ic_window
        self.max_steps = max_steps
        self.corr_threshold = corr_threshold
        self.reward_scale = reward_scale
        self.duplicate_penalty = duplicate_penalty
        # 训练目标口径（2026-09-29 成本对齐修复）：
        #   "ic"  = 旧行为：|rank_ic| × √(1/max(turnover,0.125))——抽象选择质量，
        #           低换手奖励会虚高分数（fitness 0.35 而真实 IC 仅 ~0.07），
        #           与真实回测收益脱节（现场实测：5m ETH 300+ 笔交易 -34.6%）。
        #   "net" = 验证段可交易净收益（方向收益 − 换手成本）× scale，训练目标
        #           直接对齐"扣成本后能赚多少"，高换手组合被真实成本压制。
        #           2026-10：净分**有符号**（net_clip=False 默认）——净亏为负，
        #           不再被 max(0,·) 压成同一个 0.0（详见 _composite_parts）。
        self.fitness_mode = str(fitness_mode or "ic").lower()
        self.cost_per_turn = float(cost_per_turn or 0.0)
        self.net_fitness_scale = float(net_fitness_scale or 1.0)
        # 2026-10 fitness 恒 0 修复（口径开关，一行回退）：
        #   False（新默认）= 有符号净分：净赚为正、净亏为负。
        #   True （旧行为） = max(0, 净分)：净亏一律压成同一个 0.0。
        # 旧式钳制的后果（现场取证 .optim/probe_net_fitness.py）：15m/0.1% 费率下
        # 全部候选 gross < cost ⇒ 501 轮 fitness 全 0.0 ⇒ 排序信息与 PPO 奖励
        # （reward = reward_scale × Δfitness）同时归零，训练曲线长期平线。
        # net_clip=None（默认）跟随模块常量 NET_FITNESS_CLIP（改那一行即整体回退）。
        self.net_clip = NET_FITNESS_CLIP if net_clip is None else bool(net_clip)
        # 动作掩码（E-EXP）：True 时 collect/greedy 每步只允许选未加入的因子
        # （valid_actions），组合大小恒为 max_steps 且无重复选择浪费步数。
        # 训练与最终决策同口径（_greedy_select 传 mask）。
        self.use_action_mask = bool(use_action_mask)
        self.cols = list(mat.columns)
        self.n_factors = len(self.cols)
        n = len(mat)
        self.n_train = max(200, int(n * train_ratio))
        self.n_val = min(n - 30, max(self.n_train + 100, int(n * (train_ratio + val_ratio))))
        if self.n_val >= n - 30:
            raise ValueError("数据量不足：验证段过短，请增加数据")
        self._rng = np.random.default_rng(seed)

        # ---- 无前视的因子表现特征（预计算） ----
        self._precompute_ics(mat, close, n, ic_window, precomputed_ics, precomputed_icir)
        # 换手率（全量，静态）
        from factors.analysis import factor_turnover
        self._turnover = np.asarray([factor_turnover(mat[c]) for c in self.cols])
        # 因子相关矩阵（训练段，冗余惩罚用）
        self._corr = mat.iloc[:self.n_train].corr().to_numpy()

        self._precompute_z(mat, precomputed_z)

        # run4 E5：_ics/_icir 预转 numpy 数组——_state_feats 每步 2 次
        # DataFrame.iloc[t].to_numpy(float) 行提取（pandas 行索引调度开销，profile
        # _state_feats 619 次 cumtime 1.33s），数组行索引与 iloc 行逐位一致
        # （.optim/verify_fm_e5_state.py PASS）。_ics/_icir DataFrame 保留给
        # 外部 API（factor_miner 等用 .iloc），内部热路径一律走数组。
        self._ics_arr = self._ics.to_numpy(dtype=float)
        self._icir_arr = self._icir.to_numpy(dtype=float)

        # ---- 账户状态 ----
        self._t = 0            # 决策时点（训练段内的随机位置）
        self._steps = 0        # 已执行步数（重复选择也推进，保证 episode 必终止）
        self._selected: list[int] = []  # 已选因子索引
        self._done = False
        # P2-12：fitness 缓存 {(t, tuple(sorted(selected))): parts}——
        # 同一步内 old/new fitness 与状态构造会重复计算同一集合，直接命中
        # （2026-10：value 由 float 改为 _composite_parts() 的中间量结构体）
        self._fitness_cache: dict[tuple, dict] = {}
        # 2026-10 稳健选择：组合因子序列缓存（同键同构）——子窗评分与整段评分
        # 共用一次合成，不重复合成两条链路
        self._combo_cache: dict[tuple, pd.Series] = {}


    def _precompute_ics(self, mat, close, n: int, ic_window: int,
                       precomputed_ics, precomputed_icir) -> None:
        """无前视因子表现特征预计算（支持传入预计算 IC/ICIR，避免并行收集重复计算）。"""
        # ---- 无前视的因子表现特征（预计算） ----
        # 支持传入预计算的 IC/ICIR（避免并行收集时 8 路重复计算 _rolling_ic）
        if precomputed_ics is not None:
            # 2026-10 未来函数审计修复②：预计算路径必须与自建路径同式——
            # _rolling_ic 在窗口 [i-w, i] 上对 factor vs fwd=shift(-h) 求 IC，
            # i 时刻的 ic_row 内嵌 (i, i+h] 的未来收益；shift(h) 后 t 时刻只
            # 能看到 t-h 的 ic（其内嵌收益 (t-h, t] 已完全实现，无前视）。
            # 此前仅自建路径有 shift、预计算路径（factor_miner 主训练路径）
            # 遗漏 → 状态特征 ic/|ic|/icir 与组合权重携带 1 根未来收益信息。
            self._ics = precomputed_ics.iloc[:n].shift(self.h).ffill()
            if precomputed_icir is not None:
                self._icir = precomputed_icir.iloc[:n]
            else:
                # ICIR 需从预计算 ICS 重新算（依赖 self.ic_window）
                self._icir = self._ics.rolling(ic_window * 5, min_periods=ic_window * 2).mean() / (
                    self._ics.rolling(ic_window * 5, min_periods=ic_window * 2).std() + 1e-12)
        else:
            from factors.analysis import _rolling_ic
            ics = {c: _rolling_ic(mat[c], close, h=self.h, method="rank", window=ic_window)
                   for c in self.cols}
            self._ics = pd.DataFrame(ics, index=mat.index).shift(self.h).ffill()
            self._icir = self._ics.rolling(ic_window * 5, min_periods=ic_window * 2).mean() / (
                self._ics.rolling(ic_window * 5, min_periods=ic_window * 2).std() + 1e-12)

    def _precompute_z(self, mat, precomputed_z) -> None:
        """组合因子 z-score 统计量预计算（expanding 口径与 composite_factor 逐位一致，无前视）。"""
        # P2-12：组合因子 z-score 统计量预计算一次（expanding 口径与 composite_factor
        # 逐位一致：只用截至当期的 mean/std，无前视）。fitness 每步直接从预计算 z
        # 加权求和，不再每步全量重算各列 expanding 统计量（O(n×k) → O(k)）。
        # run5 E3：支持传入预计算 z（factor_miner 训练内所有 env 共享一次计算；
        # 此前每个 worker env 构造都重算 26 列 expanding mean/std，profile 中
        # expanding.std 1692 次 cumtime 1.9s。预计算与现场计算同公式同输入
        # → 逐位一致；.optim/verify_evolve_e3_zenv.py PASS）。
        if precomputed_z is not None:
            self._z_exp = precomputed_z
        else:
            self._z_exp: dict[str, pd.Series] = {}
            for c in self.cols:
                s = mat[c]
                self._z_exp[c] = ((s - s.expanding().mean()) / (s.expanding().std() + 1e-12)).fillna(0.0)

    # ---- 兼容 ACAgent.collect_episode（max_steps 取环境上限） ----
    @property
    def n(self) -> int:
        return self.max_steps + 1

    @property
    def warmup(self) -> int:
        return 0

    @property
    def state_dim(self) -> int:
        return self.n_factors * _FEAT_PER_FACTOR + 2

    @property
    def n_actions(self) -> int:
        # 无"结束"动作：episode 强制选满 max_steps 个因子（组合大小固定，
        # RL 只学"选哪些"——避免智能体学会"立即结束"的退化策略）
        return self.n_factors

    def _state_feats(self) -> np.ndarray:
        """每因子特征（t 时点已实现信息）。"""
        # E5：numpy 数组行索引（与 iloc[t].to_numpy(float) 逐位一致）
        ic_row = self._ics_arr[self._t]
        icir_row = self._icir_arr[self._t]
        # run5 E4（复用 run4 E6 方案）：循环 np.max 改为整列矩阵一次
        # （np.max 与逐元素版同归约顺序，结果逐位一致——verify_fm_e6_state_vec.py
        # 59 组对比 PASS；run4 基础 4.4s 时增量 1.9%<5% 回滚，run5 基础 0.85s
        # 下重新判定；selected 为空时返回全 0）
        feats = np.zeros((self.n_factors, _FEAT_PER_FACTOR))
        ic_safe = np.where(np.isnan(ic_row), 0.0, ic_row)   # NaN→0（无已实现 IC）
        icir_safe = np.where(np.isnan(icir_row), 0.0, icir_row)
        if self._selected:
            max_corr = np.abs(self._corr[:, self._selected]).max(axis=1)
        else:
            max_corr = np.zeros(self.n_factors)
        sel_mask = np.zeros(self.n_factors, dtype=float)
        for i in self._selected:
            sel_mask[i] = 1.0
        feats[:, 0] = ic_safe
        feats[:, 1] = np.abs(ic_safe)
        feats[:, 2] = icir_safe
        feats[:, 3] = self._turnover
        feats[:, 4] = max_corr
        feats[:, 5] = sel_mask
        return feats

    def _composite_fitness(self) -> float:
        """当前已选组合在验证段的 fitness（0=未选）。"""
        parts = self._composite_parts()
        return 0.0 if parts is None else float(parts["fitness"])

    def fitness_breakdown(self) -> Optional[dict]:
        """当前组合验证段中间量的只读快照（诊断/落库用；未选因子返回 None）。

        2026-10 fitness 恒 0 修复配套：把 net 口径的 gross / cost / turnover /
        net（未钳制）/ rank_ic 暴露出来，训练曲线与报告才能解释"分为什么长这样"
        （此前这些中间量算完即丢，现场只能看到 fitness=0.0）。
        """
        parts = self._composite_parts()
        return None if parts is None else dict(parts)

    def _combo_at_decision(self) -> Optional[pd.Series]:
        """当前「决策时点 t + 已选集合」的组合因子序列（无前视，带缓存）。

        2026-10 稳健选择（多子窗评分）重构：把 `_composite_parts` 里"权重 → 合成"
        这段**原样**抽成独立方法，供验证段子窗评分（subwindow_parts）复用——否则
        子窗评分要在别处重写一遍权重/合成逻辑，两条链路迟早漂移（本仓库已吃过
        "曲线显示的收益与 fitness 判的不是同一个东西"的亏）。

        数值路径与抽取前逐位一致：权重 = 决策时点**已实现**滚动 IC（负 IC 反向暴露，
        |IC| ≤ 1e-6 给 0.01），合成 = composite_factor(z_mode="expanding",
        z_map=self._z_exp)（只用截至当期的统计量，无前视）。
        缓存键与 fitness 缓存同构：(t, tuple(sorted(_selected)))，reset 时一并清空。
        """
        if not self._selected:
            return None
        key = (self._t, tuple(sorted(self._selected)))
        cached = self._combo_cache.get(key)
        if cached is not None:
            return cached
        weights = {}
        for i in self._selected:
            ic = self._ics_arr[self._t, i]  # E5：数组标量索引（与 iloc[_t,i] 一致）
            ic = 0.0 if ic != ic else ic
            weights[self.cols[i]] = ic if abs(ic) > 1e-6 else 0.01  # 未实现 IC 给极小权重
        # E1：轻量合成（与 gate 路径同式同参）
        combo = composite_factor(self.mat, weights, method="ic", z_mode="expanding",
                                 z_map=self._z_exp)
        self._combo_cache[key] = combo
        return combo

    def _score_slice(self, s: np.ndarray, fwd: np.ndarray,
                     turnover: float) -> dict:
        """单段评分的**单一记账**：组合值 / 前向收益 / 换手 → fitness + 中间量。

        整段验证窗（`_composite_parts`）与验证段子窗（`subwindow_parts`）都走这里，
        保证"训练奖励消费的分"与"稳健选择排序用的分"是同一个函数（口径不可能漂移）。
        与抽取前的内联算式逐位一致（同 net_pnl_parts 记账、同 round 位数、
        同 factor_fitness 调用）。
        """
        if self.fitness_mode == "net":
            # 验证段可交易净收益（2026-09-29 成本对齐修复）：
            #   gross = mean(sign(combo) × fwd)：跟随因子方向的每根K线平均收益
            #           （无杠杆多头；方向错则亏 fwd）
            #   cost  = turnover × cost_per_turn：方向翻转的换手成本（双边费率
            #           由调用方折算，如 fee 0.1% → cost_per_turn≈0.002）
            #   fitness = (gross − cost) × net_fitness_scale
            # 选择目标直接从"IC × 低换手奖励"变成"扣成本后能赚多少"——
            # 高换手组合（5m 上实测 300+ 笔 → -34.6%）被真实成本压制。
            #
            # 2026-10 口径修复（fitness 恒 0 的根因）：旧式 `max(0, ·)` 在上述
            # 经济事实下（15m/0.1% 费率：全部候选 gross≈1e-5 << cost≈4e-4）
            # 把所有候选一律压成同一个 0.0 —— 既丢掉候选之间的排序，也让 PPO
            # 奖励 reward = reward_scale × (new − old) 恒为 0（智能体学不到东西）。
            # 现在输出**有符号净分**（净赚>0 / 净亏<0，符号正确）；旧行为一行
            # 开关回退：模块常量 NET_FITNESS_CLIP=True 或 net_clip=True。
            # 记账算式统一走 net_pnl_parts（与轮次 oos_ret 同一源，杜绝口径漂移）。
            _net = net_pnl_parts(s, fwd, turnover, self.cost_per_turn)
            gross, cost, net = _net["gross"], _net["cost"], _net["net"]
            fitness = round((max(0.0, net) if self.net_clip else net)
                            * self.net_fitness_scale, 4)
            return {"fitness": fitness, "mode": "net", "turnover": float(turnover),
                    "gross": gross, "cost": float(cost), "net": float(net),
                    "rank_ic": None, "clipped": self.net_clip,
                    "scale": float(self.net_fitness_scale),
                    "cost_per_turn": float(self.cost_per_turn)}
        rank_ic = float(round(_spearman(s, fwd), 6))
        fitness = round(factor_fitness(rank_ic, turnover), 4)
        return {"fitness": fitness, "mode": "ic", "turnover": float(turnover),
                "gross": None, "cost": None, "net": None,
                "rank_ic": rank_ic, "clipped": False,
                "scale": None, "cost_per_turn": float(self.cost_per_turn)}

    def _composite_parts(self) -> Optional[dict]:
        """当前已选组合在验证段的 fitness 与中间量（单一源，0=未选）。

        P2-12：结果按 (决策时点 t, 已选因子集合) 缓存——同一 t 内集合单调增长，
        old/new fitness 与状态构造重复计算同一集合时直接命中（奖励路径只对
        真正的新集合做一次合成 + 安检门）；z-score 统计量已在 __init__ 预计算
        （expanding 口径，无前视），合成从 O(n×k) 降到 O(k)。

        run5 E1：fitness 只消费 factor_quality_gate 的 fitness 字段，而该字段
        = round(factor_fitness(round(rank_ic,6), turnover), 4)——rank_ic 即组合
        因子全段 _spearman、turnover 即 factor_turnover。原实现先 composite_factor
        合成组合因子、再过完整 gate（滚动 IR/Newey-West/分层收益全部丢弃），
        每步 miss 约 5.4ms；轻量路径逐位一致（.optim/verify_evolve_e1_fitness.py
        600 组含 NaN/并列/常数 PASS），回合级耗时约降 80%。

        2026-10：返回值由 float 改为结构体（fitness + gross/cost/turnover/net），
        缓存键与命中语义不变；ic 分支的数值路径逐位不变。

        2026-10 稳健选择重构：权重/合成 → `_combo_at_decision()`、单段评分 →
        `_score_slice()`，本方法只剩"取验证段切片 + 走同一条评分链"。
        数值路径与重构前逐位一致（同一批 numpy 运算、同一顺序、同一 round 位数）。
        """
        combo = self._combo_at_decision()
        if combo is None:
            return None
        key = (self._t, tuple(sorted(self._selected)))
        cached = self._fitness_cache.get(key)
        if cached is not None:
            return cached
        val_slice = combo.iloc[self.n_train:self.n_val]
        val_close = self.close.iloc[self.n_train:self.n_val]
        s = val_slice.to_numpy(dtype=float)
        fwd = forward_returns(val_close, self.h).to_numpy(dtype=float)
        parts = self._score_slice(s, fwd, factor_turnover(val_slice))
        self._fitness_cache[key] = parts
        return parts

    def subwindow_parts(self, k: int = 4, min_bars: int = 20) -> Optional[dict]:
        """验证段按 k 个**不重叠**子窗的 fitness 明细（稳健选择用；未选因子返回 None）。

        为什么放在 env：子窗评分必须与训练奖励的 fitness 共用同一条链
        （同一个 `_combo_at_decision()` 组合 + 同一个 `_score_slice()` 记账），
        否则"选择时看到的分"与"训练时优化的分"会漂移。

        无前视 / 不越界（本方法只读验证段，OOS 段完全不参与）：
          * 只读验证段 [self.n_train, self.n_val)——"OOS 只报告、不进选择"的既有
            纪律不变；
          * 前向收益在**整段验证窗**上算一次再按子窗切片（与整段评分逐位同源），
            因此子窗末尾 h 根的标签落在**下一个子窗**内、仍在验证段内：不越出
            验证段、不触碰 OOS；子窗切片互斥（不重叠）；
          * 组合权重取自决策时点 t 的已实现滚动 IC（env 内部已 shift(h)），
            不使用验证段的将来信息定权重。

        参数：k = 期望子窗数；min_bars = 每子窗最少根数（不够就少切，k_used < k，
        调用方据此决定是否回退单窗口径）。返回
        {"k_requested","k_used","bars","bars_per","sub":[{fitness,turnover,...}],
        "full": {...}, "reason"}；其中 full 与 `_composite_parts()` 逐位一致
        （同一组合、同一整段切片、同一评分链）。
        """
        combo = self._combo_at_decision()
        if combo is None:
            return None
        lo, hi = int(self.n_train), int(self.n_val)
        bars = hi - lo
        k_used = int(max(1, min(int(k), bars // max(1, int(min_bars)))))
        val_slice = combo.iloc[lo:hi]
        s_all = val_slice.to_numpy(dtype=float)
        # 前向收益在整段验证窗上算一次，子窗只做切片（与整段评分逐位同源）
        fwd_all = forward_returns(self.close.iloc[lo:hi], self.h).to_numpy(dtype=float)
        # 等分边界（floor 取整）：各子窗长度差 ≤1 根，最后一窗吸收余数
        edges = [lo + (bars * i) // k_used for i in range(k_used + 1)]
        sub: list[dict] = []
        for i in range(k_used):
            a, b = edges[i] - lo, edges[i + 1] - lo
            seg = val_slice.iloc[a:b]
            p = self._score_slice(s_all[a:b], fwd_all[a:b], factor_turnover(seg))
            p["bars"] = int(b - a)
            p["start"] = int(edges[i])
            sub.append(p)
        full = self._score_slice(s_all, fwd_all, factor_turnover(val_slice))
        reason = "" if k_used == int(k) else (
            f"验证段 {bars} 根，按每子窗 ≥{int(min_bars)} 根只能切 {k_used} 个"
            f"（请求 {int(k)}）")
        return {"k_requested": int(k), "k_used": k_used, "bars": int(bars),
                "bars_per": [int(p["bars"]) for p in sub], "sub": sub,
                "full": full, "reason": reason}

    def valid_actions(self) -> np.ndarray:
        """未选因子索引（动作掩码）。use_action_mask=True 时每步强制选新因子，
        组合大小恒为 max_steps，杜绝"argmax=首动作"的重复选择浪费步数。"""
        sel = set(self._selected)
        return np.asarray([i for i in range(self.n_factors) if i not in sel], dtype=int)

    def reset(self) -> np.ndarray:
        """回到起点：随机决策时点 + 清空选择，返回初始状态。"""
        # 决策时点须在训练段内且滚动 IC 已实现（至少 2*ic_window 根）
        lo = min(2 * self.ic_window, self.n_train // 2)
        hi = max(lo + 1, self.n_train - 1)
        self._t = int(self._rng.integers(lo, hi))
        self._steps = 0
        self._selected = []
        self._done = False
        # P2-12：缓存键含 t，reset 后旧键全部失效，整体清空防内存膨胀
        self._fitness_cache = {}
        # 2026-10 稳健选择：组合序列缓存同键同构，一并清空
        self._combo_cache = {}
        return self._build_state()

    def _build_state(self) -> np.ndarray:
        feats = self._state_feats().reshape(-1)
        global_feats = np.asarray([len(self._selected) / self.max_steps,
                                   self._composite_fitness()], dtype=float)
        return np.concatenate([feats, global_feats])

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """执行动作：选择因子（或结束），返回 (next_state, reward, done, info)。"""
        assert not self._done, "环境已终止，请先 reset"
        assert 0 <= action < self.n_actions, f"非法动作 {action}"

        old_fitness = self._composite_fitness()
        info: dict[str, Any] = {"action": action, "done": False}
        reward = 0.0

        if action in self._selected:
            # 重复选择：轻微负奖励（浪费步数，学会不重复）
            reward = -self.duplicate_penalty
            info["reason"] = "duplicate"
        else:
            # 冗余惩罚：与已选集合高度相关
            penalty = 0.0
            if self._selected:
                max_corr = float(np.max(np.abs(self._corr[action, self._selected])))
                if max_corr > self.corr_threshold:
                    penalty = self.duplicate_penalty * 4
            self._selected.append(action)
            new_fitness = self._composite_fitness()
            # 奖励 = fitness 增量（放大）+ 冗余惩罚
            reward = self.reward_scale * (new_fitness - old_fitness) - penalty
            info["reason"] = "select"
            info["fitness"] = new_fitness

        # 选满 max_steps 个因子、因子池被选空、或步数耗尽后 episode 结束。
        # 2026-10 修复（空掩码 → NaN 轨迹 → PPO 权重全变 NaN）：原条件只有
        # len(_selected) >= max_steps，当因子池比 max_steps 小（如 max_steps=6
        # 而 mat 只有 3 列 / 传入自定义子集矩阵）时永不满足 → step 返回 done=False
        # → 调用方（ACAgent.collect_episode）下一步拿到**空掩码** valid_actions()=[]，
        # agent 的掩码采样进入"无正概率"防御分支 proba /= 0 → proba 全 NaN →
        # logp=NaN 写进 old_log_probs → PPO 重要性比 exp(new-old)=NaN →
        # policy_loss=NaN、actor 权重整片变 NaN（.optim/bughunt/r2_drl_probe_empty_mask.py
        # 实测：3 因子池 + max_steps=6 → 3 条 NaN logp、248 个权重变 NaN）。
        # n_factors >= max_steps（正常路径）时与旧条件逐位等价。
        self._steps += 1
        if (len(self._selected) >= min(self.max_steps, self.n_factors)
                or self._steps >= self.max_steps * 3):
            self._done = True
            info["done"] = True
            info["selected"] = [self.cols[i] for i in self._selected]
            info["final_fitness"] = self._composite_fitness()
        return self._build_state(), float(reward), self._done, info


def _filter_symbol_cols(mat, precomputed_ics, precomputed_icir, precomputed_z, symbol):
    """限本标挖掘：symbol 非空时动作空间只保留 {symbol}/ 前缀列（剥前缀取裸因子名）。

    预计算 IC/ICIR/z 随 mat 同步过滤（未来函数审计修复②，否则列索引错位）。
    返回过滤后的 (mat, ics, icir, z)。
    """
    # 2026-10 架构决策（限本标挖掘）：symbol 非空时动作空间只保留
    # {symbol}/ 前缀列（剥前缀取裸因子名）——配方 100% 可单标部署。
    # 曾全列可选 → 配方混入他标列（实测 BTC 配方 66% 权重是他标）→
    # 单标部署剥前缀丢弃 → 组合因子只剩 1/3 权重 → combo 大亏（-34%）。
    # 多标矩阵仍用于训练（跨标正则化/rel 列），但选择空间限本标。
    # 2026-10 未来函数审计修复②同批：预计算 IC/ICIR/z 随 mat 同步过滤，
    # 否则列索引错位。
    if symbol:
        sym = str(symbol).strip().upper()
        pref = f"{sym}/"
        keep = [c for c in mat.columns if str(c).startswith(pref)]
        if keep:
            rename = {c: str(c).split(pref, 1)[1] for c in keep}
            mat = mat[keep].rename(columns=rename)
            if precomputed_ics is not None:
                precomputed_ics = precomputed_ics[keep].rename(columns=rename)
            if precomputed_icir is not None:
                precomputed_icir = precomputed_icir[keep].rename(columns=rename)
            if precomputed_z is not None:
                precomputed_z = {rename[c]: v for c, v in precomputed_z.items()
                                 if c in keep}
    return mat, precomputed_ics, precomputed_icir, precomputed_z
