"""DRL 引擎优化（M4 统一 + 经验回放 + 风控）与元策略运行时专项测试。"""
import numpy as np
import pandas as pd
import pytest

from backtest.engine import BacktestConfig, run_backtest
from backtest.data_loader import generate_demo


def isolate_config_apply(monkeypatch, tmp_path, *settings_attrs: str):
    """把 `EvolveEngine.apply_config` 的副作用限制在本用例内（测试卫生，2026-10 R2）。

    背景：`apply_config` 会 (a) **原地修改全局 settings 对象**，(b) 把变更
    yaml-dump 回**真实** `config/config.yaml`（顺带抹掉文件里的注释）。
    此前部分用例只备份/还原了文件、没有还原 settings；更糟的是**并发跑测试
    （两个 pytest 进程）时会互相争用同一个 config.yaml**——实测导致全量会话里
    `test_engine_start_fail` 失败、随后整个 `test_evolve_*` 家族连锁报错。

    本 helper：
    1. 把 `config.settings.ROOT` 指到 tmp_path ⇒ 持久化写到临时目录，**绝不碰生产配置**；
    2. 对传入的 settings 属性名做 monkeypatch（用例结束自动还原，避免污染后续用例）。

    返回临时目录里的 config.yaml 路径（供断言"持久化内容正确"）。
    """
    import config.settings as _cs
    from config.settings import settings as _settings

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    src = _cs.ROOT / "config" / "config.yaml"
    tmp_cfg = cfg_dir / "config.yaml"
    if src.exists():
        tmp_cfg.write_bytes(src.read_bytes())

    monkeypatch.setattr(_cs, "ROOT", tmp_path, raising=False)
    for attr in settings_attrs:
        monkeypatch.setattr(_settings, attr, getattr(_settings, attr), raising=False)
    return tmp_cfg


# ============ T1. Signal 置信度字段 ============

def test_signal_confidence_default():
    """旧策略不设置 confidence 时默认 1.0（满置信），向后兼容。"""
    from strategies.base import Signal
    s = Signal(symbol="BTC", side="buy")
    assert s.confidence == 1.0


def test_signal_confidence_set():
    """新策略可显式设置置信度。"""
    from strategies.base import Signal
    s = Signal(symbol="BTC", side="sell", confidence=0.75)
    assert s.confidence == 0.75


# ============ T2. ReplayBuffer ============

def test_replay_buffer_push_and_len():
    from drl.agent import ReplayBuffer
    buf = ReplayBuffer(capacity=10)
    assert len(buf) == 0
    buf.push(np.array([[0.1, 0.2]]), np.array([1]), np.array([0.5]), np.array([-0.1]))
    assert len(buf) == 1


def test_replay_buffer_feature_dim():
    """feature_dim：空缓冲返回 None，有轨迹时返回状态维度（跨轮复用的守卫依据）。"""
    from drl.agent import ReplayBuffer
    buf = ReplayBuffer(capacity=10)
    assert buf.feature_dim() is None
    buf.push(np.zeros((7, 5)), np.zeros(7, dtype=int), np.zeros(7), np.zeros(7))
    assert buf.feature_dim() == 5


def test_train_drl_reuses_external_replay_buffer():
    """跨训练轮复用：调用方传入的缓冲区在训练后持有轨迹，且第二轮继续累积。

    这是"对抗灾难性遗忘"的前提——若缓冲区每轮重建，旧行情经验在轮间被完全丢弃。
    """
    from drl.agent import ReplayBuffer, train_drl
    df = generate_demo(timeframe="1h", n=400, seed=42)
    buf = ReplayBuffer(capacity=50)
    cfg = {"episodes": 1, "n_episodes": 2, "ppo_epochs": 1, "mini_batch_size": 32,
           "seed": 42, "val_eval_interval": 1,
           "replay_buffer": buf, "replay_mix_ratio": 0.3}

    train_drl(df, cfg)
    n_first = len(buf)
    assert n_first > 0, "外部缓冲区应在训练后被填充（串起来才能跨轮生效）"

    train_drl(df, cfg)
    assert len(buf) > n_first, "第二轮应继续复用同一缓冲区，而不是新建后丢弃历史"


def test_train_drl_clears_dim_mismatched_replay_buffer():
    """维度守卫：配置变更（state_window/因子列）后旧轨迹维度不符，须清空而非崩溃。"""
    from drl.agent import ReplayBuffer, train_drl
    df = generate_demo(timeframe="1h", n=400, seed=42)
    buf = ReplayBuffer(capacity=10)
    # 伪造一条与当前状态维度不符的旧轨迹（模拟改过 state_window 的缓冲）
    buf.push(np.zeros((5, 3)), np.zeros(5, dtype=int), np.zeros(5), np.zeros(5))
    assert buf.feature_dim() == 3

    train_drl(df, {"episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 32,
                   "seed": 42, "val_eval_interval": 1, "replay_buffer": buf})

    assert buf.feature_dim() != 3, "维度不符的旧轨迹必须被清空重建"
    assert len(buf) > 0 and buf.feature_dim() and buf.feature_dim() > 3


def test_replay_buffer_sample():
    from drl.agent import ReplayBuffer
    buf = ReplayBuffer(capacity=20)
    n = 5
    for i in range(n):
        buf.push(
            np.random.randn(10, 4).astype(float),
            np.random.randint(0, 5, 10).astype(int),
            np.random.randn(10).astype(float),
            np.random.randn(10).astype(float),
        )
    assert len(buf) == n
    sampled = buf.sample(batch_size=30, mix_ratio=0.5)
    assert "states" in sampled
    assert len(sampled["states"]) > 0
    assert len(sampled["segment_lengths"]) > 0


def test_replay_buffer_capacity_eviction():
    from drl.agent import ReplayBuffer
    buf = ReplayBuffer(capacity=3)
    for i in range(10):
        buf.push(
            np.array([[float(i)]]),
            np.array([1]),
            np.array([0.0]),
            np.array([0.0]),
        )
    assert len(buf) == 3  # 超过容量，最旧被剔除


def test_replay_buffer_empty_sample():
    from drl.agent import ReplayBuffer
    buf = ReplayBuffer(capacity=10)
    sampled = buf.sample(batch_size=10)
    assert len(sampled["states"]) == 0


# ============ T3. MetaController 集成模式 ============

def test_meta_controller_ensemble_backtest():
    """元策略集成模式运行完整回测，产生交易，不抛异常。"""
    df = generate_demo(timeframe="1h", n=500, seed=42)
    cfg = BacktestConfig(
        symbol="BTC/USDT", timeframe="1h",
        strategy_name="meta_controller",
        strategy_params={"sub_strategies": "dual_ma,factor_signal",
                         "mode": "ensemble", "size_pct": 0.5},
    )
    result = run_backtest(df, cfg)
    # 应有交易流水（demo 数据上信号可能稀疏，但至少引擎应完成）
    assert isinstance(result["trades"], list)
    assert isinstance(result["metrics"], dict)
    assert "total_return" in result["metrics"]


def test_meta_controller_default_params():
    from strategies import get_strategy
    st = get_strategy("meta_controller")
    assert st.name == "meta_controller"
    assert st.default_params["mode"] == "ensemble"
    assert "dual_ma" in st.default_params["sub_strategies"]


# ============ T4. RL Adaptive 置信度输出 + 恐慌风控 ============

def test_rl_adaptive_confidence_output():
    """RLAdaptiveStrategy 的 on_candle 返回带置信度的 Signal。"""
    from strategies.rl_adaptive import RLAdaptiveStrategy
    from drl.agent import ACAgent
    from drl.env import ACTION_BUCKETS, TradingEnv
    df = generate_demo(timeframe="1h", n=300, seed=42)
    # 训练一个极简模型
    env = TradingEnv(df, vol_penalty=0.0)
    agent = ACAgent(env.state_dim, len(ACTION_BUCKETS), hidden=(8, 8), seed=42)
    agent.set_epsilon_schedule(3)
    from drl.agent import train_drl
    result = train_drl(df, {"episodes": 3, "n_episodes": 2, "ppo_epochs": 1,
                            "hidden": [8, 8], "val_eval_interval": 1, "seed": 42})
    st = RLAdaptiveStrategy()
    st.update_params({"model_path": ""})  # 不加载模型，应返回 None
    # 手动设置 agent 用于测试
    st._agent = result["agent"]
    st._state_dim = result["agent"].state_dim
    closes = df["close"].to_numpy(float)
    for t in range(60, min(80, len(df))):
        price = float(closes[t])
        ctx = {
            "symbol": "BTC", "price": price,
            "position": 0.0, "cash": 10000.0,
            "indicators": {"close": price, "high": price, "low": price,
                           "open": price, "volume": 1.0, "candles_count": t + 1},
        }
        sig = st.on_candle(ctx)
        if sig is not None:
            assert 0.0 <= sig.confidence <= 1.0, f"置信度应介于 0~1，实际 {sig.confidence}"
            break


# ============ T5. 尾部风险惩罚 ============

def test_tail_risk_penalty_reduces_reward():
    """尾部风险惩罚在单根大回撤时额外扣减奖励。

    用确定性贪婪策略（同一 agent、同 seed）跑两个环境，保证动作序列一致，
    仅惩罚系数不同，比较累计奖励之和（而非 total_ret，后者是原始权益收益）。
    """
    from drl.env import TradingEnv, run_episode
    from drl.agent import ACAgent
    df = generate_demo(timeframe="1h", n=300, seed=42)
    env_no = TradingEnv(df, vol_penalty=0.0, tail_risk_penalty=0.0)
    env_yes = TradingEnv(df, vol_penalty=0.0, tail_risk_penalty=5.0)
    # 用确定性贪婪策略（同一 agent），保证两个环境动作序列一致
    agent = ACAgent(env_no.state_dim, 5, seed=3)
    # 用 return_trajectory=True 获取每步奖励
    r0 = run_episode(env_no, lambda s: agent.greedy_action(s), return_trajectory=True)
    r1 = run_episode(env_yes, lambda s: agent.greedy_action(s), return_trajectory=True)
    # 有惩罚的环境累计奖励更低
    sum_r0 = float(np.sum(r0["rewards"]))
    sum_r1 = float(np.sum(r1["rewards"]))
    assert sum_r0 >= sum_r1 - 1e-6, f"尾部风险惩罚应降低累计奖励: {sum_r0:.4f} < {sum_r1:.4f}"


# ============ T6. vol_penalty 口径统一验证 ============

def test_factor_net_fitness_costs_penalize():
    """net fitness 模式：换手成本被真实扣减，扣减额 = 换手 × 单次成本（受控变量验证）。

    【2026-10 重写：原断言为何不是产品口径的不变式】
    原用例断言 `f_net(验证段|IC| top4) >= f_net(验证段|IC| bot4)`，实测失败
    （top=0.0 bot=0.0022）。逐项拆解后确认是**用例设计问题**，产品行为正确：

    1) 排名量与 env 权重不是同一个量。top/bot 用**验证段 IC** 排名（决策时不可知
       的未来信息），而 env 的组合权重来自决策时点 t **已实现**的训练段滚动 IC
       （无前视，见 factor_env._composite_fitness）。因此 env 合成的组合不等于
       "验证段最赚的组合"，`top >= bot` 不是任何不变式。
    2) 实测（seed=7 / demo 5m 2000 根 / t=1146）：top4 组合（atr_pct, risk_regime,
       mom_accel, hl_pos20）验证段方向收益 gross = **-4.6142e-4**（亏损），
       bot4（trend_regime, obv_slope, bb_width, ma_dist_10）gross = **+2.6513e-4**。
       net 口径如实报告：top 的 gross−cost = -4.6142e-4 − 0.12782×0.002 < 0
       → max(0,·) 钳到 0.0；bot 的 = +4.47e-6 → ×500 = 0.0022。断言失败反映的是
       数据实现，不是 fitness 算错。
    3) 原用例直接写 `_selected` 而**不调用 reset()**，`_t` 停在 __init__ 的 0：
       该行滚动 IC 全为 NaN → 权重退化成等权占位 0.01，与 IC 排名彻底脱钩
       （实测 f_ic 对该组合 = 0.0267，rank_ic 仅 ~0.011，属噪声量级）。

    产品口径（由 test_factor_net_fitness_matches_manual 逐位锁定）：
        fitness = round((gross − turnover×cost_per_turn) × net_fitness_scale, 4)
    **有符号**：净亏为负（2026-10 口径修复，见下），旧式 max(0, ·) 由
    net_clip=True 一行回退（本用例两种都锁定）。
    本用例改用**受控变量**验证"成本惩罚确实生效"：同一组合、同一决策时点，
    只改 cost_per_turn，逐档核对该式；并锁定
      (a) 成本被真实减去（若忽略成本，三档 fitness 会完全相同）；
      (b) 扣减额与换手率成正比 → 同成本下换手越高扣得越多（"压制高换手"）；
      (c) 净分为负时输出负值（旧式 max(0,·) 把它压成 0.0 ⇒ 候选之间不可区分，
          这正是现场 501 轮 fitness 全 0 的成因）。
    为保证 gross 稳定高于成本（否则净亏档全是负数，用例只能验证符号），
    额外构造一列"完美预测"因子（= 下一根收益本身）作为被选组合。
    """
    from factors.engine import compute_factor_matrix
    from drl.factor_env import FactorMiningEnv
    from factors.analysis import _rolling_ic, factor_turnover, forward_returns
    from factors.mining import composite_factor

    df = generate_demo(timeframe="5m", n=2000, seed=7)
    mat = compute_factor_matrix(df)
    close = df["close"]
    # 完美预测列：sign(combo)×fwd = |fwd| > 0，使 net 口径不落入 max(0,·) 钳制区
    mat = mat.copy()
    mat["perfect_fwd"] = forward_returns(close, 1).to_numpy(float)
    _ics = pd.DataFrame({c: _rolling_ic(mat[c], close, h=1, method="rank", window=120)
                          for c in mat.columns}, index=mat.index).shift(1).ffill()
    _icir = _ics.rolling(600, min_periods=240).mean() / (
        _ics.rolling(600, min_periods=240).std() + 1e-12)
    _z_exp = {c: ((mat[c] - mat[c].expanding().mean())
                  / (mat[c].expanding().std() + 1e-12)).fillna(0.0)
              for c in mat.columns}

    def _mk(cost, clip=False):
        e = FactorMiningEnv(mat, close, h=1, ic_window=120, max_steps=4,
                            train_ratio=0.6, val_ratio=0.2, corr_threshold=0.85,
                            seed=7, precomputed_ics=_ics, precomputed_icir=_icir,
                            precomputed_z=_z_exp, use_action_mask=True,
                            fitness_mode="net", cost_per_turn=cost, net_clip=clip)
        e.reset()  # 运行态决策时点：滚动 IC 已实现，不再走 0.01 占位权重
        e._selected = [mat.columns.get_loc("perfect_fwd")]
        return e

    e_free, e_base, e_heavy = _mk(0.0), _mk(0.002), _mk(0.02)
    e_heavy_clip = _mk(0.02, clip=True)  # 旧式 max(0, ·) 回退档
    assert e_free._t == e_base._t == e_heavy._t, "同 seed 同基线的决策时点应一致"

    # 手动重算（与 env 同式同输入），逐档核对成本项
    i0 = e_free._selected[0]
    ic0 = e_free._ics_arr[e_free._t, i0]
    ic0 = 0.0 if ic0 != ic0 else float(ic0)
    w = {e_free.cols[i0]: ic0 if abs(ic0) > 1e-6 else 0.01}
    combo = composite_factor(mat, w, method="ic", z_mode="expanding", z_map=_z_exp)
    vs = combo.iloc[e_free.n_train:e_free.n_val]
    vc = close.iloc[e_free.n_train:e_free.n_val]
    fwd = forward_returns(vc, 1).to_numpy(float)
    gross = float(np.mean(np.nan_to_num(np.sign(vs.to_numpy(float)), nan=0.0)
                          * np.nan_to_num(fwd, nan=0.0)))
    turn = factor_turnover(vs)
    assert gross > 0 and turn > 0, f"受控前提不成立: gross={gross} turnover={turn}"

    scale = e_free.net_fitness_scale
    f_free, f_base, f_heavy = (e._composite_fitness() for e in (e_free, e_base, e_heavy))
    for cost, actual in ((0.0, f_free), (0.002, f_base), (0.02, f_heavy)):
        expected = round((gross - turn * cost) * scale, 4)
        assert abs(actual - expected) < 1e-9, (
            f"cost={cost} 的 fitness 与 (gross−turnover×cost)×scale 不一致："
            f"env={actual} 手算={expected} (gross={gross:.8f} turnover={turn:.6f})")

    # (a) 成本被真实减去：同组合下严格更低（若忽略成本三档会全等）
    assert f_free > f_base > f_heavy, (f_free, f_base, f_heavy)
    # (b) 扣减额与换手率成正比：penalty = turnover × cost × scale（差别仅来自 round(...,4)）
    assert abs((f_free - f_base) - turn * 0.002 * scale) < 5e-4, (
        f"成本扣减额应 = 换手×成本×scale：实际 {f_free - f_base:.6f} "
        f"期望 {turn * 0.002 * scale:.6f}")
    # (c) 2026-10 口径修复：净亏档必须输出**负值**（旧式 max(0,·) 把它压成 0.0，
    #     所有候选因而不分优劣——现场 net 口径 501 轮 fitness 全 0 的成因）。
    assert turn * 0.02 > gross, f"受控前提（重成本档确实净亏）不成立: {turn * 0.02} vs {gross}"
    assert f_heavy < 0.0, f"重成本档必须为负净分，实际 {f_heavy}"
    assert e_heavy_clip._composite_fitness() == 0.0, (
        "net_clip=True 必须逐位回退到旧行为 max(0, 净分)=0.0")

    # 真实因子矩阵（无合成列）上同一不变式同样成立：用旧用例的 top4 选择，
    # 逐档核对 —— 无论 gross 正负，fitness 必须等于该式（成本被忽略时会全等而失败）
    mat_real = compute_factor_matrix(df)
    z_real = {c: ((mat_real[c] - mat_real[c].expanding().mean())
                  / (mat_real[c].expanding().std() + 1e-12)).fillna(0.0)
              for c in mat_real.columns}

    def _mk_real(cost):
        e = FactorMiningEnv(mat_real, close, h=1, ic_window=120, max_steps=4,
                            train_ratio=0.6, val_ratio=0.2, corr_threshold=0.85,
                            seed=7, precomputed_ics=_ics[list(mat_real.columns)],
                            precomputed_icir=_icir[list(mat_real.columns)],
                            precomputed_z=z_real, use_action_mask=True,
                            fitness_mode="net", cost_per_turn=cost)
        e.reset()
        e._selected = list(range(4))
        return e

    er_free, er_base = _mk_real(0.0), _mk_real(0.002)
    w_real = {}
    for i in er_free._selected:
        ic = er_free._ics_arr[er_free._t, i]
        ic = 0.0 if ic != ic else float(ic)
        w_real[er_free.cols[i]] = ic if abs(ic) > 1e-6 else 0.01
    combo_r = composite_factor(mat_real, w_real, method="ic", z_mode="expanding",
                               z_map=z_real)
    vsr = combo_r.iloc[er_free.n_train:er_free.n_val]
    fwdr = forward_returns(close.iloc[er_free.n_train:er_free.n_val], 1).to_numpy(float)
    gross_r = float(np.mean(np.nan_to_num(np.sign(vsr.to_numpy(float)), nan=0.0)
                            * np.nan_to_num(fwdr, nan=0.0)))
    turn_r = factor_turnover(vsr)
    exp_free = round(gross_r * scale, 4)
    exp_base = round((gross_r - turn_r * 0.002) * scale, 4)
    assert abs(er_free._composite_fitness() - exp_free) < 1e-9
    assert abs(er_base._composite_fitness() - exp_base) < 1e-9
    assert er_free._composite_fitness() >= er_base._composite_fitness()


def test_factor_net_fitness_matches_manual():
    """net fitness 的手动重算逐位一致：(gross − turnover×cost) × scale（有符号）。"""
    from factors.engine import compute_factor_matrix
    from drl.factor_env import FactorMiningEnv
    from factors.analysis import _rolling_ic, factor_turnover, forward_returns
    from factors.mining import composite_factor

    df = generate_demo(timeframe="5m", n=2000, seed=7)
    mat = compute_factor_matrix(df)
    close = df["close"]
    _ics = pd.DataFrame({c: _rolling_ic(mat[c], close, h=1, method="rank", window=120)
                          for c in mat.columns}, index=mat.index).shift(1).ffill()
    _icir = _ics.rolling(600, min_periods=240).mean() / (
        _ics.rolling(600, min_periods=240).std() + 1e-12)
    _z_exp = {c: ((mat[c] - mat[c].expanding().mean())
                  / (mat[c].expanding().std() + 1e-12)).fillna(0.0)
              for c in mat.columns}
    e = FactorMiningEnv(mat, close, h=1, ic_window=120, max_steps=4,
                        train_ratio=0.6, val_ratio=0.2, corr_threshold=0.85,
                        seed=7, precomputed_ics=_ics, precomputed_icir=_icir,
                        precomputed_z=_z_exp, use_action_mask=True,
                        fitness_mode="net", cost_per_turn=0.002)

    cols = list(mat.columns[:4])
    e._selected = [mat.columns.get_loc(c) for c in cols]
    actual = e._composite_fitness()

    weights = {c: 0.1 for c in cols}
    combo = composite_factor(mat, weights, method="ic", z_mode="expanding", z_map=_z_exp)
    vs = combo.iloc[e.n_train:e.n_val]
    vc = close.iloc[e.n_train:e.n_val]
    s = vs.to_numpy(float)
    fwd = forward_returns(vc, 1).to_numpy(float)
    sig = np.nan_to_num(np.sign(s), nan=0.0)
    fwd_a = np.nan_to_num(fwd, nan=0.0)
    gross = float(np.mean(sig * fwd_a))
    cost = factor_turnover(vs) * 0.002
    expected = round((gross - cost) * 500.0, 4)
    assert abs(actual - expected) < 1e-9, f"逐位不一致: env={actual} manual={expected}"


# ============ T6b. net 口径有符号（2026-10 fitness 恒 0 修复） ============

def _directional_fixture(n: int = 600, block: int = 10, step: float = 0.01):
    """有方向性收益的合成行情 + 两个"完美预测"因子（正向 / 反向）。

    行情按 ±step 分块交替（每块 block 根），因此：
      - 每根 K 线都有明确方向，|下一根收益| = step（信号远大于 0.1%×2 的换手成本）；
      - 块长 block ⇒ 方向翻转率 ≈ 1/block（换手成本被压到 gross 的 1/50）；
      - 涨跌块数量相等 ⇒ 因子 expanding z 的均值≈0，sign(z(x)) == sign(x) 稳定成立。
    mat 两列：
      fwd_pos = 下一根收益（持多 = 赚）  → 净分为正
      fwd_neg = 负的下一根收益（持多 = 亏）→ 净分为负
    """
    seg = np.resize(np.concatenate([np.full(block, step), np.full(block, -step)]), n)
    close = 100.0 * np.cumprod(1.0 + seg)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    df = pd.DataFrame({"close": close, "high": close, "low": close,
                       "open": close, "volume": 1000.0}, index=idx)
    from factors.analysis import forward_returns
    fwd = forward_returns(df["close"], 1)
    mat = pd.DataFrame({"fwd_pos": fwd.to_numpy(float),
                        "fwd_neg": -fwd.to_numpy(float)}, index=idx)
    # 决策时点的滚动 IC 固定为正（排除"权重符号翻转"对断言方向的干扰：
    # 组合权重 = 已实现 IC，正权重 ⇒ 组合方向 = 因子方向）
    ics = pd.DataFrame({"fwd_pos": 0.2, "fwd_neg": 0.2}, index=idx)
    return df, mat, ics


def _directional_env(mat, close, ics, max_steps=1):
    from drl.factor_env import FactorMiningEnv
    return FactorMiningEnv(mat, close, h=1, ic_window=30, max_steps=max_steps,
                           train_ratio=0.6, val_ratio=0.2, seed=1,
                           precomputed_ics=ics,
                           fitness_mode="net", cost_per_turn=0.002,
                           net_fitness_scale=500.0, use_action_mask=True)


def test_factor_net_fitness_nonzero_and_signed_on_directional_market():
    """回归（现场：net 口径 501 轮 fitness 全 0.0）：有方向性收益的行情上，
    final_fitness 必须非 0 **且符号正确**——正向配方为正、反向配方为负。

    修复前 `max(0, gross − cost)` 把负净分一律压成 0.0（反向配方与"什么都没做"
    不可区分）；本用例在旧实现下必然失败（反向档期望 <0，实测 0.0）。
    """
    df, mat, ics = _directional_fixture()
    # 正向：pos = sign(fwd) ⇒ gross = mean|fwd| ≈ 1e-2，cost ≈ 0.002×(1/10) ≈ 2e-4
    e_pos = _directional_env(mat, df["close"], ics)
    e_pos.reset()
    _s, _r, done, info = e_pos.step(mat.columns.get_loc("fwd_pos"))
    assert done and "final_fitness" in info
    bd = e_pos.fitness_breakdown()
    assert bd["gross"] > 0.0, bd
    assert bd["gross"] > bd["cost"], bd
    assert bd["net"] > 0.0 and info["final_fitness"] > 0.0, (bd, info["final_fitness"])
    assert bd["fitness"] == info["final_fitness"]

    # 反向：同样成本下方向做反 ⇒ 净分必须为负（修复前被钳成 0.0）
    e_neg = _directional_env(mat, df["close"], ics)
    e_neg.reset()
    _s, _r, done, info_neg = e_neg.step(mat.columns.get_loc("fwd_neg"))
    bd_neg = e_neg.fitness_breakdown()
    assert bd_neg["gross"] < 0.0, bd_neg
    assert bd_neg["net"] < 0.0
    assert info_neg["final_fitness"] < 0.0, info_neg
    # 同一行情、同一成本下两个方向的结论必须相反（判别力的最小要求）
    assert info["final_fitness"] > 0 > info_neg["final_fitness"]


def test_factor_net_fitness_rewards_direction_over_flat():
    """判别力：正向配方的 net 分必须严格高于反向配方（且 reward 增量非 0，
    否则 PPO 的 reward = reward_scale × Δfitness 恒 0 = 学不到任何东西）。"""
    df, mat, ics = _directional_fixture()
    e = _directional_env(mat, df["close"], ics, max_steps=2)
    # 第一步选正向因子：奖励必须是真实增量（非 0）
    e.reset()
    _s, r_pos, _d, _i = e.step(mat.columns.get_loc("fwd_pos"))
    assert r_pos != 0.0, "选中第一个因子必须产生非零 reward 增量"
    e.reset()
    _s, r_neg, _d, _i = e.step(mat.columns.get_loc("fwd_neg"))
    assert r_pos > r_neg, f"正向配方的奖励应高于反向: {r_pos} vs {r_neg}"


def test_factor_net_fitness_clip_switch_restores_legacy_zero():
    """一行开关回退：net_clip=True 时净亏档输出 0.0（旧行为逐位一致）。"""
    from drl.factor_env import FactorMiningEnv
    df, mat, ics = _directional_fixture()
    e = FactorMiningEnv(mat, df["close"], h=1, ic_window=30, max_steps=1,
                        train_ratio=0.6, val_ratio=0.2, seed=1, precomputed_ics=ics,
                        fitness_mode="net", cost_per_turn=0.002,
                        net_fitness_scale=500.0, net_clip=True, use_action_mask=True)
    e.reset()
    _s, _r, done, info = e.step(mat.columns.get_loc("fwd_neg"))
    assert done and info["final_fitness"] == 0.0, info
    bd = e.fitness_breakdown()
    assert bd["clipped"] is True and bd["net"] < 0.0, bd


def test_factor_miner_reports_real_position_ratio():
    """factor_miner 必须返回真实隐含持仓比例（回归：落库占位 0.0）。

    现场取证：factor_miner 的 5 条 _log_round 都没传 position_ratio，evolve_rounds
    501/501 全 0（含 fitness 非零的轮次），前端"仓位"读数长期显示"从不建仓"——
    而 net 口径的 gross 恰恰按 pos=sign(combo) 每根在场记账。本用例在同一"有方向
    性收益"的合成行情上断言该值为**实测值**：该行情下配方每根 K 线都在场，
    只有末根（forward_return 无标签 → z 填 0）落在场外 ⇒ 119/120 ≈ 0.9917。
    """
    from drl.factor_miner import train_factor_miner
    df, mat, _ics = _directional_fixture()
    res = train_factor_miner(df, mat=mat, cfg={
        "episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
        "max_steps": 1, "ic_window": 30, "seed": 42,
        "fitness_mode": "net", "cost_per_turn": 0.002, "net_fitness_scale": 500.0})
    assert res["position_ratio"] > 0.0, "落库值不得是占位 0.0（现场 501/501 全 0 的根因）"
    assert 0.99 <= res["position_ratio"] <= 1.0, res["position_ratio"]
    assert res["meta"]["position_ratio"] == res["position_ratio"]
    assert res["meta"]["fitness_mode"] == "net" and res["meta"]["net_clip"] is False
    # 诊断中间量必须带上（解释"分为什么长这样"），且与 env 记账同源
    for k in ("val_gross", "val_cost", "val_net", "val_turnover"):
        assert k in res["meta"], k


def test_factor_miner_history_best_fitness_keeps_sign():
    """history 的 best_fitness 不得被钳到 ≥0：net 口径净亏时必须是负数，
    否则 evolve_engine 读 history[-1]["best_fitness"] 落库的曲线仍是 0 平线。

    受控构造：单列"反向预测"因子 + 把 cost_per_turn 放大到必然净亏
    （换手成本 0.05 ≫ |gross| 0.0098），此时**任何**选择都净亏 ⇒ best 必为负。
    同一输入下 net_clip=True（旧行为）必须给出 0.0 —— 这一对断言正是修复的 A/B。
    """
    from drl.factor_miner import train_factor_miner
    df, mat, _ics = _directional_fixture()
    mat_neg = mat[["fwd_neg"]]
    cfg = {"episodes": 2, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
           "max_steps": 1, "ic_window": 30, "seed": 7,
           "fitness_mode": "net", "cost_per_turn": 0.5,
           "net_fitness_scale": 500.0}
    res = train_factor_miner(df, mat=mat_neg, cfg=cfg)
    last = res["history"][-1]
    assert all(h["fitness"] < 0.0 for h in res["history"]), res["history"]
    assert last["best_fitness"] < 0.0, last
    assert last["best_fitness"] == max(h["fitness"] for h in res["history"]), (
        "best_fitness 必须是各轮 fitness 的真实最优（有符号比较）", res["history"])

    res_clip = train_factor_miner(df, mat=mat_neg,
                                  cfg={**cfg, "episodes": 1, "net_clip": True})
    assert res_clip["meta"]["net_clip"] is True
    assert res_clip["history"][-1]["best_fitness"] == 0.0, (
        "net_clip=True 必须复现旧行为（净亏 → best_fitness 0.0 平线）", res_clip["history"])


# ============ T6c. 轮次 decay（样本外衰减）不得写占位 0.0 ============

def test_factor_decay_formula_and_sentinel():
    """decay = 验证段 rank IC − 样本外 rank IC（落差）；不可判定 → 哨兵，不写 0.0。

    现场取证：factor_miner 的 5 条 _log_round 都没传 decay ⇒ 501/501 落库 0.0，
    而浮窗把它当真实"衰减"显示（与 position_ratio 同一类"假数据"缺陷）。
    """
    from drl.factor_miner import FACTOR_DECAY_NA, _factor_decay

    # 真实落差：正落差 / 反向（样本外反着做）/ 真实零落差
    assert _factor_decay(0.045, 0.030) == (pytest.approx(0.015), "")
    assert _factor_decay(0.045, -0.02) == (pytest.approx(0.065), "")
    d0, r0 = _factor_decay(0.030, 0.030)
    assert d0 == 0.0 and r0 == "", "真实零落差是合法值（0.0），必须与'不可判定'区分"

    # 不可判定：缺 IC / 非有限 / 验证段 IC 非正 → 哨兵 + 原因，且绝不等于 0.0
    for v, o in ((None, 0.03), (0.03, None), (None, None), (float("nan"), 0.03),
                 (0.03, float("inf")), (-0.01, 0.02), (0.0, 0.0)):
        d, reason = _factor_decay(v, o)
        assert d == FACTOR_DECAY_NA, (v, o, d)
        assert d != 0.0, (v, o, "不可判定不得写成 0.0（那会被当成'零衰减'）")
        assert reason, (v, o, "不可判定必须给出原因（供前端提示/排查）")

    # 哨兵可判别性：rank IC ∈ [-1,1] ⇒ 落差 ∈ [-2,2] ⇒ 哨兵在值域之外
    assert abs(FACTOR_DECAY_NA) > 2.0
    assert _factor_decay(1.0, -1.0)[0] == pytest.approx(2.0)   # 值域上界仍 ≠ 哨兵


def test_rank_ic_of_distinguishes_insufficient_samples_from_zero():
    """样本不足必须返回 None —— `_spearman` 内部对样本不足返回 0.0（与"真的零相关"
    同值），直接拿来当衰减参照就会写出一个"看起来真实"的 0.0。"""
    from drl.factor_miner import _rank_ic_of
    idx = pd.date_range("2024-01-01", periods=20, freq="15min")
    close = pd.Series(np.linspace(100.0, 110.0, 20), index=idx)
    # 只有 3 个有效点（<10）→ None，而不是 0.0
    s_few = pd.Series([np.nan] * 17 + [1.0, 2.0, 3.0], index=idx)
    assert _rank_ic_of(s_few, close, 1) is None
    # 全 NaN → None
    assert _rank_ic_of(pd.Series([np.nan] * 20, index=idx), close, 1) is None
    # 样本充足 → 数值（与 factor_quality_gate 同式：round(_spearman, 6)）
    from factors.analysis import _spearman, forward_returns
    s_ok = pd.Series(np.sin(np.arange(20.0)), index=idx)
    got = _rank_ic_of(s_ok, close, 1)
    exp = round(_spearman(s_ok.to_numpy(float),
                          forward_returns(close, 1).to_numpy(float)), 6)
    assert got == exp


def test_factor_miner_decay_is_measured_not_placeholder_zero():
    """集成：train_factor_miner 必须返回**实测** decay（= 选择段 IC − 样本外 IC），
    且同一输入下手算逐位一致；多 seed 下不得恒为 0.0（回归：501/501 全 0）。

    2026-10 nested：val 侧切片改由 meta 的**选择段（B1）**边界给出（nested 关闭时
    B1 == 旧 val，与历史口径逐位一致）；断言强度不变（仍是同一 combo/close 上的
    逐位复算 + 与 decay 列的算术自洽）。
    """
    from drl.factor_miner import FACTOR_DECAY_NA, _rank_ic_of, train_factor_miner
    df, mat, _ics = _directional_fixture()
    cfg = {"episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
           "max_steps": 1, "ic_window": 30,
           "fitness_mode": "net", "cost_per_turn": 0.002, "net_fitness_scale": 500.0}
    decs = []
    for seed in (42, 7, 11):
        res = train_factor_miner(df, mat=mat, cfg={**cfg, "seed": seed})
        m = res["meta"]
        assert res["decay"] == m["decay"] and m["decay_basis"] == "rank_ic_drop"
        assert m["decay_reason"] == "", f"该行情下应可判定: {m['decay_reason']}"
        assert res["decay"] != FACTOR_DECAY_NA, res["decay"]
        # 独立重算：用返回的 combo 与同一 close，按**选择段**边界复算两个 IC
        seg = m["nested_select"]["segments"]["select"]
        n_train, n_sel = seg["lo"], seg["hi"]
        assert m["decay_segment"] == "select"
        combo = res["composite"]
        val_ic = _rank_ic_of(combo.iloc[n_train:n_sel], df["close"].iloc[n_train:n_sel], 1)
        assert m["val_rank_ic"] == val_ic, (m["val_rank_ic"], val_ic)
        assert m["oos_rank_ic"] == res["report"]["rank_ic"], \
            "OOS 侧必须与安检门判的是同一个 rank_ic"
        assert res["decay"] == round(val_ic - m["oos_rank_ic"], 4)
        decs.append(res["decay"])
    assert any(d != 0.0 for d in decs), f"decay 不得恒 0.0（实测 {decs}）"


def test_factor_miner_decay_sentinel_when_not_applicable(monkeypatch):
    """不可判定时落库哨兵而不是 0.0（缺 rank IC 的路径，端到端）。"""
    import drl.factor_miner as fm_mod
    from drl.factor_miner import FACTOR_DECAY_NA, train_factor_miner
    df, mat, _ics = _directional_fixture()
    monkeypatch.setattr(fm_mod, "_rank_ic_of", lambda *a, **k: None)  # 模拟有效样本不足
    res = train_factor_miner(df, mat=mat, cfg={
        "episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
        "max_steps": 1, "ic_window": 30, "seed": 42,
        "fitness_mode": "net", "cost_per_turn": 0.002, "net_fitness_scale": 500.0})
    assert res["decay"] == FACTOR_DECAY_NA != 0.0, res["decay"]
    assert res["meta"]["val_rank_ic"] is None
    assert res["meta"]["decay_reason"], "哨兵必须带原因（供前端「—」提示）"


# ============ T6d. 轮次 oos_ret（样本外净收益）不得写占位 0.0 ============

def test_factor_oos_ret_is_measured_not_placeholder_zero():
    """集成（3 seed）：oos_ret 必须是实测的窗口累计净收益（比例量纲），
    与 helper 输出逐位一致，非 0.0、非哨兵。

    现场取证：factor_miner 的 5 条 _log_round 都没传 oos_ret ⇒ 501/501 落库 0.0，
    而浮窗把它当真实 OOS 收益显示（对照：策略路径 DRL_* 行 344/501 非 0）。
    """
    import drl.factor_miner as fm_mod
    from drl.factor_miner import FACTOR_OOSRET_NA, train_factor_miner
    df, mat, _ics = _directional_fixture()
    cfg = {"episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
           "max_steps": 1, "ic_window": 30,
           "fitness_mode": "net", "cost_per_turn": 0.002, "net_fitness_scale": 500.0}
    vals = []
    for seed in (42, 7, 11):
        res = train_factor_miner(df, mat=mat, cfg={**cfg, "seed": seed})
        m = res["meta"]
        assert res["oos_ret"] == m["oos_ret"] and m["oos_ret_reason"] == ""
        assert m["oos_ret_basis"] == ("compounded" if fm_mod.OOS_RET_COMPOUND else "sum")
        assert res["oos_ret"] != 0.0, "不得是占位 0.0"
        assert res["oos_ret"] != FACTOR_OOSRET_NA, res["oos_ret"]
        # 硬下界（定理，任何行情都成立）：无杠杆 ±1 仓位亏不光还倒欠 ⇒ > −100%
        assert res["oos_ret"] > -1.0, res["oos_ret"]
        # 独立复算：同一 OOS 切片直接调 helper，逐位一致（不是只断言"不等于 0"）
        n_val = m["train_bars"] + m["val_bars"]
        diag = fm_mod._oos_net_return(res["composite"].iloc[n_val:],
                                      df["close"].iloc[n_val:], 1, 0.002)
        assert res["oos_ret"] == round(diag["value"], 6), (res["oos_ret"], diag["value"])
        assert m["oos_gross"] == round(diag["gross"], 10)
        assert m["oos_turnover"] == round(diag["turnover"], 6)
        vals.append(res["oos_ret"])
    assert any(v != 0.0 for v in vals), f"oos_ret 不得恒 0.0（实测 {vals}）"


def test_factor_oos_ret_scale_guard_on_realistic_market():
    """比例量纲护栏（**正常行情**）：oos_ret ∈ (−1, +1)，与策略路径同量纲。

    注：下界 −1 是定理（无杠杆 ±1 仓位，见 sentinel 用例）；上界 +1 只在正常行情
    成立——上面那个"完美预测"合成行情每根 +1% 且连乘 120 根，+219% 是**正确**的
    复利结果（不是 bug），所以上界护栏必须放在真实感数据（generate_demo）上断言。
    """
    import drl.factor_miner as fm_mod
    from drl.factor_miner import FACTOR_OOSRET_NA, train_factor_miner
    from factors.engine import compute_factor_matrix
    df = generate_demo(timeframe="5m", n=2000, seed=42)
    mat = compute_factor_matrix(df)
    cfg = {"episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 32,
           "max_steps": 3, "ic_window": 120, "seed": 42,
           "fitness_mode": "net", "cost_per_turn": 0.002, "net_fitness_scale": 500.0}
    vals = []
    for seed in (42, 7, 11):
        res = train_factor_miner(df, mat=mat, cfg={**cfg, "seed": seed})
        assert res["oos_ret"] not in (0.0, FACTOR_OOSRET_NA), res["oos_ret"]
        assert -1.0 < res["oos_ret"] < 1.0, f"比例量纲越界: {res['oos_ret']}"
        # 独立复算（同一 OOS 切片、同一 helper）
        n_val = res["meta"]["train_bars"] + res["meta"]["val_bars"]
        diag = fm_mod._oos_net_return(res["composite"].iloc[n_val:],
                                      df["close"].iloc[n_val:], 1, 0.002)
        assert res["oos_ret"] == round(diag["value"], 6), (res["oos_ret"], diag["value"])
        vals.append(res["oos_ret"])
    assert all(v != 0.0 for v in vals), vals


def test_factor_oos_ret_matches_manual_compounding():
    """手工复算锁定聚合口径：逐根 net_t = pos·fwd − turnover×cost（与 fitness 同一
    记账源，逐根同额），复利 Π(1+net)−1；算术和分支 = N×net（同一 parts["net"]）。"""
    import drl.factor_miner as fm_mod
    from drl.factor_env import net_pnl_parts
    idx = pd.date_range("2024-01-01", periods=40, freq="15min")
    rng = np.random.default_rng(5)
    ret = rng.normal(0.001, 0.004, 40)
    close = pd.Series(100.0 * np.cumprod(1.0 + ret), index=idx)
    combo = pd.Series(np.sin(np.arange(40.0)), index=idx)   # 有正负翻转 ⇒ 有换手
    cost = 0.002
    diag = fm_mod._oos_net_return(combo, close, 1, cost)
    from factors.analysis import factor_turnover, forward_returns
    pos = np.sign(combo.to_numpy(float))
    fwd = np.nan_to_num(forward_returns(close, 1).to_numpy(float), nan=0.0)
    turnover = factor_turnover(combo)
    parts = net_pnl_parts(combo.to_numpy(float), fwd, turnover, cost)
    net = pos * fwd - parts["cost"]
    assert diag["value"] == pytest.approx(float(np.prod(1.0 + net) - 1.0), abs=1e-12)
    # 与 fitness 同一记账：逐根均值 == fitness 消费的 net（同源、无边界项）
    assert float(np.mean(net)) == pytest.approx(parts["net"], abs=1e-12)
    assert diag["gross"] == parts["gross"] and diag["turnover"] == turnover
    # 算术和分支 = net fitness 每根均值 × 根数（父任务给定的公式，逐位一致）
    assert fm_mod.OOS_RET_COMPOUND is True
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fm_mod, "OOS_RET_COMPOUND", False)
        diag_sum = fm_mod._oos_net_return(combo, close, 1, cost)
    assert diag_sum["value"] == pytest.approx(len(net) * parts["net"], abs=1e-12)


def test_factor_oos_ret_sentinel_unreachable_by_construction(monkeypatch):
    """哨兵不可达性（"会不会撞真实值"的正面论证）：

    - 复利口径：逐根因子 1+net_t ∈ (0, 2) ⇒ 累计 ∈ (−1, +∞)，**下界 −1**，
      −9.0（−900%）在值域外；长仓遇逐根腰斩的极端行情也只到 −1 附近。
    - 算术和回退分支：Σ 可以到 −15（长仓遇崩塌资产）⇒ 由安全边界守卫拦成哨兵，
      不会写成 −9.0 这种与真实值无法区分的脏数。
    """
    import drl.factor_miner as fm_mod
    n = 30
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    close = pd.Series(100.0 * (0.5 ** np.arange(n)), index=idx)   # 每根腰斩
    combo = pd.Series(1.0, index=idx)                             # 恒定做多 ⇒ pos=+1
    diag = fm_mod._oos_net_return(combo, close, 1, 0.002)
    assert diag["reason"] == "" and diag["value"] != fm_mod.FACTOR_OOSRET_NA
    assert diag["value"] > -1.0, "复利口径下界必须严格大于 −1（−100%）"
    assert diag["value"] == pytest.approx(-1.0, abs=1e-6)

    monkeypatch.setattr(fm_mod, "OOS_RET_COMPOUND", False)
    diag_sum = fm_mod._oos_net_return(combo, close, 1, 0.002)
    assert diag_sum["value"] == fm_mod.FACTOR_OOSRET_NA != 0.0
    assert "物理下界" in diag_sum["reason"], diag_sum
    # 守卫阈值高于哨兵本身，且高于"能四舍五入到哨兵"的邻域（4 位小数 → 半宽 5e-5）
    guard = fm_mod.FACTOR_OOSRET_NA + fm_mod._SENTINEL_SAFE_MARGIN
    assert fm_mod._SENTINEL_SAFE_MARGIN > 0
    assert guard - fm_mod.FACTOR_OOSRET_NA > 5e-5, (
        "任何可能四舍五入到 −9.0 的值（≤ −9.0+5e-5）都必须落在守卫阈值之下")


def test_factor_oos_ret_sentinel_when_samples_insufficient():
    """有效样本不足 → 哨兵 + 原因（绝不是 0.0）。"""
    import drl.factor_miner as fm_mod
    idx = pd.date_range("2024-01-01", periods=6, freq="15min")
    close = pd.Series(np.linspace(100.0, 101.0, 6), index=idx)
    combo = pd.Series([np.nan] * 4 + [1.0, -1.0], index=idx)   # 只有 2 个有效点
    diag = fm_mod._oos_net_return(combo, close, 1, 0.002)
    assert diag["value"] == fm_mod.FACTOR_OOSRET_NA != 0.0
    assert "不足" in diag["reason"], diag


def test_factor_oos_ret_sentinel_end_to_end(monkeypatch):
    """不可得路径端到端：train_factor_miner 落哨兵 + meta 带原因。"""
    import drl.factor_miner as fm_mod
    from drl.factor_miner import FACTOR_OOSRET_NA, train_factor_miner
    df, mat, _ics = _directional_fixture()
    monkeypatch.setattr(fm_mod, "_oos_net_return", lambda *a, **k: {
        "value": FACTOR_OOSRET_NA, "reason": "构造：OOS 段不可得",
        "basis": "compounded", "gross": None, "turnover": None, "bars": 0})
    res = train_factor_miner(df, mat=mat, cfg={
        "episodes": 1, "n_episodes": 1, "ppo_epochs": 1, "mini_batch_size": 8,
        "max_steps": 1, "ic_window": 30, "seed": 42,
        "fitness_mode": "net", "cost_per_turn": 0.002, "net_fitness_scale": 500.0})
    assert res["oos_ret"] == FACTOR_OOSRET_NA != 0.0, res["oos_ret"]
    assert res["meta"]["oos_ret_reason"], "哨兵必须带原因（供前端「—」提示）"
    assert res["meta"]["oos_gross"] is None and res["meta"]["oos_turnover"] is None


def test_vol_penalty_unified():
    """验证环境与训练环境使用相同的 vol_penalty（M4 修复）。"""
    from drl.agent import train_drl
    df = generate_demo(timeframe="1h", n=400, seed=42)
    cfg = {
        "episodes": 2, "n_episodes": 2, "ppo_epochs": 1, "mini_batch_size": 64,
        "seed": 42, "val_eval_interval": 1, "vol_penalty": 15.0,
    }
    result = train_drl(df, cfg)
    # 验证结果中有 factor_values 键（即使为 None）
    assert "factor_values" in result
    assert "factor_mu" in result
    assert "factor_sd" in result
    # 验证 PPO config 包含 replay 信息
    assert "replay" in result["ppo_cfg"]


# ============ T9. 级联因子注入 ============

def test_train_drl_factor_values():
    """train_drl 支持级联因子值注入（factor_miner 组合因子）。"""
    from drl.agent import train_drl
    df = generate_demo(timeframe="1h", n=400, seed=42)
    import numpy as np
    # 构造一个与 df 等长的随机因子值序列
    factor_values = np.random.randn(len(df)).astype(float)
    cfg = {
        "episodes": 2, "n_episodes": 2, "ppo_epochs": 1, "mini_batch_size": 64,
        "seed": 42, "val_eval_interval": 1,
        "factor_values": factor_values,
    }
    result = train_drl(df, cfg)
    assert result["agent"] is not None
    # 级联因子应被记录到结果
    assert result["factor_values"] is not None
    assert len(result["factor_values"]) == len(df)


# ============ T11. 奖励系数自动搜索 ============

def test_search_reward_coefficients():
    """奖励系数自动搜索能完成评估，返回最佳系数（含默认兜底）。"""
    from drl.agent import search_reward_coefficients
    df = generate_demo(timeframe="1h", n=600, seed=42)
    result = search_reward_coefficients(
        df, {"n_episodes": 2, "ppo_epochs": 1, "mini_batch_size": 64, "seed": 42},
        n_trials=2, quick_episodes=2)
    assert "best_cfg" in result
    assert "vol_penalty" in result["best_cfg"]
    assert "results" in result
    assert len(result["results"]) >= 1
    # 即使数据不足导致 val_ret=0，返回的 best_cfg 应有默认值
    assert result["best_cfg"]["vol_penalty"] > 0

def test_replay_enabled_training():
    """启用经验回放时训练不抛异常。"""
    from drl.agent import train_drl
    df = generate_demo(timeframe="1h", n=400, seed=42)
    cfg = {
        "episodes": 2, "n_episodes": 2, "ppo_epochs": 1, "mini_batch_size": 64,
        "seed": 42, "val_eval_interval": 1,
        "replay_capacity": 10, "replay_mix_ratio": 0.3,
    }
    result = train_drl(df, cfg)
    assert result["agent"] is not None
    assert len(result["history"]) > 0


# ============ 进化引擎测试用假 DB/会话（test_evolve_api_guards 等复用） ============

class _MetaRow:
    def __init__(self):
        self.spec_json = "{}"

    # 并行新逻辑 _log_round 用 scalar_one() 查 func.max(round_no)，
    # mock 行对象需支持 int()/float()——模拟"无历史行"（返回 0），
    # 否则 int(_MetaRow) 抛 TypeError（_MetaRow 无数值语义）。
    # spec_json 路径（scalar_one_or_none → .spec_json）不受影响。
    def __int__(self) -> int:
        return 0

    def __float__(self) -> float:
        return 0.0


class _MetaResult:
    def __init__(self, row):
        self._row = row

    def scalar_one_or_none(self):
        return self._row

    def scalar_one(self):
        return self._row


class _MetaSession:
    def __init__(self, row):
        self._row = row
        self.committed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self, stmt):
        return _MetaResult(self._row)

    async def commit(self):
        self.committed = True

    def add(self, obj):
        pass


class _MetaDB:
    def __init__(self):
        self.row = _MetaRow()
        self.session_obj = _MetaSession(self.row)

    def session(self):
        return self.session_obj


# ============ 第2项完善：训练成本闸 ============

def test_reject_downshift_retry_pure():
    """连续 OOS 被拒降频纯函数：floor<=0 关闭、未达阈值不变、达到放大 5 倍/下限 300s。"""
    from drl.evolve_engine import _reject_downshift_retry
    # 关闭
    assert _reject_downshift_retry(60, 50, 0) == 60
    # 未达阈值
    assert _reject_downshift_retry(60, 5, 6) == 60
    # 达到阈值：60*5=300（正好命中下限）
    assert _reject_downshift_retry(60, 6, 6) == 300
    # 大间隔放大
    assert _reject_downshift_retry(120, 7, 6) == 600
    # 小间隔也受下限保护
    assert _reject_downshift_retry(30, 8, 2) == 300


async def test_config_whitelist_accepts_reject_downshift_after(tmp_path, monkeypatch):
    """新配置键 reject_downshift_after 应通过热更新校验并进入 applied。

    测试卫生（2026-10 R2）：用 isolate_config_apply 把持久化重定向到 tmp_path，
    并 monkeypatch 被原地修改的 settings 属性——此前只还原文件、不还原 settings，
    会污染后续用例（且并发跑测试时与他进程争用生产 config.yaml）。
    """
    from drl.evolve_engine import EvolveEngine
    from core.bus import EventBus

    tmp_cfg = isolate_config_apply(monkeypatch, tmp_path,
                                   "engine_reject_downshift_after")
    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    result = await eng.apply_config({"engine_reject_downshift_after": 4})
    assert result["ok"] is True
    assert result["applied"].get("engine_reject_downshift_after") == 4
    # 持久化确实发生（写在临时配置里），且生产配置未被触碰
    assert tmp_cfg.exists() and "engine_reject_downshift_after" in tmp_cfg.read_text(encoding="utf-8")


async def test_config_whitelist_accepts_replay_keys(tmp_path, monkeypatch):
    """新配置键（经验回放）应通过热更新校验并进入 applied。"""
    from drl.evolve_engine import EvolveEngine
    from core.bus import EventBus

    # apply_config 会**原地修改全局 settings 对象**（并持久化回 config.yaml）。
    # 用 isolate_config_apply 把两件事都限制在本用例内——否则污染后续用例
    # （曾把默认 capacity 断言污染成 512）。
    isolate_config_apply(monkeypatch, tmp_path,
                         "strategy_replay_capacity",
                         "strategy_replay_mix_ratio")
    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    result = await eng.apply_config({"strategy_replay_capacity": 512,
                                     "strategy_replay_mix_ratio": 0.25})
    assert result["ok"] is True
    assert result["applied"].get("strategy_replay_capacity") == 512
    assert result["applied"].get("strategy_replay_mix_ratio") == 0.25


def test_evolve_engine_has_replay_slot(tmp_path):
    """引擎须持有跨轮回放槽位（默认 None/0，由 settings 决定是否启用）。"""
    from drl.evolve_engine import EvolveEngine
    from core.bus import EventBus
    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    assert hasattr(eng, "_strategy_drl_replay")
    assert eng._strategy_drl_replay is None
    assert eng._strategy_drl_replay_capacity == 0
    assert eng._strategy_drl_replay_symbol == ""


def test_replay_settings_defaults_enabled():
    """默认启用回放：遗忘是本项目的现场故障，默认应修复。

    2026-10 审计修复（MED）：capacity 从 64 提到 128（episodes=128 时每轮推 2048 条
    轨迹，64 只留最近 ~1/32 轮，"跨轮记忆"名不副实）；128 按实测内存口径
    （单轨迹≈1.24MB，128 条≈155MB）是合理档，400 会占约 484MB 常驻内存（不建议）。
    """
    from config.settings import settings
    assert settings.strategy_replay_capacity == 128
    assert settings.strategy_replay_mix_ratio == 0.3
    assert 0.0 < settings.strategy_replay_mix_ratio < 1.0


def test_train_time_budget_default_positive():
    """第2项完善：train_time_budget 默认应为正值（120s），后台无预算上限不再常驻吃 CPU。"""
    from config.settings import settings
    assert float(settings.factor_train_time_budget) > 0
