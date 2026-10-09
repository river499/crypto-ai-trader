"""占用性能优化专项（2026-10）的回归保护：热路径优化的等价性 + 深拷贝兼容。

三件事必须一直成立：
1. `MLP.step`（扁平化 Adam）与逐元素旧实现**逐位一致**——权重/动量都不能漂；
2. `copy.deepcopy(agent)` 可用（训练主循环用它保存"最佳模型快照"：
   drl/agent.py:1510、drl/factor_miner.py:220 等 4 处）。曾因 step 引入
   `threading.Lock` 而 `cannot pickle '_thread.lock' object`，异常被 except
   吞掉 ⇒ best_agent 永不更新（模型选择静默退化为"最后一轮"）；
3. `_compute_gae` 的向量化实现与旧逐元素递推等价（相对误差 ≤1e-12）。
"""
import copy
import math

import numpy as np
import pytest

from drl.agent import ACAgent, _gae_segment
from drl.nnet import MLP


class _OldMLP:
    """改动前的 step 实现（逐元素、逐层），仅用于对照。"""

    def __init__(self, W, b, lr=1e-3):
        self.lr = lr
        self.W = [np.array(w, dtype=float, copy=True) for w in W]
        self.b = [np.array(x, dtype=float, copy=True) for x in b]
        self._m_w = [np.zeros_like(w) for w in self.W]
        self._v_w = [np.zeros_like(w) for w in self.W]
        self._m_b = [np.zeros_like(x) for x in self.b]
        self._v_b = [np.zeros_like(x) for x in self.b]

    def step(self, gW, gb, t):
        t = max(1, int(t))
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1_t, b2_t = b1 ** t, b2 ** t
        for i in range(len(self.W)):
            self._m_w[i] = b1 * self._m_w[i] + (1 - b1) * gW[i]
            self._v_w[i] = b2 * self._v_w[i] + (1 - b2) * (gW[i] ** 2)
            self._m_b[i] = b1 * self._m_b[i] + (1 - b1) * gb[i]
            self._v_b[i] = b2 * self._v_b[i] + (1 - b2) * (gb[i] ** 2)
            mh = self._m_w[i] / (1 - b1_t)
            vh = self._v_w[i] / (1 - b2_t)
            self.W[i] -= self.lr * mh / (np.sqrt(vh) + eps)
            mh_b = self._m_b[i] / (1 - b1_t)
            vh_b = self._v_b[i] / (1 - b2_t)
            self.b[i] -= self.lr * mh_b / (np.sqrt(vh_b) + eps)


@pytest.mark.parametrize("dims", [(13, 32, 32, 5), (13, 32, 32, 1), (26, 64, 64, 9),
                                  (13, 5), (13, 32, 32, 32, 5)])
def test_flat_adam_bitwise_identical(dims):
    """扁平化 Adam 与旧逐元素实现逐步逐位一致（60 步随机梯度）。"""
    rng = np.random.default_rng(20261009)
    net = MLP(list(dims), seed=3, lr=1e-3)
    old = _OldMLP(net.W, net.b, lr=net.lr)
    for t in range(1, 61):
        gW = [rng.normal(0, 0.05, w.shape) for w in net.W]
        gb = [rng.normal(0, 0.05, x.shape) for x in net.b]
        old.step(gW, gb, t)
        net.step(gW, gb, t)
        for a, b in zip(old.W, net.W):
            assert np.array_equal(a, b), "权重必须逐位一致"
        for a, b in zip(old._m_w, net._m_w):
            assert np.array_equal(a, b), "一阶动量必须逐位一致"
        for a, b in zip(old._v_w, net._v_w):
            assert np.array_equal(a, b), "二阶动量必须逐位一致"


def test_mlp_deepcopy_supported_and_independent():
    """MLP 必须可 deepcopy：权重/动量保留，副本锁独立，且训练互不污染。"""
    net = MLP([13, 32, 32, 5], seed=1, lr=1e-3)
    gW = [np.full(w.shape, 0.01) for w in net.W]
    gb = [np.full(x.shape, 0.01) for x in net.b]
    net.step(gW, gb, 1)

    clone = copy.deepcopy(net)                       # 不得抛 cannot pickle lock
    assert all(np.array_equal(a, b) for a, b in zip(net.W, clone.W))
    assert all(np.array_equal(a, b) for a, b in zip(net._m_w, clone._m_w))
    assert clone._step_lock is not net._step_lock

    before = [w.copy() for w in net.W]
    clone.step(gW, gb, 2)                            # 副本继续训练
    assert np.isfinite(clone.W[0]).all()
    for a, b in zip(before, net.W):
        assert np.array_equal(a, b), "副本训练不得改动原件"


def test_agent_deepcopy_supported():
    """ACAgent 深拷贝可用（最佳模型快照路径）：权重与动量都要保留。"""
    agent = ACAgent(state_dim=13, n_actions=5, seed=7)
    states = np.random.default_rng(0).normal(size=(4, 13))
    agent.train_batch(states, np.array([0, 1, 2, 3]),
                      np.array([1.0, 2.0, 0.5, 1.5]),
                      np.array([-1.0, -1.5, -1.2, -1.3]))
    clone = copy.deepcopy(agent)
    assert all(np.array_equal(a, b) for a, b in zip(agent.actor.W, clone.actor.W))
    assert all(np.array_equal(a, b) for a, b in zip(agent.critic.W, clone.critic.W))
    assert all(np.array_equal(a, b) for a, b in zip(agent.critic._m_w, clone.critic._m_w))


def test_serialization_roundtrip_keeps_training_identical():
    """to_dict/from_dict 往返后继续训练仍与旧实现逐位一致（动量镜像同步正确）。"""
    rng = np.random.default_rng(11)
    net = MLP([13, 32, 32, 5], seed=5, lr=1e-3)
    old = _OldMLP(net.W, net.b, lr=net.lr)
    for t in range(1, 31):
        gW = [rng.normal(0, 0.05, w.shape) for w in net.W]
        gb = [rng.normal(0, 0.05, x.shape) for x in net.b]
        old.step(gW, gb, t)
        net.step(gW, gb, t)
    net = MLP.from_dict(net.to_dict())
    for t in range(31, 51):
        gW = [rng.normal(0, 0.05, w.shape) for w in net.W]
        gb = [rng.normal(0, 0.05, x.shape) for x in net.b]
        old.step(gW, gb, t)
        net.step(gW, gb, t)
    for a, b in zip(old.W, net.W):
        assert np.array_equal(a, b)
    for a, b in zip(old._v_w, net._v_w):
        assert np.array_equal(a, b)


def test_gae_vectorized_matches_recursion():
    """GAE 向量化 vs 旧递推：delta 逐位一致、结果相对误差 ≤1e-12。"""
    gamma, lam = 0.99, 0.95
    c = gamma * lam
    rng = np.random.default_rng(3)
    for T, scale in [(1, 1.0), (200, 10.0), (2000, 100.0), (15000, 10.0)]:
        rewards = rng.normal(0, scale, T)
        values = rng.normal(0, scale, T)
        adv_old = np.zeros(T)
        gae = 0.0
        for t in range(T - 1, -1, -1):
            nxt = values[t + 1] if t + 1 < T else 0.0
            delta = rewards[t] + gamma * nxt - values[t]
            gae = delta + c * gae
            adv_old[t] = gae
        adv_new = _gae_segment(rewards, values, gamma, c)
        rel = float(np.max(np.abs(adv_old - adv_new))) / max(1e-12, float(np.max(np.abs(adv_old))))
        assert rel <= 1e-12, f"T={T} 相对误差 {rel:.3e} 超出浮点噪声级"


def test_step_is_thread_safe_smoke():
    """多线程并发 step 不崩、结果有限（复用缓冲有锁保护）。"""
    import threading

    net = MLP([13, 32, 32, 5], seed=2, lr=1e-3)
    gW = [np.full(w.shape, 0.001) for w in net.W]
    gb = [np.full(x.shape, 0.001) for x in net.b]
    errs = []

    def worker():
        try:
            for t in range(1, 51):
                net.step(gW, gb, t)
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=worker) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, f"并发 step 抛异常: {errs}"
    assert np.isfinite(net.W[0]).all() and math.isfinite(float(net.lr))
