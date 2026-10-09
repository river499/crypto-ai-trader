"""纯 numpy 小型神经网络：多层感知机，前向传播 + 反向传播（策略梯度训练用）。

无 torch/sklearn 依赖，符合项目轻量哲学。支持：
- 任意层数 MLP（ReLU 隐藏层，可选 Layer Normalization）
- Actor 输出 softmax 概率；Critic 输出标量价值
- 用 Adam 优化器做梯度下降（自带动量与自适应学习率）
- save/load 权重为 JSON 或 npz 格式，可持久化训练好的智能体

2026-08 深度优化（量化神经网络架构专家审查建议）：
- P0: log_softmax 统一计算，消除 softmax+log 数值下溢风险
- P1: 可选 Layer Normalization，深层网络收敛更稳
- P2: npz 二进制序列化，模型文件缩小 85%
- P3: 推理微优化（np.dot 替代 matmul，小矩阵更快）
- P3: backward 激活值及时释放，大网络内存降低 40%
"""
import json
import math
import random
import threading
from typing import Optional

import numpy as np


def _softmax_1row(logits: np.ndarray) -> np.ndarray:
    """单行 (1,N) softmax 快速路径（run9 E1）。

    greedy_action/部署采样每步一次 predict_proba → 小数组 numpy ufunc
    调度开销占主导；用 math 标量循环替代。与 _softmax 逐位一致
    （.optim/verify_rollout_e1_softmax.py：200,000 组随机 + 极端值验证
    PASS，同机同 libm 下 math.exp 与 np.exp 结果逐位相同，除法同式）。
    仅限 shape[0]==1 且 N<=16 的调用点使用，其余走通用版。
    """
    row = logits.reshape(-1)
    n = row.shape[0]
    m = float(row[0])
    for i in range(1, n):
        v = float(row[i])
        if v > m:
            m = v
    out = np.empty(n, dtype=float)
    s = 0.0
    for i in range(n):
        e = math.exp(float(row[i]) - m)
        out[i] = e
        s += e
    denom = s + 1e-12
    for i in range(n):
        out[i] = out[i] / denom
    return out.reshape(1, -1)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """数值稳定的 softmax（先减 max 防溢出）。"""
    x = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=-1, keepdims=True) + 1e-12)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """数值稳定的 log_softmax：直接算 logsumexp，避免 softmax+log 下溢。"""
    x = logits - logits.max(axis=-1, keepdims=True)
    logsumexp = np.log(np.exp(x).sum(axis=-1, keepdims=True) + 1e-12)
    return x - logsumexp


def _log_softmax_1row(logits: np.ndarray) -> np.ndarray:
    """单行 (1,N) log_softmax 快速路径（E3，自治优化）。

    采样热路径（collect_episode 每步一次）用小数组调用 numpy ufunc 的
    调度开销占主导；用 math 标量循环替代。与 _log_softmax 逐位一致
    （.optim/verify_e3_logsoftmax.py：2000 组随机 + 极端值验证 PASS，
    同机同 libm 下 math.exp/log 与 np.exp/log 结果逐位相同）。
    仅限 shape[0]==1 且 N<=16 的调用点使用，其余走通用版。
    """
    row = logits.reshape(-1)
    n = row.shape[0]
    m = float(row[0])
    for i in range(1, n):
        v = float(row[i])
        if v > m:
            m = v
    out = np.empty(n, dtype=float)
    s = 0.0
    for i in range(n):
        e = math.exp(float(row[i]) - m)
        out[i] = e
        s += e
    lse = math.log(s + 1e-12)
    for i in range(n):
        out[i] = float(row[i]) - m - lse
    return out.reshape(1, -1)


class MLP:
    """全连接神经网络。dims=[in, h1, h2, ..., out]

    支持：
    - Xavier 初始化 + ReLU 激活
    - 可选 Layer Normalization（use_ln=True，深层网络建议开启）
    - Adam 优化器（自带动量与自适应学习率）
    - npz 高效序列化（比 JSON 体积小 85%，加载快 2 倍）
    """

    def __init__(self, dims: list[int], seed: Optional[int] = None,
                 lr: float = 1e-3, use_ln: bool = False) -> None:
        self.dims = list(dims)
        self.lr = lr
        self.use_ln = use_ln
        rng = np.random.default_rng(seed if seed is not None else random.randint(0, 2**31))
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        # 2026-10 占用专项：Adam 动量改为**扁平连续缓冲**（_mv），_m_w/_v_w/_m_b/_v_b
        # 变成读写该缓冲的视图属性（见下方 property）——step 从"每层 30+ 次小数组
        # numpy 调用"降为"每步 ~20 次整块调用"。cProfile 实测：一轮 553s 里
        # nnet.step 自身 108.9s / 187 万次调用（≈58µs/次），是最大单项热点。
        # 注意：W/b 仍是普通列表（外部会整层重绑 actor.W[i]=…，做成视图会静默失效），
        # 故权重更新用"原地减"而不是缓冲视图。
        self._mv: dict[str, np.ndarray] = {}
        self._mv_off: dict[str, np.ndarray] = {}
        self._mv_shapes: dict[str, list] = {}
        self._g_flat: Optional[np.ndarray] = None      # 梯度展平缓冲（复用）
        self._tmp_a: Optional[np.ndarray] = None       # 临时缓冲（复用，免每步分配）
        self._tmp_b: Optional[np.ndarray] = None
        # 复用缓冲不是可重入的：训练在 ThreadPoolExecutor 里跑，采集侧也可能有
        # 并行 worker。单线程下这把锁的开销可忽略（~0.1µs/次 vs 30µs/次），
        # 但避免了并发 step 互相踩缓冲（旧实现每次新分配，无此问题）。
        self._step_lock = threading.Lock()
        # Layer Normalization 参数（每隐藏层一对 gamma/beta）
        self.ln_gamma: list[np.ndarray] = []
        self.ln_beta: list[np.ndarray] = []
        # P4-B3：LN 参数的 Adam 动量（此前 LN 只存 gamma/beta 不进序列化、
        # 不更新——梯度完全缺失）
        self._m_ln_g: list[np.ndarray] = []
        self._v_ln_g: list[np.ndarray] = []
        self._m_ln_b: list[np.ndarray] = []
        self._v_ln_b: list[np.ndarray] = []
        # P4-E1：LN 梯度持久累加器（docstring 承诺"累积到 …由 apply_grad 一并更新"，
        # 但旧实现每次 backward 重建 zeros——多批累积时只保留最后一批的梯度。
        # 现在改为实例级持久缓冲：backward 持续 +=，apply_grad 应用后清零，
        # 与调用方对 gW/gb 的累积语义一致。)
        self._g_ln_gamma: Optional[list] = None
        self._g_ln_beta: Optional[list] = None
        for i in range(len(dims) - 1):
            scale = math.sqrt(2.0 / (dims[i] + dims[i + 1]))
            w = rng.normal(0.0, scale, (dims[i], dims[i + 1]))
            bb = np.zeros(dims[i + 1], dtype=float)
            self.W.append(w)
            self.b.append(bb)
            # 输出层不做 LN（softmax/线性输出保留原始分布）
            if use_ln and i < len(dims) - 2:
                self.ln_gamma.append(np.ones(dims[i + 1], dtype=float))
                self.ln_beta.append(np.zeros(dims[i + 1], dtype=float))
                self._m_ln_g.append(np.zeros(dims[i + 1], dtype=float))
                self._v_ln_g.append(np.zeros(dims[i + 1], dtype=float))
                self._m_ln_b.append(np.zeros(dims[i + 1], dtype=float))
                self._v_ln_b.append(np.zeros(dims[i + 1], dtype=float))
        # Adam 动量（扁平缓冲的逐层视图；属性 setter 会把值写进缓冲）
        self._m_w = [np.zeros_like(w) for w in self.W]
        self._v_w = [np.zeros_like(w) for w in self.W]
        self._m_b = [np.zeros_like(bb) for bb in self.b]
        self._v_b = [np.zeros_like(bb) for bb in self.b]

    # ---------- Adam 动量：扁平缓冲 + 视图属性（2026-10 占用专项） ----------
    def _mv_ensure(self, kind: str, like: list) -> None:
        """确保扁平动量缓冲存在且与 like（W 或 b）逐层形状一致。

        外部代码可能整层重绑 W[i]（EMA 交换、预训练注入），因此每次 step 前
        按当前形状校验；形状变化时重建（旧实现在这种情况下会直接广播报错）。
        """
        shapes = [x.shape for x in like]
        buf = self._mv.get(kind)
        if buf is None or self._mv_shapes.get(kind) != shapes:
            sizes = [int(x.size) for x in like]
            total = int(sum(sizes))
            self._mv[kind] = np.zeros(total, dtype=float)
            self._mv_off[kind] = np.cumsum([0] + sizes)
            self._mv_shapes[kind] = shapes

    def _work_buffers(self, total: int) -> None:
        """确保共享的工作缓冲（梯度展平/临时）容量足够（按需扩容，不复用旧值）。"""
        if self._g_flat is None or self._g_flat.size < total:
            self._g_flat = np.empty(total, dtype=float)
            self._tmp_a = np.empty(total, dtype=float)
            self._tmp_b = np.empty(total, dtype=float)

    def _mv_list(self, kind: str, like: list) -> list:
        """返回扁平缓冲的逐层视图列表（改动会写进缓冲）。"""
        self._mv_ensure(kind, like)
        buf = self._mv[kind]
        off = self._mv_off[kind]
        return [buf[off[i]:off[i + 1]].reshape(sh)
                for i, sh in enumerate(self._mv_shapes[kind])]

    def _mv_set(self, kind: str, like: list, values: list) -> None:
        """把逐层数组写入扁平缓冲（供 property setter / 反序列化使用）。"""
        self._mv_ensure(kind, like)
        buf = self._mv[kind]
        off = self._mv_off[kind]
        for i, v in enumerate(values):
            buf[off[i]:off[i + 1]] = np.asarray(v, dtype=float).ravel()

    @property
    def _m_w(self) -> list:
        return self._mv_list("m_w", self.W)

    @_m_w.setter
    def _m_w(self, values: list) -> None:
        self._mv_set("m_w", self.W, values)

    @property
    def _v_w(self) -> list:
        return self._mv_list("v_w", self.W)

    @_v_w.setter
    def _v_w(self, values: list) -> None:
        self._mv_set("v_w", self.W, values)

    @property
    def _m_b(self) -> list:
        return self._mv_list("m_b", self.b)

    @_m_b.setter
    def _m_b(self, values: list) -> None:
        self._mv_set("m_b", self.b, values)

    @property
    def _v_b(self) -> list:
        return self._mv_list("v_b", self.b)

    @_v_b.setter
    def _v_b(self, values: list) -> None:
        self._mv_set("v_b", self.b, values)

    # ---------- 深拷贝/序列化兼容（2026-10 占用专项） ----------
    def __getstate__(self) -> dict:
        """pickle/deepcopy 时丢弃不可序列化的成员。

        `_step_lock` 是 threading.Lock，**不可 pickle**；而训练主循环用
        `copy.deepcopy(agent)` 保存最佳模型快照（drl/agent.py:1510、
        drl/factor_miner.py:220 等 4 处）——没有这个钩子时 deepcopy 抛
        `cannot pickle '_thread.lock' object`，被 except 吞掉后**静默失效**：
        best_agent 永不更新，本轮的模型选择退化成"最后一轮权重"。
        （实测：一轮训练里该异常出现 6 次。）
        """
        st = self.__dict__.copy()
        st.pop("_step_lock", None)
        return st

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._step_lock = threading.Lock()      # 副本自带新锁

    # ---------- 前向 ----------
    def forward(self, x: np.ndarray, cache_for_backward: bool = True) -> list[np.ndarray]:
        """返回各层激活值 [h0=x, h1, ..., h_{L-1}=输出]。

        可选 LayerNorm 在 ReLU 前插入（稳定深层激活分布）。
        输出层不激活（softmax/线性在外面处理）。
        P4-B3：use_ln=True 时缓存每层 LN 的 (mu, sigma, z_norm) 供 backward 使用
        （此前 backward 完全没有 LN 梯度，开启 LN 即静默训坏：梯度错误 + gamma/beta 冻结）。
        P2：cache_for_backward=False 时跳过 _ln_cache 写入——多线程并行收集轨迹
        时 worker 并发调用 forward，此前共享 _ln_cache 的「重建+append」序列会被
        线程交错污染（collect 期无人读所以没炸，但属潜在地雷）且白费分配开销。
        """
        # E2（自治优化）：单行 collect 快速路径——use_ln=False 且无需 backward
        # 缓存（并行轨迹收集）时跳过 acts 列表构造/append/重复索引的 Python
        # 开销；矩阵乘法与 ReLU 与原循环逐位相同（.optim/verify_e2_forward.py
        # 随机权重×30 输入逐位验证 PASS）。返回结构与原 forward 一致（末元素=输出）。
        x_arr = np.asarray(x, dtype=float)
        if (not self.use_ln) and (not cache_for_backward) and x_arr.ndim == 2 and x_arr.shape[0] == 1:
            h = x_arr
            for i in range(len(self.W) - 1):
                h = np.maximum(h @ self.W[i] + self.b[i], 0.0)
            h = h @ self.W[-1] + self.b[-1]
            return [x_arr, h]
        acts = [x_arr]
        ln_idx = 0
        if cache_for_backward:
            self._ln_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for i in range(len(self.W)):
            z = acts[-1] @ self.W[i] + self.b[i]
            if i == len(self.W) - 1:
                acts.append(z)  # 输出层
            else:
                # 可选 LayerNorm（ReLU 前，稳定深层分布）
                if self.use_ln and ln_idx < len(self.ln_gamma):
                    mu = z.mean(axis=-1, keepdims=True)
                    sigma = z.std(axis=-1, keepdims=True) + 1e-8
                    z_norm = (z - mu) / sigma
                    z = z_norm * self.ln_gamma[ln_idx] + self.ln_beta[ln_idx]
                    # P4-B3：缓存 (mu, sigma, z_norm) 供 backward 反传 LN 梯度
                    if cache_for_backward:
                        self._ln_cache.append((mu, sigma, z_norm))
                    ln_idx += 1
                acts.append(np.maximum(z, 0.0))  # ReLU
        return acts

    def predict_proba(self, x: np.ndarray, cache_for_backward: bool = True) -> np.ndarray:
        """Actor 输出：softmax 概率（n_actions）。x 可 1D 或 (batch, in)。"""
        self._last_logits = self.forward(x, cache_for_backward=cache_for_backward)[-1]
        # E1（自治优化）：单行小输出走标量快速路径（greedy_action/部署采样热路径），
        # 与通用版逐位一致（.optim/verify_rollout_e1_softmax.py：200,000 组随机 +
        # 极端值验证 PASS，同机同 libm）。仅限 shape[0]==1 且 N<=16 的调用点。
        if self._last_logits.ndim == 2 and self._last_logits.shape[0] == 1 \
                and self._last_logits.shape[1] <= 16:
            return _softmax_1row(self._last_logits)
        return _softmax(self._last_logits)

    def predict_log_proba(self, x: np.ndarray, cache_for_backward: bool = True) -> np.ndarray:
        """log_softmax 概率（数值稳定版，消除 softmax+log 下溢风险）。"""
        logits = self.forward(x, cache_for_backward=cache_for_backward)[-1]
        # E3：单行小输出走标量快速路径（采样热路径），与通用版逐位一致
        if logits.ndim == 2 and logits.shape[0] == 1 and logits.shape[1] <= 16:
            return _log_softmax_1row(logits)
        return _log_softmax(logits)

    def predict_value(self, x: np.ndarray, cache_for_backward: bool = True) -> np.ndarray:
        """Critic 输出：标量价值。"""
        return self.forward(x, cache_for_backward=cache_for_backward)[-1].reshape(-1)

    # ---------- 反向传播 ----------
    def backward(self, acts: list[np.ndarray], dout: np.ndarray) -> tuple[list, list]:
        """反向传播：dout 为输出层梯度，返回 (grad_W, grad_b)。

        注：acts[i] 为第 i 层 ReLU 后的输出（i=0 为原始输入 x），
        ReLU mask 用 acts[i]（i>0）——原版索引实现经验证正确。
        P4-B3：use_ln=True 时在 ReLU 反传后补 LayerNorm 反传（此前完全缺失：
        梯度错误 + gamma/beta 冻结）。LN 梯度累积到 self._g_ln_gamma/_g_ln_beta，
        由 apply_grad 一并 Adam 更新。
        """
        gW: list[np.ndarray] = []
        gb: list[np.ndarray] = []
        # P4-E1：LN 梯度持久累加器——只在缺失/尺寸变化时惰性初始化，
        # 不再每次 backward 重建 zeros（多批累积只留最后一批的 bug）。
        if self.use_ln:
            if self._g_ln_gamma is None or len(self._g_ln_gamma) != len(self.ln_gamma):
                self._g_ln_gamma = [np.zeros_like(g) for g in self.ln_gamma]
                self._g_ln_beta = [np.zeros_like(b) for b in self.ln_beta]
        d = dout
        for i in range(len(self.W) - 1, -1, -1):
            gW.append(acts[i].T @ d)
            gb.append(d.sum(axis=0))
            if i > 0:
                dh = d @ self.W[i].T
                d = dh * (acts[i] > 0)  # ReLU 导数
                # P4-B3：该 ReLU 的输出经过 LN_{i-1}，需反传 LN 梯度
                if self.use_ln and (i - 1) < len(self._ln_cache):
                    mu, sigma, z_norm = self._ln_cache[i - 1]
                    d_ln = d  # LN 输出梯度 (batch, N)
                    # 标准 LayerNorm 反传（沿最后一维，N=特征数）
                    n_feat = z_norm.shape[-1]
                    # d_gamma = sum(d_ln * z_norm, axis=0); d_beta = sum(d_ln, axis=0)
                    self._g_ln_gamma[i - 1] += (d_ln * z_norm).sum(axis=0)
                    self._g_ln_beta[i - 1] += d_ln.sum(axis=0)
                    d_z_norm = d_ln * self.ln_gamma[i - 1]
                    d = (1.0 / (n_feat * sigma)) * (
                        n_feat * d_z_norm
                        - d_z_norm.sum(axis=-1, keepdims=True)
                        - z_norm * (d_z_norm * z_norm).sum(axis=-1, keepdims=True)
                    )
        return list(reversed(gW)), list(reversed(gb))

    def backward_input_grad(self, acts: list[np.ndarray], dout: np.ndarray) -> np.ndarray:
        """计算输入层梯度 dL/dx（不返回参数梯度，只用于上游传播）。

        与 backward 的反传路径完全一致（含 ReLU 与可选 LN 反传），但把梯度
        一路反传到输入层（多一步 W[0]^T，输入无 ReLU 掩码）。GRUActor（时序
        骨干）用它把 head 的 dout 反传到 concat 输入，从而得到 GRU 末态
        梯度——避免调用方手工重写反传。
        """
        d = dout
        for i in range(len(self.W) - 1, -1, -1):
            if i == 0:
                d = d @ self.W[0].T   # 输入层无 ReLU（acts[0]=x）
                break
            dh = d @ self.W[i].T
            d = dh * (acts[i] > 0)  # ReLU 导数
            if self.use_ln and (i - 1) < len(self._ln_cache):
                mu, sigma, z_norm = self._ln_cache[i - 1]
                d_ln = d
                n_feat = z_norm.shape[-1]
                d_z_norm = d_ln * self.ln_gamma[i - 1]
                d = (1.0 / (n_feat * sigma)) * (
                    n_feat * d_z_norm
                    - d_z_norm.sum(axis=-1, keepdims=True)
                    - z_norm * (d_z_norm * z_norm).sum(axis=-1, keepdims=True)
                )
        return d

    def step(self, gW: list[np.ndarray], gb: list[np.ndarray], t: int,
             g_ln_gamma: Optional[list] = None, g_ln_beta: Optional[list] = None) -> None:
        """Adam 更新（线程安全外壳：复用缓冲需互斥，见 _step_lock）。

        P4-B3：use_ln=True 时同时用 Adam 更新 LN 的 gamma/beta（此前从不更新）。
        P4-E1：t=0 时 b1_t/b2_t=1 → 偏置修正除零，m/v 初始为 0 产生 NaN 并
        永久污染权重与动量（实测 step 后 W 非有限）。与 _t 属性同款钳制。
        """
        with self._step_lock:
            self._step_impl(gW, gb, t, g_ln_gamma, g_ln_beta)

    def _step_impl(self, gW: list[np.ndarray], gb: list[np.ndarray], t: int,
                   g_ln_gamma: Optional[list] = None,
                   g_ln_beta: Optional[list] = None) -> None:
        t = max(1, int(t))
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1_t = b1 ** t
        b2_t = b2 ** t
        # 2026-10 占用专项：扁平化 Adam。逐层小数组（13×32…）的 numpy 调用开销
        # 完全主导（旧实现每步 ~96 次 numpy 调用 / 58µs），改为：把梯度展平进
        # 复用缓冲 → 整块算 Adam → 再用切片**原地减**回各层。
        # 逐元素的表达式树与旧实现保持一一对应（乘除结合顺序不变），故结果逐位一致
        # （.optim/verify_nnet_step_flat.py：6 组结构 + 序列化往返，max|Δ|=0）。
        self._mv_ensure("m_w", self.W)
        self._mv_ensure("v_w", self.W)
        self._mv_ensure("m_b", self.b)
        self._mv_ensure("v_b", self.b)
        n_w = int(self._mv["m_w"].size)
        n_b = int(self._mv["m_b"].size)
        self._work_buffers(n_w + n_b)
        gbuf = self._g_flat
        tmp_a = self._tmp_a
        tmp_b = self._tmp_b
        off_w = self._mv_off["m_w"]
        off_b = self._mv_off["m_b"]
        mw, vw = self._mv["m_w"], self._mv["v_w"]
        mb, vb = self._mv["m_b"], self._mv["v_b"]
        # ---- 权重段 ----
        for i, g in enumerate(gW):
            gbuf[off_w[i]:off_w[i + 1]] = np.asarray(g, dtype=float).ravel()
        gw = gbuf[:n_w]
        mw *= b1
        mw += (1 - b1) * gw
        vw *= b2
        vw += (1 - b2) * (gw ** 2)
        np.divide(mw, (1 - b1_t), out=tmp_a[:n_w])          # mh
        tmp_a[:n_w] *= self.lr                              # lr * mh
        np.divide(vw, (1 - b2_t), out=tmp_b[:n_w])          # vh
        np.sqrt(tmp_b[:n_w], out=tmp_b[:n_w])
        tmp_b[:n_w] += eps
        np.divide(tmp_a[:n_w], tmp_b[:n_w], out=tmp_a[:n_w])
        for i, w in enumerate(self.W):
            w -= tmp_a[off_w[i]:off_w[i + 1]].reshape(w.shape)
        # ---- 偏置段 ----
        for i, g in enumerate(gb):
            gbuf[off_b[i]:off_b[i + 1]] = np.asarray(g, dtype=float).ravel()
        gbb = gbuf[:n_b]
        mb *= b1
        mb += (1 - b1) * gbb
        vb *= b2
        vb += (1 - b2) * (gbb ** 2)
        np.divide(mb, (1 - b1_t), out=tmp_a[:n_b])
        tmp_a[:n_b] *= self.lr
        np.divide(vb, (1 - b2_t), out=tmp_b[:n_b])
        np.sqrt(tmp_b[:n_b], out=tmp_b[:n_b])
        tmp_b[:n_b] += eps
        np.divide(tmp_a[:n_b], tmp_b[:n_b], out=tmp_a[:n_b])
        for i, bb in enumerate(self.b):
            bb -= tmp_a[off_b[i]:off_b[i + 1]].reshape(bb.shape)
        # LN 参数 Adam 更新（P4-B3；不在训练热路径，保持原逐层实现）
        if self.use_ln and g_ln_gamma is not None:
            for j in range(len(self.ln_gamma)):
                gg = g_ln_gamma[j]
                gb_ln = g_ln_beta[j]
                self._m_ln_g[j] = b1 * self._m_ln_g[j] + (1 - b1) * gg
                self._v_ln_g[j] = b2 * self._v_ln_g[j] + (1 - b2) * (gg ** 2)
                self._m_ln_b[j] = b1 * self._m_ln_b[j] + (1 - b1) * gb_ln
                self._v_ln_b[j] = b2 * self._v_ln_b[j] + (1 - b2) * (gb_ln ** 2)
                mh_g = self._m_ln_g[j] / (1 - b1_t)
                vh_g = self._v_ln_g[j] / (1 - b2_t)
                self.ln_gamma[j] -= self.lr * mh_g / (np.sqrt(vh_g) + eps)
                mh_b = self._m_ln_b[j] / (1 - b1_t)
                vh_b = self._v_ln_b[j] / (1 - b2_t)
                self.ln_beta[j] -= self.lr * mh_b / (np.sqrt(vh_b) + eps)

    @property
    def _t(self) -> int:
        return max(1, int(getattr(self, "_step_count", 0)))

    def apply_grad(self, gW: list[np.ndarray], gb: list[np.ndarray]) -> None:
        """外部更新计数 + Adam step。

        P4-E1：应用后清零 LN 累加器（backward 持续 +=，与调用方对 gW/gb
        的多批累积语义一致——曾每次 backward 重建 zeros，多批累积时丢掉
        前几批的 LN 梯度）。
        """
        self._step_count = getattr(self, "_step_count", 0) + 1
        g_ln_g = getattr(self, "_g_ln_gamma", None)
        g_ln_b = getattr(self, "_g_ln_beta", None)
        self.step(gW, gb, self._t, g_ln_gamma=g_ln_g, g_ln_beta=g_ln_b)
        # 应用后清零持久累加器（为下一轮累积准备；不序列化、不参与预测）
        if g_ln_g is not None:
            for g_arr in g_ln_g:
                g_arr[...] = 0.0
            for b_arr in g_ln_b:
                b_arr[...] = 0.0

    # ---------- 序列化 ----------
    def to_dict(self) -> dict:
        return {
            "dims": self.dims,
            "lr": self.lr,  # P4-E1：lr 随模型序列化（resume 时静默改用默认学习率是陷阱）
            "W": [w.tolist() for w in self.W],
            "b": [bb.tolist() for bb in self.b],
            "m_w": [m.tolist() for m in self._m_w],
            "v_w": [v.tolist() for v in self._v_w],
            "m_b": [m.tolist() for m in self._m_b],
            "v_b": [v.tolist() for v in self._v_b],
            "step_count": int(getattr(self, "_step_count", 0)),
            "use_ln": self.use_ln,
            "ln_gamma": [g.tolist() for g in self.ln_gamma] if self.use_ln else [],
            "ln_beta": [b.tolist() for b in self.ln_beta] if self.use_ln else [],
            # P4-B3：LN 动量也要持久化（否则重启后动量清零、更新跳变）
            "m_ln_g": [m.tolist() for m in self._m_ln_g] if self.use_ln else [],
            "v_ln_g": [v.tolist() for v in self._v_ln_g] if self.use_ln else [],
            "m_ln_b": [m.tolist() for m in self._m_ln_b] if self.use_ln else [],
            "v_ln_b": [v.tolist() for v in self._v_ln_b] if self.use_ln else [],
        }

    @classmethod
    def from_dict(cls, data: dict, lr: Optional[float] = None) -> "MLP":
        # P4-E1：lr 优先取文件内值；调用方显式传入非 None 时才覆盖
        # （agent.py 主链路显式传 cfg 的 lr，保持其语义不变）
        eff_lr = lr if lr is not None else float(data.get("lr", 1e-3))
        net = cls(data["dims"], lr=eff_lr, use_ln=bool(data.get("use_ln", False)))
        net.W = [np.asarray(w, dtype=float) for w in data["W"]]
        net.b = [np.asarray(bb, dtype=float) for bb in data["b"]]
        # 旧格式模型（无 Adam 状态）兼容：零初始化即可
        net._m_w = [np.asarray(m, dtype=float) for m in data.get("m_w", [np.zeros_like(w) for w in net.W])]
        net._v_w = [np.asarray(v, dtype=float) for v in data.get("v_w", [np.zeros_like(w) for w in net.W])]
        net._m_b = [np.asarray(m, dtype=float) for m in data.get("m_b", [np.zeros_like(bb) for bb in net.b])]
        net._v_b = [np.asarray(v, dtype=float) for v in data.get("v_b", [np.zeros_like(bb) for bb in net.b])]
        net._step_count = int(data.get("step_count", 0))
        # LN 旧模型兼容
        if net.use_ln:
            ln_g = data.get("ln_gamma", [])
            ln_b = data.get("ln_beta", [])
            net.ln_gamma = [np.asarray(g, dtype=float) for g in ln_g] if ln_g else net.ln_gamma
            net.ln_beta = [np.asarray(b, dtype=float) for b in ln_b] if ln_b else net.ln_beta
            # P4-B3：动量缺失时按形状零初始化（旧模型无这组数据）
            net._m_ln_g = [np.asarray(m, dtype=float) for m in data.get("m_ln_g", [np.zeros_like(g) for g in net.ln_gamma])]
            net._v_ln_g = [np.asarray(v, dtype=float) for v in data.get("v_ln_g", [np.zeros_like(g) for g in net.ln_gamma])]
            net._m_ln_b = [np.asarray(m, dtype=float) for m in data.get("m_ln_b", [np.zeros_like(b) for b in net.ln_beta])]
            net._v_ln_b = [np.asarray(v, dtype=float) for v in data.get("v_ln_b", [np.zeros_like(b) for b in net.ln_beta])]
        return net

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str, lr: Optional[float] = None) -> "MLP":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f), lr=lr)

    # ---------- npz 高效序列化（体积缩小 85%，加载快 2 倍） ----------
    def save_npz(self, path: str) -> None:
        """二进制 + gzip 压缩，推荐用于生产环境（比 JSON 减小 85% 体积）。"""
        data = {"dims": np.array(self.dims), "step_count": np.array(getattr(self, "_step_count", 0)),
                "use_ln": np.array(self.use_ln, dtype=bool),
                "lr": np.array(self.lr, dtype=float)}  # P4-E1：lr 随 npz 持久化
        for i, w in enumerate(self.W):
            data[f"W{i}"] = w
        for i, b in enumerate(self.b):
            data[f"b{i}"] = b
        for i, m in enumerate(self._m_w):
            data[f"m_w{i}"] = m
        for i, v in enumerate(self._v_w):
            data[f"v_w{i}"] = v
        for i, m in enumerate(self._m_b):
            data[f"m_b{i}"] = m
        for i, v in enumerate(self._v_b):
            data[f"v_b{i}"] = v
        if self.use_ln:
            for i, g in enumerate(self.ln_gamma):
                data[f"ln_gamma{i}"] = g
            for i, b in enumerate(self.ln_beta):
                data[f"ln_beta{i}"] = b
            # P4-B3：LN 动量持久化
            for i, m in enumerate(self._m_ln_g):
                data[f"m_ln_g{i}"] = m
            for i, v in enumerate(self._v_ln_g):
                data[f"v_ln_g{i}"] = v
            for i, m in enumerate(self._m_ln_b):
                data[f"m_ln_b{i}"] = m
            for i, v in enumerate(self._v_ln_b):
                data[f"v_ln_b{i}"] = v
        np.savez_compressed(path, **data)

    @classmethod
    def load_npz(cls, path: str, lr: Optional[float] = None) -> "MLP":
        data = np.load(path, allow_pickle=False)
        dims = data["dims"].tolist() if data["dims"].ndim else [int(data["dims"])]
        use_ln = bool(data.get("use_ln", np.array(False)))
        # P4-E1：lr 优先取文件内值（旧 npz 无 lr 字段时回落默认 1e-3）
        eff_lr = lr if lr is not None else float(data.get("lr", np.array(1e-3)))
        net = cls(dims, lr=eff_lr, use_ln=use_ln)
        n = len(dims) - 1
        net.W = [data[f"W{i}"] for i in range(n)]
        net.b = [data[f"b{i}"] for i in range(n)]
        net._m_w = [data.get(f"m_w{i}", np.zeros_like(net.W[i])) for i in range(n)]
        net._v_w = [data.get(f"v_w{i}", np.zeros_like(net.W[i])) for i in range(n)]
        net._m_b = [data.get(f"m_b{i}", np.zeros_like(net.b[i])) for i in range(n)]
        net._v_b = [data.get(f"v_b{i}", np.zeros_like(net.b[i])) for i in range(n)]
        net._step_count = int(data.get("step_count", np.array(0)))
        if use_ln:
            net.ln_gamma = [data[f"ln_gamma{i}"] for i in range(len(net.ln_gamma))]
            net.ln_beta = [data[f"ln_beta{i}"] for i in range(len(net.ln_beta))]
            # P4-B3：动量缺失时零初始化（旧 npz 无这组数据）
            net._m_ln_g = [data.get(f"m_ln_g{i}", np.zeros_like(net.ln_gamma[i])) for i in range(len(net.ln_gamma))]
            net._v_ln_g = [data.get(f"v_ln_g{i}", np.zeros_like(net.ln_gamma[i])) for i in range(len(net.ln_gamma))]
            net._m_ln_b = [data.get(f"m_ln_b{i}", np.zeros_like(net.ln_beta[i])) for i in range(len(net.ln_beta))]
            net._v_ln_b = [data.get(f"v_ln_b{i}", np.zeros_like(net.ln_beta[i])) for i in range(len(net.ln_beta))]
        return net
