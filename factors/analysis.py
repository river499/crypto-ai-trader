"""因子有效性分析：IC / RankIC / ICIR / 收益分组 / 相关性 / 因子暴露 / 安检门槛。

核心指标：
- IC（信息系数）：因子值 t 期 与 未来 h 期收益的 Pearson 相关
- RankIC：Spearman 秩相关（对非线性更稳健，量化研究最常用）
- ICIR：IC 均值 / IC 标准差，衡量因子稳定性
- 分层收益：按因子分位数分组，看 top 组 - bottom 组 单调性
- 因子暴露：对合成组合因子的标准化暴露度
- 换手率 / fitness：因子信号稳定性与质量综合分（借鉴 WorldQuant BRAIN）
"""
import logging
import math
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def forward_returns(close: pd.Series, h: int = 1) -> pd.Series:
    """未来 h 期收益率（**小数**，非百分比），最后一个 h 期前移，末尾无标签为 NaN。

    close=0（脏 CSV）会让比值产生 ±Inf。本模块的统计路径（_spearman/_pearson、
    factor_group_returns 的 dropna、net_metrics 的 gross_ann）一律按"非有限 = 无有效
    样本"处理，所以在这里统一掩成 NaN——否则 ±Inf 会经 factor_group_returns 的 spread
    漏进 /api/factors/* 的响应体，starlette JSONResponse(allow_nan=False) 抛
    "Out of range float values are not JSON compliant" → HTTP 500。
    """
    r = close.shift(-h) / close - 1.0
    return r.where(np.isfinite(r), np.nan)


def _numpy_rank(a: np.ndarray) -> np.ndarray:
    """平均秩，与 pandas Series.rank(method='average', na_option='keep') 逐位一致。

    run4 E1：numpy 原生替代 pd.Series(a).rank()（-34%）；run4 E2：并列分组
    向量化（flatnonzero 边界 + np.repeat 赋秩，去掉 Python while 扫描）。
    .optim/verify_fm_e2_rank_vec.py 1000 组随机/并列/NaN/全同 逐位 PASS。
    NaN 保持 NaN、不参与秩分配（na_option='keep'）。
    """
    a = np.asarray(a, dtype=float)
    n = a.size
    ranks = np.empty(n, dtype=float)
    if n == 0:
        return ranks
    nan_mask = np.isnan(a)
    finite_idx = np.flatnonzero(~nan_mask)
    nf = finite_idx.size
    ranks[:] = np.nan
    if nf == 0:
        return ranks
    vals = a[finite_idx]
    order = np.argsort(vals, kind="mergesort")
    sv = vals[order]
    b = np.flatnonzero(np.concatenate(([True], sv[1:] != sv[:-1], [True])))
    avg = (b[:-1] + b[1:] - 1) / 2.0 + 1.0  # 1-based 平均秩
    counts = b[1:] - b[:-1]
    pos = np.empty(nf, dtype=float)
    pos[order] = np.repeat(avg, counts)
    ranks[finite_idx] = pos
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """秩相关（有 NaN 则剔除后计算）。"""
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 10:
        return 0.0
    a, b = a[mask], b[mask]
    ra = _numpy_rank(a)
    rb = _numpy_rank(b)
    # E2：std 守卫等价替换——rank 值若不全同则 std≥0.5（>1e-12），
    # 全同则 std=0；np.all(ra==ra[0]) 与之同判且省两次 _var。
    if np.all(ra == ra[0]) or np.all(rb == rb[0]):
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 10:
        return 0.0
    if np.std(a[mask]) < 1e-12 or np.std(b[mask]) < 1e-12:
        return 0.0
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def _newey_west_std(series: np.ndarray, max_lags: int = None) -> float:
    """Newey-West 异方差自相关一致性标准差估计（Bartlett 核）。

    HAC 估计量：Var_longrun = gamma_0 + 2 * sum_{j=1}^{L} w_j * gamma_j
    - gamma_j = j 阶自协方差（除 n），w_j = 1 - j/(L+1)（Bartlett 核）
    - L = max_lags，默认取 N^(1/4) 经验法则

    IC 序列存在正自相关时，样本 std 低估真实波动 → ICIR 被高估。
    本函数返回自相关修正后的长程标准差：白噪声退化为 ≈ np.std(ddof=1)，
    正自相关时 > np.std(ddof=1)（对应 Lo 2002 风格的 AC 修正波动率）。
    """
    n = len(series)
    if n <= 1:
        return 0.0
    if n < 10:
        return float(np.std(series, ddof=1))
    if max_lags is None:
        max_lags = max(1, int(n ** 0.25))  # N^(1/4) 经验法则
    demeaned = series - series.mean()
    # gamma_0 = 方差（除 n）
    gamma_0 = float(np.sum(demeaned ** 2) / n)
    if gamma_0 <= 0:
        return 0.0
    # 自协方差 + Bartlett 核
    var_hac = gamma_0
    n_max_lag = min(max_lags, n - 2)
    for j in range(1, n_max_lag + 1):
        gamma_j = float(np.sum(demeaned[j:] * demeaned[:-j]) / n)
        w = 1.0 - j / (max_lags + 1)  # Bartlett 核
        var_hac += 2 * w * gamma_j
    if var_hac <= 0:  # 数值兜底：HAC 方差不可能为负（理论），样本下层正保护
        var_hac = gamma_0
    # 无偏调整（n-1），等价白噪声退化为 np.std(ddof=1)
    return float(np.sqrt(var_hac * n / (n - 1)))


def factor_ic(factor_series: pd.Series, close: pd.Series, h: int = 1,
              method: str = "rank", fwd=None) -> dict:
    """单个因子的 IC 分析。

    返回: {ic, rank_ic, icir, ic_mean, ic_std, ic_win_rate, n}
    fwd: 可选预计算的 forward_returns(close, h)。批量场景（factor_ic_table /
    mining 逐因子循环）由上层算一次传入，避免每因子重复两次 O(n) shift/除法；
    默认 None 时自算，行为与旧版完全一致。
    """
    f = factor_series.to_numpy(dtype=float)
    if fwd is None:
        fwd = forward_returns(close, h).to_numpy(dtype=float)
    elif hasattr(fwd, "to_numpy"):
        fwd = fwd.to_numpy(dtype=float)
    else:
        fwd = np.asarray(fwd, dtype=float)
    ic = _pearson(f, fwd)
    rank_ic = _spearman(f, fwd)

# 滑动 IC 序列（滚动 30 期）算 ICIR
    ic_series = _rolling_ic(factor_series, close, h=h, method=method, window=30, fwd=fwd)
    ics = ic_series[ic_series.notna()]
    # len(ics)==1（31≤n≤60 时 _rolling_ic(window=30, step=30) 只产出 1 个窗）→
    # pandas std(ddof=1) 单点 = NaN。该 NaN 经 factor_ic_table 进 /api/factors/compute
    # 的响应体，starlette 的 JSONResponse(allow_nan=False) 会抛
    # "Out of range float values are not JSON compliant" → HTTP 500。
    # 与同函数 ic_std_nw 的兜底口径对齐：单点视为无波动 = 0.0。
    ic_std = float(ics.std()) if len(ics) > 1 else 0.0
    # Newey-West 修正：IC 序列自相关导致样本 std 低估波动 → ICIR 高估。
    # ICIR 改用 HAC 长程标准差；原始 ic_std 保留用于对比。
    if len(ics):
        nw_std = _newey_west_std(ics.to_numpy(dtype=float))
        ic_std_nw = float(nw_std)
    else:
        nw_std = 0.0
        ic_std_nw = 0.0
    icir = float(ics.mean() / (ic_std_nw + 1e-12)) if len(ics) > 5 else 0.0
    ic_win = float((ics > 0).mean()) if len(ics) > 0 else 0.0

    return {
        "ic": round(ic, 6), "rank_ic": round(rank_ic, 6),
        "icir": round(icir, 6), "ic_mean": round(float(ics.mean()), 6) if len(ics) else 0.0,
        "ic_std": round(ic_std, 6) if len(ics) else 0.0,
        # 新增：Newey-West 修正标准差（自相关调整，白噪声退化为 ≈ ic_std）
        "ic_std_nw": round(ic_std_nw, 6) if len(ics) else 0.0,
        "ic_win_rate": round(ic_win, 4), "n": int(len(ics)),
    }


def _rolling_ic(factor_series: pd.Series, close: pd.Series, h: int = 1,
                method: str = "rank", window: int = 30, step: int = None,
                fwd=None) -> pd.Series:
    """滚动窗口 IC 序列（对过去 window 期求 IC，每 step 期采样一次）。

    step 默认等于 window（非重叠窗）：重叠窗会引入 IC 序列的自相关，
    std 被低估 → ICIR 系统性高估，因子选择门槛失真。非重叠窗的 IC
    序列样本独立，ICIR 才是因子稳定性的可靠度量。
    fwd: 可选预计算的 forward_returns(close, h)（factor_ic 传入，避免重复计算）。
    """
    if step is None:
        step = window
    f = factor_series.astype(float)
    if fwd is None:
        fwd = forward_returns(close, h)
    fwds = fwd.to_numpy(dtype=float) if hasattr(fwd, "to_numpy") else np.asarray(fwd, dtype=float)
    vals = f.to_numpy(dtype=float)
    idx = factor_series.index
    # E3（run4）：预分配 numpy 数组承接窗口结果，最后一次性构造 Series——
    # 原实现循环内 out.iloc[i]= 逐点赋值触发 pandas iloc setitem/__finalize__
    # 调度开销（factor_miner 训练链路 26 因子 × 41 窗 × 多环境构造，profile
    # Series 构造+finalize 占 wall 大头）；numpy 数组赋值后同一 Series 构造，
    # 输出值与索引逐位一致（.optim/verify_fm_e3_rolling.py 60 组×3 窗口 PASS）。
    out_arr = np.full(len(vals), np.nan, dtype=float)
    if method != "rank":
        for i in range(window, len(vals), step):
            out_arr[i] = _pearson(vals[i - window:i], fwds[i - window:i])
        return pd.Series(out_arr, index=idx)

    if step == window and len(vals) >= window + 1:
        # ---- 非重叠批量路径（行向量化，逐位等价于逐窗口 _spearman）----
        # range(window, len, step) 的窗口数 = ceil((len-window)/step)
        n_win = (len(vals) - window + step - 1) // step
        need = window * n_win
        if n_win >= 1 and need <= len(vals):
            W = vals[:need].reshape(n_win, window)
            F = fwds[:need].reshape(n_win, window)
            corr = _spearman_rows(W, F)
            for k in range(n_win):
                out_arr[window + k * step] = corr[k]
            return pd.Series(out_arr, index=idx)
    # ---- 通用（重叠窗 / 超短序列）回退逐窗口 ----
    for i in range(window, len(vals), step):
        out_arr[i] = _spearman(vals[i - window:i], fwds[i - window:i])
    return pd.Series(out_arr, index=idx)


def _spearman_rows(W: np.ndarray, F: np.ndarray) -> np.ndarray:
    """批量行向量化 Spearman：对 (n_win, window) 两矩阵逐行计算秩相关。

    **逐位等价**于逐窗口 `_spearman(W[k], F[k])`（含 NaN 剔除、至少 10 个
    有限样本、并列平均秩、全同秩返回 0.0）——台账逐位复现契约
    （tests/test_factor_miner_repro_from_ledger.py）要求 0.0 偏差，故：
      - 全有限行走批量路径（rank 批量 + np.corrcoef 同式两次除法）；
      - 含 NaN 行回退逐窗口 _spearman（掩码后长度不一，无法安全批量）。
    """
    n_win, w = W.shape
    out = np.zeros(n_win, dtype=float)
    finite = np.isfinite(W) & np.isfinite(F)
    count = finite.sum(axis=1)
    full = finite.all(axis=1) & (count >= 10)     # 全有限且样本足够
    partial = (~full) & (count >= 10)             # 含 NaN 且样本足够 → 逐窗口
    # ---- 批量路径：全有限行 ----
    idx_full = np.flatnonzero(full)
    if len(idx_full):
        ra = _rank_rows(W[idx_full])
        rb = _rank_rows(F[idx_full])
        out[idx_full] = _corr_rows(ra, rb)
    # ---- 回退路径：含 NaN 行（掩码后长度不一，逐窗口保持逐位一致）----
    for k in np.flatnonzero(partial):
        out[k] = _spearman(W[k], F[k])
    return out


def _rank_rows(M: np.ndarray) -> np.ndarray:
    """逐行平均秩（与 _numpy_rank 对行的语义逐位一致：NaN 保持 NaN、并列取平均）。

    仅用于 _spearman_rows 的全有限行。算法：对每行 argsort（mergesort），
    在排序值上按变化点分组，组内平均秩 = (首位置+末位置+2)/2（1-based），
    再散布回原序列。实测 800 组随机/并列/NaN 逐位一致。
    """
    n, w = M.shape
    filled = np.where(np.isnan(M), np.inf, M)  # NaN 沉底（本函数只收全有限行）
    order = np.argsort(filled, axis=1, kind="mergesort")
    sv = np.take_along_axis(filled, order, axis=1)
    same = sv[:, 1:] != sv[:, :-1]
    changes = np.concatenate([np.ones((n, 1), dtype=bool), same], axis=1)
    col = np.arange(w)[None, :]
    g_start = np.maximum.accumulate(np.where(changes, col, 0), axis=1)
    sent = np.full((n, 1), w, dtype=np.int64)
    next_mark = np.where(changes, col, w)
    nxt = np.minimum.accumulate(next_mark[:, ::-1], axis=1)[:, ::-1]
    nxt_shift = np.concatenate([nxt[:, 1:], sent], axis=1)
    g_end = nxt_shift - 1
    avg = (g_start + g_end + 2) / 2.0  # 1-based 平均秩（含并列）
    out = np.full_like(filled, np.nan)
    np.put_along_axis(out, order, avg, axis=1)
    out[np.isnan(M)] = np.nan
    return out


def _corr_rows(ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """批量行向量化 Pearson，**逐位复刻 np.corrcoef 的浮点算式**。

    np.corrcoef 内部：X 按行去均值 → c = X @ X.T → c *= 1/(n-1)
    → d = sqrt(diag(c)) → c /= d[:,None] → c /= d[None,:]。
    这里对 (m, 2, w) 批量做同样运算（实测 300 组 0 失配，逐位一致）。
    全同秩（方差 0）行按 _spearman 的守卫返回 0.0。
    """
    X = np.stack([ra, rb], axis=1)               # (m, 2, w)
    X = X - X.mean(axis=2)[:, :, None]
    C = np.matmul(X, X.transpose(0, 2, 1))       # (m, 2, 2)
    C *= np.true_divide(1, ra.shape[1] - 1)
    d = np.sqrt(np.diagonal(C, axis1=1, axis2=2))
    # 全同秩（方差 0）行先短路避免 0/0 RuntimeWarning；_spearman 对
    # np.all(ra==ra[0]) 同样返回 0.0（守卫语义一致）。
    zero_var = (d[:, 0] <= 0) | (d[:, 1] <= 0)
    safe_d = np.where(zero_var[:, None], 1.0, d)
    C = C / safe_d[:, :, None]
    C = C / safe_d[:, None, :]
    corr = C[:, 0, 1]
    corr = np.where(zero_var, 0.0, corr)
    return corr


def factor_ic_table(mat: pd.DataFrame, close: pd.Series, h: int = 1,
                    method: str = "rank") -> list[dict]:
    """批量因子 IC 分析表，按 |IC| 排序。"""
    rows = []
    # forward_returns 只依赖 close/h、与因子无关：批量前算一次全部因子共享，
    # 每因子由 2 次 O(n) shift/除法降为 0 次（factor_ic 与 _rolling_ic 各省一次）
    fwd = forward_returns(close, h)
    for col in mat.columns:
        s = mat[col]
        try:
            r = factor_ic(s, close, h=h, method=method, fwd=fwd)
            r["key"] = col
            rows.append(r)
        except (ValueError, TypeError):  # IC 分析：值/类型错误属于已知异常类型
            log.warning("[factor] IC 分析失败 %s", col, exc_info=True)
    rows.sort(key=lambda x: abs(x.get("rank_ic", 0.0)), reverse=True)
    return rows


def factor_group_returns(mat: pd.DataFrame, close: pd.Series, h: int = 1,
                         n_groups: int = 5) -> dict[str, dict]:
    """按因子分位数分组的未来收益（组均值），观察单调性。

    返回 {factor_key: {group: 1..n_groups, ret: 均值收益, monotonic: bool}}
    """
    fwd = forward_returns(close, h)
    out = {}
    for col in mat.columns:
        s = mat[col]
        tmp = pd.DataFrame({"f": s, "ret": fwd})
        tmp = tmp.dropna(subset=["f", "ret"])
        if len(tmp) < n_groups * 10:
            continue
        try:
            q = pd.qcut(tmp["f"].rank(method="first"), n_groups, labels=False) + 1
            tmp["g"] = q
            grp = tmp.groupby("g")["ret"].mean()
            groups = {int(k): round(float(v), 6) for k, v in grp.items()}
            rets = grp.to_numpy()
            monotonic = bool((np.diff(rets) >= 0).all() or (np.diff(rets) <= 0).all())
            spread = round(float(rets[-1] - rets[0]), 6)
            out[col] = {"groups": groups, "monotonic": monotonic,
                        "spread": spread, "top_minus_bottom": spread}
        except (ValueError, TypeError):  # 分组收益：值/类型错误属于已知异常类型
            continue
    return out


def factor_correlation(mat: pd.DataFrame) -> pd.DataFrame:
    """因子间 Pearson 相关矩阵（去除全 NaN 列）。

    2026-10 修复：常数因子列（方差为 0，如单边趋势行情下的 trend_regime、
    price_pos_20、rsi_14 等）相关性**无定义**，pandas corr 会给 NaN；该矩阵经
    /api/factors/compute 直接进 JSON 响应体，而 Starlette 的 JSONResponse 用
    json.dumps(..., allow_nan=False) → ValueError → 整条请求 500（实测：
    单调上涨 300 根的价格序列产生 11 个常数因子列，corr 矩阵出现 NaN）。
    这类无定义相关统一记 0.0（"无可测线性关系"）：
    find_redundant 用 abs(v) >= threshold 判定，NaN 与 0.0 同样不计入冗余，
    行为不变，但响应体不再含 NaN。
    """
    cols = [c for c in mat.columns if mat[c].notna().sum() > 5]
    if len(cols) < 2:
        return pd.DataFrame()
    return mat[cols].corr().fillna(0.0)


def factor_exposure(weights: dict[str, float], mat: pd.DataFrame) -> dict[str, float]:
    """组合因子（线性加权）对每个单因子的暴露度 = 组合与单因子的相关。

    2026-10 修复：常数因子列（方差 0）的 z 恒为 0，`combo.corr(z)` 返回 NaN；
    该结果经 /api/factors/synthesize 直接进 JSON 响应体 → Starlette
    json.dumps(allow_nan=False) → 500（实测 weights={"trend_regime":1.0} +
    单调行情即命中）。零方差列对组合的贡献恒为 0，暴露度记 0.0；
    其它任何非有限相关值同样兜底为 0.0（避免 NaN 泄漏到响应体）。
    """
    if not weights or mat.empty:
        return {}
    cols = [c for c in mat.columns if c in weights and mat[c].notna().sum() > 5]
    if not cols:
        return {}
    combo = pd.Series(0.0, index=mat.index)
    for c in cols:
        z = (mat[c] - mat[c].mean()) / (mat[c].std() + 1e-12)
        combo = combo + z * weights[c]
    out = {}
    for c in cols:
        z = (mat[c] - mat[c].mean()) / (mat[c].std() + 1e-12)
        # 零方差（常数因子，或该列在组合的有效重叠区里退化）时相关无定义：
        # pandas 会给 NaN 并抛 "invalid value encountered in divide" 告警。
        # 这类列对组合的贡献恒为 0，暴露度记 0.0（不得让 NaN 进响应体）。
        pair = pd.concat([combo, z], axis=1).dropna()
        if (len(pair) < 2 or float(pair.iloc[:, 0].std()) < 1e-12
                or float(pair.iloc[:, 1].std()) < 1e-12):
            out[c] = 0.0
            continue
        r = float(combo.corr(z))
        out[c] = round(r, 4) if math.isfinite(r) else 0.0
    return out


def find_redundant(mat: pd.DataFrame, threshold: float = 0.85) -> list[dict]:
    """相关性去冗余：返回高相关因子对。"""
    corr = factor_correlation(mat)
    if corr.empty:
        return []
    pairs = []
    seen = set()
    for i in corr.columns:
        for j in corr.columns:
            if i >= j or (i, j) in seen:
                continue
            v = corr.loc[i, j]
            if abs(v) >= threshold:
                pairs.append({"factor_a": i, "factor_b": j,
                              "correlation": round(float(v), 4)})
                seen.add((j, i))
    pairs.sort(key=lambda x: -abs(x["correlation"]))
    return pairs


# ============ 多尺度 IC 稳定性 + HAC 显著性（2026-10-12 度量修复） ============
#
# **实测（data/klines.db 只读 / binance BTC/USDT 4h 原生 / 9.15 年 / n=20042）**：
# 单元 `atr_pct → 未来 24 根已实现波动率(vol)`：
#   * 全样本点 rank IC = **+0.6422**、HAC t = **+21.2~22.8**（滞后 24/20）、
#     逐年 10/10 为正、前后两段同号（+0.661/+0.411）、四分段全正；
#   * `factor_ic` 的 icir = **−0.6945**（内部固定 30 根非重叠窗；pool_scan 的
#     60/30 口径为 −0.311）——**这个数在度量另一条关系**：
#     逐窗实测 w=30 −0.348、60 −0.229、120 −0.020、240 +0.143、500 +0.254、2000 +0.458
#     ⇒ **IC 的符号随窗长翻转**：短窗量到的是局部均值回复，长窗才是"波动率水平"关系。
#
# **旧判据到底是什么（避免误判缺陷本体，实测）**：`factor_publish_verdict` 用的是
# `|icir| ≥ 0.1`，所以**符号不影响通过** —— 该单元在旧门下 `valid=True`（不通过的是
# "口径正确性"），不是"被拒绝"。旧判据真正的机器侧缺陷有两条，都有实测支撑：
#   1) **口径错配**：拿 30 根窗的 IC 去代表不是 30 根尺度的关系。短窗 IC 与点 IC 反号时，
#      `|icir|` 达标只说明"短尺度上有一条强关系"，与因子要发布的那条关系无关
#      （实测反例：真实 atr_pct → **圆移** vol 标签，旧门因 |icir|=0.1796 放行，
#      新门按 t=1.69/一致性 0.33 拒绝）；短窗正负抵消时（|icir| 小）则**误杀**长尺度关系
#      （合成夹具 tests/test_gate_multiscale_ic.py::test_long_scale_relation_* 复现该机制）。
#   2) **结构不可达**：`factor_ic` 的 `icir = mean/nw_std if len(ics) > 5 else 0.0`，
#      非重叠 30 根窗 ⇒ **n < 180 根时 icir 恒为 0** ⇒ 该判据恒不满足，
#      与信号质量无关（仓库既有实测：scripts/exp/ab_gate_reachability.py）。
#
# **修复口径**（显著性 / 稳定性分开；完整证据见 tests/test_gate_multiscale_ic.py 与
# .optim/gate_ms_9_evidence.py 的 39,168 个"圆移标签"假阳性单元）：
#   * 显著性层（**恒定生效**）：样本数 → |rank_ic| ≥ min_abs_ic（**不变**）→
#     |t_hac| ≥ MIN_ABS_T_HAC（新增，HAC/Newey-West）→ 换手。
#   * 稳定性层：多尺度证据可用（合格尺度 ≥ 2）⇒ 跨尺度一致性 + 最长尺度 + 分段一致性
#     + MULTISCALE_MIN_LEVEL_IC（替代旧的单尺度 |icir|）；不可用（样本太短）⇒ 退回旧
#     |icir| 判据（严格兜底：样本短不代表可以放行）。
#     尺度**下限 = max(30, 4h)**：窗内独立标签数 = w/h，w < 4h 时窗内不足 4 个独立标签，
#     窗 IC 的符号由更高频动态主导，不是点 IC 所测的那条关系（这类尺度照实计算并
#     **落盘**，只是不参与一致性判据——信息不丢）。
#   * 旧 `icir`（单尺度 30 根口径）保留为**信息键**并注明口径。
#   * 一行回退：`MULTISCALE_IC_GATE = False` ⇒ 逐位回到旧行为（不计算、不新增键、
#     判据仍用 |icir| ≥ min_abs_icir）；已对 HEAD 版实现做 124 组逐键比对，0 处差异
#     （.optim/gate_ms_14_revert_proof.py）。
#
# **实测假阳性（圆移 label；旧门 → 新门，单元数 = 因子数 × 位移数）**：
#   标定集 BTC-4h（744 单元/档）：收益标签 300 根 24.9%→0、600 23.7%→0、1000 20.2%→0、
#     2000 14.0%→0、4000 5.9%→0、8000 3.4%→0、20042 0.13%→0；波动率标签 300 28.6%→0、
#     600 28.5%→0.13%、1000 21.6%→0、2000 16.8%→0、4000 8.5%→0、8000 7.0%→0、20042 1.9%→0；
#     h=1 同向（收益 21.4%→0 …、波动率 25.3%→0 …）。**每格 新门 ≤ 旧门**。
#   留出集（BTC-1h 原生 / ETH-4h / SOL-4h，384 单元/档）：旧门 7.0%（1,074/15,360）→
#     新门 **0/15,360**；逐格 新门 ≤ 旧门。
#   合计 39,168 个噪声单元：旧门 3,458 次放行（8.8%）→ 新门 1 次（0.0026%，且该单元
#   同时被旧门放行）。

# 多尺度发布判据总开关（True=新口径；False=逐位回到旧的单尺度 30 根 ICIR 口径）
MULTISCALE_IC_GATE = True

# 多尺度尺度集合（根）：短/中/长。窗长必须 ≥ MULTISCALE_MIN_WINDOW 且至少容纳
# MULTISCALE_MIN_WINDOWS 个非重叠窗；绝对尺度凑不满 2 个时按样本比例（n/2、n/4、n/8）补齐。
MULTISCALE_WINDOWS = (30, 120, 500, 2000)
MULTISCALE_MIN_WINDOW = 30          # 单窗样本下限（rank IC 在 <10 点上无定义）
MULTISCALE_MIN_WINDOWS = 2          # 每个尺度至少 2 个非重叠窗，否则该尺度的均值不可用
MULTISCALE_MIN_HORIZON_MULT = 4     # 一致性判据的尺度下限 = 4×h（窗内独立标签数 ≥4）
MULTISCALE_MIN_CONSISTENCY = 0.5    # 合格尺度中与点 IC 同号的比例下限
# 多尺度路径（替代旧 icir 约束的那条路）上的**水平关系强度**下限：|rank_ic| ≥ 0.10。
# 理由：这条路径放弃了"短尺度也要有稳定 IC"的约束，必须用更强的水平关系补偿；
# 实测（留出集 BTC-1h / h=24 / vol24 / n=80104）伪回归单元落在 IC=0.091~0.0999、
# t=6.3~7.0、全尺度同号的区间（单靠 t 阈值分不开），而真实波动率关系 IC≈0.4~0.6。
# 代价：h=24/vol24/n=20042 上 7 个真实单元里丢掉 2 个最弱的（IC=0.047/0.072）。
MULTISCALE_MIN_LEVEL_IC = 0.10
MULTISCALE_SEGMENTS = 4             # 分段稳健性：等分 4 段
MULTISCALE_MIN_SEGMENT_AGREE = 0.75  # 分段中与点 IC 同号的比例下限（4 段里至少 3 段）
MULTISCALE_HAC_LAGS = 20            # Newey-West 滞后下限（与 pool_scan 同值，跨周期可比）
# 点 IC 的 HAC t 下限（**新增判据**，不是把旧阈值调低）。标定见
# .optim/gate_ms_19_threshold.py：23,808 个"圆移 label"单元（2 个周期 × 2 类标签 × 8 档 n
# × 744 单元）上 t≥4 时最差格 10/744 假阳性、t≥5 时 3/744、**t≥6 时全 32 格 0**；
# 真实标签对照的代价 = 6 个 |t|<6 的弱单元（全在 vol 标签、n≤8000；t=21 的
# atr_pct→vol 强关系不受影响）。伪回归（慢因子 vs 慢标签）实测能到 |t|≈5.7 ⇒ 4 不够。
MIN_ABS_T_HAC = 6.0
# 多尺度证据**不可用**时（样本太短，合格尺度 < 2）的兜底：
#   True  = 退回旧 |icir| ≥ min_abs_icir 判据（与旧门逐位一致；但旧 icir 在 n<180 根时
#           恒为 0 ⇒ 等价于"一律拒绝"，与信号质量无关，见 ab_gate_reachability.py）。
#   False = 只用显著性层（|rank_ic| ≥ 0.03 + |t_hac| ≥ 6）—— 能修掉"短样本 icir≡0 恒拒"
#           这个结构性误杀（实测：合成方向性夹具 n=150 / IC=0.79 会被旧门恒拒、
#           被该分支正确放行）。
#   实测（.optim/gate_ms_24_fallback.py，23,808 个圆移单元 + 992 个真实对照）：
#   **两分支结论完全相同**（各 1 个假阳性、11 个真实通过）⇒ 当前数据上无差异，
#   默认取 True（保守：样本短到无法测量时与旧门一致，不引入未标定的放行路径）。
MULTISCALE_FALLBACK_ICIR = True


def _rank_std(a: np.ndarray) -> np.ndarray:
    """标准化秩（NaN 保持）。mean(z(rank f)·z(rank y)) == spearman（影响函数）。"""
    r = _numpy_rank(a)
    fin = np.isfinite(r)
    out = np.full(r.size, np.nan)
    if fin.sum() < 2:
        return out
    sd = float(np.std(r[fin]))
    if sd < 1e-12:
        return out
    out[fin] = (r[fin] - float(np.mean(r[fin]))) / sd
    return out


def factor_ic_t_hac(factor_series, close=None, h: int = 1, fwd=None,
                    rank_ic: Optional[float] = None, max_lags: Optional[int] = None) -> float:
    """全样本点 (rank) IC 的 **HAC(Newey-West) t 值**——重叠标签下的正确显著性。

    IC 的估计量是影响函数 a_i = z(rank f_i)·z(rank y_i) 的样本均值（mean(a) == spearman），
    故其 HAC 标准误 = `_newey_west_std(a) / sqrt(n)`（复用仓库现成 Bartlett 核 HAC，
    不重造估计量）。y 是 h 期前瞻重叠标签 ⇒ a 至少有 h 阶 MA 结构，滞后取下限
    `max(MULTISCALE_HAC_LAGS, h)`。|t| < 2 近似"未修正 t"（白噪声退化）。
    """
    fa = np.asarray(factor_series.to_numpy(dtype=float) if hasattr(factor_series, "to_numpy")
                    else factor_series, dtype=float)
    if fwd is None:
        if close is None:
            raise ValueError("factor_ic_t_hac 需要 close 或 fwd 之一")
        fwd = forward_returns(close, h)
    ya = fwd.to_numpy(dtype=float) if hasattr(fwd, "to_numpy") else np.asarray(fwd, dtype=float)
    if rank_ic is None:
        rank_ic = float(_spearman(fa, ya))
    lags = max(int(MULTISCALE_HAC_LAGS), int(h)) if max_lags is None else int(max_lags)
    a = _rank_std(fa) * _rank_std(ya)
    a = a[np.isfinite(a)]
    if a.size < 3:
        return 0.0
    se = float(_newey_west_std(a, max_lags=lags))
    return float(float(rank_ic) / (se / math.sqrt(a.size) + 1e-12))


def _n_nonoverlap_windows(n: int, w: int) -> int:
    """`_rolling_ic(window=w, step=w)` 在该长度上实际产出的窗数（i = w, 2w, … < n）。"""
    return (n - 1) // w if n > 0 and w > 0 else 0


def _multiscale_windows(n: int, h: int, windows=None) -> list[int]:
    """参与计算的尺度集合（升序、去重）。

    尺度 w 可用的充要条件是它能容纳 ≥ MULTISCALE_MIN_WINDOWS 个**非重叠窗**
    （`_n_nonoverlap_windows`，与 `_rolling_ic` 的取样点逐位对齐）。

    绝对尺度 MULTISCALE_WINDOWS 中可用的先留下；不足 2 个时按样本比例补齐
    （n/2、n/4、n/8，同样受"≥ MULTISCALE_MIN_WINDOW 根 + 窗数够"约束）——
    小样本下"短/中/长"只能是相对的。一个都凑不出（样本极短）⇒ 返回空 ⇒ 调用方退回旧判据。
    """
    out: list[int] = []
    for w in (windows if windows is not None else MULTISCALE_WINDOWS):
        w = int(w)
        if (w >= MULTISCALE_MIN_WINDOW and w not in out
                and _n_nonoverlap_windows(n, w) >= MULTISCALE_MIN_WINDOWS):
            out.append(w)
    if len(out) < 2:
        for k in (1, 2, 3):
            w = int(n // (2 ** k))
            if (w >= MULTISCALE_MIN_WINDOW and w not in out
                    and _n_nonoverlap_windows(n, w) >= MULTISCALE_MIN_WINDOWS):
                out.append(w)
    return sorted(out)


def factor_scale_ic(factor_series, close=None, h: int = 1, method: str = "rank",
                    fwd=None, windows=None) -> dict:
    """多尺度滚动 IC + 跨尺度/分段一致性 + 点 IC 的 HAC t —— 发布判据的**全部证据**。

    逐尺度 IC 用仓库现成的 `_rolling_ic`（非重叠窗 step=window，与 factor_ic 的 icir 同源），
    点 IC 用 `_spearman`，HAC t 用 `factor_ic_t_hac`。返回（全部 JSON 友好）：

      point_ic            全样本点 rank IC
      t_hac / hac_lags    点 IC 的 HAC t 与所用滞后
      ic_scales           {"30": {"window","ic","n_win","eligible","agree"}, ...}
      scale_consistency   合格尺度中与点 IC 同号的比例（无合格尺度 ⇒ None）
      n_scales/n_agree    合格尺度数 / 同号数
      longest_window/longest_ic/longest_agree  最长合格尺度及其符号一致性
      segment_ics/segment_agreement            等分 4 段的点 IC 与同号比例
      usable              证据是否足以启用新判据（合格尺度 ≥ 2）
      horizon_floor       合格尺度的窗长下限（= max(30, 4h)）
    """
    fs = (factor_series if hasattr(factor_series, "to_numpy")
          else pd.Series(np.asarray(factor_series, dtype=float)))
    fa = np.asarray(fs.to_numpy(dtype=float), dtype=float)
    if fwd is None:
        if close is None:
            raise ValueError("factor_scale_ic 需要 close 或 fwd 之一")
        fwd = forward_returns(close, h)
    ya = fwd.to_numpy(dtype=float) if hasattr(fwd, "to_numpy") else np.asarray(fwd, dtype=float)
    fwd_s = fwd if hasattr(fwd, "to_numpy") else pd.Series(ya)
    n = int(fa.size)
    point = float(_spearman(fa, ya))
    lags = max(int(MULTISCALE_HAC_LAGS), int(h))
    t_hac = factor_ic_t_hac(fa, fwd=ya, rank_ic=point, max_lags=lags)
    floor = max(int(MULTISCALE_MIN_WINDOW), int(MULTISCALE_MIN_HORIZON_MULT) * int(h))

    scales: dict[str, dict] = {}
    wins = _multiscale_windows(n, h, windows)
    for w in wins:
        series = _rolling_ic(fs, close, h=h, method=method, window=w, step=w, fwd=fwd_s)
        v = series.dropna().to_numpy(dtype=float)
        if v.size < MULTISCALE_MIN_WINDOWS:
            continue
        ic_w = float(v.mean())
        eligible = bool(w >= floor)
        scales[str(w)] = {
            "window": int(w), "ic": round(ic_w, 6), "n_win": int(v.size),
            "eligible": eligible,
            "agree": bool(np.sign(ic_w) == np.sign(point)) if point != 0 else False,
        }

    elig = [s for s in scales.values() if s["eligible"]]
    n_agree = sum(1 for s in elig if s["agree"])
    consistency = (float(n_agree) / len(elig)) if elig else None
    longest = max(elig, key=lambda s: s["window"]) if elig else None

    segs: list[float] = []
    k = int(MULTISCALE_SEGMENTS)
    if k >= 2 and n >= k * 10:
        step = n // k
        for i in range(k):
            lo = i * step
            hi = n if i == k - 1 else (i + 1) * step
            segs.append(round(float(_spearman(fa[lo:hi], ya[lo:hi])), 6))
    seg_agree = (float(sum(1 for s in segs if np.sign(s) == np.sign(point))) / len(segs)
                 if segs and point != 0 else None)

    return {
        "point_ic": round(point, 6), "t_hac": round(t_hac, 4), "hac_lags": int(lags),
        "ic_scales": scales,
        "scale_consistency": (None if consistency is None else round(consistency, 6)),
        "n_scales": len(elig), "n_agree": int(n_agree),
        "longest_window": (None if longest is None else longest["window"]),
        "longest_ic": (None if longest is None else longest["ic"]),
        "longest_agree": (None if longest is None else bool(longest["agree"])),
        "segment_ics": segs,
        "segment_agreement": (None if seg_agree is None else round(seg_agree, 6)),
        "horizon_floor": int(floor),
        "usable": bool(len(elig) >= 2),
    }


def multiscale_stability_reason(multiscale: Optional[dict]) -> list[str]:
    """多尺度稳定性判据的未通过原因（**唯一一处**；通过返回空表）。

    判据三条（全部来自 factor_scale_ic 的证据，不含点 IC 的绝对水平——那是显著性层的事）：
      1) 跨尺度一致性 ≥ MULTISCALE_MIN_CONSISTENCY（合格尺度中与点 IC 同号的比例）
      2) **最长合格尺度**必须与点 IC 同号（点估计所在尺度的对齐，防"只有短窗有信号"）
      3) 分段一致性 ≥ MULTISCALE_MIN_SEGMENT_AGREE（4 段里至少 3 段与点 IC 同号）
    """
    if not multiscale or not multiscale.get("usable"):
        return []
    why: list[str] = []
    c = multiscale.get("scale_consistency")
    if c is None or float(c) < MULTISCALE_MIN_CONSISTENCY:
        why.append(f"跨尺度一致性{c if c is None else f'{float(c):.2f}'}"
                   f"<{MULTISCALE_MIN_CONSISTENCY}（{multiscale.get('n_agree')}/"
                   f"{multiscale.get('n_scales')} 个尺度与点IC同号）")
    if multiscale.get("longest_agree") is False:
        why.append(f"最长尺度({multiscale.get('longest_window')}根)"
                   f"IC={multiscale.get('longest_ic')}与点IC反号")
    sa = multiscale.get("segment_agreement")
    if sa is None or float(sa) < MULTISCALE_MIN_SEGMENT_AGREE:
        why.append(f"分段一致性{sa if sa is None else f'{float(sa):.2f}'}"
                   f"<{MULTISCALE_MIN_SEGMENT_AGREE}")
    return why


def signal_layer_reason(rank_ic: Optional[float] = None, icir: Optional[float] = None,
                        turnover: Optional[float] = None, samples: Optional[int] = None,
                        gates: Optional[dict] = None, t_hac: Optional[float] = None,
                        multiscale: Optional[dict] = None) -> tuple[bool, str]:
    """**信号层判据的单一真源**：返回 (ok, reason)。门与 factor_publish_verdict 都调这里。

    判据分两层（MULTISCALE_IC_GATE=True 时）：
      * **显著性层（恒定生效）**：样本数 → |rank_ic| ≥ min_abs_ic（**不变**）→
        |t_hac| ≥ MIN_ABS_T_HAC（新增，HAC/Newey-West）→ 换手。
        多尺度证据**不可用**时通过集合 = 旧口径 ∧ |t_hac| ≥ 6 ⇒ **严格是旧口径的子集**；
        可用时旧 |icir| 判据被替换（不是叠加）⇒ 非单调，用 39,168 个圆移标签单元做
        逐格假阳性对照证明「新门 ≤ 旧门」（见模块头注释与 .optim/gate_ms_report.md）。
      * **稳定性层**：多尺度证据可用（合格尺度 ≥ 2）⇒ |rank_ic| ≥ MULTISCALE_MIN_LEVEL_IC
        + 跨尺度一致性 + 最长尺度 + 分段一致性，**替代**旧的单尺度 |icir| ≥ min_abs_icir；
        不可用（样本太短）⇒ 按 MULTISCALE_FALLBACK_ICIR 兜底（默认 True = 退回旧 icir 判据）。

    关闭 MULTISCALE_IC_GATE ⇒ 完全不看 t_hac / multiscale，逐位回到旧判据。
    """
    g = {**DEFAULT_GATES, **(gates or {})}
    why: list[str] = []
    if samples is not None and int(samples) < g["min_samples"]:
        why.append(f"样本过少({int(samples)}<{g['min_samples']})")
    if rank_ic is not None and abs(float(rank_ic)) < g["min_abs_ic"]:
        why.append(f"|rank_ic|={abs(float(rank_ic)):.4f}<{g['min_abs_ic']}")
    if MULTISCALE_IC_GATE:
        # 显著性层：点 IC 的 HAC t（重叠标签的必要修正）。证据缺失 ⇒ 记为不通过（从严）
        if t_hac is None or abs(float(t_hac)) < MIN_ABS_T_HAC:
            why.append(f"|t_hac|={'None' if t_hac is None else f'{abs(float(t_hac)):.2f}'}"
                       f"<{MIN_ABS_T_HAC}")
        if multiscale and multiscale.get("usable"):
            # 替代路径必须拿出更强的**水平关系**证据（见 MULTISCALE_MIN_LEVEL_IC 注释）
            if rank_ic is None or abs(float(rank_ic)) < MULTISCALE_MIN_LEVEL_IC:
                why.append(f"|rank_ic|={'None' if rank_ic is None else f'{abs(float(rank_ic)):.4f}'}"
                           f"<{MULTISCALE_MIN_LEVEL_IC}（多尺度路径要求更强的水平关系）")
            why.extend(multiscale_stability_reason(multiscale))
        elif (MULTISCALE_FALLBACK_ICIR and icir is not None
              and abs(float(icir)) < g["min_abs_icir"]):
            # 多尺度证据不可用（样本太短）⇒ 退回旧的单尺度 30 根 icir 判据
            why.append(f"|icir|={abs(float(icir)):.4f}<{g['min_abs_icir']}")
    elif icir is not None and abs(float(icir)) < g["min_abs_icir"]:
        why.append(f"|icir|={abs(float(icir)):.4f}<{g['min_abs_icir']}")
    if turnover is not None and float(turnover) > g["max_turnover"]:
        why.append(f"换手过高({float(turnover):.2f}>{g['max_turnover']})")
    return (not why), "；".join(why)


# ============ 换手率 / fitness 评分 / 因子安检门 ============

# 因子安检门槛默认值（AI 挖掘、进化变体、模型因子共用同一套质检标准）
DEFAULT_GATES = {
    "min_abs_ic": 0.03,    # |rank_ic| 最低门槛（与 ic_weighted_composite 的 min_abs_ic 同口径）
    "min_abs_icir": 0.1,   # |icir| 门槛（**单尺度 30 根口径**）：多尺度证据可用时已被
                           #   跨尺度/分段一致性替代；仅在证据不可用或总开关关闭时生效
    "max_turnover": 0.5,   # 换手上限（信号方向翻转率 0-1，高换手=高交易成本）
    "min_samples": 20,     # 有效样本下限
}


def factor_turnover(factor_series: pd.Series) -> float:
    """因子换手率：信号方向翻转频率（0-1）。

    借鉴 BRAIN turnover 语义，针对单标的时序因子做适配：
    统计因子符号在相邻两期发生翻转的比例（0=方向恒定，1=每期都翻=纯噪音）。
    高换手意味着高交易成本，fitness 评分会显著惩罚。

    run5 E2：numpy 化（原 pandas sign/diff/abs/dropna/mean 全链路；
    profile 显示 factor_miner 训练回合内 2038 次调用 cumtime 3.3s）。
    与 pandas 版逐位一致（.optim/verify_evolve_e2_turnover.py 2000 组
    含 0/NaN/常数 PASS）：replace(0,nan) → np.where；diff 首元素 NaN 被
    drop 等价；除以 2 为精确位运算；mean 归约同序。
    """
    v = factor_series.to_numpy(dtype=float)
    v = np.where(v == 0.0, np.nan, v)  # 0 值不参与方向判定
    d = np.abs(np.diff(np.sign(v)))
    d = d[np.isfinite(d)]
    if d.size == 0:
        return 0.0
    return float((d / 2.0).mean())


def factor_fitness(rank_ic: float, turnover: float, min_turnover: float = 0.125) -> float:
    """fitness 式综合评分（借鉴 BRAIN：fitness = Sharpe×√(|Returns|/max(Turnover,0.125))）。

    本地化适配（单标的时序因子）：
      fitness = |rank_ic| × √(1 / max(turnover, min_turnover))
    - |rank_ic| 类比信号强度（Sharpe 的角色）
    - 1/max(turnover, 0.125) 类比换手惩罚：低换手加分，极端高换手被压制

    注意：**信号强度评分用 |rank_ic| 是刻意的**（BRAIN 式），与"能否发布"无关；
    发布方向要求见 factor_publish_verdict（2026-10-11 b 修复）。
    """
    return float(abs(rank_ic) * math.sqrt(1.0 / max(turnover, min_turnover)))


def factor_publish_verdict(rank_ic: Optional[float] = None, *,
                           icir: Optional[float] = None,
                           turnover: Optional[float] = None,
                           samples: Optional[int] = None,
                           gates: Optional[dict] = None,
                           signal_ok: Optional[bool] = None,
                           signal_reason: str = "",
                           enabled: bool = True,
                           t_hac: Optional[float] = None,
                           multiscale: Optional[dict] = None) -> dict:
    """因子**发布判据的单一真源**：门（factor_quality_gate）与引擎（_oos_gate_passed）
    都调这里，不允许任何一侧再自带一套阈值/符号判据。

    2026-10-11（b 修复）背景：此前 `factor_quality_gate` 用 **|rank_ic|** 判 `valid`，
    而 `drl/evolve_rules._oos_gate_passed` 另有一份 `rank_ic > 0` ⇒ 同一份产物
    "一个门说过、另一个门说不过"（实测 long300 组 9 seed 中 6 个 `valid=True` 但 IC 全为负）。

    三层语义（都保留，不丢信息）：
      - ``fitness``（信号**强度**）继续用 |rank_ic|（BRAIN 式评分，**不改**）
      - ``valid_signal_only`` = 信号层达标（|rank_ic|/|icir|/换手/样本），不看方向
      - ``direction_ok`` = ``rank_ic > 0``：组合权重按决策时点 IC 定向，负 IC = 实时反着做
        （E-EXP 生产实锤：round 727 发布 rank_ic=-0.0416 却 valid=True）⇒ 不可发布
      - ``valid`` = 信号达标 **且方向正确**（部署语义）
      - ``publish_ok`` = ``enabled and valid``（引擎/API 的发布判定）

    参数：
      signal_ok: 调用方（如 factor_quality_gate 用自定义 gates 判过）直接给定信号层结论；
                 为 None 时用 icir/turnover/samples（+ 多尺度证据）按 `gates`
                 (默认 DEFAULT_GATES) 现算——判据本体在 signal_layer_reason（唯一一处）。
      rank_ic:   None = **调用方未提供方向证据**（老报告）⇒ `direction_ok=None`，
                 `valid` 退回信号层结论（与旧行为逐位一致，不放行也不拒绝）。
      enabled:   OOS 段是否有样本外证据（False ⇒ 一律不可发布）。
      t_hac:     点 IC 的 HAC t 值（显著性层证据，见 factor_ic_t_hac）。
      multiscale: factor_scale_ic 的证据包（多尺度稳定性层）；**不可用（样本太短）时
                 自动退回旧 |icir| ≥ min_abs_icir 判据**，绝不因证据缺失而放行。

    2026-10-12（度量修复）：信号层判据移入 signal_layer_reason（门与本函数共用同一处），
    并新增 t_hac / ic_scales / scale_consistency 等**信息键**（旧键一个不删）。
    """
    g = {**DEFAULT_GATES, **(gates or {})}
    reason_signal = signal_reason
    if signal_ok is None:
        signal_ok, reason_signal = signal_layer_reason(
            rank_ic=rank_ic, icir=icir, turnover=turnover, samples=samples, gates=g,
            t_hac=t_hac, multiscale=multiscale)

    # 方向层：唯一一处定义"负 IC 不可发布"
    direction_ok: Optional[bool]
    reason_direction = ""
    if rank_ic is None:
        direction_ok = None
    else:
        try:
            v = float(rank_ic)
        except (TypeError, ValueError):
            direction_ok, reason_direction = False, f"OOS 秩IC无效（{rank_ic}），拒绝发布"
        else:
            if v != v:      # NaN
                direction_ok, reason_direction = False, f"OOS 秩IC无效（{rank_ic}），拒绝发布"
            elif v <= 0.0:
                direction_ok = False
                reason_direction = f"OOS 秩IC非正（{v:.4f}），因子方向反转，拒绝发布"
            else:
                direction_ok = True

    valid = bool(signal_ok) and direction_ok is not False
    reason = "；".join(x for x in (reason_signal, reason_direction) if x)
    ms = multiscale or {}
    return {
        "enabled": bool(enabled),
        "valid": bool(enabled and valid),
        "publish_ok": bool(enabled and valid),
        "valid_signal_only": bool(signal_ok),
        "direction_ok": direction_ok,
        "reason": reason,
        "reason_signal": reason_signal,
        "reason_direction": reason_direction,
        # 新增信息键（不参与判据；旧键一个不删）——多尺度证据回显，便于台账/API 复查
        "t_hac": (ms.get("t_hac") if t_hac is None else t_hac),
        "ic_scales": ms.get("ic_scales") or {},
        "scale_consistency": ms.get("scale_consistency"),
        "segment_agreement": ms.get("segment_agreement"),
        "multiscale_usable": bool(ms.get("usable")),
    }


def factor_quality_gate(series: pd.Series, close: pd.Series, h: int = 1,
                        gates: Optional[dict] = None,
                        method: str = "rank",
                        cross_validate_data: Optional[dict] = None,
                        cross_factor_fn: Optional = None,
                        fwd=None) -> dict:
    """因子安检门：一次性计算 IC/RankIC/ICIR/换手/fitness/分层单调性，并给出 valid 判定。

    用途：AI 挖掘因子、进化变体、模型因子上线前的统一质检关卡
    （借鉴 WorldQuant BRAIN 的 IS 检查 + Alphalens 因子评估）。

    fwd: 可选**自定义标签**（默认 None = 未来 h 期收益 forward_returns(close, h)）。
         研究/测试用：把同一套判据用在非收益目标上（如"未来 h 根已实现波动率"）——
         2026-10-12 度量修复要覆盖的长尺度关系正是这一类。生产发布路径不传此参数 ⇒
         标签、判据、阈值全不变。
    cross_validate_data: 可选跨品种验证数据 dict[symbol -> pd.DataFrame] (OHLCV)。
         需配合 cross_factor_fn (callable(df)->pd.Series) 使用，计算各品种因子序列后
         做 IC/ICIR 方向一致性检查。
    cross_factor_fn: 可调用对象，接收一个 OHLCV DataFrame 返回因子 Series。
         当 cross_validate_data 不为 None 且 cross_factor_fn 不为 None 时启用跨品种验证。
         当 cross_validate_data 为 None 时行为与旧版完全一致（不新增返回键）。

    返回 {valid, reason, ic, rank_ic, icir, ic_win_rate, turnover, fitness,
          spread, monotonic, samples, n_ic,
          valid_signal_only, direction_ok, publish_ok, reason_signal, reason_direction}
          当 cross_validate_data 提供时追加 cross_validation, cross_detail。
          2026-10-12（度量修复）追加：t_hac, hac_lags, ic_scales, scale_consistency,
          n_scales, n_agree, longest_window, longest_ic, longest_agree, segment_ics,
          segment_agreement, multiscale_usable, horizon_floor
          （仅在 MULTISCALE_IC_GATE=True 时出现；关闭时逐位回到旧键集）。

    2026-10-11（b 修复）：`valid` 现在**包含方向要求**（rank_ic > 0，部署语义），
    信号层结论单列 `valid_signal_only`；判据全部来自 factor_publish_verdict（单一真源）。
    旧键一个不删；`fitness` 仍用 |rank_ic|（BRAIN 式评分，不变）。

    2026-10-12（度量修复）：信号层判据改为「点 IC（不变）+ HAC t + 多尺度稳定性」，
    见 signal_layer_reason / factor_scale_ic 的模块注释；`icir` 保留但注明是单尺度 30 根口径。
    """
    g = {**DEFAULT_GATES, **(gates or {})}
    # 标签：默认未来 h 期收益；调用方可用 fwd 传自定义目标（研究/测试；生产不传）
    fwd = forward_returns(close, h) if fwd is None else fwd
    icr = factor_ic(series, close, h=h, method=method, fwd=fwd)
    s = series.astype(float)
    samples = int(s.notna().sum())
    turnover = factor_turnover(s)
    fitness = factor_fitness(icr.get("rank_ic", 0.0), turnover)
    # 分层收益（单调性 + 多空 spread）
    grp = factor_group_returns(pd.DataFrame({"f": s}), close, h=h, n_groups=5)
    spread = monotonic = None
    row = grp.get("f")
    if row:
        spread = row.get("spread")
        monotonic = row.get("monotonic")

    # 多尺度稳定性 + HAC 显著性证据（总开关关闭时不计算、不新增键 = 逐位回到旧行为）
    ms = factor_scale_ic(series, close, h=h, method=method, fwd=fwd) if MULTISCALE_IC_GATE else None

    # 信号层判据（唯一一处：signal_layer_reason）——门与 factor_publish_verdict 共用
    signal_ok, reason_signal = signal_layer_reason(
        rank_ic=icr.get("rank_ic", 0.0), icir=icr.get("icir", 0.0), turnover=turnover,
        samples=samples, gates=g, t_hac=(ms or {}).get("t_hac"), multiscale=ms)

    # 发布判据单一真源（信号层原因来自上面这段，方向层在 factor_publish_verdict 里定义）
    verdict = factor_publish_verdict(icr.get("rank_ic", 0.0), signal_ok=signal_ok,
                                     signal_reason=reason_signal,
                                     t_hac=(ms or {}).get("t_hac"), multiscale=ms)

    result = {
        "valid": verdict["valid"],
        "reason": verdict["reason"],
        "ic": icr["ic"], "rank_ic": icr["rank_ic"],
        # 旧键保留：icir 是**单尺度 30 根口径**（多尺度证据可用时不再作发布判据，仅供参考）
        "icir": icr["icir"],
        "ic_win_rate": icr["ic_win_rate"],
        "turnover": round(turnover, 4),
        "fitness": round(fitness, 4),
        "spread": spread, "monotonic": monotonic,
        "samples": samples, "n_ic": icr["n"],
        # 新增键（旧键一个不删）：把"信号存在但方向反了"的信息显式留下
        "valid_signal_only": verdict["valid_signal_only"],
        "direction_ok": verdict["direction_ok"],
        "publish_ok": verdict["publish_ok"],
        "reason_signal": verdict["reason_signal"],
        "reason_direction": verdict["reason_direction"],
    }
    if ms is not None:
        # 新增键（旧键一个不删）：显著性 + 多尺度稳定性证据
        result.update({
            "t_hac": ms["t_hac"], "hac_lags": ms["hac_lags"],
            "ic_scales": ms["ic_scales"], "scale_consistency": ms["scale_consistency"],
            "n_scales": ms["n_scales"], "n_agree": ms["n_agree"],
            "longest_window": ms["longest_window"], "longest_ic": ms["longest_ic"],
            "longest_agree": ms["longest_agree"],
            "segment_ics": ms["segment_ics"], "segment_agreement": ms["segment_agreement"],
            "multiscale_usable": ms["usable"], "horizon_floor": ms["horizon_floor"],
        })

    # 跨品种验证（仅当 cross_validate_data 和 cross_factor_fn 均提供时启用）
    if cross_validate_data is not None and cross_factor_fn is not None:
        main_ic = icr.get("rank_ic", 0.0)
        sv_cross = []
        for sym, cdf in cross_validate_data.items():
            if len(cdf) < 200:
                continue
            try:
                s_c = cross_factor_fn(cdf).astype(float)
                g_c = factor_quality_gate(s_c, cdf["close"], h=h, gates=gates, method=method)
                if g_c["samples"] >= 20:
                    sv_cross.append({"symbol": sym, "rank_ic": g_c["rank_ic"],
                                     "icir": g_c["icir"], "samples": g_c["samples"]})
            except Exception:
                continue
        if not sv_cross:
            result["cross_validation"] = "not_configured"
            result["cross_detail"] = []
        else:
            aligned = [x for x in sv_cross if np.sign(x["rank_ic"]) == np.sign(main_ic) or main_ic == 0.0]
            if len(aligned) == len(sv_cross) and len(aligned) > 0 and np.mean([x["rank_ic"] for x in aligned]) >= 0.01:
                result["cross_validation"] = "passed"
            else:
                result["cross_validation"] = "failed"
            result["cross_detail"] = sv_cross

    return result


def _consecutive_same_sign(roll: list, negative: bool = True) -> int:
    """统计序列末尾连续同符号段长度（用于 IC 衰变连续判定）。"""
    count = 0
    for v in reversed(roll):
        if (negative and v < 0) or (not negative and v > 0):
            count += 1
        else:
            break
    return count


def periodic_ic_refresh(data_by_symbol: dict[str, pd.DataFrame],
                        horizon: int = 1) -> dict:
    """用各品种最新行情计算所有已注册因子的滚动 IC，按衰变规则自动上线/下线。

    data_by_symbol: {symbol: OHLCV DataFrame}，每只品种须 ≥200 根K线。
    horizon: 预测期数（默认 1）。

    返回 {"updated": [key,...], "offlined": [key,...], "onlined": [key,...]}
    """
    from .library import _BY_KEY, _ALIVE, _IC_DECAY

    offlined, onlined = [], []
    for key, f in _BY_KEY.items():
        roll = _IC_DECAY.get(key, {"rolling_ic": []})["rolling_ic"]
        valid_ics = []
        for sym, df in data_by_symbol.items():
            if len(df) < 200:
                continue
            try:
                s = f.series(df).astype(float)
                if s.notna().sum() < 30:
                    continue
                r = factor_ic(s, df["close"], h=horizon, method="rank")
                valid_ics.append(r["rank_ic"])
            except Exception as e:
                log.debug("[factor] IC 刷新 %s 跳过 %s: %s", key, sym, e)
                continue
        if not valid_ics:
            continue
        roll.append(float(np.mean(valid_ics)))
        if len(roll) > 30:
            roll.pop(0)
        mean_ic = float(np.mean(roll))
        # icir = 滚动 IC 序列 mean / std（与 factor_ic 同口径：用 Newey-West
        # 修正标准差，自相关下样本 std 低估波动 → ICIR 高估；短序列退化为
        # np.std(ddof=1)；样本不足时 icir 置 0.0 阻止无意下线）
        if len(roll) >= 3:
            icir = float(np.mean(roll) / (_newey_west_std(np.asarray(roll, dtype=float)) + 1e-12))
        else:
            icir = 0.0
        default_decay = {"rolling_ic": [], "rolling_icir": 0.0, "last_updated": None,
                         "auto_offline": False, "auto_online": False}
        decay = _IC_DECAY.get(key, dict(default_decay))
        decay["rolling_ic"] = roll
        decay["rolling_icir"] = round(icir, 4)
        decay["last_updated"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        _IC_DECAY[key] = decay

        alive = _ALIVE.get(key, True)
        if alive and mean_ic < -0.01 and icir < -0.1 and _consecutive_same_sign(roll, negative=True) >= 3:
            _ALIVE[key] = False
            decay["auto_offline"] = True
            offlined.append(key)
            log.warning("[factor] 因子 %s IC 衰变（mean_ic=%.4f icir=%.4f）→ 自动下线", key, mean_ic, icir)
        elif not alive and mean_ic > 0.01 and _consecutive_same_sign(roll, negative=False) >= 3:
            _ALIVE[key] = True
            decay["auto_online"] = True
            onlined.append(key)
            log.info("[factor] 因子 %s IC 恢复（mean_ic=%.4f）→ 自动上线", key, mean_ic)

    return {"updated": list(_BY_KEY.keys()), "offlined": offlined, "onlined": onlined}
