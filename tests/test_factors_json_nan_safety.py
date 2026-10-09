"""factors/ 的 JSON 安全回归：任何 NaN/inf 不得进入 API 响应体。

Starlette 的 JSONResponse.render 用 `json.dumps(..., allow_nan=False)`，
响应体里出现 NaN/inf 会让**整条请求**抛 ValueError → HTTP 500
（web/api/live.py 亦已为同类问题加过 isfinite 守卫）。

本文件锁定三处实测可复现的泄漏：
1. `factor_correlation`：常数因子列（单边行情下的 trend_regime 等）相关无定义 →
   pandas corr 给 NaN → /api/factors/compute 的 correlation.matrix 带 NaN → 500。
2. `factor_exposure`：常数因子列 z 恒为 0 → corr 为 NaN →
   /api/factors/synthesize 的 exposure 带 NaN → 500（weights 由请求体直接给定）。
3. `fit_model_factor(epochs<5)`：早停分支一次都不执行 → best_val_loss 保持 inf →
   /api/factors/model-factor 响应体与 factor_custom KV 落库 → 500。
"""
import json

import numpy as np
import pandas as pd


def _strict_json(payload: dict) -> str:
    """与 Starlette JSONResponse.render 同参序列化（NaN/inf 会直接抛 ValueError）。"""
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def _trending_ohlcv(n: int = 300) -> pd.DataFrame:
    """单调上涨行情：trend_regime / rsi_14 / price_pos_20 等列退化为常数。"""
    px = np.arange(n, dtype=float) + 100.0
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": px, "high": px + 1.0, "low": px - 1.0,
                         "close": px, "volume": np.full(n, 10.0)}, index=idx)


def test_trending_market_has_constant_factor_columns():
    """可达性前提：单边行情确实产生常数因子列（NaN 泄漏的触发条件）。"""
    from factors.engine import compute_factor_matrix

    mat = compute_factor_matrix(_trending_ohlcv())
    const_cols = [c for c in mat.columns if mat[c].nunique(dropna=True) <= 1]
    assert const_cols, "单边行情应产生常数因子列（否则本组用例失去意义）"
    assert "trend_regime" in const_cols


def test_factor_correlation_has_no_nan():
    """常数因子列的相关性按 0.0 记，矩阵不得含 NaN（否则 /compute 500）。"""
    from factors.analysis import factor_correlation
    from factors.engine import compute_factor_matrix

    mat = compute_factor_matrix(_trending_ohlcv())
    corr = factor_correlation(mat)
    assert not corr.empty
    assert not corr.isna().to_numpy().any(), "corr 矩阵不得含 NaN"
    assert np.isfinite(corr.to_numpy(float)).all()
    # 未修复时 pandas corr 对常数列给 NaN：
    raw = mat[[c for c in mat.columns if mat[c].notna().sum() > 5]].corr()
    assert raw.isna().to_numpy().any(), "前提校验：原始 corr 确实产生 NaN"
    # 与 Starlette 同参序列化（/api/factors/compute 的 correlation.matrix 路径）
    _strict_json({"correlation": {"columns": list(corr.columns),
                                  "matrix": corr.round(4).values.tolist()}})


def test_factor_exposure_finite_on_constant_factor():
    """常数因子的暴露度记 0.0（不是 NaN），响应体可严格 JSON 序列化。"""
    from factors.analysis import factor_exposure

    idx = pd.RangeIndex(200)
    mat = pd.DataFrame({"const_f": np.ones(200),
                        "real_f": np.sin(np.arange(200) / 7.0)}, index=idx)
    exp = factor_exposure({"const_f": 1.0, "real_f": 1.0}, mat)
    assert exp["const_f"] == 0.0, f"常数因子暴露度应为 0.0，实际 {exp['const_f']!r}"
    assert all(np.isfinite(v) for v in exp.values())
    _strict_json({"exposure": exp})

    # 真实因子矩阵上的常数列同样不泄漏
    from factors.engine import compute_factor_matrix
    m2 = compute_factor_matrix(_trending_ohlcv())
    e2 = factor_exposure({c: 1.0 for c in m2.columns}, m2)
    assert all(np.isfinite(v) for v in e2.values()), e2
    _strict_json({"exposure": e2})


def test_model_factor_meta_json_safe():
    """epochs<5（早停分支不执行）时 best_val_loss 必须是 None 而不是 inf。"""
    from backtest.data_loader import generate_demo
    from factors.model_factor import fit_model_factor

    df = generate_demo(timeframe="1h", n=400, seed=42)
    res = fit_model_factor(df, h=1, epochs=3, seed=42)
    assert res["meta"]["best_val_loss"] is None, (
        f"未评估过 val 损失时应为 None（inf 会让 JSONResponse 500），"
        f"实际 {res['meta']['best_val_loss']!r}")
    _strict_json({"meta": res["meta"]})

    # 正常轮次（>=5 epochs）仍给出真实的有限损失
    res2 = fit_model_factor(df, h=1, epochs=10, seed=42)
    assert res2["meta"]["best_val_loss"] is not None
    assert np.isfinite(res2["meta"]["best_val_loss"])
    _strict_json({"meta": res2["meta"]})
