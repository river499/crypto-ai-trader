"""combo 因子直通修复回归：多标挖因子 combo_spec 前缀剥除 + expanding z。

背景（2026-10 架构决策）：保留因子DRL→因子信号直通交易（combo 路径），
策略DRL 配置关闭。多标挖因子的 combo_spec 键带标前缀（BTC/USDT/mom_accel），
原 factor_signal._combo_factor_value 直接 get_factor(整键) → 恒 None →
combo 策略永不交易（trades=0，因子端 IC 5/5 过门却从未转化为收益的根因）。

本测试锁住修复：
1. 带主标前缀的键被正确剥除并参与合成（返回非 None）；
2. 其它标的列 / rel_* 跨标列被跳过（单标部署无法重建）；
3. 无 base_symbol 时无法判标 → 安全跳过（不崩溃、不误用）；
4. 返回值与 CompositeFactorEvaluator 直算一致（expanding z 无前视口径）。
"""
import json

import numpy as np
import pandas as pd


def _make_df(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.002, n)) + 50
    return pd.DataFrame({
        "open": c * 0.998, "high": c * 1.005, "low": c * 0.995,
        "close": c, "volume": rng.integers(1000, 5000, n).astype(float),
    })


def _feed(st, df: pd.DataFrame) -> None:
    for i in range(len(df)):
        r = df.iloc[i]
        st._push_ohlcv({"price": float(r["close"]),
                        "indicators": {k: float(r[k]) for k in
                                       ("open", "high", "low", "close", "volume")}})


def _make(combo_spec: dict, base_symbol: str = "BTC/USDT"):
    from strategies.factor_signal import FactorSignalStrategy
    st = FactorSignalStrategy()
    st.params["factor"] = "combo"
    st.params["base_symbol"] = base_symbol
    st.params["combo_spec"] = json.dumps(combo_spec)
    return st


def test_combo_prefixed_keys_stripped_and_value_returned():
    """主标前缀键剥除后应返回非 None（修复前恒 None）。"""
    df = _make_df()
    st = _make({"BTC/USDT/mom_accel": 0.5, "BTC/USDT/vol_z20": 0.3})
    _feed(st, df)
    val = st._combo_factor_value()
    assert val is not None and val == val


def test_combo_skips_other_symbol_and_rel_columns():
    """其它标列 / rel_* 跨标列跳过，但主标列仍能合成。"""
    df = _make_df()
    st = _make({
        "BTC/USDT/mom_accel": 0.5,
        "ETH/USDT/adx_14": -0.2,   # 其它标 → 跳过
        "rel_mom10": 0.1,          # 跨标相对列 → get_factor 找不到 → 自然跳过
    })
    _feed(st, df)
    val = st._combo_factor_value()
    assert val is not None and val == val


def test_combo_without_base_symbol_skips_prefixed_safely():
    """无 base_symbol（手工配置）时带前缀键安全跳过，不崩溃、不误用。"""
    df = _make_df()
    st = _make({"BTC/USDT/mom_accel": 0.5}, base_symbol="")
    _feed(st, df)
    # 前缀键无法判标 → 跳过 → 无有效列 → None（安全，不抛异常）
    val = st._combo_factor_value()
    assert val is None


def test_combo_value_matches_composite_evaluator():
    """返回值与 CompositeFactorEvaluator 直算一致（expanding z 口径）。"""
    from factors.mining import CompositeFactorEvaluator
    df = _make_df()
    w = {"BTC/USDT/mom_accel": 0.5, "BTC/USDT/vol_z20": 0.3}
    st = _make(w)
    _feed(st, df)
    val = st._combo_factor_value()
    from factors.engine import compute_factor_matrix
    mat = compute_factor_matrix(df, keys=["mom_accel", "vol_z20"])
    assert mat is not None
    # 直算（剥前缀后的裸权重）
    ev = CompositeFactorEvaluator({"mom_accel": 0.5, "vol_z20": 0.3}).eval(df)
    assert val is not None and ev is not None
    assert abs(val - ev) < 1e-9, f"{val} != {ev}"


def test_combo_nan_spec_safe():
    """空/非法 combo_spec 返回 None，不崩溃。"""
    from strategies.factor_signal import FactorSignalStrategy
    st = FactorSignalStrategy()
    st.params["factor"] = "combo"
    st.params["combo_spec"] = ""
    assert st._combo_factor_value() is None
    st.params["combo_spec"] = "not-json{"
    assert st._combo_factor_value() is None
    st.params["combo_spec"] = "42"  # 非 dict
    assert st._combo_factor_value() is None


def test_zhold_mode_buy_sell_on_sign():
    """zhold 模式：空仓时 z>0 买入、持仓中 z≤0 卖出（z 符号持续持仓）。"""
    from strategies.factor_signal import FactorSignalStrategy
    st = FactorSignalStrategy()
    st.params.update({"factor": "custom", "mode": "zhold", "expression": "close / 100 - 1",
                      "buy_threshold": 0.0, "sell_threshold": 0.0,
                      "size_pct": 0.5, "stop_loss_pct": 0.1, "take_profit_pct": 0.5,
                      "min_hold_bars": 0})

    def _ctx(price, position, close=None):
        c = close if close is not None else price
        return {"symbol": "BTC/USDT", "price": price, "position": position,
                "indicators": {"candles_count": 60, "close": c, "open": c * 0.999,
                               "high": c * 1.001, "low": c * 0.999, "volume": 1000.0}}

    # 喂 5 根暖机（_custom_factor_value 需 len>=5），再测信号
    for i in range(5):
        st.on_candle(_ctx(100.0, 0.0))
    # z>0（close=105 > 缓冲均值~100）→ 空仓买入
    sig = st.on_candle(_ctx(105.0, 0.0))
    assert sig is not None and sig.side == "buy", f"{sig}"
    st.on_fill("BTC/USDT", "buy", 105.0)  # 模拟成交（设 _entry）
    # 持仓中 z≤0（close=90 显著低于缓冲均值~101）→ 卖出离场
    sig2 = st.on_candle(_ctx(90.0, 0.5))
    assert sig2 is not None and sig2.side == "sell", f"{sig2}"
    # 持仓中 z>0（close=110 高于均值）→ 继续持有（None）
    assert st.on_candle(_ctx(110.0, 0.5)) is None
