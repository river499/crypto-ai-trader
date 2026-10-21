"""全局做空：策略层真实做空逻辑的回归测试（2026-10-20）。

昨天只加了 `use_short` 参数默认值（"假开关"），既没有做空信号也不满足 Pine 一致性。
本文件锁死两处**真实**做空逻辑：
- grid：双向网格（上涨开空/加空，回落由买入分支回补）
- price_action：阻力受阻/反弹缩量开空 + 空头镜像止损止盈
"""
import pytest

from strategies import get_strategy


def _ctx(price, ind=None, position=0.0, symbol="BTC/USDT"):
    return {"symbol": symbol, "price": price, "position": position,
            "cash": 10000.0, "timeframe": "1h", "indicators": ind or {}}


# ---------------- grid：双向网格 ----------------
def test_grid_opens_short_on_rise_when_flat():
    st = get_strategy("grid")
    assert st.params["use_short"] is True
    st.on_candle(_ctx(100.0))                      # 锚定基准价
    sig = st.on_candle(_ctx(102.5))                # 上涨超过 2%
    assert sig is not None and sig.side == "sell"
    assert "开空" in sig.reason


def test_grid_no_short_when_disabled():
    st = get_strategy("grid")
    st.update_params({"use_short": False})
    st.on_candle(_ctx(100.0))
    assert st.on_candle(_ctx(102.5)) is None, "关闭做空后上涨不得开空"


def test_grid_covers_short_on_fall():
    st = get_strategy("grid")
    st.on_candle(_ctx(100.0))
    st.on_candle(_ctx(102.5))
    st.on_fill("BTC/USDT", "sell", 102.5)          # 已成空
    sig = st.on_candle(_ctx(100.0))                # 回落一档
    assert sig is not None and sig.side == "buy", "空头网格回落应回补（买入）"


def test_grid_long_behavior_unchanged():
    """现货语义（use_short=False）下与原版逐位一致。"""
    st = get_strategy("grid")
    st.update_params({"use_short": False})
    st.on_candle(_ctx(100.0))
    sig = st.on_candle(_ctx(97.0))
    assert sig is not None and sig.side == "buy" and "网格买入" in sig.reason


# ---------------- price_action：做空入场与镜像风控 ----------------
def _pa_ind(resistance=110.0, support=90.0, rsi=80.0, vol=1.5):
    return {"candles_count": 100, "rsi": rsi, "sr": {"resistance": resistance,
                                                     "support": support},
            "pa": {"volume_ratio": vol}}


def test_price_action_shorts_on_resistance_rejection():
    st = get_strategy("price_action")
    st.on_candle(_ctx(100.0, _pa_ind()))           # 建立前收盘基线
    sig = st.on_candle(_ctx(110.0, _pa_ind()))     # 贴阻力 + RSI 超买
    assert sig is not None and sig.side == "sell"
    assert "开空" in sig.reason


def test_price_action_short_disabled_blocks_short():
    st = get_strategy("price_action")
    st.update_params({"use_short": False})
    st.on_candle(_ctx(100.0, _pa_ind()))
    assert st.on_candle(_ctx(110.0, _pa_ind())) is None


def test_price_action_short_stop_and_target_mirrored():
    st = get_strategy("price_action")
    st.on_candle(_ctx(100.0, _pa_ind()))
    st.on_fill("BTC/USDT", "sell", 110.0)          # 开空于 110
    assert st._side == "short" and st._entry == pytest.approx(110.0)
    lv = st.protective_levels(_ctx(105.0, _pa_ind(), position=-1.0))
    assert lv is not None and lv["stop"] > 110.0, "空头止损必须在开仓价上方"
    assert lv["take_profit"] < 110.0, "空头止盈必须在开仓价下方"
    # 价格下跌 4%+ → 空头止盈（买入回补）
    sig = st.on_candle(_ctx(105.0, _pa_ind(), position=-1.0))
    assert sig is not None and sig.side == "buy" and "止盈" in sig.reason


def test_price_action_short_cover_resets_side():
    st = get_strategy("price_action")
    st.on_candle(_ctx(100.0, _pa_ind()))
    st.on_fill("BTC/USDT", "sell", 110.0)
    st.on_fill("BTC/USDT", "buy", 104.0)           # 平空
    assert st._side == "" and st._entry is None


# ---------------- ai_grid：空头侧网格（2026-10-20） ----------------
def _grid_ctx(price, position=0.0):
    return _ctx(price, {"atr": 1.0, "rsi": 50.0}, position=position)


def test_ai_grid_opens_short_on_rise():
    st = get_strategy("ai_grid")
    assert st.params["use_short"] is True
    st.on_candle(_grid_ctx(100.0))                  # 锚定
    sig = st.on_candle(_grid_ctx(101.0))            # 上涨超过间距(约0.5%)
    assert sig is not None and sig.side == "sell"
    assert "开空" in sig.reason


def test_ai_grid_short_take_profit_on_fall():
    st = get_strategy("ai_grid")
    st.on_candle(_grid_ctx(100.0))
    st.on_candle(_grid_ctx(101.0))
    st.on_fill("BTC/USDT", "sell", 101.0)          # 已成空
    assert st._side == "short" and st._grids_short == 1
    sig = st.on_candle(_grid_ctx(99.0))             # 回落 2% > tp 1.5%
    assert sig is not None and sig.side == "buy" and "止盈" in sig.reason


def test_ai_grid_short_stop_on_breakout():
    st = get_strategy("ai_grid")
    st.on_candle(_grid_ctx(100.0))
    st._side, st._entry_px = "short", 101.0
    sig = st.on_candle(_grid_ctx(106.0))            # 上涨 5% = stop_pct
    assert sig is not None and sig.side == "buy" and "止损" in sig.reason
    assert st._anchor is None, "止损后必须重置锚点（否则旧锚点会反复触发）"


def test_ai_grid_short_disabled():
    st = get_strategy("ai_grid")
    st.update_params({"use_short": False})
    st.on_candle(_grid_ctx(100.0))
    assert st.on_candle(_grid_ctx(101.0)) is None


# ---------------- ai_martin：镜像做空（2026-10-20） ----------------
def _martin_ctx(price, rsi=50.0, slope=0.0, position=0.0):
    # 趋势强度由 (ma_fast - ma_slow)/atr 派生（_ind_vals 统一口径），atr=1 ⇒ 差值即斜率
    return _ctx(price, {"rsi": rsi, "atr": 1.0, "ma_fast": 100.0 + slope,
                        "ma_slow": 100.0}, position=position)


def test_ai_martin_opens_short_on_overbought():
    st = get_strategy("ai_martin")
    assert st.params["use_short"] is True
    sig = st.on_candle(_martin_ctx(100.0, rsi=75.0))   # 100-35=65 超买
    assert sig is not None and sig.side == "sell" and "做空" in sig.reason


def test_ai_martin_short_adds_with_multiplier():
    st = get_strategy("ai_martin")
    st.on_fill("BTC/USDT", "sell", 100.0)            # 首单做空
    st._entry_px, st._first_entry = 100.0, 100.0
    st._adds = 1                                     # 第 2 次加仓才按 multiplier 放大
    sig = st.on_candle(_martin_ctx(102.0, position=-1.0))   # 上涨 2% > 间距 1.5%
    assert sig is not None and sig.side == "sell" and "加空" in sig.reason
    assert sig.size_pct > st.params["base_size_pct"], "倍投应放大仓位"


def test_ai_martin_short_blocks_add_in_strong_uptrend():
    st = get_strategy("ai_martin")
    st.on_fill("BTC/USDT", "sell", 100.0)
    st._entry_px, st._first_entry = 100.0, 100.0
    sig = st.on_candle(_martin_ctx(102.0, slope=0.05, position=-1.0))  # 强上涨
    assert not (sig is not None and sig.side == "sell"), "强逆势不得加空"


def test_ai_martin_short_circuit_breaker():
    st = get_strategy("ai_martin")
    st.on_fill("BTC/USDT", "sell", 100.0)
    st._entry_px, st._first_entry = 100.0, 100.0
    sig = st.on_candle(_martin_ctx(105.0, position=-1.0))   # +5% = stop_pct
    assert sig is not None and sig.side == "buy" and "熔断" in sig.reason


def test_ai_martin_short_take_profit():
    st = get_strategy("ai_martin")
    st.on_fill("BTC/USDT", "sell", 100.0)
    st._entry_px, st._first_entry = 100.0, 100.0
    sig = st.on_candle(_martin_ctx(97.5, position=-1.0))    # -2.5% > tp 2%
    assert sig is not None and sig.side == "buy" and "止盈" in sig.reason


def test_ai_martin_short_disabled():
    st = get_strategy("ai_martin")
    st.update_params({"use_short": False})
    assert st.on_candle(_martin_ctx(100.0, rsi=80.0)) is None
