"""回测引擎做空支持回归：contract_short 开空/平空/负仓位/盈亏方向。

背景（2026-10 合约改造第二步）：用户 OKX 合约账户支持做空。撮合层
contract_short=True 时：position==0 的 sell 开空（负仓位）、position<0 的
buy 平空（FIFO 反向摊销）。equity=cash+position×price 对负仓位天然正确。
验证不依赖策略注册，直接用固定时序策略调 run_matching_loop。
"""
import numpy as np
import pandas as pd

from backtest._matching import run_matching_loop
from backtest.engine import BacktestConfig
from indicators.vectorized import precompute_indicator_series
from strategies.base import Signal, Strategy


class _FixedShortStrategy(Strategy):
    """固定时序：第 50 根开空 → 第 150 根平空 → 之后空仓。"""
    name = "fixed_short"
    default_params = {}

    def __init__(self):
        super().__init__()
        self._step = 0

    def reset(self):
        super().reset()
        self._step = 0

    def on_candle(self, ctx: dict):
        self._step += 1
        position = ctx.get("position", 0.0)
        if self._step == 50 and position == 0:
            return Signal(ctx["symbol"], "sell", 0.5, strategy=self.name, reason="开空")
        if self._step == 150 and position < 0:
            return Signal(ctx["symbol"], "buy", 1.0, strategy=self.name, reason="平空")
        return None


def _df() -> pd.DataFrame:
    n = 200
    px = 100 * np.exp(np.concatenate([np.linspace(0, 0.10, n // 2),
                                      np.linspace(0.10, 0.0, n - n // 2)]))
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    return pd.DataFrame({
        "open": px * 0.999, "high": px * 1.002, "low": px * 0.998,
        "close": px, "volume": np.full(n, 1000.0),
    }, index=idx)


def _run(cfg: BacktestConfig, df: pd.DataFrame) -> dict:
    closes = df["close"].to_numpy(float)
    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    vols = df["volume"].to_numpy(float)
    series = precompute_indicator_series(closes, opens, highs, lows, vols,
                                         ma_fast_period=10, ma_slow_period=30)
    st = _FixedShortStrategy()
    st.reset()
    return run_matching_loop(
        data=df, cfg=cfg, strategy=st,
        closes=closes, opens=opens, highs=highs, lows=lows,
        series=series, need_sr=False, sr_series=None, pa_series=None,
        volumes=vols, record_buy_trades=True)


def _cfg(**kw) -> BacktestConfig:
    base = dict(symbol="BTC/USDT", timeframe="15m", strategy_name="fixed_short",
                strategy_params={}, start_cash=10000.0, fee_rate=0.0,
                slippage=0.0, leverage=1.0, contract_short=True)
    base.update(kw)
    return BacktestConfig(**base)


def test_short_open_and_cover_accounting():
    """开空→平空闭环：sell 开空负仓位、buy 平空归零、pnl 方向正确。"""
    r = _run(_cfg(), _df())
    trades = r["trades"]
    sides = [t["side"] for t in trades]
    assert len(trades) >= 2 and "sell" in sides and "buy" in sides, f"sides={sides}"
    open_t, cover_t = trades[0], next(t for t in trades if t["side"] == "buy")
    assert open_t["reason"] == "开空" and cover_t["reason"] == "平空"
    # R3：开空轮的平均建仓价必须是开空成交价（曾为 0.0）
    assert open_t["entry_price"] > 0, f"开空轮 entry_price 应为开空价: {open_t['entry_price']}"
    assert abs(open_t["entry_price"] - open_t["price"]) < 1e-6, \
        f"开空轮 entry_price 应等于成交价: {open_t['entry_price']} vs {open_t['price']}"
    # 空头卖高买低 → 盈利（行情第 150 根已从峰值回落）
    assert cover_t["pnl"] > 0, f"空头应卖高买低盈利: {cover_t['pnl']}"
    assert abs(r["position"]) < 1e-6, f"平空后仓位应归零: {r['position']}"
    # equity 应含空头完整收益（开空 cash 增加、平空扣回）
    assert r["equity_curve"][-1] > 10000.0, "空头盈利应推高最终权益"


def test_short_disabled_keeps_spot_semantics():
    """contract_short=False（默认）：sell 无法开空 → 无空头成交。"""
    r = _run(_cfg(contract_short=False), _df())
    # 现货下第 50 根 sell（position==0）被忽略（无持仓可平）→ 只有 0 笔
    assert len(r["trades"]) == 0, f"现货模式不应产生做空成交: {r['trades']}"
    assert r["position"] == 0.0


def test_short_with_fees_records_both_sides():
    """带手续费：开空和平空都记录、手续费计入 pnl。"""
    cfg = _cfg(fee_rate=0.001, maker_fee_rate=0.001, taker_fee_rate=0.001)
    r = _run(cfg, _df())
    trades = r["trades"]
    assert len(trades) == 2, f"应有开空+平空两笔: {trades}"
    cover = next(t for t in trades if t["side"] == "buy")
    # 手续费 0.1% × 名义：平空 pnl = 毛收益 - fee（应仍为正但小于无费情形）
    assert cover["fee"] > 0 and cover["pnl"] < 6.0, f"手续费应扣减 pnl: {cover}"
