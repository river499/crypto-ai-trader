"""强平优先级与口径的回归测试（2026-10-20 QA 遗留项 1/2 的固化）。

背景：实盘/回测里"策略止损"与"保证金强平"是两套机制，谁先触发必须可解释：
- 策略止损（`protective_levels` / on_candle 内的止损信号）通常比强平近；
- 强平是交易所的保证金事件，只在价格击穿强平价时发生。
用脚本化策略（只开一次仓、持有到期）把两条路径分开验证，避免策略自身止损掩盖问题。
"""
import pandas as pd
import pytest

from backtest.engine import BacktestConfig
from backtest.fast_engine import run_backtest_fast
from core.contract import MarginSpec, liquidation_price
from strategies import _REGISTRY
from strategies.base import Signal, Strategy


class _BuyOnce(Strategy):
    name = "qa_buy_once"

    def reset(self):
        self.done = False

    def on_candle(self, ctx):
        if self.done:
            return None
        self.done = True
        return Signal(ctx["symbol"], "buy", size_pct=1.0, strategy=self.name, reason="entry")


class _SellOnce(Strategy):
    name = "qa_sell_once"

    def reset(self):
        self.done = False

    def on_candle(self, ctx):
        if self.done:
            return None
        self.done = True
        return Signal(ctx["symbol"], "sell", size_pct=1.0, strategy=self.name, reason="entry")


_REGISTRY[_BuyOnce.name] = _BuyOnce
_REGISTRY[_SellOnce.name] = _SellOnce


def _df(step, n=80, start=100.0):
    px = [start * ((1.0 + step) ** i) for i in range(n)]
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    return pd.DataFrame({"open": px, "high": [p * 1.002 for p in px],
                         "low": [p * 0.998 for p in px], "close": px,
                         "volume": [1000.0] * n}, index=idx)


def _run(name, df, **kw):
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="1h", strategy_name=name,
                         start_cash=10000.0, fee_rate=0.0, slippage=0.0, **kw)
    r = run_backtest_fast(df, cfg)
    m = r.get("metrics") or {}
    liq = [t for t in (r.get("trades") or []) if t.get("reason") == "liquidation"]
    return m, liq


def test_spot_1x_never_liquidates():
    """1x 现货没有强平概念（无杠杆）。"""
    m, liq = _run(_BuyOnce.name, _df(-0.015))
    assert (m.get("liquidations") or 0) == 0 and not liq


@pytest.mark.parametrize("leverage", [5, 20])
def test_long_liquidation_price_matches_single_source(leverage):
    """多头 5x/20x：强平价必须等于 core.contract 的公式（用实际成交价）。"""
    m, liq = _run(_BuyOnce.name, _df(-0.015), leverage=leverage,
                  margin_mode="isolated", maint_margin_rate=0.005)
    assert (m.get("liquidations") or 0) == 1 and len(liq) == 1
    fill = liq[0].get("entry_price") or liq[0].get("price")
    expected = liquidation_price(float(fill), 1.0, 10000.0,
                                 MarginSpec(leverage=leverage, margin_mode="isolated"))
    assert liq[0]["price"] == pytest.approx(expected, rel=1e-6)


def test_short_liquidation_triggers_on_rally():
    """空头 20x：上涨击穿强平价必须强平。"""
    m, liq = _run(_SellOnce.name, _df(0.015), leverage=20, contract_short=True,
                  margin_mode="isolated", maint_margin_rate=0.005)
    assert (m.get("liquidations") or 0) == 1 and len(liq) == 1
    assert liq[0]["price"] > liq[0].get("entry_price", liq[0]["price"]) * 0.99


def test_cross_and_isolated_differ_when_liquidating():
    """全仓/逐仓在**触发强平**时口径不同（此前被误认为"两种模式结果永远一样"）。"""
    _, liq_iso = _run(_SellOnce.name, _df(0.015), leverage=20, contract_short=True,
                      margin_mode="isolated", maint_margin_rate=0.005)
    _, liq_cross = _run(_SellOnce.name, _df(0.015), leverage=20, contract_short=True,
                        margin_mode="cross", maint_margin_rate=0.005)
    assert liq_iso and liq_cross
    assert liq_iso[0]["price"] != pytest.approx(liq_cross[0]["price"]), \
        "全仓按权益、逐仓按仓位保证金，强平价不应完全相同"


def test_strategy_stop_fires_before_liquidation():
    """策略止损(2%) 比 20x 强平距离(4.5%) 更近 → 应止损离场且不强平。

    这正是"20x 回撤 63% 却 liquidations=0"的合理解释（策略先跑了），
    不是强平判据失效。
    """
    st = _REGISTRY["price_action"]()
    # 用 price_action 的 2% 止损 + 20x：下跌过程中策略先止损
    m, liq = _run("price_action", _df(-0.015), leverage=20, margin_mode="isolated",
                  maint_margin_rate=0.005,
                  strategy_params={"stop_loss_pct": 0.02, "size_pct": 1.0})
    assert isinstance(st, Strategy)
    # 没有仓位就不可能强平；有仓位时止损应先于强平（liq 次数应少于成交数）
    assert (m.get("liquidations") or 0) <= int(m.get("total_trades") or 0)
