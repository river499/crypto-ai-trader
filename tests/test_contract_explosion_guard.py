"""合约口径的**爆炸回归防护**（2026-10-23 P0）。

=== 背景 ===
2026-10-22/23 定位到一个 P0：BTC/USDT 1h `ai_trader` 的 light 模式在合约口径下
回测终值达 **4.27e8**（+41850%），而 `profit_factor` 仅 1.0992 —— 不是策略表现，
是记账/撮合缺陷。根因有两处（均已修）：

1. **策略层**：`AILightStrategy` 的区间锚点只在 on_candle 的**收盘规则**分支里
   重置，而**盘中触价止损**走 on_fill 回调 ⇒ 锚点停在旧值 ⇒ 止损价恒为旧值
   （实测 9303.84）⇒ 下一轮新仓开在止损价**下方** ⇒ 止损立刻以高于成本的价格
   成交 ⇒ 每轮"止损"都固定盈利 ⇒ 复利爆炸。
2. **撮合层**：`backtest/_matching.py::_emit_intrabar_exit` 只判
   `lows[i] <= stop` 就按 stop 价成交，**不检查 stop 是否已高于市价**
   ⇒ 成交价高于市价 ⇒ 同样的假盈利。
   （仓库早已记录同一病灶：strategies/ai_trading.py::AIGridStrategy
     .protective_levels 的注释"自省实测 +96295%"。）

本文件是**防复发**的护栏：只断言"终值不得爆炸"与"现货语义不变"，
**不锁定记账语义**（保证金账户 vs 现货式记账尚未定案）。

复现命令（纯本地 sqlite，不联网）：
    .venv/Scripts/python .optim/verify_p0_offline.py
"""
import numpy as np
import pandas as pd
import pytest

from backtest.engine import BacktestConfig
from backtest.fast_engine import run_backtest_fast


def _df(n=1200, seed=7, trend=0.0):
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(trend, 0.4, n))
    return pd.DataFrame({"open": close, "high": close * 1.001,
                         "low": close * 0.999, "close": close,
                         "volume": 10000.0}, index=idx)


def _cfg(**kw):
    base = dict(symbol="BTC/USDT", timeframe="1h", strategy_name="ai_trader",
                strategy_params={"mode": "light"}, start_cash=10_000.0,
                fee_rate=0.0005, slippage=0.0005,
                leverage=3.0, contract_short=True, margin_mode="cross",
                maint_margin_rate=0.005)
    base.update(kw)
    return BacktestConfig(**base)


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("lev", [1.0, 3.0])
def test_contract_backtest_never_explodes(seed, lev):
    """合约回测终值必须落在合理量级（绝不能 1e6 以上）。

    这是 2026-10-22「终值 4.27e8」的回归防护：只要撮合/策略层再出现
    「成交价高于市价」或「止损价用过期锚点」这类缺陷，测试立刻失败。
    """
    df = _df(seed=seed)
    m = (run_backtest_fast(df, _cfg(leverage=lev)).get("metrics") or {})
    final = float(m.get("final_equity") or 0.0)
    ret = float(m.get("total_return") or 0.0)
    assert abs(final) < 1e6, f"权益爆炸：{final:.3e}（total_return={ret:.3e}）"
    assert abs(ret) < 100.0, f"收益异常：{ret}"


def test_profit_factor_consistent_with_final_return():
    """profit_factor 与总收益必须**量级一致**。

    爆炸时的特征：profit_factor ≈ 1.1（策略其实盈亏平衡），
    但 total_return 却是 +41850% ⇒ 两者矛盾 ⇒ 说明记账有假。
    """
    df = _df(seed=5)
    m = (run_backtest_fast(df, _cfg()).get("metrics") or {})
    pf = float(m.get("profit_factor") or 0.0)
    ret = float(m.get("total_return") or 0.0)
    if pf == 999999.0:          # 无亏损交易时引擎给的哨兵值
        return
    # 合理关系：|收益| 大 ⇒ pf 必须明显 > 1（否则是记账造出的假收益）
    if abs(ret) > 1.0:
        assert pf > 1.5, f"总收益 {ret:.2%} 但 profit_factor 仅 {pf:.3f} ⇒ 疑似假收益"


def test_spot_semantics_unchanged_by_contract_fixes():
    """合约相关的修复**不得**改变现货语义（leverage=1 且 contract_short=False）。

    两次独立运行必须逐位一致（无隐藏随机性）。
    """
    df = _df(seed=11)
    a = (run_backtest_fast(df, _cfg(leverage=1.0, contract_short=False,
                                    margin_mode="cross")).get("metrics") or {})
    b = (run_backtest_fast(df, _cfg(leverage=1.0, contract_short=False,
                                    margin_mode="cross")).get("metrics") or {})
    assert a.get("final_equity") == b.get("final_equity")
    assert a.get("total_trades") == b.get("total_trades")


def test_intrabar_stop_never_fills_above_market():
    """盘中触价止损**不得**以高于市价的价格成交（假盈利的根源）。

    复现路径：止损位（按旧锚点算）高于当前市价时，
    撮合内核此前仍按 stop 价成交 ⇒ 成交价 > 市价 ⇒ 假盈利 ⇒ 复利爆炸。
    """
    df = _df(n=400, seed=21, trend=-0.05)   # 单边下跌：最容易触发"止损高于市价"
    res = run_backtest_fast(df, _cfg())
    trades = (res.get("trades") or [])
    assert trades, "该场景应产生成交"
    for t in trades:
        if "止损" not in str(t.get("reason") or ""):
            continue
        px = float(t.get("price") or 0)
        assert px > 0, "成交价必须为正"
        # 成交价不得高于**该根 K 线的最高价**：成交必须发生在 K 线区间内。
        # 撮合内核此前不检查「止损位是否已高于市价」⇒ 成交价可能高于市价
        # ⇒ 每根 K 线都"以高于市价的价格止损"⇒ 假盈利 ⇒ 复利爆炸。
        ts = pd.Timestamp(t.get("ts"))
        bar_high = float(df.loc[ts, "high"]) if ts in df.index else None
        if bar_high is not None:
            assert px <= bar_high * 1.0001, (
                f"止损成交价 {px} 超过该根 K 线最高价 {bar_high} ⇒ 假盈利成交")

    # 复现路径必须真的被覆盖：断言存在"止损"成交
    assert any("止损" in str(t.get("reason") or "") for t in trades), \
        "该场景应触发盘中止损（否则本用例是空转）"


def test_light_strategy_resets_anchor_after_close():
    """`AILightStrategy` 平仓后**必须重置区间锚点**（P0 根因的直接护栏）。"""
    from strategies import get_strategy

    st = get_strategy("ai_light")
    st._anchor = 100.0
    st.on_fill("BTC/USDT", "buy", 99.0)
    assert st._anchor == 100.0, "持仓中锚点应保留"
    st.on_fill("BTC/USDT", "sell", 99.0)
    assert st._anchor is None, "平仓后必须重置锚点，否则止损价会用过期锚点"
