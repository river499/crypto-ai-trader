"""纸面账户 做空+杠杆 记账回归测试（S2，口径镜像 backtest/_matching.py）。"""
import pytest

from exchange.paper import PaperAccount


def test_legacy_behavior_unchanged():
    """默认（leverage=1, short_enabled=False）：余额不足/持仓不足仍抛错（旧行为）。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0)
    pa.apply_fill("BTC/USDT", "buy", 2.0, 5000.0)   # 花光
    with pytest.raises(ValueError):
        pa.apply_fill("BTC/USDT", "buy", 1.0, 100.0)  # 余额不足
    with pytest.raises(ValueError):
        pa.apply_fill("BTC/USDT", "sell", 3.0, 100.0)  # 持仓不足（无做空）
    assert pa.positions["BTC/USDT"]["qty"] == 2.0


def test_leverage_allows_cash_debt():
    """leverage=2：买入名义仓位超过现金 → 现金负债（equity 口径仍正确）。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0, leverage=2.0)
    pa.apply_fill("BTC/USDT", "buy", 3.0, 5000.0)   # 名义 15000 > 现金 10000 → 负债 5000
    assert pa.cash < 0
    # equity = cash + qty×price = -5000 + 15000 = 10000（初始现金，P&L 0）
    assert abs((pa.cash + 3.0 * 5000.0) - 10000.0) < 1e-9


def test_short_open_and_cover():
    """short_enabled：position==0 的 sell 开空（负仓位、现金收 proceeds），buy 回补。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0, short_enabled=True)
    r = pa.apply_fill("BTC/USDT", "sell", 10.0, 100.0)  # 开空
    assert r["position"]["qty"] == -10.0
    assert pa.cash == 10000.0 + 1000.0                  # 卖出收 proceeds
    # 回补（平空）：价格 80 → 赚 (100-80)×10
    r2 = pa.apply_fill("BTC/USDT", "buy", 10.0, 80.0)
    assert r2["position"]["qty"] == 0.0
    assert abs(pa.cash - (11000.0 - 800.0)) < 1e-9      # 付 800 买回
    # 平空后再买开多照常
    pa.apply_fill("BTC/USDT", "buy", 1.0, 80.0)
    assert pa.positions["BTC/USDT"]["qty"] == 1.0


def test_short_requires_enabled():
    """short_enabled=False 时 sell 开空仍拒绝（做空是显式开关）。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0)
    with pytest.raises(ValueError):
        pa.apply_fill("BTC/USDT", "sell", 1.0, 100.0)


def test_short_fifo_amortization():
    """分批开空 FIFO 摊销：先开 5@100 再开 5@120，回补 5 用最早批次（成本100）。"""
    pa = PaperAccount(start_cash=10000.0, fee_rate=0.0, short_enabled=True)
    pa.apply_fill("BTC/USDT", "sell", 5.0, 100.0)
    pa.apply_fill("BTC/USDT", "sell", 5.0, 120.0)
    assert pa.positions["BTC/USDT"]["qty"] == -10.0
    assert pa.positions["BTC/USDT"]["short_lots"] == [(5.0, 100.0), (5.0, 120.0)]
    pa.apply_fill("BTC/USDT", "buy", 5.0, 90.0)
    # 最早批次成本 100：回补 5@90 → 现金变化 -450；剩余 short_lots=[(5.0,120.0)]
    assert pa.positions["BTC/USDT"]["short_lots"] == [(5.0, 120.0)]
    assert abs(pa.cash - (10000.0 + 5 * 100.0 + 5 * 120.0 - 5 * 90.0)) < 1e-9
