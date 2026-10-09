"""交易所费率配置回归：settings 字段 + fee_profile 注入回测（OKX 用户费率）。

背景（2026-10 合约改造第三步）：用户 OKX 费率入库——
- settings 新增 exchange_spot/contract_maker/taker/funding（默认=用户实测费率）
- web/api/evolve.py _CONFIG_KEYS 白名单可改可持久化
- web/api/backtest.py fee_profile 三档（""=legacy 0.001 / "spot" / "contract"）
"""
import numpy as np
import pandas as pd

from backtest.engine import BacktestConfig, run_backtest


def _fee_kwargs():
    from web.api.backtest import _fee_kwargs

    class _B:
        fee_profile = ""

    assert _fee_kwargs(_B()) == {}, "legacy 档不应覆盖费率"

    class _B_spot(_B):
        fee_profile = "spot"

    kw = _fee_kwargs(_B_spot())
    assert abs(kw["maker_fee_rate"] - 0.0008) < 1e-9
    assert abs(kw["taker_fee_rate"] - 0.001) < 1e-9

    class _B_ct(_B):
        fee_profile = "contract"

    kw = _fee_kwargs(_B_ct())
    assert abs(kw["maker_fee_rate"] - 0.0002) < 1e-9
    assert abs(kw["taker_fee_rate"] - 0.0005) < 1e-9
    assert "funding_rate" in kw


def test_settings_fee_fields_exist():
    """settings 费率字段已入库（默认=OKX 用户实测值）。"""
    from config.settings import settings
    assert abs(settings.exchange_spot_maker_fee - 0.0008) < 1e-9
    assert abs(settings.exchange_spot_taker_fee - 0.001) < 1e-9
    assert abs(settings.exchange_contract_maker_fee - 0.0002) < 1e-9
    assert abs(settings.exchange_contract_taker_fee - 0.0005) < 1e-9
    assert settings.exchange_contract_funding_rate > 0


def test_evolve_config_keys_include_fees():
    """evolve 配置白名单已含 5 个费率键（面板可改可持久化）。"""
    from web.api.evolve import _CONFIG_KEYS
    for k in ("exchange_spot_maker_fee", "exchange_spot_taker_fee",
              "exchange_contract_maker_fee", "exchange_contract_taker_fee",
              "exchange_contract_funding_rate"):
        assert k in _CONFIG_KEYS, f"{k} 未进白名单"


def test_contract_profile_backtest_runs():
    """contract 档费率跑通真实回测（maker/taker/funding 生效，不抛错）。"""
    n = 300
    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    px = 100 * np.exp(np.linspace(0, 0.1, n) + 0.02 * np.sin(np.linspace(0, 6 * np.pi, n)))
    df = pd.DataFrame({
        "open": px * 0.999, "high": px * 1.002, "low": px * 0.998,
        "close": px, "volume": rng.integers(1000, 5000, n),
    }, index=idx)
    cfg = BacktestConfig(symbol="BTC/USDT", timeframe="15m", strategy_name="dual_ma",
                         strategy_params={"fast_period": 5, "slow_period": 20},
                         start_cash=10000.0, fee_rate=0.0005, maker_fee_rate=0.0002,
                         taker_fee_rate=0.0005, funding_rate=0.00000313,
                         slippage=0.0005, leverage=1.0, contract_short=True)
    r = run_backtest(df, cfg, bootstrap=False)
    assert r["metrics"] is not None
    assert len(r["trades"]) > 0, "应产生交易"
