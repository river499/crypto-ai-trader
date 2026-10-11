"""全局做空+杠杆 S3：实盘引擎 settings 接线守卫测试。"""
import inspect


def test_settings_carry_contract_switches():
    """settings 源带全局做空/杠杆开关（默认现货语义）。"""
    from config.settings import settings
    assert settings.strategy_short_enabled is False
    assert settings.contract_leverage == 1.0


def test_engine_passes_switches_to_paper_account():
    """_bootstrap_mode 的 PaperAccount 必须接收 settings 开关（防死配置回归）。"""
    from engine import trading_engine
    src = inspect.getsource(trading_engine)
    assert "short_enabled=settings.strategy_short_enabled" in src
    assert "leverage=settings.contract_leverage" in src
