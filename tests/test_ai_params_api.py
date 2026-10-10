"""AI 参数配置 API 契约：GET 附带注册表元数据 + 白名单冻结 + POST 校验。"""
import pytest
from fastapi.testclient import TestClient


class _StubEvolve:
    """最小 EvolveEngine 桩：只提供 config_keys 与 apply_config。"""

    config_keys = {"engine_symbols": ["BTC/USDT"], "engine_timeframe": "15m",
                   "factor_episodes": 8, "strategy_enabled": False}

    async def apply_config(self, changes):
        return {"ok": True, "applied": changes, "persisted": False}


class _StubEngine:
    evolve = _StubEvolve()


@pytest.fixture
def api():
    from fastapi import FastAPI
    from web.api.evolve import router
    app = FastAPI()
    app.include_router(router)
    app.state.engine = _StubEngine()
    return TestClient(app)


def test_config_get_returns_registry_meta(api):
    """GET /config 同时返回当前值与分组元数据。"""
    r = api.get("/api/evolve/config")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["config"]["factor_episodes"] == 8
    groups = d["meta"]["groups"]
    assert [g["key"] for g in groups] == ["factor", "strategy", "evolve", "risk", "advanced"]
    assert sum(len(g["params"]) for g in groups) == 74  # 71→74：3 个死设置补字段
    adv = next(g for g in groups if g["key"] == "advanced")
    assert adv["collapsed"] is True


def test_config_whitelist_frozen_contract():
    """白名单键集合冻结：改注册表不能悄悄加/减可热改项。"""
    from web.api.evolve import _CONFIG_KEYS
    expected = {
        "engine_symbols", "engine_timeframe", "factor_interval", "strategy_interval",
        "strategy_enabled", "engine_rolling_window", "engine_rollback_threshold",
        "factor_episodes", "strategy_episodes", "risk_vol_penalty",
        "risk_oos_min_bars", "risk_cross_symbol_oos", "engine_min_new_bars", "confirm_shrink",
        "factor_fitness_mode", "factor_cost_per_turn",
        "factor_net_fitness_scale",
        "obs_walkforward_enabled", "obs_walkforward_folds",
        "obs_walkforward_bars", "obs_walkforward_min_trades",
        "strategy_reset_after_rejects",
        "obs_gap01_enabled", "obs_gap01_folds", "obs_gap01_bars", "obs_gap01_min_trades",
        "obs_gap01_cost_multiplier", "obs_gap01_fail_reset_after", "obs_gap01_stable_pass_required",
        "obs_longwindow_enabled", "obs_longwindow_30d_bars",
        "obs_longwindow_90d_bars", "obs_longwindow_every_n",
        "factor_train_time_budget", "engine_min_train_gap_sec", "engine_train_on_demo", "engine_anchor_max_fitness",
        "strategy_population", "strategy_n_episodes",
        "strategy_ppo_epochs", "strategy_min_trade_zone",
        "strategy_replay_capacity", "strategy_replay_mix_ratio",
        "engine_reject_downshift_after",
        "engine_stall_rounds", "engine_rounds_keep", "engine_stop_training_grace",
        "exchange_spot_maker_fee", "exchange_spot_taker_fee",
        "exchange_contract_maker_fee", "exchange_contract_taker_fee",
        "exchange_contract_funding_rate",
    }
    assert _CONFIG_KEYS == expected, (
        f"多: {sorted(_CONFIG_KEYS - expected)} 少: {sorted(expected - _CONFIG_KEYS)}")


def test_config_post_rejects_unknown_key(api):
    """未知键仍返回 422（白名单校验不因派生而放松）。"""
    r = api.post("/api/evolve/config", json={"not_a_param": 1})
    assert r.status_code == 422


def test_config_post_accepts_registry_key(api):
    """注册表内的可热改键可提交（走 stub apply_config）。"""
    r = api.post("/api/evolve/config", json={"factor_episodes": 16})
    assert r.status_code == 200, r.text
    assert r.json()["applied"]["factor_episodes"] == 16
