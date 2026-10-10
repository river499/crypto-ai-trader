"""AI 参数配置 API 契约：GET 附带注册表元数据 + 白名单冻结 + POST 校验。"""
import pytest
from fastapi.testclient import TestClient


class _StubEvolve:
    """最小 EvolveEngine 桩：只提供 config_keys 与 apply_config。"""

    config_keys = {"symbols": ["BTC/USDT"], "timeframe": "15m",
                   "factor_miner_episodes": 8, "strategy_drl_enabled": False}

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
    assert d["config"]["factor_miner_episodes"] == 8
    groups = d["meta"]["groups"]
    assert [g["key"] for g in groups] == ["factor", "strategy", "evolve", "risk", "advanced"]
    assert sum(len(g["params"]) for g in groups) == 71
    adv = next(g for g in groups if g["key"] == "advanced")
    assert adv["collapsed"] is True


def test_config_whitelist_frozen_contract():
    """白名单键集合冻结：改注册表不能悄悄加/减可热改项。"""
    from web.api.evolve import _CONFIG_KEYS
    expected = {
        "symbols", "timeframe", "factor_miner_interval", "strategy_drl_interval",
        "strategy_drl_enabled", "rolling_window", "rollback_threshold",
        "factor_miner_episodes", "strategy_drl_episodes", "vol_penalty",
        "oos_min_bars", "cross_symbol_oos", "min_new_bars", "confirm_shrink",
        "factor_miner_fitness_mode", "factor_miner_cost_per_turn",
        "factor_miner_net_fitness_scale",
        "strategy_drl_walkforward_obs", "strategy_drl_walkforward_folds",
        "strategy_drl_walkforward_bars", "walkforward_min_trades",
        "strategy_drl_reset_after_rejects",
        "gap01_obs", "gap01_folds", "gap01_bars", "gap01_min_trades",
        "gap01_cost_multiplier", "gap01_fail_reset_after", "gap01_stable_pass_required",
        "strategy_drl_longwindow_obs", "strategy_drl_longwindow_30d_bars",
        "strategy_drl_longwindow_90d_bars", "strategy_drl_longwindow_every_n",
        "train_time_budget", "min_train_gap_sec", "train_on_demo", "anchor_max_fitness",
        "strategy_drl_population", "strategy_drl_n_episodes",
        "strategy_drl_ppo_epochs", "strategy_drl_min_trade_zone",
        "strategy_drl_replay_capacity", "strategy_drl_replay_mix_ratio",
        "reject_downshift_after",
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
    r = api.post("/api/evolve/config", json={"factor_miner_episodes": 16})
    assert r.status_code == 200, r.text
    assert r.json()["applied"]["factor_miner_episodes"] == 16
