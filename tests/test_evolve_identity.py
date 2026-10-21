"""训练身份指纹与因子 OOS 基线隔离测试（Task 4）。

1. _identity_mismatch：缺身份字段（旧锚点）与跨 symbol/timeframe/config 均不可比；
2. 训练路径：身份一致的锚点仍保护，身份不一致（旧锚点缺字段）不压新模型；
3. 因子挖掘：OOS 安检不过的因子不得成为 factor best，也不得发布级联因子文件。
"""

import pytest

import drl.evolve_engine as ev
from backtest.data_loader import generate_demo
from core.bus import EventBus
from drl.agent import ACAgent
from drl.evolve_engine import EvolveEngine, _identity_mismatch, _training_identity
from tests.test_drl_optimizations import _MetaDB


def _agent():
    return ACAgent(state_dim=2, n_actions=2, hidden=(2, 2), seed=7)


def test_identity_mismatch_blocks_cross_symbol_comparison():
    anchor = {"model": "strategy_drl", "symbol": "BTC/USDT", "timeframe": "1h",
              "state_window": 1, "factor_signature": "", "config_fingerprint": "abc"}
    current = {**anchor, "symbol": "ETH/USDT"}
    reason = _identity_mismatch(anchor, current)
    assert reason is not None and "symbol" in reason


def test_identity_mismatch_blocks_timeframe_change():
    anchor = {"model": "strategy_drl", "symbol": "BTC/USDT", "timeframe": "1h",
              "state_window": 1, "factor_signature": "", "config_fingerprint": "abc"}
    current = {**anchor, "timeframe": "15m"}
    assert _identity_mismatch(anchor, current) is not None


def test_missing_identity_is_unknown_not_comparable():
    anchor = {"symbol": "BTC/USDT"}
    current = {"symbol": "BTC/USDT"}
    reason = _identity_mismatch(anchor, current)
    assert reason is not None and "缺少身份字段" in reason


def test_matching_identity_is_comparable():
    anchor = {"model": "strategy_drl", "symbol": "BTC/USDT", "timeframe": "1h",
              "state_window": 4, "factor_signature": "a", "config_fingerprint": "abc"}
    current = dict(anchor)
    assert _identity_mismatch(anchor, current) is None


def test_training_identity_is_deterministic_canonical():
    a = _training_identity("strategy_drl", "BTC/USDT", "1h",
                           config={"b": 2, "a": 1})
    b = _training_identity("strategy_drl", "BTC/USDT", "1h",
                           config={"a": 1, "b": 2})
    assert a["config_fingerprint"] == b["config_fingerprint"]
    assert a["symbol"] == "BTC/USDT" and a["timeframe"] == "1h"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    eng = EvolveEngine(_MetaDB(), EventBus(), tmp_path / "models")
    eng._rolling_window = 200
    df = generate_demo(timeframe="1h", n=400, seed=42)

    async def _fake_fetch(symbol: str = "", bars: int = 0):
        return df
    monkeypatch.setattr(eng, "_fetch_latest_data", _fake_fetch)
    holder = {"result": None}
    monkeypatch.setattr(ev, "train_factor_miner",
                        lambda df_, mat=None, cfg=None, on_progress=None: holder["result"])
    return eng, holder


def _factor_result(oos_valid=True, fitness=0.6, oos_ret=0.05):
    """带方向证据（rank_ic）与样本外净收益（oos_ret）的报告 —— 2026-10 部署门要求。

    oos_ret>0 才走"安检通过"路径；未带/非正 ⇒ 被 `_oos_gate_passed` 净收益硬门拦下。
    """
    return {
        "agent": _agent(),
        "history": [{"best_fitness": fitness}],
        "composite": None,
        "weights": {},
        "selected_factors": ["rsi(close,14)"],
        "report": {"enabled": True, "valid": oos_valid, "reason": "",
                   "rank_ic": 0.05},
        "oos_ret": oos_ret,
    }


@pytest.mark.asyncio
async def test_factor_oos_rejected_does_not_become_best_and_no_cascade_files(engine, monkeypatch):
    """OOS 安检不过的因子：只存档，不写 best、不发布级联（npy/权重/元数据）。"""
    eng, holder = engine
    holder["result"] = _factor_result(oos_valid=False)

    await eng._train_factor_miner_once()

    assert eng.zoo.best_fitness("factor_miner") is None, "被拦因子不得成为 best"
    assert not eng.zoo._best_path("factor_miner").exists(), "best 文件不得生成"
    # 级联文件不得生成
    cascade_files = [p for p in eng.zoo.models_dir.glob("_cascade_*")]
    assert cascade_files == [], f"被拦因子不得发布级联文件: {cascade_files}"
    # 存档留证且不占版本名额
    arch_dir = eng.zoo._model_dir("factor_miner") / "archive"
    assert arch_dir.exists() and any(arch_dir.glob("*.json.gz"))
    assert not eng.zoo.list_versions("factor_miner")
    assert eng._factor_miner_status["oos_rejected"]


@pytest.mark.asyncio
async def test_factor_oos_passed_becomes_best(engine, monkeypatch):
    eng, holder = engine
    holder["result"] = _factor_result(oos_valid=True)

    await eng._train_factor_miner_once()

    assert eng.zoo.best_fitness("factor_miner") == 0.6
    assert eng._factor_miner_status["oos_rejected"] == ""


def test_factor_identity_fingerprint_includes_fitness_mode():
    """fitness_mode/cost_per_turn 纳入 config 指纹（2026-09-29 成本对齐修复）。

    旧 ic 口径 fitness≈0.35 与新的 net 口径不同量级，若不入指纹，
    _identity_mismatch 会判"可比"然后 _should_rollback 把新模型压回旧锚点，
    训练目标切换被回退保护抵消。入指纹后新旧口径自动判不可比、重建基线。
    """
    base = _training_identity(
        "factor_miner", "ETH/USDT", "5m", state_window=1,
        config={"episodes": 8, "ic_window": 120, "corr_threshold": 0.85,
                "train_ratio": 0.6, "val_ratio": 0.2, "action_masking": True})

    net = _training_identity(
        "factor_miner", "ETH/USDT", "5m", state_window=1,
        config={"episodes": 8, "ic_window": 120, "corr_threshold": 0.85,
                "train_ratio": 0.6, "val_ratio": 0.2, "action_masking": True,
                "fitness_mode": "net", "cost_per_turn": 0.002})

    ic = _training_identity(
        "factor_miner", "ETH/USDT", "5m", state_window=1,
        config={"episodes": 8, "ic_window": 120, "corr_threshold": 0.85,
                "train_ratio": 0.6, "val_ratio": 0.2, "action_masking": True,
                "fitness_mode": "ic", "cost_per_turn": 0.0})

    assert base["config_fingerprint"] != net["config_fingerprint"], "新旧口径指纹应不同"
    assert net["config_fingerprint"] != ic["config_fingerprint"], "net 与 ic 指纹应不同"
    assert _identity_mismatch({"config_fingerprint": base["config_fingerprint"]}, net) is not None
    assert _identity_mismatch({"config_fingerprint": net["config_fingerprint"]}, ic) is not None


def test_factor_identity_fingerprint_includes_net_clip():
    """net_clip（净分是否钳到 ≥0）纳入 config 指纹（2026-10 fitness 恒 0 修复）。

    量纲/符号口径变了就必须重建基线：修复后新轮 fitness 是**负数**（净亏），
    而旧锚点是 0.0（max(0,·) 压出来的平线）。若指纹不变 → _identity_mismatch
    判"可比" → _should_rollback(-0.09, 0.0)（old<=0 分支：new < old）为真 ⇒
    每一轮新模型都被压回旧 0.0 锚点、训练永远推不动。入指纹后旧锚点自动判
    不可比、重建基线（与 2026-09-29 切 net 口径时同一处理）。
    """
    from drl.evolve_rules import _should_rollback
    cfg = {"episodes": 8, "ic_window": 120, "corr_threshold": 0.85,
           "train_ratio": 0.6, "val_ratio": 0.2, "action_masking": True,
           "fitness_mode": "net", "cost_per_turn": 0.002}
    legacy = _training_identity("factor_miner", "BTC/USDT", "15m",
                                state_window=1, config=dict(cfg))
    signed = _training_identity("factor_miner", "BTC/USDT", "15m",
                                state_window=1, config={**cfg, "net_clip": False})
    clipped = _training_identity("factor_miner", "BTC/USDT", "15m",
                                 state_window=1, config={**cfg, "net_clip": True})

    assert legacy["config_fingerprint"] != signed["config_fingerprint"], \
        "旧锚点（无 net_clip）必须与新口径判不可比"
    assert signed["config_fingerprint"] != clipped["config_fingerprint"], \
        "开关两态必须互不可比（不得拿负分口径去和钳制口径比）"
    assert _identity_mismatch(
        {"config_fingerprint": legacy["config_fingerprint"]}, signed) is not None
    # 反向确认：若不判不可比，回退保护真的会把新负分压回旧 0.0 锚点
    assert _should_rollback(-0.0922, 0.0, 0.95) is True
