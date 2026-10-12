"""因子挖掘接线回归：试验台账（缺口 1）+ 分布报告（缺口 2）（2026-10）。

交付要求"会话级自证"在这里：跑一次**真实** `train_factor_miner`（小样本/短 episode，
台账指向 tmp_path），断言"**能从台账里数出本轮试了几个候选**"——这是缺口 1 的直接验收。
另外锁定：
  * 台账写成的是**同一批数**（候选行 select_score 与训练端候选明细逐个对得上，
    不是"另算一套"）；
  * 分布：轮内统计与手算一致、跨轮滚动随轮次增长且翻转计数正确；
  * 写失败不影响训练主流程（注入异常后训练/评分照常完成）；
  * 落盘位置可配 + **测试里绝不写生产路径**（不传路径时不碰 data/logs/trials.jsonl）；
  * 只增字段：既有 meta/history 键与语义不变；status 透传 distribution / trials_ledger。
"""
import asyncio
import json
from pathlib import Path

import pytest

from drl import trials_ledger as tl
from drl.factor_miner import train_factor_miner
from tests.test_drl_optimizations import _directional_fixture
from tests.test_drl_trials_ledger import _manual_stats

PROD_LEDGER = Path("data") / "logs" / "trials.jsonl"


def _cfg(path=None, **over):
    cfg = {"episodes": 4, "n_episodes": 2, "ppo_epochs": 1, "mini_batch_size": 8,
           "max_steps": 2, "ic_window": 30, "seed": 5, "fitness_mode": "net",
           "cost_per_turn": 0.002, "net_fitness_scale": 500.0,
           "round_no": 11, "symbol": "BTC/USDT", "timeframe": "4h"}
    if path is not None:
        cfg["trials_ledger_path"] = str(path)
    cfg.update(over)
    return cfg


def _rows(path, stage):
    return [r for r in tl.read_records(path) if r["stage"] == stage]


# ===================== 1) 会话级自证：能从台账数出本轮试了几个候选 =====================

def test_ledger_counts_candidates_of_a_real_round(tmp_path):
    """**缺口 1 直接验收**：真实训练一轮后，台账能回答"我试了几个候选、各自多少分"。"""
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p))

    recs = tl.read_records(p)
    eps = [r for r in recs if r["stage"] == "episode" and r["round_no"] == 11]
    cands = res["meta"]["robust_select"]["candidates"]
    # ① 数量：台账候选行数 == 训练端 episodes == 训练端候选明细条数（三处一致）
    assert len(eps) == res["meta"]["episodes"] == len(cands) == 4
    # ② 分值：逐条对得上（台账不是"另算一套数"）
    assert [r["select_score"] for r in eps] == [c["robust_score"] for c in cands]
    assert [r["candidate_id"] for r in eps] == ["ep1", "ep2", "ep3", "ep4"]
    assert all(r["decision"] == "not_chosen" and r["provisional"] is True for r in eps)
    # ③ 每条候选行都带因子列表/种子/标/周期（可复现所需的最小上下文）
    assert all(r["factors"] and r["seed"] == 5 and r["symbol"] == "BTC/USDT"
               and r["timeframe"] == "4h" and r["model"] == "factor_miner" for r in eps)
    # ④ 轮级三种 stage 齐备且可唯一定位
    assert set(r["stage"] for r in recs) == {"episode", "select", "report", "oos"}
    keys = [(r["round_no"], r["candidate_id"], r["stage"]) for r in recs]
    assert len(set(keys)) == len(keys) == 7          # 4 候选 + select + report + oos
    assert res["meta"]["trials_ledger"]["records_this_round"] == 7
    assert res["meta"]["trials_ledger"]["failures"] == 0
    # ⑤ 必填字段齐全（每条）
    for r in recs:
        for k in tl.REQUIRED_FIELDS:
            assert k in r, (k, r)
    # ⑥ 选中行=本轮部署配方（因子与最终返回一致）+ 门判定明细
    sel = _rows(p, "select")[0]
    assert sel["decision"] == "chosen"
    assert sel["factors"] == list(res["selected_factors"])
    rep = _rows(p, "report")[0]
    assert rep["candidate_id"] == "round"
    assert rep["publish_ok"] == res["report"]["valid"]
    assert rep["rank_ic"] == res["report"]["rank_ic"]
    assert rep["oos_ret"] == pytest.approx(res["oos_ret"], abs=1e-9)
    # ⑦ 记录是合法 UTF-8 JSONL（中文 reason 不破行；行数 == 记录数）
    raw = p.read_text(encoding="utf-8").strip().splitlines()
    assert len(raw) == 7 and all(json.loads(ln) for ln in raw)


# ===================== 1b) v2：权重的落盘与对齐 =====================

def test_candidate_and_round_rows_carry_aligned_weights(tmp_path):
    """v2：候选行带**自己的**权重、轮级行带**部署配方**权重，且都与 factors 一一对应同序。"""
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p))
    recs = tl.read_records(p)
    assert all(r["schema"] == tl.LEDGER_SCHEMA == 2 for r in recs)
    # 每条承载配方的记录：weights 键集合 == factors 集合、顺序一致、值有限
    for r in recs:
        status, why = tl.weights_status(r)
        assert status == tl.WEIGHTS_OK, (r["stage"], status, why)
        w = tl.weights_of(r)
        assert list(w) == list(r["factors"]), r["stage"]
        assert set(w) == set(r["factors"])
        assert all(isinstance(v, float) and v == v for v in w.values())
    # 候选行 = 该候选自己的权重（不同候选可以不同）；且带自己的决策时点
    eps = _rows(p, "episode")
    assert all(isinstance(r["decision_t"], int) and r["decision_t"] > 0 for r in eps)
    cands = res["meta"]["robust_select"]["candidates"]
    assert [list(r["weights"]) for r in eps] == [list(c["selected"]) for c in cands]
    # 轮级行 = 最终部署配方（与返回的 selected_factors/weights 对齐）
    for stage in ("select", "report", "oos"):
        row = _rows(p, stage)[0]
        assert row["factors"] == list(res["selected_factors"]), stage
        assert list(row["weights"]) == list(res["selected_factors"]), stage
        assert row["weights_stored"] == res["weights"], (
            f"{stage}: weights_stored 必须 == 引擎落库/级联用的 4 位小数副本")
    # 全精度 vs 4 位副本：同一份权重的两种精度（不改变既有字段语义）
    rep = _rows(p, "report")[0]
    for k, v in tl.weights_of(rep).items():
        assert v == pytest.approx(rep["weights_stored"][k], abs=5e-5)
    # 复现上下文齐备（窗口 + 段位 + 口径 + 决策时点）
    ctx = rep["context"]
    for k in ("exchange", "h", "ic_window", "max_steps", "train_ratio", "val_ratio",
              "nested", "select_ratio", "report_ratio", "train_eval_ratio",
              "fitness_mode", "cost_per_turn", "net_fitness_scale", "net_clip",
              "composite", "n_bars", "n_train", "n_sel", "n_val",
              "window_start_ms", "window_end_ms", "decision_t"):
        assert k in ctx, k
    assert (ctx["n_bars"], ctx["n_train"], ctx["n_val"]) == (
        len(df), res["meta"]["train_bars"],
        res["meta"]["train_bars"] + res["meta"]["val_bars"])
    assert ctx["decision_t"] == res["meta"]["deployed_decision_t"] == rep["decision_t"]
    assert rep["deployed_select_score"] == res["meta"]["deployed_select_fitness"]
    assert rep["deployed_report_score"] == res["meta"]["deployed_report_fitness"]
    # 滚动报告带权重覆盖度（复算方看这个数）
    assert res["meta"]["distribution"]["rolling"]["weights"]["with_weights"] == 1


def test_ledger_weights_rebuild_the_deployed_composite(tmp_path):
    """台账轮级权重重建的组合因子必须与训练端 composite 逐位相同（0.0 偏差）。"""
    import numpy as np
    from factors.mining import composite_factor
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p))
    rep = _rows(p, "report")[0]
    combo = composite_factor(mat, tl.weights_of(rep), method="ic", z_mode="expanding")
    dev = float(np.nanmax(np.abs(combo.to_numpy() - res["composite"].to_numpy())))
    stored = composite_factor(mat, rep["weights_stored"], method="ic", z_mode="expanding")
    dev_stored = float(np.nanmax(np.abs(stored.to_numpy() - res["composite"].to_numpy())))
    print(f"\n[权重] 全精度重建 maxdiff={dev:.3e}；4 位副本重建 maxdiff={dev_stored:.3e}")
    assert dev == 0.0, "全精度台账权重必须逐位重建部署组合因子"
    assert dev_stored >= dev, "量化副本不可能比全精度更接近原值"
    # 4 位副本仍是同一份配方（键与顺序一致），差异只来自量化
    assert list(rep["weights_stored"]) == list(rep["factors"])


def test_record_per_candidate_is_flushed_before_round_ends(tmp_path, monkeypatch):
    """候选行在**评估时刻**落盘：即便本轮后续抛异常，已评估的候选也已在文件里。"""
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    from drl import factor_miner as fm

    def _boom(*a, **k):
        raise RuntimeError("finalize 崩了（模拟评估后崩溃）")

    monkeypatch.setattr(fm, "_fm_finalize", _boom)
    with pytest.raises(RuntimeError):
        train_factor_miner(df, mat=mat, cfg=_cfg(p))
    eps = _rows(p, "episode")
    assert len(eps) == 4, "评估已完成 4 个候选 ⇒ 4 行必须已经在盘上"
    assert all(r["select_score"] is not None for r in eps)


# ===================== 2) 分布：轮内 + 跨轮滚动 =====================

def test_within_round_distribution_matches_candidates_by_hand(tmp_path):
    """轮内分布必须与**手算**一致，且来源就是本轮候选分（不是别的数）。"""
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p))
    d = res["meta"]["distribution"]
    scores = [c["robust_score"] for c in res["meta"]["robust_select"]["candidates"]]
    m = _manual_stats(scores)
    r = d["round"]
    assert r["n"] == m["n"] == 4
    for k in ("min", "max", "range", "median", "mean", "std"):
        assert r[k] == m[k], (k, r[k], m[k])
    assert r["winner"] == max(scores)
    assert r["winner_margin"] == r["winner"] - r["median"]
    # 部署分 = 落库曲线口径的 best_fitness（保留锚点时才可能与 winner 不同）
    assert r["deployed"] == res["history"][-1]["best_fitness"]
    assert d["source"]["enabled"] is True and Path(d["source"]["ledger"]) == p
    assert d["source"]["windows"] == list(tl.ROLLING_WINDOWS)
    # 轮级行里也带同一份轮内分布（台账自含，便于事后核对）
    assert _rows(p, "report")[0]["within_round"]["median"] == r["median"]


def test_rolling_distribution_grows_and_counts_flips(tmp_path):
    """跨轮滚动：随轮次增长、窗口样本数如实标注、**翻转计数正确**（缺口 2 的核心）。"""
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    # 先造 4 轮历史（+, +, −, −），再造第 5 轮（真实训练，本合成行情下为正）
    for i, score in enumerate([1.0, 1.0, -1.0, -1.0], start=1):
        tl.default_ledger(p, round_no=i).record(
            "report", candidate_id=tl.ROUND_CANDIDATE_ID, select_score=score,
            report_score=score / 2, publish_ok=(score > 0), decision="chosen")
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p, round_no=5))
    roll = res["meta"]["distribution"]["rolling"]
    assert roll["rounds"] == 5
    w = roll["select"][0]
    assert w["window"] == 20 and w["n"] == 5 and w["n_available"] == 5
    assert w["enough"] is False and "5" in w["insufficient"], "不足 20 轮必须标注样本数"
    # 符号：[+, +, −, −, +] ⇒ 正 3 / 负 2 ⇒ 同号占比 3/5；
    # 翻转发生在 2→3（掉头）与 4→5（回来）两次 ⇒ flip_rate = 2/4
    assert (w["sign_positive"], w["sign_negative"]) == (3, 2)
    assert w["sign_consistency"] == 3 / 5
    assert w["flips"] == 2 and w["flip_rate"] == 0.5
    # ok 轮占比按 publish_ok 计：历史 2 轮 + **本轮**。
    # 2026-10-12 度量修复（factors/analysis.py::MULTISCALE_IC_GATE）后本轮判**过门**（3/5）：
    # 本合成夹具是强方向性信号（OOS 段 rank_ic=+0.789 / n=150），旧门判"不过"**只因**
    # `icir` 恒为 0 —— `factor_ic` 的 icir 需要 >5 个非重叠 30 根窗（n ≥ 180），150 根时
    # 结构性不可达（与信号质量无关，见 scripts/exp/ab_gate_reachability.py）。新判据改用
    # 点 IC + HAC t + 多尺度稳定性，不再有这个结构性误杀。
    assert w["ok_ratio"] == pytest.approx(3 / 5)
    assert roll["select"][1]["window"] == 50 and roll["select"][1]["n"] == 5
    # 选择外（B2）序列同样给出
    assert roll["report"][0]["n"] == 5
    txt = tl.format_distribution(res["meta"]["distribution"])
    assert "跨轮选择段/20轮" in txt and "样本不足" in txt and "翻转=2" in txt


def test_rolling_window_boundary_single_round_is_annotated(tmp_path):
    """只有 1 轮：不报错、标注样本数（窗口 20/50 都没满）。"""
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p))
    roll = res["meta"]["distribution"]["rolling"]
    assert roll["rounds"] == 1
    for st in roll["select"]:
        assert st["n"] == 1 and st["enough"] is False and st["insufficient"]
        assert st["flips"] == 0 and st["flip_rate"] is None


# ===================== 3) 写失败 / 测试隔离 / 契约 =====================

def test_ledger_write_failure_does_not_interrupt_training(tmp_path, monkeypatch):
    """注入写盘异常 ⇒ 训练与评分照常完成（台账是旁路观测，绝不阻断主流程）。"""
    p = tmp_path / "trials.jsonl"

    def _boom(self, payload):
        raise OSError("磁盘满（注入异常）")

    monkeypatch.setattr(tl.TrialLedger, "_append_payload", _boom)
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p))
    # 训练主体没被中断：配方/权重/曲线/报告全在
    assert res["selected_factors"] and res["weights"] and res["composite"] is not None
    assert len(res["history"]) == 4 and res["history"][-1]["best_fitness"] is not None
    assert res["report"]["enabled"] is True
    # 分布照样算得出来（轮内分布不依赖写盘；跨轮读不到台账记为 0 轮，不抛）
    assert res["meta"]["distribution"]["round"]["n"] == 4
    assert res["meta"]["distribution"]["rolling"]["rounds"] == 0
    # 失败被如实记账（可观测），且没有半截文件
    info = res["meta"]["trials_ledger"]
    assert info["failures"] == 7 and info["written"] == 0
    assert not p.exists()


def test_tests_never_write_production_ledger(tmp_path):
    """不传台账路径（pytest 进程）⇒ 生产 data/logs/trials.jsonl 里**不会出现本测试的记录**。

    2026-10 加固：生产应用此时正在**并发**写这份台账（每个训练轮追加一行），所以不能再用
    "整文件字节不变"判定（会被正常的生产写入打成假失败）。改为：
      ① 运行前已有的行**逐字不变**（测试绝不改写/删除既有记录）；
      ② 新增的行里**不得**出现本测试的指纹（timeframe="4h" + round_no=11 + 本测试用的标）；
      ③ 台账在 pytest 进程内根本没被启用（enabled=False / path=None）。
    """
    def _lines():
        if not PROD_LEDGER.exists():
            return []
        return [ln for ln in PROD_LEDGER.read_text(encoding="utf-8").splitlines()
                if ln.strip()]

    before = _lines()
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(None))
    assert res["meta"]["trials_ledger"]["enabled"] is False
    assert res["meta"]["trials_ledger"]["path"] is None
    assert res["meta"]["distribution"]["source"]["enabled"] is False
    assert "台账未启用" in res["meta"]["distribution"]["source"]["reason"]
    after = _lines()
    assert after[:len(before)] == before, "测试不得改写生产台账的既有行"
    new_rows = [json.loads(ln) for ln in after[len(before):]]
    ours = [r for r in new_rows
            if r.get("timeframe") == "4h" and r.get("round_no") == 11
            and r.get("symbol") == "BTC/USDT" and r.get("stage") == "episode"]
    assert not ours, f"pytest 绝不允许写生产台账，却出现了本测试的记录: {ours[:1]}"
    # 轮内分布仍可用（唯一不依赖台账的部分）
    assert res["meta"]["distribution"]["round"]["n"] == 4
    assert res["meta"]["distribution"]["rolling"]["rounds"] == 0


def test_explicit_tmp_path_beats_pytest_isolation(tmp_path):
    """显式传 tmp 路径（或环境变量）时台账照常启用——测试可自证，生产可覆盖。"""
    p = tmp_path / "custom" / "nested" / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p))
    assert p.exists() and res["meta"]["trials_ledger"]["path"] == str(p)
    assert res["meta"]["trials_ledger"]["round_no"] == 11


def test_round_no_autoincrements_when_caller_omits_it(tmp_path):
    """直调（web 手动挖掘/脚本）不传 round_no ⇒ 按台账尾部轮号 +1 自增，轮序列连续。"""
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    first = train_factor_miner(df, mat=mat, cfg=_cfg(p, round_no=None))
    second = train_factor_miner(df, mat=mat, cfg=_cfg(p, round_no=None))
    assert first["meta"]["trials_ledger"]["round_no"] == 1
    assert second["meta"]["trials_ledger"]["round_no"] == 2
    rounds = sorted({r["round_no"] for r in tl.read_records(p)})
    assert rounds == [1, 2]
    assert second["meta"]["distribution"]["rolling"]["rounds"] == 2


def test_kill_switch_disables_ledger_but_keeps_distribution(tmp_path):
    """cfg["trials_ledger"]=False ⇒ 显式关闭台账（复检/基准用），轮内分布照常。"""
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p, trials_ledger=False))
    assert not p.exists()
    assert res["meta"]["trials_ledger"]["enabled"] is False
    assert res["meta"]["trials_ledger"]["written"] == 0
    assert "显式关闭" in res["meta"]["distribution"]["source"]["reason"]
    assert res["meta"]["distribution"]["round"]["n"] == 4


def test_meta_and_history_contract_unchanged(tmp_path):
    """只增字段：既有 meta/history 键语义不变，history 行不加新键。"""
    p = tmp_path / "trials.jsonl"
    df, mat, _ics = _directional_fixture(n=600)
    res = train_factor_miner(df, mat=mat, cfg=_cfg(p))
    for k in ("algo", "h", "ic_window", "max_steps", "n_factors", "episodes",
              "n_episodes", "ppo_epochs", "mini_batch_size", "corr_threshold",
              "action_masking", "greedy_evals", "lr_anneal", "train_bars",
              "val_bars", "oos_bars", "elapsed_sec", "fitness_mode", "net_clip",
              "cost_per_turn", "net_fitness_scale", "val_turnover", "val_gross",
              "val_cost", "val_net", "val_rank_ic", "oos_rank_ic", "decay",
              "decay_basis", "decay_reason", "oos_ret", "oos_ret_basis",
              "oos_ret_reason", "oos_gross", "oos_turnover", "position_ratio",
              "robust_select", "nested_select", "fitness_oos_select_free"):
        assert k in res["meta"], k
    assert "distribution" in res["meta"] and "trials_ledger" in res["meta"]
    # 新增字段必须能通过**严格** JSON（allow_nan=False）：Web/API 与 KV 会直接序列化 meta
    json.dumps({"distribution": res["meta"]["distribution"],
                "trials_ledger": res["meta"]["trials_ledger"]},
               ensure_ascii=False, allow_nan=False)
    assert set(res["history"][-1]) == {
        "episode", "fitness", "best_fitness", "robust_score", "robust_applied",
        "sub_min", "fitness_reward", "fitness_report", "fitness_val_legacy",
        "select_optimism", "policy_loss", "value_loss", "steps"}
    assert res["history"][-1]["episode"] == 4
    # 台账记录不改变曲线口径：轮级行的 select_score == 曲线上的 best_fitness
    assert _rows(p, "report")[0]["select_score"] == res["history"][-1]["best_fitness"]


# ===================== 4) status()/meta 暴露（只增字段，不动 UI） =====================

def test_log_round_writes_trial_gate_row(tmp_path, monkeypatch):
    """evolve_engine 的四条处置路径 → 台账 gate 行（chosen/rolled_back/not_chosen）。"""
    from tests.test_evolve_factor_deploy import _engine
    p = tmp_path / "gate.jsonl"
    monkeypatch.setattr(tl, "resolve_ledger_path",
                        lambda explicit=None: Path(explicit) if explicit else p)
    eng = _engine(tmp_path)
    eng._factor_miner_status["episode"] = 7

    async def _go():
        for status in ("ok", "rollback", "oos_rejected", "demo_blocked"):
            await eng._log_round("factor_miner", "BTC/USDT", "4h", "exchange", 0.02,
                                 status=status)
        # 非训练轮的 status（manual_rollback）不是一次"试验"，不记台账
        await eng._log_round("factor_miner", "", "4h", "manual", 0.0,
                             status="manual_rollback")
        # 策略管线不写因子台账
        await eng._log_round("strategy_drl", "BTC/USDT", "4h", "exchange", 0.5,
                             status="ok")

    asyncio.run(_go())
    rows = tl.read_records(p, stages=("gate",))
    assert [r["decision"] for r in rows] == ["chosen", "rolled_back", "not_chosen",
                                            "not_chosen"]
    assert [r["publish_ok"] for r in rows] == [True, False, False, False]
    assert [r["reason"] for r in rows] == ["ok", "rollback", "oos_rejected",
                                           "demo_blocked"]
    assert all(r["round_no"] == 7 and r["candidate_id"] == "round"
               and r["model"] == "factor_miner" for r in rows)


async def test_status_exposes_distribution_and_ledger(tmp_path, monkeypatch):
    """status()['factor_miner'] 必须能看到分布与台账状态（只增字段）。"""
    import drl.evolve_engine as ev
    from backtest.data_loader import generate_demo
    from tests.test_evolve_factor_deploy import _engine, _factor_result
    from strategies import remove_dynamic

    eng = _engine(tmp_path)
    eng._rolling_window = 200
    df = generate_demo(timeframe="1h", n=400, seed=42)

    async def _stub_fetch(symbol="", bars: int = 0):
        return df

    dist = {"round": {"n": 4, "median": 0.5, "min": 0.1, "max": 0.9, "range": 0.8,
                      "std": 0.2, "winner": 0.9, "winner_margin": 0.4},
            "rolling": {"rounds": 3, "windows": [20, 50], "select": [], "report": []},
            "source": {"enabled": True, "ledger": "x.jsonl", "reason": "",
                       "windows": [20, 50]}}
    result = {**_factor_result(),
              "meta": {"distribution": dist,
                       "trials_ledger": {"enabled": True, "path": "x.jsonl",
                                         "written": 7, "failures": 0}}}
    monkeypatch.setattr(eng, "_fetch_latest_data", _stub_fetch)
    monkeypatch.setattr(ev, "train_factor_miner",
                        lambda df_, mat=None, cfg=None, on_progress=None: result)
    monkeypatch.setattr(eng.zoo, "save_agent",
                        lambda agent, name, *, meta=None, is_best=True: None)

    async def _stub_refresh(name, symbol, df_, version):
        return None

    monkeypatch.setattr(eng, "_refresh_factor_strategy_backtest", _stub_refresh)
    _strat = ""
    try:
        await eng._train_factor_miner_once(force=True)
        _strat = eng._factor_miner_status["combo_strategy"]
        view = eng.status()["factor_miner"]
        assert view["distribution"] == dist
        assert view["trials_ledger"]["written"] == 7
        # 只增字段：既有键仍在
        assert view["combo_strategy"] == _strat and "episode" in view
        # 桩结果不带这些键时也不炸（老测试契约）
        monkeypatch.setattr(ev, "train_factor_miner",
                            lambda df_, mat=None, cfg=None, on_progress=None:
                            _factor_result())
        await eng._train_factor_miner_once(force=True)
        assert eng.status()["factor_miner"]["distribution"] is None
    finally:
        if _strat:
            remove_dynamic(_strat)
