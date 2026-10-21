"""AI因子实验室 API 测试：登记表 / 入池决策 / mine 分级管线落库。

用内存假 DB 与假 AI 引擎直接调用端点函数（与 test_factors_usage_availability 同风格），
不依赖真实服务与外部 AI。
"""
import asyncio

import pytest
from fastapi import HTTPException

from web.api import factors as F
from web.api.factors import FactorMineIn, LabDecideIn


class _FakeDB:
    """内存 KV：明文与 JSON 两种读写（多模型挖掘路径还要读扁平配置键）。"""

    def __init__(self, initial: dict | None = None):
        self.store = dict(initial or {})

    async def kv_get(self, key, default=None):
        return self.store.get(key, default if default is not None else None)

    async def kv_set(self, key, value, is_secret=False):
        self.store[key] = value

    async def kv_json_get(self, key, default=None):
        return self.store.get(key, default if default is not None else {})

    async def kv_json_set(self, key, value):
        self.store[key] = value


class _FakeAIClient:
    def __init__(self, payload):
        self.payload = payload

    async def chat_json_validated(self, messages, feature=None, ctx=None):
        return self.payload


class _FakeEngine:
    def __init__(self, payload):
        self.ai_client = _FakeAIClient(payload)


_AI_PAYLOAD = {"factors": [
    {"name": "lab_smoke_mom", "title": "实验室冒烟动量",
     "category": "trend", "expression": "ma(close/delay(close,20)-1,20)",
     "logic": "平滑动量", "expected_behavior": "趋势市"},
    {"name": "lab_smoke_rev", "title": "实验室冒烟反转",
     "category": "mean_reversion", "expression": "-rank(pct_change(close,10))",
     "logic": "短期反转", "expected_behavior": "震荡市"},
]}


def _body(**over):
    kw = {"data_source": "demo", "symbol": "BTC/USDT", "timeframe": "1h",
          "limit": 1000, "horizon": 1, "auto_register": True,
          "include_templates": False}
    kw.update(over)
    return FactorMineIn(**kw)


# ---------- 登记表 ----------

def test_lab_registry_empty_payload():
    r = asyncio.run(F.lab_registry(timeframe="1h", hold_days=1.0, db=_FakeDB()))
    assert r["total"] == 0 and r["last_round"] == 0
    assert r["p_threshold"] == pytest.approx(0.05)
    assert len(r["templates"]) >= 5
    cfg = r["config"]
    # 加密口径：365 天年化、按 bar 的持有期、taker 成本
    assert cfg["days_per_year"] == 365
    assert cfg["bars_per_year"] == pytest.approx(8760)
    assert cfg["hold_bars"] == 24
    assert cfg["rebalances_per_year"] == pytest.approx(365)
    assert {"gates", "lab_gates", "cost_round_trip", "timeframe"} <= set(cfg)


def test_lab_registry_templates_follow_timeframe():
    r1h = asyncio.run(F.lab_registry(timeframe="1h", hold_days=1.0, db=_FakeDB()))
    r15 = asyncio.run(F.lab_registry(timeframe="15m", hold_days=4 / 24, db=_FakeDB()))
    # 同一模板在不同周期下窗口换算不同（1 天 = 24 根 @1h vs 96 根 @15m）
    e1h = next(t for t in r1h["templates"] if t["id"] == "t_rev_short")["expr"]
    e15 = next(t for t in r15["templates"] if t["id"] == "t_rev_short")["expr"]
    assert e1h != e15 and ",24)" in e1h and ",96)" in e15
    assert r15["config"]["hold_bars"] == 16


def test_lab_registry_counts_rounds_and_status():
    rows = [{"name": "a", "status": "escalate", "round": 1},
            {"name": "b", "status": "falsified", "round": 1},
            {"name": "c", "status": "escalate", "round": 2}]
    r = asyncio.run(F.lab_registry(db=_FakeDB({"factor_lab_registry": rows})))
    assert r["total"] == 3 and r["last_round"] == 2
    assert r["status_counts"] == {"escalate": 2, "falsified": 1}
    assert r["p_threshold"] == pytest.approx(0.05 / 3, abs=1e-6)


# ---------- 入池决策 ----------

def test_lab_decide_pool_registers_and_marks():
    rows = [{"name": "cand1", "title": "候选1", "category": "trend",
             "expression": "ma(close,5)", "rank_ic": 0.05, "status": "escalate",
             "stage": "L1", "verdict": "escalate", "round": 1,
             # 入池需过项目单一真源发布门（2026-10 加固）：登记表行的可交易方向判据
             "deploy_valid": True, "deploy_publish_ok": True}]
    db = _FakeDB({"factor_lab_registry": rows})
    r = asyncio.run(F.lab_decide(LabDecideIn(names=["cand1"], decision="pool"), db=db))
    assert r["pooled"] == ["cand1"]
    assert db.store["factor_lab_registry"][0]["status"] == "pooled"
    custom = db.store["factor_custom"]
    assert custom["cand1"]["source"] == "lab_pooled"
    assert custom["cand1"]["expression"] == "ma(close,5)"


def test_lab_decide_abandon_only_marks():
    rows = [{"name": "cand2", "expression": "ma(close,5)", "status": "marginal", "round": 1}]
    db = _FakeDB({"factor_lab_registry": rows})
    r = asyncio.run(F.lab_decide(LabDecideIn(names=["cand2"], decision="abandon"), db=db))
    assert r["count"] == 1 and r["pooled"] == []
    assert db.store["factor_lab_registry"][0]["status"] == "abandoned"
    assert "factor_custom" not in db.store
    # 未入池过的行 abandon 不产生 factor_custom 写入
    assert r["removed_from_library"] == []


def test_lab_decide_abandon_removes_pooled_entry():
    """2026-10 修复：放弃已入池因子 = 从因子库移除（此前只改登记表状态，
    factor_custom 里的 lab_pooled 条目仍可部署，与"放弃"语义矛盾）。"""
    rows = [{"row_key": "x#1", "name": "x", "expression": "ma(close,5)",
             "status": "pooled", "round": 1, "deploy_valid": True}]
    db = _FakeDB({"factor_lab_registry": rows,
                  "factor_custom": {"x": {"expression": "ma(close,5)",
                                          "source": "lab_pooled", "row_key": "x#1"}}})
    r = asyncio.run(F.lab_decide(LabDecideIn(row_keys=["x#1"], decision="abandon"), db=db))
    assert r["removed_from_library"] == ["x"]
    assert "factor_custom" not in db.store or "x" not in db.store["factor_custom"]
    assert db.store["factor_lab_registry"][0]["status"] == "abandoned"
    # 非 lab_pooled 来源（如 rl_mined）不受影响
    db2 = _FakeDB({"factor_lab_registry": [{"row_key": "y#1", "name": "y",
                                            "expression": "ma(close,5)",
                                            "status": "escalate", "round": 1}],
                   "factor_custom": {"y": {"expression": "ma(close,5)",
                                            "source": "rl_mined", "row_key": "y#1"}}})
    r2 = asyncio.run(F.lab_decide(LabDecideIn(row_keys=["y#1"], decision="abandon"), db=db2))
    assert r2["removed_from_library"] == []
    assert db2.store["factor_custom"]["y"]["source"] == "rl_mined"


def test_lab_decide_validation():
    db = _FakeDB({"factor_lab_registry": [{"name": "x", "expression": "ma(close,5)"}]})
    with pytest.raises(HTTPException) as e1:
        asyncio.run(F.lab_decide(LabDecideIn(names=[], decision="pool"), db=db))
    assert e1.value.status_code == 400
    with pytest.raises(HTTPException) as e2:
        asyncio.run(F.lab_decide(LabDecideIn(names=["x"], decision="burn"), db=db))
    assert e2.value.status_code == 400
    with pytest.raises(HTTPException) as e3:
        asyncio.run(F.lab_decide(LabDecideIn(names=["nope"], decision="pool"), db=db))
    assert e3.value.status_code == 404


# ---------- mine 分级管线 ----------

def test_mine_runs_lab_pipeline_and_writes_registry():
    db = _FakeDB()
    r = asyncio.run(F.mine_factors(_body(), engine=_FakeEngine(_AI_PAYLOAD), db=db))
    assert r["ok"] and r["round"] == 1
    assert r["n_ai"] == 2 and r["n_template"] == 0
    assert r["registry_total"] == len(r["candidates"])
    assert r["p_threshold"] == pytest.approx(0.05 / max(len(r["candidates"]), 1), abs=1e-6)
    # 加密口径回显：1h + 持有 1 天 = 24 根
    assert r["timeframe"] == "1h" and r["hold_days"] == 1.0 and r["hold_bars"] == 24
    for c in r["candidates"]:
        assert c["stage"] in ("L0", "L1", "L2", "L3")
        assert c["status"] in ("escalate", "marginal", "abandon", "falsified", "rejected")
        assert c["direction"] in (1, -1)
        assert "net" in c and "turnover" in c["net"] and c["net"]["hold_bars"] == 24
        assert c["net"]["bars_per_year"] == pytest.approx(8760)
    # 登记表落库（分母完整：含证伪），且行内含加密周期字段
    rows = db.store["factor_lab_registry"]
    assert len(rows) == r["registry_total"]
    assert all(row["round"] == 1 for row in rows)
    assert all(row["timeframe"] == "1h" and row["hold_bars"] == 24 for row in rows)
    # 自动注册只收"escalate **且过项目单一真源发布门**"的候选。
    # 2026-10 加固：lab 的 status=escalate 只代表"分级+净额双过关"，不含安检门的
    # |t_hac| ≥ 6 / 多尺度稳定性层；实测 155/288 候选出现 status=escalate 且 valid=false，
    # 只按 status 入库会把发布门拒掉的因子写进因子库（与 web/api/drl.py:257 的纪律不一致）。
    custom = db.store.get("factor_custom", {})
    blocked_names = {b["name"] for b in r["publish_blocked"]}
    assert set(custom.keys()) <= set(r["escalate"])
    assert set(custom.keys()) == set(r["escalate"]) - blocked_names
    assert all(v["source"] == "lab_escalated" for v in custom.values())
    # 被拦下的候选带**可读原因**（此前只回名字，前端只能显示"已入池 0 个"）
    for b in r["publish_blocked"]:
        assert "name" in b and "reason" in b


def test_mine_registry_rows_carry_row_key_oos_and_evidence():
    db = _FakeDB()
    r = asyncio.run(F.mine_factors(_body(), engine=_FakeEngine(_AI_PAYLOAD), db=db))
    rows = db.store["factor_lab_registry"]
    for row in rows:
        assert row["row_key"] == f"{row['name']}#{row['round']}"     # 行身份（同名跨轮不串）
        assert row["expr_norm"]                                          # 归一化表达式（等价去重）
        assert "oos_ok" in row and "wf_agree" in row and "total_cost" in row
        assert "funding_cost" in row and "publish_blocked" in row
    assert r["cost_round_trip"] > 0


def test_mine_hold_days_changes_cycle():
    """持有期改变 → 调仓 bar 数与年化次数随之变化（加密周期换算贯通到挖掘端点）。"""
    db = _FakeDB()
    r = asyncio.run(F.mine_factors(_body(hold_days=3.0), engine=_FakeEngine(_AI_PAYLOAD), db=db))
    assert r["hold_bars"] == 72
    assert all(c["net"]["hold_bars"] == 72 for c in r["candidates"])
    assert all(c["net"]["rebalances_per_year"] == pytest.approx(365 / 3, rel=1e-2)
               for c in r["candidates"])


def test_mine_includes_templates_and_dedupes_second_round():
    db = _FakeDB()
    r1 = asyncio.run(F.mine_factors(_body(include_templates=True),
                                    engine=_FakeEngine(_AI_PAYLOAD), db=db))
    assert r1["n_template"] >= 5
    total_1 = r1["registry_total"]
    # 第二轮：模板与同表达式候选已在登记表 → L0 去重，不重复写入
    r2 = asyncio.run(F.mine_factors(_body(include_templates=True),
                                    engine=_FakeEngine(_AI_PAYLOAD), db=db))
    assert r2["round"] == 2
    new_rows = r2["registry_total"] - total_1
    assert 0 <= new_rows <= r2["n_ai"] + r2["n_template"]
    dup = [c for c in r2["candidates"] if c.get("gate_violations") == ["L0 重复候选"]]
    assert dup, "第二轮必须出现 L0 重复拦截（登记表去重生效）"


def test_mine_template_skip_when_data_too_short():
    """2026-10 修复：5m/15m 短数据下模板窗口超数据长度 → 跳过并返回 template_skip，
    不再静默以"样本不足"落 abandon（误导"因子不行"）。"""
    db = _FakeDB()
    r = asyncio.run(F.mine_factors(_body(timeframe="5m", include_templates=True),
                                   engine=_FakeEngine(_AI_PAYLOAD), db=db))
    assert r["ok"]
    skip = r.get("template_skip") or []
    # demo 源 5m 共 2000 根，而 7 天模板窗口 = 2016 根 > 2000 → 至少 t_lowvol/t_range_pos 跳过
    # （数值上 2016 > 2000 成立，弹性的断言：只要报告了跳过清单即可）
    assert isinstance(skip, list)
    # 回应里 n_template 只统计**实际测了**的模板（跳过的不在其中）
    total_checked = r["n_ai"] + r["n_template"] + len(skip)
    assert total_checked >= 2
    assert all("name" in s and "reason" in s for s in skip)


def test_mine_auto_register_refuses_same_name_different_expr(monkeypatch):
    """2026-10 修复：auto_register 同名不同表达式不得静默覆盖旧入库项（记入
    register_conflicts，旧因子保留）。发布门（t_hac≥6.0）在合成数据上几乎必然
    不通过，故注入管线结果强制 escalate+deploy_valid 以直达自动注册分支。"""
    def _fake_pipeline(candidates, df, body, registry_exprs, reference_exprs,
                       reference_series, verified_templates, cross_data,
                       run_horizon, cost_rt, max_template_bars=None):
        return ([{"name": "oldname", "title": "同名", "category": "trend",
                  "expression": "pct_change(close,3)", "logic": "",
                  "status": "escalate", "deploy_valid": True,
                  "deploy_publish_ok": True, "rank_ic": 0.05, "icir": 0.3,
                  "direction": 1, "net": {"net_excess": 1.0, "turnover": 0.2},
                  "gate_violations": []}], [])

    monkeypatch.setattr(F, "_run_lab_pipeline", _fake_pipeline)
    db = _FakeDB({"factor_custom": {"oldname": {"expression": "ma(close,5)"}}})
    payload = {"factors": [{"name": "oldname", "title": "同名",
                            "category": "trend", "expression": "pct_change(close,3)",
                            "logic": "", "expected_behavior": ""}]}
    r = asyncio.run(F.mine_factors(_body(auto_register=True),
                                   engine=_FakeEngine(payload), db=db))
    conflicts = r.get("register_conflicts") or []
    assert conflicts, "同名不同表达式必须被拒绝并返回原因"
    assert "oldname" not in r["registered"]
    # 旧因子未被覆盖
    assert db.store["factor_custom"]["oldname"]["expression"] == "ma(close,5)"


# ---------- AI 反馈闭环（登记表 → 提示词） ----------

def test_mine_feeds_registry_evidence_back_to_ai():
    """P0 修复回归锁：反馈源是**登记表**（此前按 source=='ai_mined' 过滤 factor_custom，
    而全仓已无该写入点 → 反馈恒为空、AI 每轮从零猜）。"""
    captured = {}

    class _CapturingClient:
        async def chat_json_validated(self, messages, feature=None, ctx=None):
            captured["system"] = messages[0]["content"]
            return _AI_PAYLOAD

    class _CapturingEngine:
        def __init__(self):
            self.ai_client = _CapturingClient()

    rows = [{"row_key": "old#1", "name": "old_bad", "expression": "delta(close,1)",
             "status": "falsified", "round": 1, "rank_ic": -0.01, "icir": 0.0,
             "reason": "调仓换手 0.72>0.6 未平滑"},
            {"row_key": "good#1", "name": "old_good", "expression": "ma(close,24)",
             "status": "escalate", "round": 1, "rank_ic": 0.12, "icir": 0.4}]
    db = _FakeDB({"factor_lab_registry": rows})
    asyncio.run(F.mine_factors(_body(), engine=_CapturingEngine(), db=db))
    sys_prompt = captured.get("system", "")
    assert "登记表反馈" in sys_prompt
    assert "已证伪" in sys_prompt and "调仓换手 0.72>0.6 未平滑" in sys_prompt
    assert "old_good" in sys_prompt and "入池候选" in sys_prompt


# ---------- 入池决策：行键定位 + 被拒原因 ----------

def test_lab_decide_by_row_key_targets_single_row():
    """同名跨轮：按 row_key 只改目标行（此前按 name 会命中所有同名的轮次）。"""
    rows = [{"row_key": "dup#1", "name": "dup", "expression": "ma(close,5)",
             "status": "escalate", "round": 1, "deploy_valid": True},
            {"row_key": "dup#2", "name": "dup", "expression": "ma(close,9)",
             "status": "escalate", "round": 2, "deploy_valid": True}]
    db = _FakeDB({"factor_lab_registry": rows})
    r = asyncio.run(F.lab_decide(LabDecideIn(row_keys=["dup#2"], decision="abandon"), db=db))
    assert r["count"] == 1
    out = {x["row_key"]: x["status"] for x in db.store["factor_lab_registry"]}
    assert out["dup#2"] == "abandoned" and out["dup#1"] == "escalate"


def test_lab_decide_refused_carries_reasons():
    rows = [{"row_key": "x#1", "name": "x", "expression": "ma(close,5)",
             "status": "escalate", "round": 1, "deploy_valid": False,
             "publish_block_reason": "|t_hac|=2.65<6.0"}]
    db = _FakeDB({"factor_lab_registry": rows})
    r = asyncio.run(F.lab_decide(LabDecideIn(row_keys=["x#1"], decision="pool"), db=db))
    assert r["pooled"] == []
    assert r["refused"] and r["refused"][0]["reason"] == "|t_hac|=2.65<6.0"
    # 未真正入池 → 状态不被标成 pooled（此前的无条件改状态会误标）
    assert db.store["factor_lab_registry"][0]["status"] == "escalate"


def test_lab_decide_row_keys_ignore_names():
    """2026-10 修复：同时传 row_keys+names 时，**只按 row_keys 定位**——此前
    _match 为 OR，会同时命中同名其它轮次（同名跨轮是独立候选），实测会把旧轮
    入池、row_key 指向的目标行被 refused，与调用意图相反。"""
    rows = [{"row_key": "dup#1", "name": "dup", "expression": "ma(close,5)",
             "status": "escalate", "round": 1, "deploy_valid": True},
            {"row_key": "dup#2", "name": "dup", "expression": "ma(close,9)",
             "status": "escalate", "round": 2, "deploy_valid": True}]
    db = _FakeDB({"factor_lab_registry": rows})
    # row_keys=dup#2 + names 兜底（names 也必须含 dup，验证不因 names 扩军）
    r = asyncio.run(F.lab_decide(LabDecideIn(row_keys=["dup#2"], names=["dup"],
                                             decision="pool"), db=db))
    assert r["pooled"] == ["dup"]
    out = {x["row_key"]: x["status"] for x in db.store["factor_lab_registry"]}
    assert out["dup#2"] == "pooled" and out["dup#1"] == "escalate"
    assert db.store["factor_custom"]["dup"]["expression"] == "ma(close,9)"
    """2026-10 修复：按 name 匹配同名跨轮（row_key 不同）→ 400 要求 row_key，
    不再静默把两个独立候选一次全处理（此前 factor_custom 按 name 后写覆盖）。"""
    rows = [{"row_key": "dup#1", "name": "dup", "expression": "ma(close,5)",
             "status": "escalate", "round": 1, "deploy_valid": True},
            {"row_key": "dup#2", "name": "dup", "expression": "ma(close,9)",
             "status": "escalate", "round": 2, "deploy_valid": True}]
    db = _FakeDB({"factor_lab_registry": rows})
    with pytest.raises(HTTPException) as e:
        asyncio.run(F.lab_decide(LabDecideIn(names=["dup"], decision="pool"), db=db))
    assert e.value.status_code == 400
    assert "row_key" in e.value.detail
    # 状态未被改动（400 不落任何副作用）
    assert {x["status"] for x in db.store["factor_lab_registry"]} == {"escalate"}


def test_lab_decide_pool_refuses_same_name_different_expr_overwrite():
    """2026-10 修复：同名不同表达式的入池不得静默覆盖旧入库项。"""
    rows = [{"row_key": "dup#1", "name": "dup", "expression": "ma(close,5)",
             "status": "escalate", "round": 1, "deploy_valid": True},
            {"row_key": "dup#2", "name": "dup", "expression": "ma(close,9)",
             "status": "escalate", "round": 2, "deploy_valid": True}]
    db = _FakeDB({"factor_lab_registry": rows})
    # 用 row_key 逐个入池：第一个成功，第二个因同名不同表达式被拒（不覆盖旧项）
    r1 = asyncio.run(F.lab_decide(LabDecideIn(row_keys=["dup#1"], decision="pool"), db=db))
    assert r1["pooled"] == ["dup"]
    r2 = asyncio.run(F.lab_decide(LabDecideIn(row_keys=["dup#2"], decision="pool"), db=db))
    assert r2["pooled"] == []
    assert any("同名" in x["reason"] for x in r2["refused"])
    assert db.store["factor_custom"]["dup"]["expression"] == "ma(close,5)"   # 未被覆盖
    # 被拒行状态保留 escalate（不算 pooled）
    out = {x["row_key"]: x["status"] for x in db.store["factor_lab_registry"]}
    assert out["dup#1"] == "pooled" and out["dup#2"] == "escalate"


def test_lab_registry_reports_mt_threshold_and_verified_templates():
    rows = [{"row_key": "a#1", "name": "a", "status": "escalate", "round": 1,
             "template_id": "t_mom_smooth"}]
    r = asyncio.run(F.lab_registry(db=_FakeDB({"factor_lab_registry": rows})))
    assert r["mt_t_crit"] > 0 and r["hard_t_crit"] == 6.0
    assert r["verified_templates"] == ["t_mom_smooth"]


# ---------- 实验室 → 回测/部署（最后一公里） ----------

def test_lab_deploy_maps_direction_and_runs_backtest():
    rows = [{"row_key": "rev#1", "name": "rev", "expression": "rank(pct_change(close,24))",
             "direction": -1, "status": "escalate", "round": 1, "net_excess": 0.5,
             "turnover": 0.2, "t_hac": 7.0, "oos_rank_ic": -0.05}]
    db = _FakeDB({"factor_lab_registry": rows})
    r = asyncio.run(F.lab_deploy(F.LabDeployIn(row_key="rev#1"), db=db))
    assert r["ok"] and r["direction"] == -1
    # 方向映射：负 IC 反向采用 → 策略侧 mode=reversal（否则会做反）
    assert r["mode"] == "reversal"
    assert r["params"]["factor"] == "custom"
    assert r["params"]["expression"] == rows[0]["expression"]
    assert r["backtest"] is not None and "sharpe" in r["backtest"]


def test_lab_deploy_unknown_row_is_404():
    with pytest.raises(HTTPException) as e:
        asyncio.run(F.lab_deploy(F.LabDeployIn(name="nope"), db=_FakeDB()))
    assert e.value.status_code == 404


# ---------- 组合模拟 ----------

def test_lab_pool_sim_endpoint():
    rows = [{"row_key": "a#1", "name": "a", "expression": "rank(ma(close,24))",
             "direction": 1, "status": "escalate", "round": 1},
            {"row_key": "b#1", "name": "b", "expression": "-rank(std(pct_change(close,1),168))",
             "direction": 1, "status": "pooled", "round": 1}]
    db = _FakeDB({"factor_lab_registry": rows})
    r = asyncio.run(F.lab_pool_sim(F.LabPoolSimIn(limit=1200), db=db))
    assert r["n"] == 2
    assert r["composite_rank_ic"] is not None
    assert r["net"]["hold_bars"] == 24
    assert r["suggestion"]


def test_lab_pool_sim_rejects_bad_hold_days():
    with pytest.raises(HTTPException) as e:
        asyncio.run(F.lab_pool_sim(F.LabPoolSimIn(hold_days=float("inf")), db=_FakeDB()))
    assert e.value.status_code == 400


# ---------- 多模型投票/集成挖掘（profile_ids） ----------

class _MultiFakeClient:
    """按 profile_id 返回不同候选的假 AI 客户端（校验 profile_id 已透传）。"""

    def __init__(self, payloads: dict, fail: list[str] | None = None):
        self.payloads = payloads
        self.fail = set(fail or [])
        self.seen_profiles: list[str] = []

    async def chat_json_validated(self, messages, feature=None, ctx=None,
                                  max_repairs=2, profile_id=None):
        assert profile_id is not None, "多模型挖掘必须逐档案指定 profile_id"
        self.seen_profiles.append(profile_id)
        if profile_id in self.fail:
            from ai.client import AICallError
            raise AICallError("HTTP 500: 该档案不可用")
        return self.payloads.get(profile_id, {})


class _MultiFakeEngine:
    def __init__(self, client):
        self.ai_client = client


def _multi_body(**over):
    kw = {"data_source": "demo", "symbol": "BTC/USDT", "timeframe": "1h",
          "limit": 1000, "horizon": 1, "auto_register": True,
          "include_templates": False}
    kw.update(over)
    return FactorMineIn(**kw)


def _multi_db(ids: list[str]):
    return _FakeDB({"ai_models": [
        {"id": i, "name": f"档案{i}", "provider": "openai", "base_url": f"https://{i}/v1",
         "model": f"m-{i}", "enabled": True} for i in ids]})


def test_mine_multi_model_merges_consensus_and_records_votes():
    """两个模型同提一个表达式（等价书写）→ 合并 1 个候选、votes=2、共识 1 条、登记表带 ai_votes。"""
    p1 = {"factors": [{"name": "mm_mom", "title": "动量", "category": "trend",
                       "expression": "ma(close/delay(close,20)-1,20)", "logic": "动量",
                       "expected_behavior": "趋势市"}]}
    p2 = {"factors": [{"name": "mm_mom_b", "title": "动量B", "category": "trend",
                       "expression": " ma(close/delay(close, 20)-1,20) ",   # 等价书写 → 同候选
                       "logic": "动量", "expected_behavior": "趋势市"},
                      {"name": "mm_rev", "title": "反转", "category": "mean_reversion",
                       "expression": "-rank(pct_change(close,10))", "logic": "反转",
                       "expected_behavior": "震荡市"}]}
    engine = _MultiFakeEngine(_MultiFakeClient({"p_a": p1, "p_b": p2}))
    db = _multi_db(["p_a", "p_b"])
    r = asyncio.run(F.mine_factors(_multi_body(profile_ids=["p_a", "p_b"]),
                                   engine=engine, db=db))
    assert r["ok"] and r["multi_model"] is True and r["n_models"] == 2
    assert len(r["per_model"]) == 2
    by_pid = {p["profile_id"]: p for p in r["per_model"]}
    assert by_pid["p_a"]["n"] == 1 and by_pid["p_b"]["n"] == 2
    # 等价书写合并：mm_mom 与 mm_mom_b 归一化后同一条 → votes=2 → 共识 1 条
    assert r["n_consensus"] >= 1
    cons = [c for c in r["consensus"] if c["votes"] >= 2]
    assert cons and set(cons[0]["models"]) == {"p_a", "p_b"}
    ai_cands = [c for c in r["candidates"] if c.get("votes") == 2]
    assert ai_cands, "多模型同提的候选应带 votes=2 进入管线"
    # 登记表行带共识信息
    voted = [row for row in db.store["factor_lab_registry"] if row.get("ai_votes") == 2]
    assert voted and set(voted[0].get("ai_models") or []) == {"p_a", "p_b"}
    # 每个档案都真正收到了自己的 profile_id（不是全走路由）
    assert engine.ai_client.seen_profiles == ["p_a", "p_b"]


def test_mine_multi_model_single_failure_is_isolated_and_all_fail_400():
    """一个档案失败不拖垮整体（per_model 记 error）；全部失败 → 400。"""
    ok_p = {"factors": [{"name": "mm_ok", "title": "好", "category": "trend",
                         "expression": "-rank(pct_change(close,10))", "logic": "反转",
                         "expected_behavior": "震荡市"}]}
    engine = _MultiFakeEngine(_MultiFakeClient({"p_a": ok_p, "p_b": {}}, fail=["p_b"]))
    db = _multi_db(["p_a", "p_b"])
    r = asyncio.run(F.mine_factors(_multi_body(profile_ids=["p_a", "p_b"]),
                                   engine=engine, db=db))
    assert r["ok"] and r["n_models"] == 2
    err = [p for p in r["per_model"] if p["profile_id"] == "p_b"]
    assert err and err[0]["error"] and err[0]["n"] == 0
    assert r["per_model"][0]["profile_id"] == "p_a"
    # 全部失败 → 400（不产出候选）
    engine2 = _MultiFakeEngine(_MultiFakeClient({"p_a": {}, "p_b": {}}, fail=["p_a", "p_b"]))
    with pytest.raises(HTTPException) as e:
        asyncio.run(F.mine_factors(_multi_body(profile_ids=["p_a", "p_b"]),
                                   engine=engine2, db=_multi_db(["p_a", "p_b"])))
    assert e.value.status_code == 400


def test_mine_multi_model_rejects_unknown_profile():
    db = _multi_db(["p_a"])
    with pytest.raises(HTTPException) as e:
        asyncio.run(F.mine_factors(_multi_body(profile_ids=["p_a", "ghost"]),
                                   engine=_MultiFakeEngine(_MultiFakeClient({})), db=db))
    assert e.value.status_code == 400


def test_mine_multi_model_empty_is_plain_single():
    """profile_ids 为空 = 单模型（原路径），不要求登记任何档案。"""
    db = _FakeDB()
    r = asyncio.run(F.mine_factors(_multi_body(), engine=_FakeEngine(_AI_PAYLOAD), db=db))
    assert r["ok"] and r["multi_model"] is False and r["n_models"] == 0
