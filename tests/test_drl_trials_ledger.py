"""试验台账（trials ledger）与分布统计的单元测试（2026-10，缺口 1/2）。

锁定交付要求逐条：
1. 台账：必填字段齐全、追加语义（第二次调用不覆盖第一次）、轮转（超限后新文件 +
   旧文件保留）、崩溃安全（flush 后立即可读）、写失败被吞掉（不抛）；
2. 路径可配 + **测试里绝不写生产路径**（pytest 未显式传路径 ⇒ 台账整体禁用）；
3. 分布：轮内统计与**手算逐位一致**、跨轮滚动窗口边界（不足 N 轮不报错且标注样本数）、
   符号一致率/翻转计数的定义与手算一致、坏行（截断/非 JSON）跳过。

自证（"能从台账里数出本轮试了几个候选"）在 tests/test_factor_miner_distribution.py。
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from drl import trials_ledger as tl


# ===================== 手算基准（与实现无关的独立算法） =====================

def _manual_stats(xs):
    """逐位手算：总体均值/方差（ddof=0）、排序法中位、极差。"""
    a = sorted(float(x) for x in xs)
    n = len(a)
    mean = sum(a) / n
    var = sum((x - mean) ** 2 for x in a) / n
    med = a[n // 2] if n % 2 else (a[n // 2 - 1] + a[n // 2]) / 2
    return {"n": n, "min": a[0], "max": a[-1], "range": a[-1] - a[0],
            "median": med, "mean": mean, "std": math.sqrt(var)}


def _manual_quantile(sorted_vals, q):
    """numpy 默认（linear）分位数的独立实现：位置 = q·(n−1)。"""
    a = sorted(float(x) for x in sorted_vals)
    pos = q * (len(a) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return a[lo]
    return a[lo] + (pos - lo) * (a[hi] - a[lo])


# ===================== 1) 台账：字段 / 追加 / flush / 唯一性 =====================

def test_record_writes_all_required_fields_as_valid_json(tmp_path):
    """每条记录必须"必填字段齐全 + 是合法 JSON"（NaN 不许出现在文件里）。"""
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, model="factor_miner", symbol="BTC/USDT",
                            timeframe="4h", seed=7, round_no=3)
    assert led.enabled and led.path == p
    assert led.record("episode", candidate_id="ep1", select_score=float("nan"),
                      factors=["a", "b"]) is True
    raw = p.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw, raw
    rec = json.loads(raw.strip())
    for k in tl.REQUIRED_FIELDS:
        assert k in rec, f"缺少必填字段 {k}"
    # 上下文字段
    assert (rec["round_no"], rec["model"], rec["symbol"], rec["timeframe"],
            rec["stage"], rec["candidate_id"], rec["seed"]) == (
        3, "factor_miner", "BTC/USDT", "4h", "episode", "ep1", 7)
    assert rec["factors"] == ["a", "b"]
    # NaN 一律写 None（JSON 无法表示 NaN，写 NaN 会让别的工具解析失败）
    assert rec["select_score"] is None
    assert rec["ts"] > 0 and rec["schema"] == tl.LEDGER_SCHEMA
    # 未提供的必填字段写 None（不写 0.0 冒充"没测"）
    for k in ("report_score", "oos_ret", "rank_ic", "icir", "valid", "publish_ok",
              "weights"):
        assert rec[k] is None, (k, rec[k])


def test_append_does_not_overwrite_and_is_immediately_readable(tmp_path):
    """追加语义 + 崩溃安全：record() 返回后，另一个读句柄必须立刻看到全部行。"""
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=1)
    assert led.record("episode", candidate_id="ep1", select_score=1.0)
    assert led.record("episode", candidate_id="ep2", select_score=2.0)
    # 立刻用全新句柄读（模拟"崩溃后重启/外部工具"）
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2, "第二次调用必须追加而不是覆盖"
    recs = [json.loads(ln) for ln in lines]
    assert [r["candidate_id"] for r in recs] == ["ep1", "ep2"]
    assert [r["select_score"] for r in recs] == [1.0, 2.0]
    assert led.written == 2 and led.failures == 0
    # 读回 API 与原始行一致
    assert [r["candidate_id"] for r in tl.read_records(p)] == ["ep1", "ep2"]


def test_torn_and_bad_lines_are_skipped(tmp_path):
    """崩溃截断的半行 / 非 JSON 行 / 非 dict 行跳过，不影响其余行（也不抛）。"""
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=1)
    led.record("episode", candidate_id="ep1", select_score=1.0)
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"stage": "episode", "candidate_id": "ep2", "selec')   # 截断半行
        f.write("\nnot-json-at-all\n[1, 2, 3]\n\n")
    led.record("episode", candidate_id="ep3", select_score=3.0)
    ids = [r["candidate_id"] for r in tl.read_records(p)]
    assert ids == ["ep1", "ep3"], ids


def test_unique_key_round_candidate_stage(tmp_path):
    """同一条记录可唯一定位：(round_no, candidate_id, stage)（要求原文）。"""
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=5)
    led.record("episode", candidate_id="ep1")
    led.record("episode", candidate_id="ep2")
    led.record("select", candidate_id="ep1", decision="chosen")
    led.record("report", candidate_id=tl.ROUND_CANDIDATE_ID, select_score=1.0)
    led.record("oos", candidate_id=tl.ROUND_CANDIDATE_ID, oos_ret=0.1)
    keys = [(r["round_no"], r["candidate_id"], r["stage"]) for r in tl.read_records(p)]
    assert len(set(keys)) == len(keys) == 5


def test_rotation_creates_new_file_and_keeps_old(tmp_path):
    """按大小轮转：超限即新文件，旧文件保留、份数受 keep 约束。

    上限 1500B ≈ 3 条记录（单条约 0.4KB：20+ 个必填字段）；上限必须显著大于单条记录，
    否则轮转语义退化为"攒两条再轮转"（见 record() 里的 `size > plen` 守卫）。
    """
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=1, max_bytes=1500, keep=2)
    for i in range(30):
        assert led.record("episode", candidate_id=f"ep{i}", select_score=float(i))
    assert p.exists() and p.stat().st_size <= 1500
    assert Path(f"{p}.1").exists(), "轮转后必须保留旧文件"
    assert Path(f"{p}.2").exists()
    assert not Path(f"{p}.3").exists(), "保留份数不得超过 keep"
    # 旧文件内容可读（轮转不损坏历史记录）
    old = tl.read_records(Path(f"{p}.1"))
    assert old and all(r["stage"] == "episode" for r in old)
    # 轮转过的台账整体仍可读（当前 + 备份）
    cur = tl.read_records(p)
    assert len(cur) + len(old) >= 1


def test_rotation_does_not_thrash_when_limit_below_one_record(tmp_path):
    """退化配置（max_bytes < 单条记录）不得"每次写入都轮转"⇒ 不丢最近记录。"""
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=1, max_bytes=100, keep=2)
    for i in range(6):
        led.record("episode", candidate_id=f"ep{i}", select_score=float(i))
    # 最近两条必须还在（当前文件 + .1），而不是每条都被轮转裁掉
    seen = {r["candidate_id"] for r in tl.read_records(p)} | {
        r["candidate_id"] for r in tl.read_records(Path(f"{p}.1"))}
    assert {"ep4", "ep5"} <= seen, seen


def test_write_failure_is_swallowed_and_counted(tmp_path, monkeypatch):
    """写失败必须被吞掉（不抛、不影响调用方），并计数 + 只 warning 一次。"""
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=1)

    def _boom(self, payload):
        raise OSError("disk full (injected)")

    monkeypatch.setattr(tl.TrialLedger, "_append_payload", _boom)
    assert led.record("episode", candidate_id="ep1") is False
    assert led.record("episode", candidate_id="ep2") is False
    assert led.failures == 2 and led.written == 0
    assert not p.exists()


def test_disabled_ledger_is_a_noop(tmp_path, monkeypatch):
    """禁用态（未解析到路径）：record 返回 False，不创建任何文件。"""
    led = tl.default_ledger(None)
    assert led.enabled is False and led.path is None
    assert led.record("episode", candidate_id="ep1") is False
    assert led.written == 0 and led.info()["path"] is None


# ===================== 2) 落盘位置可配 + 测试隔离 =====================

def test_resolve_path_precedence_explicit_env_default(tmp_path, monkeypatch):
    """优先级：显式入参 > 环境变量 > 默认 data/logs/trials.jsonl。"""
    explicit = tmp_path / "x.jsonl"
    monkeypatch.setattr(tl, "_under_pytest", lambda: False)   # 模拟生产进程
    env = tmp_path / "env.jsonl"
    monkeypatch.setenv(tl.LEDGER_ENV_VAR, str(env))
    assert tl.resolve_ledger_path(explicit) == explicit      # 显式最高
    assert tl.resolve_ledger_path() == env                   # 其次环境变量
    monkeypatch.delenv(tl.LEDGER_ENV_VAR)
    assert tl.resolve_ledger_path() == tl.DEFAULT_LEDGER_PATH
    assert tl.DEFAULT_LEDGER_PATH.name == "trials.jsonl"
    assert tl.DEFAULT_LEDGER_PATH.parent.name == "logs"
    assert tl.DEFAULT_LEDGER_PATH.is_absolute(), "默认路径必须与 CWD 无关"


def test_pytest_process_never_resolves_production_path(monkeypatch):
    """**测试里绝不写生产路径**：pytest 进程内（未显式传路径）一律禁用。

    即使环境变量被设置也不写（环境变量是部署配置，测试要台账必须显式传 tmp_path）。
    """
    monkeypatch.setenv(tl.LEDGER_ENV_VAR, str(Path("data") / "logs" / "trials.jsonl"))
    assert tl.resolve_ledger_path() is None
    led = tl.default_ledger(None)
    assert led.enabled is False and led.path is None
    assert led.record("episode", candidate_id="ep1") is False


# ===================== 3) 轮内分布：与手算逐位一致 =====================

def test_within_round_stats_matches_hand_computation_exactly():
    """轮内统计必须与手算**逐位相等**（==，不是 approx）：min/中位/max/极差/σ/边际。"""
    scores = [1.0, 3.0, 2.0, -1.0]
    st = tl.within_round_stats(scores, winner=3.0)
    m = _manual_stats(scores)
    for k in ("n", "min", "max", "range", "median", "mean", "std"):
        assert st[k] == m[k], (k, st[k], m[k])
    assert st["median"] == 1.5 and st["range"] == 4.0 and st["min"] == -1.0
    # 总体方差（ddof=0）：[1,2] → σ=0.5（样本口径会是 0.7071…，这里必须钉住总体口径，
    # 因为 _margin_gate 的 σ 就是 np.std 默认口径）
    two = tl.within_round_stats([1.0, 2.0])
    assert two["std"] == 0.5 and two["std"] == _manual_stats([1.0, 2.0])["std"]
    assert two["winner"] == 2.0 and two["winner_margin"] == 0.5
    assert two["winner_z"] == 1.0
    # 胜出边际 = 赢家 − 中位（与 _margin_gate 的 actual 同定义）
    assert st["winner_margin"] == 3.0 - 1.5
    # 部署分另记（保留锚点时可与 challenger 最大值不同）
    st2 = tl.within_round_stats(scores, winner=3.0, deployed=2.0)
    assert st2["deployed"] == 2.0 and st2["deployed_margin"] == 0.5
    assert st2["winner"] == 3.0
    # 输入顺序无关（内部排序）
    assert tl.within_round_stats([-1.0, 2.0, 3.0, 1.0])["scores"] == [-1.0, 1.0, 2.0, 3.0]


def test_within_round_stats_empty_is_none_not_zero():
    """空/全非有限 ⇒ n=0 且统计量全 None（**绝不写 0.0** 冒充"分布为零"）。"""
    for bad in ([], None, [float("nan"), float("inf")], ["x", None]):
        st = tl.within_round_stats(bad)
        assert st["n"] == 0 and st["scores"] == []
        for k in ("min", "median", "max", "range", "std", "winner", "winner_margin"):
            assert st[k] is None, (bad, k, st[k])


# ===================== 4) 跨轮滚动：定义 + 窗口边界 =====================

def test_rolling_window_stats_matches_hand_computation_exactly():
    """滚动窗口：中位/IQR/符号一致率/翻转计数与手算逐位一致。"""
    scores = [1.0, 2.0, -1.0, 3.0, -2.0]
    st = tl.rolling_window_stats(scores, window=3)          # 取最近 3 轮
    tail = [-1.0, 3.0, -2.0]
    assert st["n"] == 3 and st["n_available"] == 5
    assert st["enough"] is True and st["insufficient"] == ""
    assert st["score_min"] == -2.0 and st["score_max"] == 3.0
    assert st["score_median"] == _manual_stats(tail)["median"] == -1.0
    assert st["score_q1"] == _manual_quantile(tail, 0.25) == -1.5
    assert st["score_q3"] == _manual_quantile(tail, 0.75) == 1.0
    assert st["score_iqr"] == 2.5
    # 符号一致率 = max(正号轮数, 负号轮数) / 非零轮数 = 2/3
    assert (st["sign_positive"], st["sign_negative"], st["sign_zero"]) == (1, 2, 0)
    assert st["sign_consistency"] == 2 / 3
    # 与"最后一轮同号"的占比 = 2/3（另一种读法，一并给出）
    assert st["sign_consistency_vs_last"] == 2 / 3
    # 翻转计数：(-1→3) 翻、(3→-2) 翻 ⇒ 2 次 / 2 对
    assert st["flips"] == 2 and st["flip_rate"] == 1.0
    assert st["first_score"] == -1.0 and st["last_score"] == -2.0
    assert st["change"] == -1.0
    # 更小的窗口：全 5 轮
    st5 = tl.rolling_window_stats(scores, window=5)
    assert st5["n"] == 5 and st5["enough"] is True
    assert st5["sign_positive"] == 3 and st5["sign_negative"] == 2
    assert st5["sign_consistency"] == 3 / 5
    assert st5["flips"] == 3, "1→2 不翻、2→-1 翻、-1→3 翻、3→-2 翻 ⇒ 3 次"


def test_rolling_window_insufficient_rounds_is_annotated_not_error():
    """不足 N 轮：不报错、照算，并标注可用样本数 + 原因（要求原文）。"""
    st = tl.rolling_window_stats([0.5, -0.25], window=20)
    assert st["n"] == 2 and st["n_available"] == 2 and st["enough"] is False
    assert "2" in st["insufficient"] and "20" in st["insufficient"]
    assert st["score_median"] == _manual_stats([0.5, -0.25])["median"] == 0.125
    assert st["flips"] == 1 and st["flip_rate"] == 1.0
    assert st["sign_consistency"] == 0.5
    empty = tl.rolling_window_stats([], window=20)
    assert empty["n"] == 0 and empty["n_available"] == 0 and empty["insufficient"]
    assert empty["score_median"] is None and empty["flips"] is None


def test_rolling_zero_scores_do_not_count_as_a_sign():
    """0 分不参与符号统计（既不进分子也不进分母），但仍是真实分数。"""
    st = tl.rolling_window_stats([0.0, 1.0, -1.0], window=3)
    assert (st["sign_positive"], st["sign_negative"], st["sign_zero"]) == (1, 1, 1)
    assert st["sign_consistency"] == 0.5
    # 相邻比较跳过含 0 的对 ⇒ 只剩 (1,-1) 一对，翻转 1 次
    assert st["flips"] == 1 and st["flip_rate"] == 1.0
    assert st["score_median"] == 0.0
    all_zero = tl.rolling_window_stats([0.0, 0.0], window=2)
    assert all_zero["sign_consistency"] is None and all_zero["sign_consistency_vs_last"] is None
    assert all_zero["flips"] == 0 and all_zero["flip_rate"] is None


def test_rolling_report_reads_ledger_round_rows(tmp_path):
    """跨轮滚动分布的**数据源是台账轮级行**（stage=report）：ok 占比/中位/IQR/翻转。"""
    p = tmp_path / "trials.jsonl"
    for i, (score, rep, ok) in enumerate(
            [(1.0, 0.5, True), (-1.0, -0.5, False), (2.0, 1.0, True)], start=1):
        tl.default_ledger(p, round_no=i).record(
            "report", candidate_id=tl.ROUND_CANDIDATE_ID, select_score=score,
            report_score=rep, publish_ok=ok, decision="chosen" if ok else "not_chosen")
    rep = tl.rolling_report(p, windows=(2, 3))
    assert rep["rounds"] == 3 and rep["windows"] == [2, 3]
    w2 = rep["select"][0]
    assert w2["window"] == 2 and w2["n"] == 2 and w2["enough"] is True
    assert w2["ok_rounds"] == 1 and w2["ok_ratio"] == 0.5
    assert w2["score_median"] == 0.5
    assert w2["score_q1"] == _manual_quantile([-1.0, 2.0], 0.25) == -0.25
    assert w2["score_q3"] == _manual_quantile([-1.0, 2.0], 0.75) == 1.25
    assert w2["score_iqr"] == 1.5
    assert w2["sign_consistency"] == 0.5 and w2["flips"] == 1
    w3 = rep["select"][1]
    assert w3["n"] == 3 and w3["ok_rounds"] == 2 and w3["ok_ratio"] == 2 / 3
    assert w3["score_median"] == 1.0 and w3["score_iqr"] == 1.5
    assert w3["sign_consistency"] == 2 / 3 and w3["flips"] == 2
    # 第二个口径：选择外（B2）分同样给出
    assert rep["report"][0]["n"] == 2 and rep["report"][1]["n"] == 3
    assert rep["report"][1]["score_median"] == _manual_stats([-0.5, 0.5, 1.0])["median"] == 0.5
    # 窗口不足时标注样本数（台账只有 3 轮）
    rep50 = tl.rolling_report(p, windows=(50,))
    assert rep50["select"][0]["n"] == 3 and rep50["select"][0]["enough"] is False
    # 台账不存在 ⇒ 空结果，不抛
    missing = tl.rolling_report(tmp_path / "nope.jsonl")
    assert missing["rounds"] == 0 and missing["select"][0]["n"] == 0


def test_round_records_dedupes_same_round_no(tmp_path):
    """同一轮被补写多行时，滚动统计只算一轮（取最后一条）。"""
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=1)
    led.record("report", candidate_id=tl.ROUND_CANDIDATE_ID, select_score=9.0)
    led.record("report", candidate_id=tl.ROUND_CANDIDATE_ID, select_score=1.0)
    led.record("episode", candidate_id="ep1", select_score=123.0)   # 非轮级行不算
    recs = tl.round_records(p)
    assert len(recs) == 1 and recs[0]["select_score"] == 1.0
    assert tl.rolling_report(p)["select"][0]["n"] == 1


def test_read_records_tail_limit_keeps_valid_lines(tmp_path):
    """尾部读取（滚动统计只需最近若干轮）：只读尾部字节，且首行被截断时丢弃。"""
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=1)
    for i in range(50):
        led.record("report", candidate_id=tl.ROUND_CANDIDATE_ID, select_score=float(i))
    all_recs = tl.read_records(p)
    assert len(all_recs) == 50
    tail = tl.read_records(p, max_bytes=1500)
    assert 0 < len(tail) < 50
    assert [r["round_no"] for r in tail] == [1] * len(tail)      # 只有一轮（round_no 相同）
    assert [r["select_score"] for r in tail] == [float(i) for i in
                                                 range(50 - len(tail), 50)]
    # 极端边界：字节上限小于一条记录 ⇒ 尾部无完整行，返回空且不抛
    assert tl.read_records(p, max_bytes=10) == []
    # limit 取最后 N 条
    assert len(tl.read_records(p, limit=3)) == 3


def test_build_distribution_shape_and_disabled_source(tmp_path):
    """build_distribution 的形状（轮内 + 跨轮）与"台账禁用"时的可观测原因。"""
    p = tmp_path / "trials.jsonl"
    tl.default_ledger(p, round_no=1).record(
        "report", candidate_id=tl.ROUND_CANDIDATE_ID, select_score=1.0, publish_ok=True)
    d = tl.build_distribution([0.1, 0.3], winner=0.3, deployed=0.3, path=p)
    assert d["round"]["n"] == 2 and d["round"]["median"] == 0.2
    assert d["rolling"]["rounds"] == 1 and d["rolling"]["select"][0]["n"] == 1
    assert d["source"]["enabled"] is True and d["source"]["windows"] == list(tl.ROLLING_WINDOWS)
    off = tl.build_distribution([0.1], path=None, ledger_enabled=False, reason="台账未启用")
    assert off["rolling"]["rounds"] == 0 and off["rolling"]["select"] == []
    assert off["source"]["enabled"] is False and off["source"]["reason"] == "台账未启用"
    txt = tl.format_distribution(off)
    assert "轮内 n=1" in txt and "n=0" in txt
    empty_txt = tl.format_distribution(tl.build_distribution([], path=None,
                                                             ledger_enabled=False))
    assert "无候选分" in empty_txt and "n=0" in empty_txt
    assert "台账未启用" in empty_txt


def test_format_distribution_marks_insufficient_sample(tmp_path):
    """日志摘要必须把"样本不足"写出来（不让人误读成"窗口满"）。"""
    p = tmp_path / "trials.jsonl"
    tl.default_ledger(p, round_no=1).record(
        "report", candidate_id=tl.ROUND_CANDIDATE_ID, select_score=-0.5, publish_ok=False)
    txt = tl.format_distribution(tl.build_distribution([-0.5], path=p))
    assert "轮内 n=1" in txt and "样本不足" in txt and "-0.5000" in txt


def test_jsonable_handles_numpy_and_non_finite():
    """_jsonable：numpy 标量/数组、Path、NaN/Inf → JSON 可表示（非有限值 → None）。"""
    out = tl._jsonable({"a": np.float64(1.5), "b": np.int32(3), "c": np.array([1, 2]),
                        "d": np.bool_(True), "e": float("inf"), "f": Path("x/y"),
                        "g": [np.float32("nan")]})
    assert out == {"a": 1.5, "b": 3, "c": [1, 2], "d": True, "e": None,
                   "f": str(Path("x/y")), "g": [None]}
    assert json.loads(json.dumps(out)) == out


def test_code_version_is_short_hex_or_empty():
    """代码版本尽力而为：取到就是 git short sha，取不到是空串（绝不抛）。"""
    v = tl.code_version()
    assert isinstance(v, str) and len(v) <= 12
    assert v == "" or all(c in "0123456789abcdef" for c in v)


def test_code_fingerprint_pins_source_content(tmp_path):
    """代码指纹 = 台账口径源文件内容的 crc32（独立复算验证）——未提交改动也能区分。

    背景：`code_version`（git HEAD）在未提交工作区下会**说谎**（生产台账实测：schema=2
    的新行与 schema=1 的旧行写着同一个 HEAD sha，代码却不是同一份）。
    """
    import zlib
    root = Path(tl.__file__).resolve().parent
    h = 0
    for name in ("factor_miner.py", "trials_ledger.py"):
        h = zlib.crc32((root / name).read_bytes(), h)
    fp = tl.code_fingerprint()
    assert fp == f"{h & 0xFFFFFFFF:08x}", "指纹定义必须与独立复算一致"
    assert tl.code_fingerprint() == fp, "同进程内必须稳定（缓存）"
    p = tmp_path / "trials.jsonl"
    tl.default_ledger(p, round_no=1).record("episode", candidate_id="ep1",
                                            factors=["a"], weights={"a": 1.0})
    rec = tl.read_records(p)[0]
    assert rec["code_fingerprint"] == fp
    assert rec["code_version"] == tl.code_version()
    assert tl.default_ledger(p).info()["code_fingerprint"] == fp


@pytest.mark.parametrize("bad", [None, "", 0])
def test_last_round_no_on_missing_ledger_is_zero(bad):
    assert tl.last_round_no(bad) == 0


def test_last_round_no_reads_max_round(tmp_path):
    p = tmp_path / "trials.jsonl"
    for i in (1, 4, 2):
        tl.default_ledger(p, round_no=i).record("episode", candidate_id=f"ep{i}")
    assert tl.last_round_no(p) == 4


# ===================== 5) v2：权重入库 + v1 优雅降级 =====================

def _v2_row(**kw) -> dict:
    """造一条 v2 轮级行（默认权重与因子一一对应）。"""
    row = {"schema": 2, "round_no": 1, "stage": "report", "candidate_id": "round",
           "factors": ["a", "b"], "weights": {"a": 0.5, "b": -0.25},
           "select_score": 0.1, "publish_ok": True}
    row.update(kw)
    return row


def test_schema_is_v2_and_weights_is_required_field(tmp_path):
    """schema 1→2：`weights` 进入必填字段，落盘记录带 schema=2 与权重。"""
    assert tl.LEDGER_SCHEMA == 2
    assert "weights" in tl.REQUIRED_FIELDS
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=1)
    assert led.info()["schema"] == 2
    led.record("episode", candidate_id="ep1", factors=["a", "b"],
               weights={"a": 0.5, "b": -0.25}, decision_t=300)
    rec = tl.read_records(p)[0]
    assert rec["schema"] == 2
    assert rec["weights"] == {"a": 0.5, "b": -0.25} and rec["decision_t"] == 300
    assert tl.weights_status(rec) == (tl.WEIGHTS_OK, "")
    assert tl.weights_of(rec) == {"a": 0.5, "b": -0.25}
    # 权重为 numpy 标量也必须是合法 JSON（不写 NaN）
    led.record("episode", candidate_id="ep2", factors=["a"],
               weights={"a": np.float64(0.25)})
    raw = p.read_text(encoding="utf-8")
    assert "NaN" not in raw and json.loads(raw.splitlines()[-1])["weights"] == {"a": 0.25}


def test_weights_status_graceful_degradation_matrix():
    """读取方降级矩阵：ok / missing(v1) / empty / mismatch —— **绝不**补等权或 0。"""
    # ok：一一对应
    assert tl.weights_status(_v2_row())[0] == tl.WEIGHTS_OK
    assert tl.weights_of(_v2_row()) == {"a": 0.5, "b": -0.25}
    # ok 但顺序不同 ⇒ 仍可用，reason 提示顺序（不误判为坏数据）
    st, why = tl.weights_status(_v2_row(weights={"b": -0.25, "a": 0.5}))
    assert st == tl.WEIGHTS_OK and "顺序" in why
    assert list(tl.weights_of(_v2_row(weights={"b": -0.25, "a": 0.5}))) == ["b", "a"]
    # v1 旧记录：没有 weights 键 ⇒ missing（且 reason 指明 v1）
    v1 = {"schema": 1, "round_no": 1, "stage": "report", "factors": ["a", "b"]}
    st, why = tl.weights_status(v1)
    assert st == tl.WEIGHTS_MISSING and "v1" in why, (st, why)
    assert tl.weights_of(v1) is None
    # 该 stage 不承载配方（gate 行）⇒ empty
    assert tl.weights_status(_v2_row(weights=None, factors=[]))[0] == tl.WEIGHTS_EMPTY
    assert tl.weights_status(_v2_row(weights={}))[0] == tl.WEIGHTS_EMPTY
    assert tl.weights_of(_v2_row(weights={})) is None
    # 对不上 ⇒ mismatch（长度/名字/类型），一律 None
    for bad in ({"a": 0.5}, {"a": 0.5, "b": 0.1, "c": 0.0}, {"a": 0.5, "c": 0.1},
                {"a": "x", "b": 0.1}, [0.5, 0.1]):
        row = _v2_row(weights=bad)
        assert tl.weights_status(row)[0] == tl.WEIGHTS_MISMATCH, bad
        assert tl.weights_of(row) is None, bad
    assert tl.weights_status(_v2_row(factors=[]))[0] == tl.WEIGHTS_MISMATCH
    assert tl.weights_status(None)[0] == tl.WEIGHTS_MISMATCH
    # 退化输入永不抛
    for row in (None, {}, {"weights": 3}, {"weights": {"a": None}, "factors": ["a"]}):
        tl.weights_status(row)
        tl.weights_of(row)


def test_weights_coverage_counts_and_is_exposed_in_rolling_report(tmp_path):
    """覆盖度：多少轮可精确复现；`rolling_report()["weights"]` 与日志摘要都要写出来。"""
    p = tmp_path / "trials.jsonl"
    led = tl.default_ledger(p, round_no=1)
    led.record("report", candidate_id="round", factors=["a"], weights={"a": 0.5},
               select_score=1.0, publish_ok=True)
    # 混一条 v1 旧行（同文件、同 stage）——读取方必须把它标注出来
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({"schema": 1, "round_no": 2, "stage": "report",
                            "candidate_id": "round", "factors": ["b"],
                            "select_score": -1.0, "publish_ok": False}) + "\n")
    led.set_context(round_no=3)
    led.record("report", candidate_id="round", factors=["b"], weights={"b": -0.5},
               select_score=2.0, publish_ok=True)
    cov = tl.weights_coverage(tl.round_records(p))
    assert cov["with_weights"] == 2 and cov["legacy_missing"] == 1
    assert cov["schema_versions"] == [1, 2] and cov["total"] == 3
    roll = tl.rolling_report(p)
    assert roll["weights"] == cov, "滚动报告必须带权重覆盖度（复算方据此判断样本量）"
    assert roll["rounds"] == 3, "旧行仍参与分数统计（只是不能精确复现）"
    txt = tl.format_distribution(tl.build_distribution([1.0], path=p))
    assert "权重复现 2/3 轮" in txt and "v1 旧记录 1 轮无权重" in txt
    assert tl.weights_coverage([])["total"] == 0
    assert tl.weights_coverage(None)["with_weights"] == 0


def test_mixed_v1_v2_file_reads_and_rolls_without_error(tmp_path):
    """v1/v2 混存文件：读取、去重、滚动统计、日志摘要全都不炸。"""
    p = tmp_path / "trials.jsonl"
    rows = [_v2_row(round_no=1, select_score=1.0),
            {"schema": 1, "round_no": 2, "stage": "report", "candidate_id": "round",
             "factors": ["a"], "select_score": -1.0},
            _v2_row(round_no=3, select_score=2.0)]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                 encoding="utf-8")
    assert len(tl.read_records(p)) == 3
    assert len(tl.round_records(p)) == 3
    st = tl.rolling_report(p)["select"][0]
    assert st["n"] == 3 and st["flips"] == 2
    assert tl.weights_of(tl.read_records(p)[1]) is None      # v1 行不伪造权重
    assert tl.weights_of(tl.read_records(p)[0]) is not None
