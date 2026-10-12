"""试验台账（trials ledger）：把"我试了多少次"变成一等公民（2026-10，缺口 1/2）。

## 为什么要有这个模块
`docs/调研-因子挖掘验证与防过拟合实践-2026-10-12.md` §建议 2 / `docs/调研-落地映射-…`
第 1 行：LdP 第三定律要求"**必须上报全部试验**"（不报 N ⇒ 无法评估假发现概率），
而本仓已跑 2000+ 轮却**没有任何台账** ⇒ 多重检验校正 / Deflated Sharpe（DSR）连
"试了多少次"都答不出。因此每一次候选评估都追加落盘一行 JSONL，N 可被逐条数出来。

## 缺口 2 的配套：分布（轮内 + 跨轮滚动）
曲线上的一个数字既没有轮内分布也没有跨轮分布，符号翻转了没人知道。本模块另外提供
两个纯统计量（不消耗额外算力——**不是**"每轮跑 9 个种子"）：
  * `within_round_stats`：**轮内候选（episode）分布**，min/中位/max/极差/σ + 胜出边际；
  * `rolling_window_stats`：**跨轮滚动窗口**（最近 20/50 轮）的 ok 轮占比、分数中位与
    IQR、符号一致率、翻转计数。

## 落盘与工程约束（与交付要求逐条对应）
- 路径可配，默认 `data/logs/trials.jsonl`（`REPO_ROOT/data/logs`，与 CWD 无关）；
  优先级：显式 path 参数 > 环境变量 `DRL_TRIALS_LEDGER` > 默认路径。
- **测试隔离**：pytest 环境下（未显式传 path 时）台账**整体禁用**，绝不写生产路径；
  测试要台账必须显式传 `cfg["trials_ledger_path"]=tmp_path/...`（见 `resolve_ledger_path`）。
- **追加写 + 立即 flush**：每条一行、写完即 flush（同进程/跨进程立即可读，
  崩溃不丢**已记**行）。刻意不做 per-record `fsync`：它在 Windows 上是 ms 级开销，
  而台账记的是"已完成的评估"，掉电丢尾部一行的代价远小于每轮多花十几 ms。
- **按大小轮转**：单文件超 `LEDGER_MAX_BYTES`（32MB）即轮转为 `trials.jsonl.1`，
  旧的依次后移，最多保留 `LEDGER_KEEP`（5）份 ⇒ 不会无限增长。
- **写失败绝不影响主流程**：`record()` 内部吞掉一切异常、返回 False 并 warning
  （同一个失败连击只 warn 一次，避免刷日志）。
- **可唯一定位**：`(round_no, candidate_id, stage)` 三元组唯一（见 `STAGES` 语义）；
  轮内候选行先落（评估时刻，`provisional=True`），定案后另写 `stage="select"` 行。

## 记录语义（字段与 stage）
必填字段见 `REQUIRED_FIELDS`（缺什么写 None，**绝不**用 0.0 冒充"没测"）。
- `stage="episode"`：一次候选评估。`candidate_id="ep<ep>"`，`select_score` = 选择口径分，
  `report_score` = B2（选择外）分，`weights` = **该候选自己的**权重向量（与 `factors` 同序），
  `decision_t` = 该候选的决策时点，`decision` 为评估时刻默认 `not_chosen`（`provisional=True`）。
- `stage="select"`：本轮定案行。`decision="chosen"`；候选挑战者胜出时 `candidate_id="ep<ep>"`，
  边际门未过而保留锚点配方时为 `candidate_id="incumbent"` + `kept_incumbent=True`。
- `stage="report"`：轮级记账行（`candidate_id="round"`），跨轮滚动统计的唯一数据源；
  `select_score` = 本轮部署配方的选择段分（与落库曲线同值），`report_score` = 选择外分，
  另带 `publish_ok`/`rank_ic`/`icir`/`valid`/`reason` 与轮内分布摘要。
- `stage="oos"`：样本外安检行（`candidate_id="round"`）：`oos_ret` + 门判定明细。
- `stage="gate"`：**发布/回退**判定行（`candidate_id="round"`，由 evolve_engine 的
  `_log_round` 写入）：`decision ∈ {chosen, not_chosen, rolled_back}`，`reason` = 落库 status。

## v2（2026-10）：权重入库 —— 让"精确复现"成为可能
v1 只记 `factors`，权重缺失 ⇒ PBO/DSR 体检只能用**等权约定**重建历史配方
（`docs/分析-PBO体检-2026-10-12.md`：符号 41/41 对，但秩相关弱 −0.09~+0.14、
重建值系统性更负 1.49×/1.94×）。**v2 起每条承载配方的记录都带 `weights`
（`{"factor": weight}`，与同记录 `factors` 同序）**：
- 候选行（`stage="episode"`）：该候选**自己的**全精度权重；`decision_t` = 其决策时点；
- 轮级行（`select`/`report`/`oos`）：**最终部署**配方的全精度权重 = 产生本行
  `deployed_select_score`/`deployed_report_score`/`oos_ret`/`rank_ic` 的那一份；
  另有 `weights_stored` = 引擎落库/级联用的 4 位小数量化副本
  （== `train_factor_miner()["weights"]`，复现"部署态"用它）。

**v1 → v2 兼容（读取方必须优雅降级）**：旧记录没有 `weights` 字段 ⇒
`weights_status(rec)` 给出 `("missing", "v1 旧记录…")`、`weights_of(rec)` 返回 **None**；
**绝不**用 0 或等权"补"一个权重（那是把"没记"伪装成"记了"）。`weights_coverage(rows)`
给出"多少轮可精确复现"，`rolling_report()["weights"]` 一并带出，`format_distribution`
的日志行末尾会写 `权重复现 x/y 轮`。`schema` 字段按记录写入（v1 行是 1、v2 行是 2）。

**代码身份**：`code_version` = git HEAD 短 sha；`code_fingerprint` = 台账口径相关源文件
（`factor_miner.py`+`trials_ledger.py`）内容的 crc32。两者并存的原因（生产实测）：
未提交的工作区改动也会报成 HEAD 的 sha（当时 schema=2 与 schema=1 的行都写着同一个
sha，代码却不是同一份）⇒ 要"任取一条记录追到当时的代码"，必须看指纹。

**复现"这一轮的分数"所需的一切都在 v2 记录里**：`factors` + `weights` + 轮级 `context`
（窗口首尾 ms、段位边界 n_train/n_sel/n_val、h/ic_window/口径开关/合成式/决策时点）。
最小复现路径（只看台账 + K 线库，不需要模型权重文件）::

    rec = read_records(path, stages=("report",))[-1]
    ctx = rec["context"]
    df = kline_store.load_df(exchange, rec["symbol"], rec["timeframe"],
                             start_ms=ctx["window_start_ms"], end_ms=ctx["window_end_ms"])
    env = FactorMiningEnv(compute_factor_matrix(df), df["close"],
                          h=ctx["h"], ic_window=ctx["ic_window"], max_steps=ctx["max_steps"],
                          train_ratio=ctx["train_ratio"], val_ratio=ctx["val_ratio"],
                          nested=ctx["nested"], select_ratio=ctx["select_ratio"],
                          report_ratio=ctx["report_ratio"], train_eval_ratio=ctx["train_eval_ratio"],
                          fitness_mode=ctx["fitness_mode"], cost_per_turn=ctx["cost_per_turn"],
                          net_fitness_scale=ctx["net_fitness_scale"], net_clip=ctx["net_clip"],
                          symbol=rec["symbol"])
    env._t = ctx["decision_t"]
    env._selected = [env.cols.index(f) for f in rec["factors"]]
    env._fitness_cache, env._combo_cache = {}, {}
    env.segment_parts("select")["fitness"]     # == rec["deployed_select_score"]
    env.segment_parts("report")["fitness"]     # == rec["deployed_report_score"]
    combo = env._combo_at_decision()           # == 训练端 result["composite"]
（实测逐位一致，偏差 0.0；见 tests/test_factor_miner_repro_from_ledger.py）
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

# ===================== 落盘位置（可配；代码常量，不新增 settings 字段） =====================
# 产品口径是"参数软件强制"（tests/test_param_rename_lock 要求 getattr(settings, X) 的 X
# 必须是真实字段）⇒ 台账位置不新增 settings 字段，只用：显式入参 / 环境变量 / 默认常量。
# schema 版本：1 = 只有 factors（无权重）；2 = 含 weights/weights_stored/context（可精确复现）
LEDGER_SCHEMA = 2
LEDGER_FILENAME = "trials.jsonl"
LEDGER_ENV_VAR = "DRL_TRIALS_LEDGER"
_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER_PATH = _REPO_ROOT / "data" / "logs" / LEDGER_FILENAME

# 轮转：单文件上限 32MB，保留 5 份历史（trials.jsonl.1 … trials.jsonl.5）
LEDGER_MAX_BYTES = 32 * 1024 * 1024
LEDGER_KEEP = 5

# 跨轮滚动窗口（最近 N 轮）。为什么不是"每轮 9 个种子"：生产一轮约 60s，×9 会拖垮
# 引擎；分布改由**轮内候选分布 + 跨轮滚动窗口**给出（零额外算力）。
ROLLING_WINDOWS = (20, 50)

# stage 语义（见模块 docstring）；`(round_no, candidate_id, stage)` 在台账内唯一。
STAGES = ("episode", "select", "report", "oos", "gate")
ROUND_CANDIDATE_ID = "round"

# 每条记录至少要有这些键（缺省写 None —— 不写 0.0 冒充"没测"）
REQUIRED_FIELDS = (
    "ts", "round_no", "model", "symbol", "timeframe", "stage", "candidate_id",
    "seed", "factors", "weights", "select_score", "report_score", "oos_ret",
    "decision", "rank_ic", "icir", "valid", "publish_ok", "reason",
)

# 读回时默认只看尾部 1MB（约 4k 行）：滚动统计只需最近 20/50 轮，不必整文件解析
TAIL_READ_BYTES = 1 << 20


def _under_pytest() -> bool:
    """是否运行在 pytest 进程中（测试隔离用：台账绝不写生产路径）。"""
    return ("PYTEST_CURRENT_TEST" in os.environ) or ("pytest" in sys.modules)


def resolve_ledger_path(explicit: Any = None) -> Optional[Path]:
    """解析台账落盘路径。返回 None = 本进程禁用台账（不写任何文件）。

    优先级：显式 path（cfg["trials_ledger_path"] / 构造入参）> 环境变量
    `DRL_TRIALS_LEDGER` > 默认 `data/logs/trials.jsonl`。
    **pytest 进程里（未显式传 path 时）一律返回 None**：既有测试大量调用
    `train_factor_miner`，若默认落生产路径就会污染生产台账（交付要求："测试里
    绝不写生产路径"）。要测台账必须显式传 tmp_path。
    """
    if explicit:
        return Path(explicit)
    if _under_pytest():
        return None
    env = os.environ.get(LEDGER_ENV_VAR)
    if env:
        return Path(env)
    return DEFAULT_LEDGER_PATH


def code_version() -> str:
    """尽力而为地取当前代码版本（git HEAD 短 sha；取不到返回 ""）。

    只读 `.git/HEAD`/`refs`/`packed-refs`，不 spawn 子进程（子进程在受限沙箱下
    可能不可用，且每次训练都 spawn 是浪费）。台账里带版本是为了"任取一条记录，
    能追到当时的代码"（可复现性）。
    """
    try:
        git = _REPO_ROOT / ".git"
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            ref_file = git / ref
            if ref_file.exists():
                return ref_file.read_text(encoding="utf-8").strip()[:12]
            packed = git / "packed-refs"
            if packed.exists():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(" " + ref):
                        return line.split(" ", 1)[0][:12]
            return ""
        return head[:12]
    except Exception:  # noqa: BLE001  版本拿不到不是错误（只影响可追溯性）
        return ""


# 台账口径相关源文件（内容指纹用）——与 code_version（git HEAD）互补，见 code_fingerprint
_FINGERPRINT_FILES = ("factor_miner.py", "trials_ledger.py")
_FP_CACHE: Optional[str] = None


def code_fingerprint() -> str:
    """台账口径相关源文件内容的 crc32（8 位十六进制，取不到为空串）。

    **为什么需要它（2026-10 实测于生产台账）**：`code_version()` 读的是 `.git/HEAD`，
    而**未提交的工作区改动**同样报成 HEAD 的 sha——生产台账里 schema=2 的新行与 schema=1
    的旧行都写着 `d71d63013bbc`，但产生它们的代码并不是同一份 ⇒"任取一条记录能追到当时
    的代码"这个承诺在未提交状态下是假的。指纹按**文件内容**算，未提交也能区分。
    首次调用后缓存：进程内代码不再变，缓存反而更贴近"实际加载进内存的那份代码"。
    """
    global _FP_CACHE
    if _FP_CACHE is not None:
        return _FP_CACHE
    h = 0
    try:
        for name in _FINGERPRINT_FILES:
            try:
                h = zlib.crc32((_REPO_ROOT / "drl" / name).read_bytes(), h)
            except OSError:
                continue
    except Exception:  # noqa: BLE001  指纹拿不到不是错误（只影响可追溯性）
        h = 0
    _FP_CACHE = f"{h & 0xFFFFFFFF:08x}" if h else ""
    return _FP_CACHE


def _jsonable(value: Any) -> Any:
    """把任意值转成 JSON 可表示的形式（numpy 标量/数组、Path、NaN/Inf → None）。

    NaN/Inf 必须转 None：`json.dumps` 会写出 `NaN` 这种**非法 JSON**，其它语言/工具
    读台账会直接解析失败。
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return [_jsonable(x) for x in value.tolist()]
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:  # noqa: BLE001
            pass
    return str(value)


class TrialLedger:
    """追加式 JSONL 台账（进程内线程安全；写失败不抛、不影响训练主流程）。

    典型用法（训练端每轮）::

        led = default_ledger(model="factor_miner", symbol=sym, seed=seed, round_no=n)
        led.record("episode", candidate_id="ep1", select_score=0.42, factors=[...])
    """

    def __init__(self, path: Any = None, *, model: str = "factor_miner",
                 symbol: str = "", timeframe: str = "", seed: Any = None,
                 round_no: int = 0, factors: Optional[Sequence[str]] = None,
                 max_bytes: int = LEDGER_MAX_BYTES, keep: int = LEDGER_KEEP,
                 enabled: Optional[bool] = None, extra: Optional[dict] = None):
        resolved = resolve_ledger_path(path)
        self.path: Optional[Path] = resolved
        self.enabled = bool(resolved is not None) if enabled is None else bool(enabled)
        if not self.enabled:
            self.path = resolved if resolved is not None else None
        self.model = str(model)
        self.symbol = str(symbol or "")
        self.timeframe = str(timeframe or "")
        self.seed = seed
        self.round_no = int(round_no or 0)
        self.factors = list(factors or [])
        self.max_bytes = int(max_bytes)
        self.keep = max(1, int(keep))
        self.extra: dict = dict(extra or {})
        self.written = 0
        self.failures = 0
        self._warned = False
        self._lock = threading.Lock()
        self._version = code_version()
        self._fingerprint = code_fingerprint()

    # ---------- 上下文 ----------
    def set_context(self, **kw) -> None:
        """更新随每条记录一起写的上下文（round_no/model/symbol/…/factors）。"""
        for k, v in kw.items():
            if k == "extra" and isinstance(v, dict):
                self.extra.update(v)
            elif hasattr(self, k):
                setattr(self, k, v)

    # ---------- 写 ----------
    def build_record(self, stage: str, candidate_id: Any = None, **fields) -> dict:
        """组装一条完整记录：必填字段齐全 + 上下文字段 + 调用方字段（不丢键）。"""
        row: dict[str, Any] = {"schema": LEDGER_SCHEMA, "code_version": self._version,
                               "code_fingerprint": self._fingerprint}
        row.update({k: None for k in REQUIRED_FIELDS})
        row.update({
            "ts": time.time(),
            "round_no": int(self.round_no or 0),
            "model": self.model,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "stage": str(stage),
            "candidate_id": (str(candidate_id) if candidate_id is not None
                             else ROUND_CANDIDATE_ID),
            "seed": self.seed,
            "factors": list(self.factors),
        })
        row.update(self.extra)
        extra = fields.pop("extra", None)
        row.update(fields)
        if isinstance(extra, dict):
            row.update(extra)
        return {k: _jsonable(v) for k, v in row.items()}

    def record(self, stage: str, candidate_id: Any = None, **fields) -> bool:
        """追加一条记录并立即 flush。返回 True=已落盘；False=禁用或写失败（已 warning）。

        **任何异常都不会向上抛**：台账是旁路观测，写不进去绝不允许中断训练/评分
        （交付要求"写失败不得影响训练主流程"）。
        """
        if not self.enabled or self.path is None:
            return False
        try:
            payload = json.dumps(self.build_record(stage, candidate_id, **fields),
                                 ensure_ascii=False) + "\n"
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                size = self.path.stat().st_size if self.path.exists() else 0
                plen = len(payload.encode("utf-8"))
                # 轮转条件里带 `size > plen`：只有"当前文件比一条记录还大"时轮转才真的
                # 腾出空间。max_bytes 若被配成小于单条记录，旧式无条件轮转会对每次写入都
                # 轮转一次（一堆单行备份被 keep 上限裁掉 = 静默丢记录）；这条守卫让它退化
                # 成"攒两条再轮转"，不丢最近数据。生产 max_bytes=32MB vs 单条 ~1KB，
                # 该分支永不触发（仅为配置错误兜底）。
                if size > plen and size + plen > self.max_bytes:
                    self._rotate_locked()
                self._append_payload(payload)
            self.written += 1
            self._warned = False
            return True
        except Exception as e:  # noqa: BLE001
            self.failures += 1
            if not self._warned:
                self._warned = True
                log.warning("[trials] 台账写入失败（已忽略、不影响训练；path=%s）: %s",
                            self.path, e)
            return False

    def _append_payload(self, payload: str) -> None:
        """真正落盘（单测注入异常用：写失败路径必须不影响主流程）。"""
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(payload)
            f.flush()          # 立即 flush：崩溃不丢**已记**行（刻意不做 per-record fsync）

    def _rotate_locked(self) -> None:
        """大小轮转：trials.jsonl → .1 → .2 …，超出 keep 的最旧文件删除。"""
        for i in range(self.keep, 0, -1):
            src = self.path if i == 1 else Path(f"{self.path}.{i - 1}")
            dst = Path(f"{self.path}.{i}")
            if not src.exists():
                continue
            if dst.exists():
                dst.unlink()
            os.replace(src, dst)

    def tail(self, **kw) -> list:
        """读回本台账尾部记录（滚动统计算法见 rolling_report）。"""
        if self.path is None:
            return []
        return read_records(self.path, **kw)

    # ---------- 便于自证/诊断 ----------
    def info(self) -> dict:
        return {"enabled": bool(self.enabled),
                "schema": LEDGER_SCHEMA,
                "path": (str(self.path) if self.path else None),
                "written": int(self.written),
                "failures": int(self.failures),
                "max_bytes": int(self.max_bytes), "keep": int(self.keep),
                "code_version": self._version,
                "code_fingerprint": self._fingerprint,
                "env_var": LEDGER_ENV_VAR}


def default_ledger(path: Any = None, **ctx) -> TrialLedger:
    """按解析规则建台账（pytest 且未显式传 path ⇒ 自动禁用，见 resolve_ledger_path）。"""
    explicit = bool(path)
    led = TrialLedger(path, **ctx)
    if not explicit and resolve_ledger_path(None) is None:
        led.enabled = False
    return led


# ===================== 读侧（滚动统计的唯一数据源） =====================

def read_records(path: Any, *, max_bytes: int = TAIL_READ_BYTES,
                 stages: Optional[Iterable[str]] = None,
                 limit: Optional[int] = None) -> list:
    """读 JSONL 台账（默认只读尾部 max_bytes，按文件顺序返回 dict 列表）。

    容错：路径为空/非法、文件不存在/不可读 ⇒ 返回空列表（不抛）；空行/坏行/崩溃
    截断的半行**跳过**（不影响其余行）；非 dict 行跳过。
    """
    if not path:
        return []
    try:
        p = Path(path)
    except TypeError:
        return []
    if not p.exists():
        return []
    try:
        size = p.stat().st_size
        with open(p, "rb") as f:
            if max_bytes and size > int(max_bytes):
                f.seek(size - int(max_bytes))
                f.readline()            # 丢弃可能被截断的首行
            raw = f.read()
    except OSError:                      # 读不到（权限/被删）⇒ 空，不抛
        return []
    want = set(stages) if stages else None
    out: list = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(rec, dict):
            continue
        if want is not None and rec.get("stage") not in want:
            continue
        out.append(rec)
    if limit and limit > 0:
        out = out[-int(limit):]
    return out


# ===================== 权重读回（v2）：缺权重必须优雅降级，绝不用等权/0 冒充 =====================

# weights_status 的取值（读取方按它决定"这一轮能不能精确复现"）
WEIGHTS_OK = "ok"                # weights 与 factors 一一对应（可精确复现该配方）
WEIGHTS_MISSING = "missing"      # v1 旧记录：根本没有 weights 字段
WEIGHTS_EMPTY = "empty"          # 该 stage 不承载配方（如 gate 行）⇒ 空
WEIGHTS_MISMATCH = "mismatch"    # weights 与 factors 对不上（长度/名字/类型）⇒ 不可信


def weights_status(rec: dict) -> tuple:
    """一条记录的权重可用性：返回 ``(status, reason)``，status 见 WEIGHTS_* 常量。

    **v1 → v2 兼容的唯一判据**：旧记录（没有 `weights` 键）返回
    ``(WEIGHTS_MISSING, "v1 旧记录（schema<2）无 weights，无法精确复现该配方")``，
    调用方据此把这一轮排除出"精确复现"集合，而**不是**拿等权或 0 补一个权重
    （那会把"没记"伪装成"记了"，正是本轮要消灭的缺陷）。
    """
    if not isinstance(rec, dict):
        return WEIGHTS_MISMATCH, "记录不是 dict"
    w = rec.get("weights")
    if "weights" not in rec:
        sch = rec.get("schema")
        return WEIGHTS_MISSING, (f"v{sch} 旧记录（schema<2）无 weights，"
                                 f"无法精确复现该配方" if sch else
                                 "旧记录无 weights，无法精确复现该配方")
    if w is None or w == {}:
        return WEIGHTS_EMPTY, "该 stage 不承载配方（无权重）"
    if not isinstance(w, dict):
        return WEIGHTS_MISMATCH, f"weights 不是 dict（{type(w).__name__}）"
    factors = rec.get("factors")
    if not isinstance(factors, (list, tuple)) or not factors:
        return WEIGHTS_MISMATCH, "factors 缺失/为空，无法校验权重对应关系"
    fset = [str(f) for f in factors]
    if len(w) != len(fset):
        return WEIGHTS_MISMATCH, f"权重数 {len(w)} != 因子数 {len(fset)}"
    if set(str(k) for k in w) != set(fset):
        return WEIGHTS_MISMATCH, "权重键集合与 factors 不一致"
    try:
        for v in w.values():
            float(v)
    except (TypeError, ValueError):
        return WEIGHTS_MISMATCH, "权重含非数值"
    if [str(k) for k in w] != fset:
        return WEIGHTS_OK, "权重与 factors 的**顺序**不一致（键集合一致，按名字取用）"
    return WEIGHTS_OK, ""


def weights_of(rec: dict) -> Optional[dict]:
    """读回配方权重（v2+）；不可用时返回 **None**（不抛、不补等权、不补 0）。

    返回 dict 按记录里的书写顺序（== `factors` 顺序）。
    """
    status, _why = weights_status(rec)
    if status != WEIGHTS_OK:
        return None
    try:
        return {str(k): float(v) for k, v in rec["weights"].items()}
    except (TypeError, ValueError):
        return None


def weights_coverage(records: Optional[Iterable[dict]]) -> dict:
    """权重覆盖度：台账里有多少条记录可精确复现（PBO/DSR 复算方据此判断样本量）。"""
    n_ok = n_missing = n_empty = n_mismatch = 0
    schemas: set = set()
    for r in (records or []):
        if isinstance(r, dict) and r.get("schema") is not None:
            schemas.add(r["schema"])
        status, _why = weights_status(r)
        if status == WEIGHTS_OK:
            n_ok += 1
        elif status == WEIGHTS_MISSING:
            n_missing += 1
        elif status == WEIGHTS_EMPTY:
            n_empty += 1
        else:
            n_mismatch += 1
    total = n_ok + n_missing + n_empty + n_mismatch
    return {"with_weights": n_ok, "without_weights": n_missing + n_empty + n_mismatch,
            "legacy_missing": n_missing, "empty": n_empty, "mismatch": n_mismatch,
            "total": total, "schema_versions": sorted(schemas),
            "note": ("with_weights = 可精确复现的配方数；legacy_missing = v1 旧记录"
                     "（无权重，只能用等权近似）")}


def last_round_no(path: Any, *, max_bytes: int = TAIL_READ_BYTES) -> int:
    """台账尾部见过的最大轮号（0=台账不存在/为空）——直调路径的轮号自增依据。"""
    best = 0
    for r in read_records(path, max_bytes=max_bytes):
        try:
            best = max(best, int(r.get("round_no") or 0))
        except (TypeError, ValueError):
            continue
    return best


def round_records(path: Any, *, max_rounds: Optional[int] = None,
                  max_bytes: int = TAIL_READ_BYTES) -> list:
    """轮级记账行（stage="report"），**按 round_no 去重取最后一条**，按时间顺序返回。

    去重的原因：同一轮可能重试/补写多行（幂等重放），滚动统计只应把它算一轮。
    """
    recs = read_records(path, max_bytes=max_bytes, stages=("report",))
    by_round: dict = {}
    order: list = []
    for r in recs:
        key = r.get("round_no")
        if key not in by_round:
            order.append(key)
        by_round[key] = r                      # 后写覆盖先写（取最后一条）
    seq = [by_round[k] for k in order]
    if max_rounds and max_rounds > 0:
        seq = seq[-int(max_rounds):]
    return seq


# ===================== 分布统计（纯函数，数学口径写死在 docstring） =====================

def _finite(values: Optional[Iterable]) -> list:
    out = []
    for v in (values or []):
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def within_round_stats(scores: Optional[Iterable], winner: Optional[float] = None,
                       deployed: Optional[float] = None) -> dict:
    """**轮内候选（episode）分布**：min/中位/max/极差/σ + 胜出边际。

    口径（全部为总体统计量，ddof=0，与 `_margin_gate` 的 `np.std` 同口径）：
      * median = `np.median`；std = `np.std`（总体）；range = max − min；
      * winner（缺省 = 本批最大分）与 `winner_margin = winner − median`（即"胜出边际"，
        与 `_margin_gate` 的 actual 同定义）；
      * deployed/deployed_margin：**实际部署配方**的分与边际（保留锚点时它可能不是
        challenger 的最大值，故与 winner 分开记）。
    不可用输入（空/全非有限）⇒ 全 None + n=0，**绝不写 0.0** 冒充"分布为零"。
    """
    a = sorted(_finite(scores))
    out = {"n": len(a), "min": None, "median": None, "max": None, "range": None,
           "std": None, "mean": None, "winner": None, "winner_margin": None,
           "winner_z": None, "deployed": None, "deployed_margin": None,
           "scores": [], "basis": "轮内候选（episodes）选择口径分（robust_score）"}
    if not a:
        return out
    arr = np.asarray(a, dtype=float)
    med = float(np.median(arr))
    std = float(np.std(arr))
    win = (float(np.max(arr)) if winner is None else float(winner))
    dep = None if deployed is None else float(deployed)
    out.update(min=a[0], max=a[-1], range=float(a[-1] - a[0]), median=med,
               std=std, mean=float(np.mean(arr)), winner=win,
               winner_margin=float(win - med),
               winner_z=(None if std <= 0 else float((win - med) / std)),
               deployed=dep,
               deployed_margin=(None if dep is None else float(dep - med)),
               scores=[float(x) for x in a])
    return out


def rolling_window_stats(scores: Optional[Iterable], window: int) -> dict:
    """**跨轮滚动窗口**统计：ok 轮占比 / 分数中位与 IQR / 符号一致率 / 翻转计数。

    入参 scores 是按时间升序的**轮级分数**（`round_records` 的 `select_score`），
    **窗口在本函数内取"最近 window 个"**（调用方不要预先切片，避免两处口径漂移）；
    `n_available` 是传入的总轮数、`n` 是实际参与统计的轮数（= min(n_available, window)）。
    口径（定义写死，避免"同号占比"的歧义）：
      * ok_ratio = 通过 OOS 安检门的轮占比（按 `publish_ok=True` 计数，见 rolling_report）；
      * 中位/IQR：`np.median` 与 `np.percentile([25,75])`（线性插值），IQR = Q3 − Q1；
      * **sign_consistency = max(正号轮数, 负号轮数) / 非零轮数**（"最近 N 轮里分数同号的
        占比"，0 分不计入分母）；
      * sign_consistency_vs_last = 与窗口**最后一轮**同号的轮次 / 非零轮数（另一种读法，
        一并给出以免口径歧义）；
      * flips = 相邻两轮符号发生变化的次数（0 分不参与相邻比较），
        flip_rate = flips / 参与比较的相邻对数。
    样本不足窗口（n_available < window）**不报错**：照算并标 `enough=False` +
    `insufficient` 原因（写明可用轮数）。
    """
    raw = _finite(scores)
    n_avail = len(raw)
    a = raw[-int(window):] if window and int(window) > 0 else raw
    n = len(a)
    out = {"window": int(window), "n": n, "n_available": n_avail,
           "enough": bool(n_avail >= int(window)),
           "insufficient": ("" if n_avail >= int(window)
                            else f"台账可用轮次 {n_avail} < 窗口 {int(window)}"
                                 f"（统计量按现有 {n_avail} 轮计算，已标注样本数）"),
           "ok_rounds": None, "ok_ratio": None, "ok_basis": "publish_ok(OOS 安检门)",
           "score_min": None, "score_max": None, "score_median": None,
           "score_q1": None, "score_q3": None, "score_iqr": None,
           "sign_positive": 0, "sign_negative": 0, "sign_zero": 0,
           "sign_consistency": None, "sign_consistency_vs_last": None,
           "sign_basis": "同号占比 = 与窗口内主导符号一致的轮次 / 非零轮次",
           "flips": None, "flip_rate": None,
           "first_score": None, "last_score": None, "change": None}
    if n == 0:
        return out
    arr = np.asarray(a, dtype=float)
    srt = sorted(a)
    q1, q3 = (float(x) for x in np.percentile(arr, [25, 75]))
    signs = [0 if x == 0.0 else (1 if x > 0 else -1) for x in a]
    n_pos = signs.count(1)
    n_neg = signs.count(-1)
    n_zero = signs.count(0)
    n_nonzero = n_pos + n_neg
    pairs = [(signs[i], signs[i + 1]) for i in range(n - 1)
             if signs[i] != 0 and signs[i + 1] != 0]
    flips = sum(1 for p, q in pairs if p != q)
    out.update(score_min=srt[0], score_max=srt[-1], score_median=float(np.median(arr)),
               score_q1=q1, score_q3=q3, score_iqr=float(q3 - q1),
               sign_positive=n_pos, sign_negative=n_neg, sign_zero=n_zero,
               sign_consistency=(None if n_nonzero == 0
                                 else float(max(n_pos, n_neg) / n_nonzero)),
               sign_consistency_vs_last=(
                   None if n_nonzero == 0 or signs[-1] == 0
                   else float(sum(1 for s in signs if s == signs[-1]) / n_nonzero)),
               flips=flips,
               flip_rate=(None if not pairs else float(flips / len(pairs))),
               first_score=a[0], last_score=a[-1], change=float(a[-1] - a[0]))
    return out


def _with_ok(scores: list, ok_flags: list, window: int) -> dict:
    """在滚动统计上补 ok 轮占比（ok 与分数来自同一批轮级行，按**窗口**对齐）。"""
    st = {**rolling_window_stats(scores, window)}
    w = int(window or 0)
    flags = [bool(x) for x in (ok_flags or [])]
    if w > 0:
        flags = flags[-w:]
    st["ok_rounds"] = int(sum(1 for f in flags if f))
    st["ok_ratio"] = (None if not flags else float(st["ok_rounds"] / len(flags)))
    return st


def rolling_report(path: Any, *, windows: Sequence[int] = ROLLING_WINDOWS,
                   max_bytes: int = TAIL_READ_BYTES,
                   stages: Sequence[str] = ("report",),
                   value_keys: Sequence[str] = ("select_score", "report_score")) -> dict:
    """从台账读回轮级行 → 每个窗口/每个分数口径的滚动统计。

    返回 ``{"rounds": 可用轮数, "basis": 口径说明, "windows": [...],
             "select": [滚动统计…], "report": [滚动统计…]}``：
      * `select`  = 部署配方的**选择段**分（与落库曲线同值）——符号翻转监控的主序列；
      * `report`  = **选择外**（B2）分——从不参与训练/选择的那段上的分数。
    台账缺失/为空 ⇒ `rounds=0` 且各窗口统计 n=0（不抛异常）。
    """
    recs = round_records(path, max_bytes=max_bytes)
    if not recs:
        recs = read_records(path, max_bytes=max_bytes, stages=tuple(stages))
    out: dict[str, Any] = {"rounds": len(recs),
                           "basis": "轮级行 stage=report；窗口=最近 N 条记账轮次",
                           "windows": [int(w) for w in windows],
                           # v2：多少轮带权重（可精确复现）——PBO/DSR 复算方看这个数
                           "weights": weights_coverage(recs)}
    for key in value_keys:
        # ok 标志与分数必须来自**同一批行**（下标对齐）；窗口切片由
        # rolling_window_stats 内部完成（不在这里预先切片，避免两处口径漂移）
        pairs = [(v[0], bool(r.get("publish_ok")))
                 for r in recs for v in [_finite([r.get(key)])] if v]
        series = [v for v, _f in pairs]
        ok_flags = [f for _v, f in pairs]
        out[key.split("_")[0]] = [_with_ok(series, ok_flags, int(w)) for w in windows]
    return out


def build_distribution(round_scores: Optional[Iterable] = None, *,
                       within: Optional[dict] = None, winner: Optional[float] = None,
                       deployed: Optional[float] = None, path: Any = None,
                       windows: Sequence[int] = ROLLING_WINDOWS,
                       ledger_enabled: bool = True, reason: str = "") -> dict:
    """轮内分布 + 跨轮滚动分布（缺口 2 的 meta/log 载荷；**只增字段**）。

    `within` 可传入已算好的轮内统计（避免同一次训练里重复计算）；不给则由
    `round_scores/winner/deployed` 现算。
    """
    w = (within if within is not None
         else within_round_stats(round_scores, winner=winner, deployed=deployed))
    rolling: dict = {"rounds": 0, "basis": "", "windows": [int(x) for x in windows],
                     "select": [], "report": [],
                     "weights": weights_coverage([])}
    if ledger_enabled and path:
        rolling = rolling_report(path, windows=windows)
    return {
        "round": w,
        "rolling": rolling,
        "source": {"ledger": (str(path) if path else None),
                   "enabled": bool(ledger_enabled and path),
                   "reason": reason,
                   "windows": [int(x) for x in windows]},
    }


def format_distribution(dist: Optional[dict]) -> str:
    """一行摘要（日志用）：轮内 + 各个滚动窗口（含样本数/一致率/翻转）。"""
    d = dist or {}
    r = d.get("round") or {}
    if not r.get("n"):
        head = "轮内 n=0（无候选分）"
    else:
        head = (f"轮内 n={r['n']} min={r['min']:+.4f} 中位={r['median']:+.4f} "
                f"max={r['max']:+.4f} 极差={r['range']:.4f} σ={r['std']:.4f} "
                f"胜出边际={r['winner_margin']:+.4f}")
        if r.get("deployed_margin") is not None:
            head += f" 部署分={r['deployed']:+.4f}(边际 {r['deployed_margin']:+.4f})"
    parts = [head]
    roll = d.get("rolling") or {}
    for key, label in (("select", "选择段"), ("report", "选择外")):
        stats = roll.get(key) or []
        for st in stats:
            if not st.get("n"):
                parts.append(f"跨轮{label}/{st['window']}轮：n=0")
                continue
            parts.append(
                f"跨轮{label}/{st['window']}轮：n={st['n']}"
                f"{'' if st['enough'] else '(样本不足)'} ok={_pct(st['ok_ratio'])} "
                f"中位={_fmt(st['score_median'])} IQR={_fmt(st['score_iqr'])} "
                f"同号={_pct(st['sign_consistency'])} 翻转={st['flips']}")
        if not stats:
            parts.append(f"跨轮{label}：n=0（台账未启用或无轮级行）")
    cov = roll.get("weights") or {}
    if cov.get("total"):
        parts.append(f"权重复现 {cov.get('with_weights', 0)}/{cov['total']} 轮"
                     + (f"（v1 旧记录 {cov['legacy_missing']} 轮无权重）"
                        if cov.get("legacy_missing") else ""))
    return "；".join(parts)


def _fmt(v) -> str:
    return "n/a" if v is None else f"{float(v):+.4f}"


def _pct(v) -> str:
    return "n/a" if v is None else f"{float(v) * 100:.0f}%"
