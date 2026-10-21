"""策略注册表：内置策略 + AI 动态设计策略。"""
import logging
import threading
from copy import deepcopy
from typing import Optional
from .base import Strategy
from .ai_trading import (AIGridStrategy, AILightStrategy, AIMartingaleStrategy,
                         AITraderStrategy, AITrendStrategy)
from .dual_ma import DualMAStrategy
from .factor_signal import FactorSignalStrategy
from .grid import GridStrategy
from .price_action import PriceActionStrategy
from .rl_adaptive import RLAdaptiveStrategy
from .meta import MetaController

log = logging.getLogger(__name__)

_REGISTRY: dict[str, type[Strategy]] = {
    DualMAStrategy.name: DualMAStrategy,
    GridStrategy.name: GridStrategy,
    PriceActionStrategy.name: PriceActionStrategy,
    RLAdaptiveStrategy.name: RLAdaptiveStrategy,
    FactorSignalStrategy.name: FactorSignalStrategy,
    MetaController.name: MetaController,
    # 2026-10-19 AI 交易板块：四套 AI 策略 + 自动切换的元策略
    AILightStrategy.name: AILightStrategy,
    AITrendStrategy.name: AITrendStrategy,
    AIGridStrategy.name: AIGridStrategy,
    AIMartingaleStrategy.name: AIMartingaleStrategy,
    AITraderStrategy.name: AITraderStrategy,
}
# 2026-10 审计修复（MED）：_DYNAMIC 被 web 请求线程（register/remove）与引擎主循环
# 线程（list/get）共享读写。不加锁时，迭代期间另一线程插入会抛
# "dictionary changed size during iteration"（500）或读到半更新 spec。
_DYNAMIC_LOCK = threading.RLock()
_DYNAMIC: dict[str, dict] = {}   # AI 设计策略 -> {name, title, description, logic, params, executor}


def _draft_reason_from_flags(spec: dict) -> str:
    """由检测标记推导草稿原因；返回空串 = 不是草稿（过了门）。

    规则**只此一处**：`ai/strategy_designer.py::draft_reason_for` 直接**委托**本函数
    （早前两份实现漂移过，已合并为单一事实源）。
    """
    if spec.get("blocked_by_overfit"):
        return "过拟合检测未通过（回炉后仍未过），证据不支持其稳健性"
    if spec.get("overfit_inconclusive"):
        return "证据不足（样本外成交太少，过拟合检测无法判定）"
    if spec.get("overfit_suspected"):
        # R3：verdict="疑似过拟合" 在引擎自动接管门（trading_engine.py:1883）、
        # 就绪度评估（gap01_assess.py:17）与 DRL 部署门里都被当作"不可用"，
        # 唯独设计路径曾让它注册成 active —— 统一为"未证明"（draft）。
        return "过拟合检测判定『疑似过拟合』，证据不支持其稳健性（可人工启用）"
    if spec.get("overfit_unverified"):
        # R3：守卫**没跑成**（异常/数据问题）不等于通过 —— 此前零标记 ⇒ active
        return "过拟合检测未能完成（异常或数据问题），无法判定其稳健性"
    if spec.get("density_unverified"):
        # R3：信号密度门**未能完成检测**（K线不足 1000 根 / 检测抛异常）时不再冒充通过。
        # 此前该路径 passed=True 且不带标记 ⇒ 直接 active。
        return "信号密度未能验证（K线不足 1000 根或检测异常），无法判定其可交易性"
    if spec.get("validation_degraded"):
        # R3（第 35 批）：迭代的**验证门降级**（校验窗口不足、无法切出选优/留出段）
        # 此前只写一条 log.warning 就照常注册 ⇒ 未经验证的产物看起来"已验证"。
        # 与上面几条 fail-open 同类，统一标为 draft（可人工启用）。
        return "校验窗口过短，未能做留出段（样本外）验证，证据不足"
    if spec.get("created_by") == "evolve_engine" and "evolve_meta" in spec:
        # 2026-10（策略可信度硬门）：进化部署的策略必须带**已测得且为正**的样本外
        # 净收益（evolve_meta.oos_ret，部署门 `drl.evolve_rules._oos_gate_passed` 的
        # 净收益判据同源）。取证：evolve_combo_ETH_USDT 的 spec 只有 IC 指标
        # （oos_report 无 oos_ret），而部署轮 oos_ret=-0.2312 —— 注册层无从判断，
        # 于是"样本外 -23%"的策略以 active 身份被实盘用了 6 周。
        # 现在：spec 没带净收益/净收益非正 ⇒ 一律"未证明"（draft，可人工启用）。
        # 2026-10-18（自审核 H1 修正）：`evolve_meta` 必须**非空**才适用本规则 ——
        # `_register_rl_evolve`（DRL_* 谱系）同样写 created_by="evolve_engine" 但从不
        # 携带 evolve_meta（其验证证据走 zoo 谱系文件、注册层不可判），曾把全部
        # DRL_* 策略误判为草稿（热更新/迭代父代被禁、live preflight 阻断启动）。
        em = spec["evolve_meta"]
        oos_ret = em.get("oos_ret")
        if oos_ret is None:
            return "样本外净收益缺失（部署门要求 oos_ret>0，未证明能盈利）"
        try:
            v = float(oos_ret)
        except (TypeError, ValueError):
            return "样本外净收益无效（未证明能盈利）"
        if v != v:   # NaN 守卫：NaN<=0 恒 False，曾漏判（自审核 M2，与部署门 fail-closed 对齐）
            return "样本外净收益无效（NaN，未证明能盈利）"
        if v <= 0:
            return (f"样本外净收益为负（{v:+.4f}），"
                    "不满足实盘部署门（可人工复核后启用）")
    _mf = spec.get("marks_failed")
    if _mf:
        # R3-20（决策 ③' + 用户决定"接"）：风险类判据（sharpe / oos_anchor / dd）降级为
        # **标记**后，未过标记的产物仍会被注册 —— 按用户决定把它标为 draft（未证明）：
        # 仍可用、可人工启用，但 **AI 不自动接管**（engine/trading_engine.py:1665 与
        # web/api/ai.py:927 都按 `is_draft` 拦截），也不会成为迭代父代。
        # 放在最后：前面的理由（过拟合/密度/验证降级）都比"风险标记"更严重，优先报。
        _names = "、".join(str(x) for x in
                           (_mf if isinstance(_mf, (list, tuple)) else [_mf]))
        return (f"留出段风险标记未过（{_names}）：收益更高但风险调整后表现退化，"
                "证据不足以让 AI 自动接管（可人工启用）")
    return ""


def register_dynamic(name: str, spec: dict, *, on_conflict: str = "overwrite") -> Optional[str]:
    """注册动态策略，成功返回**实际注册用的名字**（被拒/失败返回 None）。

    spec 可含 executor（默认 price_action）指定执行器类，
    param_schema / default_params 用于让前端参数面板正确渲染对应策略的参数。

    向后兼容：旧 DRL 策略记录没有 executor 字段，通过名字前缀 rl_ 或
    params 含 model_path 自动推断为 rl_adaptive 执行器。

    `on_conflict="rename"`（R3-14）：**在锁内**完成"查重 + 选名 + 写入"，并发同名设计
    因此拿到互不相同的名字。此前重名避让在 `ai/strategy_designer.py` 里是
    check-then-act（中间隔两次 await）⇒ 两个并发设计选中同一个名字 ⇒ 都注册（后者
    覆盖前者）+ 都插 DB ⇒ `UNIQUE constraint failed: ai_strategies.name` ⇒ HTTP 500，
    且注册表里是 A 版、DB 里是 B 版。调用方必须用**返回值**去落库。

    R3-16/17（本轮修复）：**注册前校验，坏记录一律拒绝**（返回 None + 告警）。
    `_DYNAMIC` 是所有读路径的单一事实源，一条坏记录足以打挂整站（均已实测复现）：
      · `params` 非 dict  → `list_strategies()` 抛 ValueError ⇒ `/api/trading/strategies` 500
      · `executor` 不在 `_REGISTRY` → `get_strategy()` 抛 ValueError/AttributeError；
        若它正好是配置里的默认策略，`TradingEngine.__init__` 就失败 ⇒ lifespan 失败
        ⇒ **整个 Web UI 起不来**（web/main.py:129）。
    选择"拒绝"而不是"修补成能跑的"：宁可让这条记录不出现并留下告警，也不要凭空
    编一份参数，让用户以为这条策略是正常的。
    """
    if not isinstance(spec, dict):
        log.warning("[strategies] 拒绝注册动态策略 %r：spec 不是 dict（实际 %s）",
                    name, type(spec).__name__)
        return None
    spec = dict(spec)
    spec["name"] = name
    if "executor" not in spec:
        params = spec.get("params") or {}
        if name.startswith("rl_") or "model_path" in params:
            spec["executor"] = "rl_adaptive"
        else:
            spec["executor"] = "price_action"
    executor = spec["executor"]
    if not isinstance(executor, str) or executor not in _REGISTRY:
        log.warning("[strategies] 拒绝注册动态策略 %r：executor=%r 不是可用执行器（可用：%s）；"
                    "该记录会让 get_strategy() 抛异常，作为默认策略时会导致整站起不来",
                    name, executor, sorted(_REGISTRY))
        return None
    if not isinstance(spec.get("params", {}), dict):
        log.warning("[strategies] 拒绝注册动态策略 %r：params 不是 dict（实际 %s）；"
                    "该记录会让策略列表接口抛异常（500）", name, type(spec["params"]).__name__)
        return None
    # R3：`param_schema` 与 `params` 同类 —— `list_strategies()` 里是
    # `dict(spec.get("param_schema", {}))`，非 dict（如字符串）会在那里抛 ValueError
    # ⇒ 策略列表接口 500。上一批只堵了 params，这里补上同一个洞（同一个漏斗，同一类后果）。
    if "param_schema" in spec and not isinstance(spec["param_schema"], dict):
        log.warning("[strategies] 拒绝注册动态策略 %r：param_schema 不是 dict（实际 %s）；"
                    "该记录会让策略列表接口抛异常（500）", name,
                    type(spec["param_schema"]).__name__)
        return None
    # 显式 schema / params 缺失时回退到执行器类自带
    # R3：param_schema 必须**深拷贝**。此前直接塞入类属性那个 dict 对象（实测 4/4 执行器
    # 都共享同一对象）⇒ 任何消费方（前端参数面板、AI 提示词渲染、校验器）一旦写入，
    # 就污染**类级** schema，影响本进程后续所有设计与校验（与 catalog 那处同类）。
    spec.setdefault("param_schema", deepcopy(_REGISTRY[executor].param_schema))
    spec.setdefault("params", dict(_REGISTRY[executor].default_params))
    # L2：状态归一化。status="draft" = 未证明（过拟合未过 / 样本外证据不足）：
    # 仍保留在库里供用户手动启用，但不参与迭代链父代选择、不进引擎 AI 热更新通道。
    # ⚠️ **由检测标记推导**，不依赖调用方记得设 status——否则漏设一处就会让草稿
    # 重新长成"正常策略"。显式带合法 status 的以显式为准（留给"人工提升为可用"）。
    if spec.get("status") not in ("active", "draft"):
        spec["status"] = "draft" if _draft_reason_from_flags(spec) else "active"
    # R3（第 36 批）：**草稿必须带原因**。此前上面那句只把原因当布尔用、从不写
    # `spec["draft_reason"]` ⇒ 直接经注册表进来的产物（Pine 导入 / DRL / 脚本）会显示
    # "草稿"却没有原因，用户只看到"未证明"、看不到为什么。
    # `setdefault`：上游（mark_status / 设计器）已显式给出的原因优先，不覆盖。
    if spec["status"] == "draft":
        spec.setdefault("draft_reason", _draft_reason_from_flags(spec))
    with _DYNAMIC_LOCK:
        # R3-14：**锁内**查重 + 改名 —— 并发同名设计因此拿到互不相同的名字，
        # 调用方用返回值落库即可避免 "UNIQUE constraint failed"（500）与
        # "注册表 A 版 / DB B 版" 的分裂。
        # R3-12：**内置名也算冲突**。此前只查 `_DYNAMIC`，而内置名在 `_REGISTRY` 里
        # ⇒ AI 把策略命名为 `dual_ma` 时不会被改名，直接**遮蔽内置策略**
        # （`get_strategy` 先查动态表：实测 fast_period 从 10 变成 AI 那份的 99；
        # 列表里内置项也被换成 AI 那份）。设计/迭代两条通道都走 rename，所以这里补上。
        if on_conflict == "rename" and (name in _DYNAMIC or name in _REGISTRY):
            base_name = name
            n = 0
            while name in _DYNAMIC or name in _REGISTRY:
                n += 1
                suffix = f"_v{n}"
                name = base_name[:48 - len(suffix)] + suffix
            spec["name"] = name
            log.warning("[strategies] 动态策略名 %r 已被占用（并发同名设计或**内置策略名**），"
                        "改用 %r", base_name, name)
        elif name in _REGISTRY and name not in _DYNAMIC:
            # 覆盖语义**保留**：`tests/test_strategy_interop.py` 明确锁定
            # "同名动态策略覆盖内置项后，列表不得出现两条同名"。但这件事必须**说出来** ——
            # 它等于用一份动态策略替换掉内置实现（引擎按名取到的将是后者）。
            log.warning("[strategies] 动态策略 %r 与**内置策略同名**：内置实现将被遮蔽"
                        "（get_strategy 先查动态表）；如非本意请换个名字重新注册", name)
        _DYNAMIC[name] = spec
    return name


def get_strategy(name: str) -> Strategy:
    # 动态策略优先：AI 迭代/设计会覆盖内置同名策略（如迭代 dual_ma 后参数应生效）
    with _DYNAMIC_LOCK:
        if name in _DYNAMIC:
            executor = _DYNAMIC[name].get("executor", "price_action")
            base = _REGISTRY.get(executor)
            if base is None:
                raise ValueError(f"动态策略 {name} 的 executor 无效: {executor}")
            st = base()
            st.name = name
            # R3 修复（P0）：**必须把 executor 身份挂到实例上**。
            # `backtest/_matching.py:515::needs_sr` 读的是 `getattr(strategy, "executor", name)`，
            # 而此前全仓库没有任何地方给策略实例赋 `executor` ⇒ getattr 恒走 fallback 拿到
            # **动态名**（如 "ai_momentum_reversal"）⇒ needs_sr=False ⇒ 撮合循环从不注入
            # indicators["sr"]/["pa"] ⇒ PriceActionStrategy 的 breakout(broken_resistance) /
            # pullback(support) 两个入场分支**恒不成立**。
            # 实测（.optim/bughunt/round3/lab/probe_needs_sr_routing.py，同数据同参数只换名字）：
            #   strategy_name="price_action"     → 3 笔成交
            #   strategy_name=<动态名>            → 0 笔成交、收益 0.00%
            # 而纸面/实盘经 ws_market 快照恒带 sr/pa ⇒ 回测说"没信号"、实盘却在真下单。
            st.executor = executor
            st.description = _DYNAMIC[name].get("description", st.description)
            st.update_params(_DYNAMIC[name].get("params", {}))
            return st
    if name in _REGISTRY:
        st = _REGISTRY[name]()
        # 内置策略的名字就是执行器名，仍显式挂上：让 needs_sr 不再依赖"名字恰好等于
        # 执行器名"这一巧合（同名动态策略覆盖时最容易踩）。
        st.executor = name
        return st
    raise ValueError(f"未知策略: {name}，可用: {_available_names_for_error()}")


def _available_names_for_error() -> list[str]:
    """取"可用策略名"用于**报错消息**：任何异常都不得掩盖真正的错误。

    R3：此前报错消息里直接调 `list_strategies()` —— 一旦它自身抛异常
    （例如某条动态记录损坏：params 非 dict、spec 非法），"未知策略 X" 这条
    真正的病因就会被另一个异常顶掉，现场只剩一个与之无关的堆栈。
    错误消息必须指向真实原因（B5 精神），故这里把列举失败也如实写进消息。
    """
    try:
        return [s["name"] for s in list_strategies()]
    except Exception as e:  # noqa: BLE001
        log.warning("[strategies] 列举可用策略失败（报错消息降级）: %s", e)
        return [f"<列举失败: {type(e).__name__}: {e}>"]


def list_strategies() -> list[dict]:
    """列出全部可用策略：内置 + 动态（AI 设计/迭代/DRL/仓库）。

    同名动态策略覆盖内置项（与 get_strategy 的优先级一致），故跳过被覆盖的内置条目
    ——否则前端下拉会出现两个同名 option、表格出现重复 key、策略对比重复计一次。
    """
    out = [
        {"name": cls.name, "description": cls.description,
         "default_params": dict(cls.default_params), "param_schema": cls.param_schema,
         "source": "builtin", "builtin": True}
        for cls in _REGISTRY.values() if cls.name not in _DYNAMIC
    ]
    with _DYNAMIC_LOCK:
        for name, spec in _DYNAMIC.items():
            out.append({
                "name": name, "description": spec.get("description", ""),
                "default_params": dict(spec.get("params", {})),
                "param_schema": dict(spec.get("param_schema", {})),
                "executor": spec.get("executor", "price_action"),
                "title": spec.get("title", ""),
                "logic": spec.get("logic", ""),
                "risk_tips": spec.get("risk_tips", []),
                "version": spec.get("version", ""),
                "iter_no": spec.get("iter_no"),
                "based_on": spec.get("based_on", ""),
                "created_by": spec.get("created_by", ""),
                "overfit": spec.get("overfit"),
                "blocked_by_overfit": spec.get("blocked_by_overfit", False),
                # L2：草稿状态。"draft" = 未证明（过拟合未过 / 样本外证据不足），
                # 前端据此分区显示，迭代父代选择与引擎 AI 热更新据此排除。
                "status": spec.get("status", "active"),
                "draft": spec.get("status") == "draft",
                "draft_reason": spec.get("draft_reason") or _draft_reason_from_flags(spec),
                "overfit_inconclusive": spec.get("overfit_inconclusive", False),
                "model_path": (spec.get("params") or {}).get("model_path", ""),
                "source": "ai",
                "ai_designed": True,
            })
    return out


def get_dynamic(name: str) -> Optional[dict]:
    with _DYNAMIC_LOCK:
        return _DYNAMIC.get(name)


def is_draft(name: str) -> bool:
    """该动态策略是否为「未证明」草稿。

    草稿 = 过拟合检测未过、或样本外证据不足，仍入库供人工审阅启用，
    但：① 不能作为迭代链的父代（避免低交易/过拟合特征被继承放大）；
        ② 引擎的 AI 参数热更新通道不采用（人工启用的策略由人负责，AI 不接管）。
    """
    with _DYNAMIC_LOCK:
        return (_DYNAMIC.get(name) or {}).get("status") == "draft"


def rename_dynamic(old_name: str, new_name: str) -> bool:
    """重命名动态策略（内置策略不可改名）。返回是否成功。"""
    with _DYNAMIC_LOCK:
        if old_name not in _DYNAMIC:
            return False
        if new_name in _REGISTRY or new_name in _DYNAMIC:
            raise ValueError(f"策略名 {new_name} 已被占用")
        spec = _DYNAMIC.pop(old_name)
        spec["name"] = new_name
        _DYNAMIC[new_name] = spec
        return True


def remove_dynamic(name: str) -> bool:
    """删除动态策略（内置策略不可删除）。返回是否成功。"""
    with _DYNAMIC_LOCK:
        if name in _DYNAMIC:
            _DYNAMIC.pop(name, None)
            return True
        return False


def retarget_lineage(old_name: str, new_name: str) -> int:
    """把**引用了 `old_name` 作为血缘根**的动态策略改指 `new_name`，返回改动条数。

    R3（第 46 批）：此前改名只搬自己，子代的 `based_on` 仍指旧名 ⇒ 改个名就把整条
    迭代链打断（子代再迭代时按第 38 批的守卫报"基线策略已不在策略库中"）。
    改名应对用户保持**图谱不变**，所以这里把引用一并改写。在注册表锁内进行。
    """
    n = 0
    with _DYNAMIC_LOCK:
        for name, spec in _DYNAMIC.items():
            if name == new_name or not isinstance(spec, dict):
                continue
            if spec.get("based_on") == old_name:
                spec["based_on"] = new_name
                n += 1
    return n


def dynamic_names() -> list[str]:
    with _DYNAMIC_LOCK:
        return list(_DYNAMIC)
