"""AI因子实验室核心（大赛成熟体系 + **加密原生口径**）。

大赛（A 股）的成熟流程被机制化，但**逻辑与周期参数全部换成加密口径**：

| 维度 | 大赛（A 股） | 本实验室（加密） |
|---|---|---|
| 交易时间 | 252 交易日/年，4 小时/日，有收盘 | **7×24×365**，无收盘、无停牌 |
| 周期单位 | 天（5 日调仓） | **bar**（周期=1m/5m/15m/1h/4h/1d…，按天换算 bar 数） |
| 涨跌停 | ±10% 板、T+1 | **无涨跌停、T+0**（无板效应可用） |
| 中性化基准 | 市值 `RANK(MARKET_CAP)` | **无市值字段** → 波动率暴露 / 量能暴露中性化 |
| 成本 | 单边 0.3%（佣金+印花税+滑点） | **taker 双边 + 滑点 ≈ 0.2%**（无印花税） |
| 换手口径 | 每 5 日调仓的组替换率 | **调仓点采样**（每 hold_bars 根比较一次方向），非逐 bar |
| 评价口径 | 截面 RankIC（沪深全 A 横截面） | **单标的时序 RankIC**（本系统是单标的时序因子，分组=时序分位） |

体系仍是大赛那套，只是参数与暴露定义换了市场：
1. **模板库 L1**：加密风格化事实（短周期反转、低波异象、量价背离、非流动性溢价、影线压力…）
   窗口按**天**定义、按 timeframe 换算成 bar；每轮自动进管线，不等 AI。
2. **分级验证 L0–L3**：L0 预检（沙箱 + 登记表去重）→ L1 模板复用（一次定论）/
   L2 新模板（短窗 probe + 全区间）→ L3 证伪（调仓换手过高未平滑 / 短窗 regime 塌陷 /
   未做暴露中性化 / 净额为负）。
3. **净额铁律（加密口径）**：年成本 = 调仓换手 × 单次成本 × 每年调仓次数；
   净超额 = 年化毛超额 − 年成本（年化按 365 天与 bar 频率换算）。
4. **冗余正交化**：与现役池 |rho|>0.7 的候选降级正交化，不重复占池。
5. **判定三选一 + 登记表 + 入池决策**：escalate / orthogonalize / abandon，全部落登记表
   （多重检验分母完整），仅 escalate 入池。
"""
import logging
import math
from typing import Optional

import numpy as np
import pandas as pd

from .analysis import (DEFAULT_GATES, factor_group_returns,
                       factor_quality_gate, factor_turnover)
from .mining import FactorExecutor, validate_expression

log = logging.getLogger(__name__)

# ============ 0. 加密周期换算（7×24×365，周期=bar） ============

# 支持的 K 线周期 → 分钟数（与前端 tfOptions 对齐；未知周期按 1h 处理）
TF_MINUTES: dict[str, int] = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480, "12h": 720,
    "1d": 1440, "3d": 4320, "1w": 10080,
}
DAYS_PER_YEAR = 365          # 加密 7×24 全年交易（A 股为 252 交易日）


def tf_minutes(timeframe: str) -> int:
    return TF_MINUTES.get(str(timeframe or "").strip().lower(), 60)


def bars_per_day(timeframe: str) -> float:
    """每天多少根 bar（7×24 无休市）。"""
    return 1440.0 / tf_minutes(timeframe)


def bars_per_year(timeframe: str) -> float:
    """每年多少根 bar（365 天，非 A 股 252 交易日）。"""
    return DAYS_PER_YEAR * bars_per_day(timeframe)


def rebalance_bars(timeframe: str, hold_days: float) -> int:
    """调仓/持有周期（天）→ bar 数（至少 1 根）。"""
    return max(1, int(round(max(float(hold_days), 1.0 / 24.0) * bars_per_day(timeframe))))


def window_bars(timeframe: str, days: float) -> int:
    """按天定义的因子窗口 → bar 数（至少 2 根，保证窗口函数有意义）。"""
    return max(2, int(round(float(days) * bars_per_day(timeframe))))


# 加密实验室默认参数（与 A 股口径的差异见模块 docstring）
CRYPTO_LAB = {
    "hold_days": 1.0,          # 默认调仓/持有周期：1 天（加密 24/7，日内亦可）
    "cost_round_trip": 0.002,  # 单次换手成本：taker 双边 + 滑点（≈0.2%，无印花税）
    "funding_daily": 0.0003,   # 永续资金费率近似：0.03%/天（保守按纯成本计，不赌方向）
    "high_turnover": 0.60,     # 每次调仓换手上限（A 股 40%/5日 → 加密按调仓点采样）
    "neutral_corr": 0.70,      # 与波动率/量能暴露相关上限（加密无市值字段）
    "redundancy": 0.70,        # 与现役池/内置库相关上限（冗余 → 正交化）
    "min_samples": 50,         # 登记/判定所需最小样本
    "oos_ratio": 0.20,         # 样本外预留段（尾部）：决策口径=前 80%，确认口径=尾 20%
    "wf_folds": 3,             # 走查折数（决策段内切分，验方向一致性）
}


# ============ 1. 模板库（加密风格化事实 → 沙箱表达式，窗口按天换算） ============

def build_templates(timeframe: str = "1h") -> list[dict]:
    """按 timeframe 生成模板：窗口以「天」定义 → 换算 bar，避免 20 bar 在 1h 上只有 20 小时的错配。"""
    d1 = window_bars(timeframe, 1)     # 1 天
    d3 = window_bars(timeframe, 3)     # 3 天
    d7 = window_bars(timeframe, 7)     # 7 天
    return [
        {
            "id": "t_rev_short",
            "name": "短周期反转·波动中性化",
            "origin": "体系：中性化模板（大赛市值中性化）→ 加密无市值字段，改用波动率暴露中性化",
            "expr": f"-rank(pct_change(close,{d1})) - rank(std(pct_change(close,1),{d7}))",
            "category": "mean_reversion",
            "logic": "加密短周期反转（1 天）+ 低波动条件叠加，剔除波动率暴露后的反转信号",
        },
        {
            "id": "t_mom_smooth",
            "name": "平滑趋势动量",
            "origin": "体系：MA 平滑救活高换手信号（大赛 a112m20 换手 54%→27%）→ 窗口按加密天换算",
            "expr": f"ma(close/delay(close,{d3})-1,{d1})",
            "category": "trend",
            "logic": "3 天动量再做 1 天均线平滑：把高频趋势信号压成低换手可交易因子",
        },
        {
            "id": "t_lowvol",
            "name": "低波动异象",
            "origin": "体系：低波/波动率调节机制（大赛榜一配方分量）",
            "expr": f"-rank(std(pct_change(close,1),{d7}))",
            "category": "volatility",
            "logic": "7 天已实现波动取负：加密低波动币种的相对优势（低波异象）",
        },
        {
            "id": "t_vp_divergence",
            "name": "量价背离",
            "origin": "体系：量能与价格共振/背离（大赛量价模板的加密化）",
            "expr": f"-rank(pct_change(close,{d1})*(volume/ma(volume,{d1})-1))",
            "category": "volume",
            "logic": "放量上涨后反转：量价共振越强，后续回吐概率越高（加密情绪驱动特征）",
        },
        {
            "id": "t_range_pos",
            "name": "区间位置",
            "origin": "体系：价格位置模板（大赛一年新高距离的加密短周期化）",
            "expr": f"rank((close-min(low,{d7}))/(max(high,{d7})-min(low,{d7})))",
            "category": "trend",
            "logic": "7 天区间相对位置：高位突破延续 / 低位反弹的加密趋势结构",
        },
        {
            "id": "t_illiquidity",
            "name": "非流动性溢价",
            "origin": "体系：流动性/量能轴（大赛低换手/流动性溢价的加密化：单位成交额冲击）",
            "expr": "rank(abs(pct_change(close,1))/(volume*close))",
            "category": "volume",
            "logic": "Amihud 型非流动性：单位成交额引起的价格冲击越大，风险补偿越高",
        },
        {
            "id": "t_wick_pressure",
            "name": "影线压力",
            "origin": "体系：微观结构模板（加密 24/7 无收盘，影线=盘中买卖压痕迹）",
            "expr": "-rank((high-close)/(high-low))",
            "category": "mean_reversion",
            "logic": "上影线占比高=上方抛压，取负做多下影线承接的标的",
        },
        {
            "id": "t_vol_shock_rev",
            "name": "量能冲击反转",
            "origin": "体系：量能放大假设（大赛 amt20 在 A 股证伪）→ 加密量能冲击反转重验",
            "expr": f"-rank(volume/ma(volume,{d1})-1)",
            "category": "volume",
            "logic": "成交量相对 1 天均量放大后反转：加密放量多为情绪高点",
        },
    ]


def template_candidates(timeframe: str = "1h", max_bars: Optional[int] = None) -> list[dict]:
    """程序化模板候选（L1 模板内复用）：按 timeframe 生成，不等 AI。

    max_bars：数据长度上限（bar）。模板最大窗口超过该值的候选会被**跳过**——
    它们即使被求值也是全 NaN（2026-10 修复：5m/15m 短数据下 7 天窗口
    2016/672 根远超数据长度，此前全部静默 abandon，误导"因子不行"）。
    跳过项带 `skipped` 标记，由调用方决定是否展示；不改其表达式定义。
    """
    out = []
    for t in build_templates(timeframe):
        item = {
            "name": t["id"].replace("_", ""),
            "title": t["name"],
            "category": t["category"],
            "expression": t["expr"],
            "logic": t["logic"],
            "expected_behavior": t["origin"],
            "template_id": t["id"],
            "from_template": True,
        }
        if max_bars is not None and template_max_bars(t) > int(max_bars):
            item["skipped"] = True
            item["skip_reason"] = (
                f"模板最大窗口 {template_max_bars(t)} 根 > 数据长度 {int(max_bars)} 根"
                f"（{timeframe}，7 天窗口换算 {window_bars(timeframe, 7)} 根）——求值将全 NaN")
        out.append(item)
    return out


def template_max_bars(t: dict) -> int:
    """模板表达式里的最大窗口常量（bar）——用于数据可行性检查。"""
    import re as _re
    nums = [int(x) for x in _re.findall(r"\d+", str(t.get("expr") or ""))]
    return max(nums) if nums else 1


def match_template(expression: str, timeframe: str = "1h") -> Optional[dict]:
    """命中模板库**原文**则返回模板元信息（程序化模板候选的判定依据）。"""
    expr = expression.strip()
    for t in build_templates(timeframe):
        if t["expr"] == expr:
            return t
    return None


# ---- 表达式归一化（等价去重 / 模板族匹配） ----

_VAR_ALIASES = {"c": "close", "v": "volume"}     # 与 mining._VARIABLES 的短别名一致


def _num_text(v) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return repr(v)
    return str(int(f)) if f.is_integer() else repr(f)


def _render_node(node) -> str:
    import ast as _ast
    if isinstance(node, _ast.Name):
        return _VAR_ALIASES.get(node.id, node.id)
    if isinstance(node, _ast.Constant):
        return _num_text(node.value) if isinstance(node.value, (int, float)) else repr(node.value)
    if isinstance(node, _ast.BinOp):
        op = {_ast.Add: "+", _ast.Sub: "-", _ast.Mult: "*", _ast.Div: "/",
              _ast.Mod: "%", _ast.Pow: "**", _ast.FloorDiv: "//"}.get(type(node.op), "?")
        return f"({_render_node(node.left)}{op}{_render_node(node.right)})"
    if isinstance(node, _ast.UnaryOp):
        op = {_ast.UAdd: "+", _ast.USub: "-", _ast.Not: "not "}.get(type(node.op), "?")
        return f"({op}{_render_node(node.operand)})"
    if isinstance(node, _ast.Call):
        fn = node.func.id if isinstance(node.func, _ast.Name) else "?"
        return f"{fn}({','.join(_render_node(a) for a in node.args)})"
    if isinstance(node, _ast.Compare):
        ops = {_ast.Lt: "<", _ast.LtE: "<=", _ast.Gt: ">", _ast.GtE: ">=",
               _ast.Eq: "==", _ast.NotEq: "!="}
        parts = [_render_node(node.left)]
        for op, comp in zip(node.ops, node.comparators):
            parts.append(ops.get(type(op), "?") + _render_node(comp))
        return "(" + "".join(parts) + ")"
    if isinstance(node, _ast.BoolOp):
        joiner = " and " if isinstance(node.op, _ast.And) else " or "
        return "(" + joiner.join(_render_node(v) for v in node.values) + ")"
    if isinstance(node, _ast.IfExp):
        return f"({_render_node(node.body)} if {_render_node(node.test)} else {_render_node(node.orelse)})"
    return "?"


def normalize_expression(expr: str) -> str:
    """沙箱表达式归一化（等价去重用）：变量别名统一、空白/大小写/数字写法规范化。

    刻意**不做代数变换**（不重排、不化简）——只消除书写差异，
    避免把语义不同的式子误判成同一个。
    """
    import ast as _ast
    import re as _re
    text = str(expr or "").strip()
    if not text:
        return ""
    try:
        tree = _ast.parse(text, mode="eval")
    except SyntaxError:
        return _re.sub(r"\s+", "", text.lower())
    return _render_node(tree.body)


def expression_skeleton(expr: str) -> str:
    """归一化后把数字常量替换为 N → 模板**族**骨架（同族不同窗口视为等价构造）。"""
    import re as _re
    norm = normalize_expression(expr)
    if not norm:
        return ""
    return _re.sub(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", "N", norm)


def template_family(expression: str, timeframe: str = "1h") -> Optional[dict]:
    """按**骨架**匹配模板族：同族的不同窗口变体也算命中（L1 模板内复用的前提）。"""
    sk = expression_skeleton(expression)
    if not sk:
        return None
    for t in build_templates(timeframe):
        if expression_skeleton(t["expr"]) == sk:
            return t
    return None


# ---- 暴露中性化变体（体系"中性化翻正"的加密对应） ----

def exposure_base_expr(exposure_name: str, timeframe: str) -> Optional[str]:
    """加密主导暴露的沙箱表达式（用于构造中性化变体）。"""
    d1 = window_bars(timeframe, 1)
    d7 = window_bars(timeframe, 7)
    return {
        "波动率暴露": f"std(pct_change(close,1),{d7})",
        "量能暴露": f"ma(volume,{d1})",
        "趋势暴露": f"ma(close,{d7})",
    }.get(exposure_name)


def neutralize_expression(expr: str, exposure_name: str, timeframe: str,
                          beta: Optional[float] = None,
                          base_expr: Optional[str] = None) -> Optional[str]:
    """构造中性化变体：`rank(原式) − β·rank(暴露基准)`（大赛 RANK(X)−RANK(MARKET_CAP) 的**秩残差**加密版）。

    2026-10 修复（两点）：
    1. 两侧都转秩：原实现只对基准转秩、原式裸减（`X − rank(base)`），量纲错配
       （X 是 O(0.1) 的动量值，rank(base) 是 O(n) 的秩）→ 变体被基准项淹没，
       实测 8 模板暴露相关全部向 ±1 恶化。rank() 单调保序，两侧同为秩才等价于
       "秩空间去暴露"。
    2. 嵌入 OLS 斜率 β：`rank(X) − rank(base)`（β=1）只对相关系数恰为 +1 的
       因子正交；对负相关/部分相关模板（实测 t_rev_short -0.676→-0.921、
       t_lowvol -1.0 纹丝不动）仍然失效。秩空间回归 `rank(X) = β·rank(base)+ε`
       的 β 由决策段拟合后作为**常量**嵌入表达式，残差与基准的秩相关被压到
       ≈0（实测 8 模板 |corr|≤0.25，除"原因子=暴露本身"的 t_lowvol 被
       0.999 检查丢弃）。β=None 时退化为 β=1（保守默认，文档/测试用）。
    """
    base = base_expr or exposure_base_expr(exposure_name, timeframe)
    if not base or not str(expr).strip():
        return None
    orig = str(expr).strip()
    if beta is None:
        return f"rank({orig}) - rank({base})"
    return f"rank({orig}) - {beta:.6f} * rank({base})"


def fit_neutralize_beta(expr: str, exposure_name: str, df: pd.DataFrame,
                        timeframe: str, hold_days: float = CRYPTO_LAB["hold_days"],
                        oos_ratio: float = CRYPTO_LAB["oos_ratio"],
                        min_samples: int = 50) -> Optional[float]:
    """决策段上拟合秩回归斜率 β：rank(原式) = β·rank(暴露基准) + ε。

    用**决策段前 (1−oos_ratio)**（与 grade_candidate 同一口径，不把预留样本外
    卷进拟合 → 变体判定不因 β 拟合段泄漏 OOS）。样本不足/基准方差为 0 → None
    （调用方放弃该变体，避免垃圾表达式）。

    2026-10 修复（拟合域 = 求值域）：表达式里的 `rank()` 是 `s.rank(pct=True)`
    （mining._FUNCTIONS，**整段 df 上**的分位秩）——生成的中性化表达式由
    FactorExecutor 在**整段 df** 上求值，再按段切片。因此 β 必须在**同一秩空间**
    拟合：先对整段 df 的序列求 pct 秩，再切片到决策段。旧实现先切片后 .rank()
    （决策段内的 1..n 秩）与求值域不一致 → 残差只是近似正交（强 regime 切换
    合成数据实测残差相关 0.28，docstring 曾宣称 ≈0）。
    """
    base = exposure_base_expr(exposure_name, timeframe)
    if not base:
        return None
    try:
        df_is, _ = split_decision_oos(df, oos_ratio=oos_ratio, h=rebalance_bars(timeframe, hold_days))
        s_full = FactorExecutor(expr).eval(df).astype(float)
        b_full = FactorExecutor(base).eval(df).astype(float)
    except Exception:  # noqa: BLE001
        return None
    # 与求值同域：整段 pct 秩 → 切片到决策段（不是决策段内重排秩）
    s = s_full.rank(pct=True).loc[df_is.index]
    b = b_full.rank(pct=True).loc[df_is.index]
    mask = np.isfinite(s.to_numpy(dtype=float)) & np.isfinite(b.to_numpy(dtype=float))
    if int(mask.sum()) < min_samples:
        return None
    x = b.to_numpy(dtype=float)[mask]
    y = s.to_numpy(dtype=float)[mask]
    var_x = float(np.var(x))
    if var_x < 1e-12:
        return None
    beta = float(np.cov(x, y)[0, 1] / var_x)
    if not np.isfinite(beta):
        return None
    return beta



# ============ 2. 净额铁律（加密口径：调仓点采样换手 + 365 天年化） ============

def position_weights(series: pd.Series) -> pd.Series:
    """单标的时序因子的仓位权重：**展开窗口** z 标准化后截断到 [-1, 1]（多空仓位代理）。

    2026-10 修复（无前视）：原实现用**全样本**均值/标准差 → 某根 bar 的权重
    隐含了它之后的样本统计量，换手/资金费率/净额口径系统性偏乐观。改用
    expanding（min_periods=20）后，每根只依赖截至当期的信息。
    早期段（<20 根）无统计量 → NaN，turnover_at 已 dropna、avg_abs_w 用 skipna
    均值，不影响下游；诊断口径与实际可交易信号一致。
    """
    s = series.astype(float)
    if s.notna().sum() < 2:
        return s * 0.0
    mu = s.expanding(min_periods=20).mean()
    sd = s.expanding(min_periods=20).std()
    z = (s - mu) / (sd + 1e-12)
    return z.clip(-1.0, 1.0)


def turnover_at(series: pd.Series, step: int) -> float:
    """调仓换手（对齐大赛 C 分量口径）：Σ|w_new − w_old| / 2 在调仓点上的均值。

    用**仓位变化**而非仅方向翻转：方向恒定但强度变化的因子同样产生交易成本
    （加密因子多为连续仓位型，仅看符号会低估成本）。
    """
    w = position_weights(series).iloc[::max(int(step), 1)].dropna()
    if len(w) < 2:
        return 0.0
    return float((w.diff().abs().dropna() / 2.0).mean())


def net_metrics(series: pd.Series, close: pd.Series, h: Optional[int] = None,
                timeframe: str = "1h", hold_days: float = CRYPTO_LAB["hold_days"],
                cost_round_trip: float = CRYPTO_LAB["cost_round_trip"],
                funding_daily: float = CRYPTO_LAB["funding_daily"]) -> dict:
    """加密净额换算（含资金费率）。

    - 调仓/持有周期以**天**给定，按 timeframe 换算为 bar：hold_bars
    - 换手按**调仓点采样**的仓位变化（Σ|Δw|/2）——加密逐 bar 换手会严重高估成本，
      故成本与门槛用调仓口径；逐 bar 值另存 turnover_bar 供诊断
    - 交易成本 = 调仓换手 × 单次成本 × 每年调仓次数（每年 = 365 天的 bar 数）
    - **资金费率成本** = 平均仓位 × 日费率 × 365（永续持仓成本；保守按纯成本计，
      即不假设资金费率方向对自己有利）——backtest 侧已建模 funding，本实验室此前缺这一项
    - 净超额 = 年化毛超额 − 交易成本 − 资金费率成本
    """
    hold_bars = rebalance_bars(timeframe, hold_days)
    hh = hold_bars if h is None else int(h)
    s = series.astype(float)
    turnover_reb = turnover_at(s, hold_bars)              # 调仓口径（成本/门槛用）
    turnover_bar = turnover_at(s, 1)                      # 逐 bar（诊断）
    flip_rate = factor_turnover(s.iloc[::hold_bars])      # 方向翻转率（诊断）
    rebalances_per_year = bars_per_year(timeframe) / hold_bars
    annual_cost = turnover_reb * cost_round_trip * rebalances_per_year

    w = position_weights(s)
    avg_abs_w = float(w.abs().mean()) if w.notna().any() else 0.0
    funding_cost = avg_abs_w * funding_daily * DAYS_PER_YEAR
    total_cost = annual_cost + funding_cost

    spread = None
    row = factor_group_returns(pd.DataFrame({"f": s}), close, h=hh, n_groups=5).get("f")
    if row is not None:
        spread = row.get("spread")
    gross_ann = None
    if spread is not None and spread == spread:      # not NaN
        gross_ann = spread * rebalances_per_year
    net_excess = None
    if gross_ann is not None:
        net_excess = gross_ann - total_cost

    return {
        "turnover": round(float(turnover_reb), 4),          # 调仓口径换手（Σ|Δw|/2）
        "turnover_bar": round(float(turnover_bar), 4),      # 逐 bar（诊断）
        "flip_rate": round(float(flip_rate), 4),            # 方向翻转率（诊断）
        "annual_cost": round(float(annual_cost), 4),        # 交易成本（年化）
        "funding_cost": round(float(funding_cost), 4),      # 资金费率成本（年化）
        "total_cost": round(float(total_cost), 4),          # 总成本（年化）
        "avg_abs_weight": round(avg_abs_w, 4),
        "gross_ann": round(float(gross_ann), 4) if gross_ann is not None else None,
        "net_excess": round(float(net_excess), 4) if net_excess is not None else None,
        "hold_days": round(float(hold_days), 4),
        "hold_bars": hold_bars,
        "horizon_bars": hh,
        "timeframe": timeframe,
        "rebalances_per_year": round(float(rebalances_per_year), 1),
        "bars_per_year": round(float(bars_per_year(timeframe)), 1),
        "cost_round_trip": cost_round_trip,
        "funding_daily": funding_daily,
    }


# ============ 3. 分级验证管线（L0–L3，加密暴露中性化） ============

LAB_GATES = {
    "high_turnover": CRYPTO_LAB["high_turnover"],
    "neutral_corr": CRYPTO_LAB["neutral_corr"],
    "redundancy": CRYPTO_LAB["redundancy"],
    "min_samples": CRYPTO_LAB["min_samples"],
}


def _series_corr(a: pd.Series, b: pd.Series) -> Optional[float]:
    """两条因子序列的秩相关（共同有效样本）。

    2026-10 修复：原实现走 `b.reindex(a.index)`，索引含**重复标签**时 pandas 直接抛
    `ValueError: cannot reindex on an axis with duplicate labels`，异常一路冒到
    `grade_candidate` → `/api/factors/mine` 500（纵深防御：当前 demo/csv/exchange
    三个数据源都在 `data_loader._to_df` 去重，但 `_series_corr` 是共享助手，
    不能假设调用方一定给了唯一索引）。
    改为**按位置对齐**：索引相同时与旧的 reindex 语义逐位等价，且不受重复标签影响。
    """
    aa = a.astype(float)
    bb = b.astype(float)
    if not aa.index.equals(bb.index):
        try:
            bb = bb.reindex(aa.index)
        except (ValueError, KeyError, pd.errors.InvalidIndexError):
            return None            # 索引不可对齐（含重复标签）→ 视为无证据
    av = aa.to_numpy(dtype=float)
    bv = bb.to_numpy(dtype=float)
    mask = np.isfinite(av) & np.isfinite(bv)
    if int(mask.sum()) < LAB_GATES["min_samples"]:
        return None
    x = pd.Series(av[mask]).rank()
    y = pd.Series(bv[mask]).rank()
    if x.std() == 0 or y.std() == 0:
        return None
    return float(x.corr(y))


def _exposure_corr(series: pd.Series, df: pd.DataFrame, timeframe: str) -> tuple[Optional[float], Optional[str]]:
    """与加密主导暴露的最大 |秩相关|：波动率暴露 / 量能（流动性）暴露。

    加密无市值字段，因子最大的隐含暴露是**波动率**（其次量能与趋势）；
    暴露相关过高说明信号只是 β 的替身 → 建议中性化（大赛"市值中性化普适"的加密对应）。
    """
    d1 = window_bars(timeframe, 1)
    d7 = window_bars(timeframe, 7)
    exposures = {
        "波动率暴露": df["close"].pct_change().rolling(d7).std(),
        "量能暴露": df["volume"].rolling(d1).mean(),
        "趋势暴露": df["close"].rolling(d7).mean(),
    }
    best, best_name = None, None
    for name, base in exposures.items():
        c = _series_corr(series.astype(float), base)
        if c is None:
            continue
        if best is None or abs(c) > abs(best):
            best, best_name = c, name
    return best, best_name


def _max_corr_with_refs(series: pd.Series, df: Optional[pd.DataFrame] = None,
                        reference_exprs: Optional[list] = None,
                        reference_series: Optional[dict] = None
                        ) -> tuple[Optional[float], Optional[str]]:
    """与参照池的最大 |秩相关|（冗余度检查）；返回 (值, 参照名)。

    参照池两类合并：
      - reference_exprs：登记表里现役池候选的表达式（escalate/pooled）
      - reference_series：**内置因子库**的序列 {显示名: Series}——首轮池子为空时
        冗余检查仍然有效（"新因子其实就是 RSI/MA 的变体"第一轮就该被发现）
    """
    best, best_name = None, None
    if reference_series:
        for label, ref in reference_series.items():
            try:
                c = _series_corr(series, ref)
            except Exception:  # noqa: BLE001
                continue
            if c is not None and (best is None or abs(c) > abs(best)):
                best, best_name = c, label
    if reference_exprs and df is not None:
        for expr in reference_exprs:
            try:
                ref = FactorExecutor(expr).eval(df).astype(float)
            except Exception:  # noqa: BLE001
                continue
            c = _series_corr(series, ref)
            if c is None:
                continue
            if best is None or abs(c) > abs(best):
                best, best_name = c, expr
    return best, best_name


def _split_probe(df: pd.DataFrame, ratio: float = 0.35):
    """L2 短窗 probe 段 + 全区间：短窗只验公式/方向，不全信短窗数字（体系纪律）。"""
    n = len(df)
    n_probe = max(int(n * ratio), 60)
    return df.iloc[:n_probe], df.iloc[n_probe:]


def split_decision_oos(df: pd.DataFrame, oos_ratio: float = CRYPTO_LAB["oos_ratio"],
                       h: int = 1) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """决策段 / 样本外预留段（尾部）切分。

    体系纪律"预留样本外"的加密落地：**决策口径只用前 80%**，尾 20% 只作确认
    （过拟合的候选在全区间看似有效、在留出段塌陷）。数据太短（留出段不足以
    支撑 h 期收益 + 最小样本）时返回 None，判定侧标记 oos_skipped（不惩罚但留痕）。
    """
    n = len(df)
    n_oos = int(n * oos_ratio)
    need = max(LAB_GATES["min_samples"], 2 * int(h) + 10)
    if n_oos < need or (n - n_oos) < need:
        return df, None
    return df.iloc[: n - n_oos], df.iloc[n - n_oos:]


def walk_forward_ics(series: pd.Series, close: pd.Series, h: int,
                     folds: int = CRYPTO_LAB["wf_folds"]) -> list[float]:
    """决策段内等分折的 IC 序列（方向一致性证据）：折内样本不足则该折跳过。"""
    from .analysis import factor_ic
    n = len(series)
    if folds < 2 or n < folds * (LAB_GATES["min_samples"] // 2):
        return []
    out: list[float] = []
    bounds = [(int(i * n / folds), int((i + 1) * n / folds)) for i in range(folds)]
    for lo, hi in bounds:
        s = series.iloc[lo:hi].astype(float)
        if int(s.notna().sum()) < 20:
            continue
        try:
            ic = factor_ic(s, close.iloc[lo:hi], h=h, method="rank")
            v = ic.get("rank_ic")
            if v is not None and v == v:
                out.append(float(v))
        except Exception:  # noqa: BLE001
            continue
    return out


def _robustness_evidence(res: dict) -> tuple[bool, str]:
    """稳健性证据（体系的多尺度/HAC/分段一致性）是否齐备。

    判据本体在 analysis.signal_layer_reason（发布门），这里只做**可读回显与分级**：
    证据不可用（多尺度门关闭或样本太短）→ 不阻断，但 reason 里标注"证据不可用"。
    """
    t = res.get("t_hac")
    usable = res.get("multiscale_usable")
    parts = []
    if t is not None:
        parts.append(f"|t_hac|={abs(float(t)):.2f}")
    if res.get("scale_consistency") is not None:
        parts.append(f"尺度一致={res['scale_consistency']}")
    if res.get("segment_agreement") is not None:
        parts.append(f"分段一致={res['segment_agreement']}")
    return bool(usable), ("、".join(parts) if parts else "证据不可用（多尺度门关闭或样本不足）")



def grade_candidate(cand: dict, df: pd.DataFrame, h: Optional[int] = None,
                    registry_exprs: Optional[set] = None,
                    gates: Optional[dict] = None,
                    probe_ratio: float = 0.35,
                    cross_validate_data: Optional[dict] = None,
                    reference_exprs: Optional[list] = None,
                    reference_series: Optional[dict] = None,
                    verified_templates: Optional[set] = None,
                    timeframe: str = "1h",
                    hold_days: float = CRYPTO_LAB["hold_days"],
                    cost_round_trip: float = CRYPTO_LAB["cost_round_trip"],
                    funding_daily: float = CRYPTO_LAB["funding_daily"],
                    oos_ratio: float = CRYPTO_LAB["oos_ratio"],
                    wf_folds: int = CRYPTO_LAB["wf_folds"]) -> dict:
    """对单个候选跑 L0–L3 分级验证（加密口径），返回 lab 判定。

    **决策口径 = 前 (1−oos_ratio) 段**，尾部 oos_ratio 段为**预留样本外**只作确认
    （体系纪律：留出段不参与选择）；数据太短时 `oos_skipped=True`，不惩罚但留痕。

    返回键：valid/rank_ic/icir/turnover/fitness/spread（安检门原键，决策段口径）+
      stage: L0(预检) / L1(模板族已验证的变体) / L2(新模板/首见模板) / L3(证伪)
      status: escalate / marginal / abandon / falsified / rejected
      verdict: escalate / orthogonalize / abandon
      net: 加密净额（调仓换手 / 交易成本 / **资金费率成本** / 总成本 / 净超额）
      template: 命中/同族的模板 {id,name} 或 None
      gate_violations: [str, ...]
      exposure_corr/exposure_name: 与加密主导暴露的最大 |rho|
      max_corr/corr_with: 与**现役池 + 内置因子库**参照池的最大 |rho|
      oos_rank_ic/oos_ok/oos_skipped: 预留样本外确认
      wf_ics/wf_agree/wf_ok: 决策段走查（分段方向一致性）
      t_hac/scale_consistency/segment_agreement/multiscale_usable: 体系稳健性证据
      publish_blocked/deploy_reason: 过 lab 但未过项目发布门时的显式标记
    """
    g = {**DEFAULT_GATES, **(gates or {})}
    expr = str(cand.get("expression", "")).strip()
    expr_norm = normalize_expression(expr)
    hold_bars = rebalance_bars(timeframe, hold_days)
    hh = hold_bars if h is None else int(h)

    # L0 预检：沙箱合法性 + 登记表去重（**归一化后**比较，等价书写不再重复测）
    violations: list[str] = []
    try:
        validate_expression(expr)
    except Exception as e:  # noqa: BLE001
        return {**cand, "stage": "L0", "status": "rejected",
                "verdict": "abandon", "reason": f"L0 表达式非法：{e}",
                "valid": False, "gate_violations": ["L0 表达式非法"]}
    # 2026-10 修复：中性化变体的 L0 去重用**逻辑键**（来源+暴露）而非表达式归一化。
    # 变体表达式嵌入了 β 常量（fit_neutralize_beta 决策段拟合），数据尾增长会让
    # β 微变 → normalize_expression 渲染出不同 norm → 同一逻辑变体跨轮被当新候选，
    # 登记表分母随轮次膨胀、多重检验阈值被稀释。逻辑键与数据无关，跨轮稳定。
    if registry_exprs:
        dup_key = expr_norm
        if cand.get("neutralized_from") and cand.get("neutralized_exposure"):
            dup_key = (f"neutralized:{cand['neutralized_from']}:"
                       f"{cand['neutralized_exposure']}")
        if dup_key and dup_key in registry_exprs:
            return {**cand, "stage": "L0", "status": "rejected",
                    "verdict": "abandon", "reason": "L0 重复候选（登记表已有同源中性化变体，不重复测）",
                    "valid": False, "gate_violations": ["L0 重复候选"]}

    # 模板：原文命中（首见）或**同族变体**；族未验证过 → 一律走 L2 全验（体系纪律）
    tmpl_exact = match_template(expr, timeframe)
    tmpl = tmpl_exact or template_family(expr, timeframe)
    verified = bool(tmpl and (tmpl["id"] in (verified_templates or set())))

    # 决策段 / 预留样本外段
    df_is, df_oos = split_decision_oos(df, oos_ratio, hh)
    close_is = df_is["close"]

    # 在整段 df 上求值再按段取用**：窗口函数（ma/std/max…）需要暖机历史，
    # 直接在短段上求值会让长窗因子整段 NaN（假证伪）——分段必须切片，不能重算。
    try:
        s_full = FactorExecutor(expr).eval(df).astype(float)
    except Exception as e:  # noqa: BLE001
        return {**cand, "stage": "L0", "status": "rejected",
                "verdict": "abandon", "reason": f"L0 执行失败：{e}",
                "valid": False, "gate_violations": ["L0 执行失败"]}
    s = s_full.loc[df_is.index] if df_oos is not None else s_full

    # 数据长度守卫（2026-10）：窗口 > 数据长度 → 因子全 NaN，这是**数据问题不是因子
    # 证伪**。此前静默以"样本不足(0<20)"落 abandon，用户误以为因子不行。这里显式
    # 标注 data_short 并给可读原因（模板候选由 run_pipeline 的 max_template_bars 预跳过；
    # AI 候选任意窗口也在此兜底）。
    n_valid_full = int(s_full.notna().sum())
    max_win = template_max_bars({"expr": expr})
    if n_valid_full == 0 and len(df) < max(2, max_win):
        return {**cand, "stage": "L0", "status": "rejected",
                "verdict": "abandon",
                "reason": (f"数据长度不足：表达式窗口 {max_win} 根 > 数据 {len(df)} 根"
                           f"（{timeframe}），因子全 NaN。请增大 limit 或改用更长周期（1h/1d）。"),
                "valid": False, "gate_violations": ["数据长度不足"],
                "data_short": True}

    # 决策段安检（IC 视界 = 持有期 bar 数）
    gate = factor_quality_gate(s, close_is, h=hh, method="rank", gates=g,
                               cross_validate_data=cross_validate_data,
                               cross_factor_fn=FactorExecutor(expr).eval if cross_validate_data else None)
    base = {**cand, **{k: gate[k] for k in
                       ("valid", "reason", "ic", "rank_ic", "icir", "ic_win_rate",
                        "turnover", "fitness", "spread", "monotonic", "samples")}}
    base["expr_norm"] = expr_norm
    base["decision_bars"] = int(len(df_is))
    base["oos_bars"] = int(len(df_oos)) if df_oos is not None else 0
    base["cross_validation"] = gate.get("cross_validation", "not_configured")
    base["cross_detail"] = gate.get("cross_detail", [])

    # 体系稳健性证据（多尺度 IC / HAC / 分段一致性）留痕：判定可见、可审计
    for k in ("t_hac", "hac_lags", "ic_scales", "scale_consistency", "n_scales",
              "n_agree", "segment_ics", "segment_agreement", "multiscale_usable"):
        if k in gate:
            base[k] = gate[k]
    evidence_ok, evidence_text = _robustness_evidence(base)
    base["evidence_ok"] = evidence_ok
    base["evidence_text"] = evidence_text

    # 单一真源发布判据的**显式**留痕（安检门对原始方向的意见，与 lab 的 status 分开）
    base["gate_valid"] = gate.get("valid")
    base["gate_publish_ok"] = gate.get("publish_ok")
    base["gate_reason"] = gate.get("reason", "")

    # 方向选择（体系"方向 flag"的加密对应）：|IC| 达标但 IC 为负 → 反向使用
    rank_ic_v = gate.get("rank_ic") or 0.0
    direction = 1 if rank_ic_v >= 0 else -1
    base["direction"] = direction
    net = net_metrics(s * direction, close_is, h=hh, timeframe=timeframe,
                      hold_days=hold_days, cost_round_trip=cost_round_trip,
                      funding_daily=funding_daily)
    base["net"] = net

    # 部署口径发布判据：对**可交易方向**的序列判（判据本体仍是安全门单一真源）
    gate_deploy = gate if direction > 0 else factor_quality_gate(
        s * direction, close_is, h=hh, method="rank", gates=g)
    base["deploy_valid"] = bool(gate_deploy.get("valid"))
    base["deploy_publish_ok"] = bool(gate_deploy.get("publish_ok"))
    base["deploy_reason"] = gate_deploy.get("reason", "")

    # 暴露中性化检查（加密：波动率/量能/趋势暴露；过高 → 信号只是暴露替身）
    exposure_corr, exposure_name = _exposure_corr(s, df_is, timeframe)
    base["exposure_corr"] = round(exposure_corr, 4) if exposure_corr is not None else None
    base["exposure_name"] = exposure_name
    if exposure_corr is not None and abs(exposure_corr) > LAB_GATES["neutral_corr"]:
        violations.append(
            f"与{exposure_name}相关 {exposure_corr:.2f}>0.7（疑似未做暴露中性化，建议中性化后再验）")

    # 调仓换手过高未平滑（体系：高换手净额必转负）
    if net["turnover"] > LAB_GATES["high_turnover"]:
        violations.append(
            f"调仓换手 {net['turnover']:.2f}>0.6 未平滑"
            f"（每次调仓换掉 {net['turnover']*100:.0f}% 仓位，建议 MA 平滑；"
            f"逐 bar 换手 {net['turnover_bar']:.2f} 仅作诊断）")

    # 短窗 vs 决策段（L2 才做 probe；L1 复用已验证族不重复试探）
    stage = "L1" if (tmpl and verified and not tmpl_exact) else "L2"
    base["probe_rank_ic"] = None
    base["probe_skipped"] = False
    if stage == "L2" and len(df_is) >= 120:
        probe, _ = _split_probe(df_is, probe_ratio)
        try:
            s_p = s_full.loc[probe.index]          # 暖机历史来自整段（同 OOS 口径）
            # 2026-10 修复：probe 视界必须与决策段一致（hh）。此前用
            # min(hh, len(probe)//5) 缩短视界 → 5m/1d 等周期下 probe 的
            # 112 根视界 vs 决策段 288 根，短窗"塌陷"判定其实是视界错配的假证伪。
            # 探针段不足以支撑 hh 前视收益时**跳过 probe**（probe_skipped 留痕），
            # 而不是换一个更短的视界（换了就不是在检验同一预测任务）。
            # 余量 20：保证 ≥20 个独立前视收益样本，避免 ~11 个点把噪声当"塌陷"。
            if len(probe) - hh >= 20:
                ic_p = factor_quality_gate(s_p, probe["close"], h=hh,
                                           method="rank", gates=g)
                ic_p_v = ic_p.get("rank_ic")
                ic_full_v = gate.get("rank_ic")
                if ic_p_v is not None and ic_p_v == ic_p_v:
                    base["probe_rank_ic"] = ic_p_v
                    if abs(ic_p_v) >= g.get("min_abs_ic", 0.03) and (ic_full_v is None or abs(ic_full_v) < g.get("min_abs_ic", 0.03)):
                        violations.append(
                            f"短窗 |IC|={abs(ic_p_v):.3f} 高但决策段 |IC|={abs(ic_full_v) if ic_full_v is not None else 0:.3f} 塌陷"
                            "（短窗 regime 放大不可信：加密 regime 切换快，必须决策段确认）")
            else:
                base["probe_skipped"] = True        # 探针段太短，不缩视界，留痕跳过
        except Exception:  # noqa: BLE001
            pass

    # 预留样本外确认（体系纪律：留出段不参与选择，只做"是否成立"的裁决）
    base["oos_rank_ic"] = None
    base["oos_ok"] = None
    base["oos_skipped"] = df_oos is None
    if df_oos is not None:
        try:
            s_oos = s_full.loc[df_oos.index]       # 暖机历史来自整段（见上方注释）
            # 2026-10 修复：OOS 视界必须与决策段一致（hh）。此前 min(hh, len//5)
            # 把样本外确认偷换成更短视界的任务（5m 下 80 根 vs 决策 288 根），
            # "样本外不成立"可能只是视界错配。留出段不足以支撑 hh 时**跳过
            # 确认**（oos_skipped=True 留痕，不惩罚），不缩视界。余量 20 同上。
            if len(df_oos) - hh >= 20:
                ic_oos = factor_quality_gate(s_oos, df_oos["close"], h=hh, method="rank", gates=g)
                ic_oos_v = ic_oos.get("rank_ic")
                base["oos_rank_ic"] = ic_oos_v
                if ic_oos_v is None or ic_oos_v != ic_oos_v:
                    base["oos_ok"] = False
                    violations.append("样本外段 IC 不可计算（数据不足/常数），无法确认")
                else:
                    same_dir = (ic_oos_v >= 0) == (rank_ic_v >= 0)
                    enough = abs(ic_oos_v) >= g.get("min_abs_ic", 0.03)
                    base["oos_ok"] = bool(same_dir and enough)
                    if not base["oos_ok"]:
                        violations.append(
                            f"样本外不成立：预留尾段 |IC|={abs(ic_oos_v):.3f}"
                            f"{'方向相反' if not same_dir else '低于门槛'}"
                            "（体系纪律：留出段不参与选择，塌陷即证伪）")
            else:
                base["oos_skipped"] = True          # 留出段太短 → 不确认、不惩罚（留痕）
        except Exception:  # noqa: BLE001
            base["oos_ok"] = False
            violations.append("样本外段执行失败，无法确认")

    # 决策段走查（分段方向一致性；证据不足时不阻断）
    wf_ics = walk_forward_ics(s, close_is, hh, folds=wf_folds)
    wf_agree = None
    if len(wf_ics) >= 2:
        same = sum(1 for v in wf_ics if (v >= 0) == (rank_ic_v >= 0))
        wf_agree = round(same / len(wf_ics), 3)
    wf_ok = (wf_agree is None) or (wf_agree >= 0.667)
    base["wf_ics"] = [round(v, 4) for v in wf_ics]
    base["wf_agree"] = wf_agree
    base["wf_ok"] = bool(wf_ok)

    # 冗余度（现役池 + 内置因子库参照；|rho|>0.7 → 正交化，不是证伪）
    refs = [e for e in (reference_exprs or []) if e and normalize_expression(e) != expr_norm]
    max_corr, corr_with = _max_corr_with_refs(s, df_is, refs, reference_series)
    base["max_corr"] = round(max_corr, 4) if max_corr is not None else None
    base["corr_with"] = corr_with
    redundant = max_corr is not None and abs(max_corr) > LAB_GATES["redundancy"]

    # ---- 判定（体系 research loop 三选一）----
    ic_ok = gate.get("rank_ic") is not None and abs(gate.get("rank_ic", 0.0)) >= g.get("min_abs_ic", 0.03)
    net_ok = net["net_excess"] is not None and net["net_excess"] > 0
    low_turn = net["turnover"] <= LAB_GATES["high_turnover"]

    if violations:
        base["stage"] = "L3"
        base["status"] = "falsified"
        base["verdict"] = "abandon"
        base["gate_violations"] = violations
        base["reason"] = "；".join(violations)
        base["valid"] = False
    elif ic_ok and net_ok and low_turn and not redundant and wf_ok:
        base["stage"] = stage
        base["status"] = "escalate"
        base["verdict"] = "escalate"
        base["gate_violations"] = []
        base["reason"] = (
            f"分级+净额双过关（决策段 {base['decision_bars']} 根，调仓 {net['hold_bars']} 根 ≈ "
            f"{net['hold_days']} 天，总成本 {net['total_cost']}，净超额 {net['net_excess']}）")
    elif ic_ok:
        base["stage"] = stage
        base["status"] = "marginal"
        base["verdict"] = "orthogonalize" if (redundant or not low_turn) else "abandon"
        base["gate_violations"] = violations
        if redundant:
            base["reason"] = (f"与参照池冗余 |rho|={abs(max_corr):.2f}>0.7"
                              f"（参照：{corr_with}）——体系离线闭环：冗余走正交化，不重复占池")
        elif not wf_ok:
            base["reason"] = (f"走查分段方向不一致（{base['wf_agree']} 同号，{len(wf_ics)} 折）"
                              "——信号不稳，暂不入池")
        else:
            base["reason"] = base.get("reason") or (
                f"信号达标但净额/换手不达标（调仓 {net['hold_bars']} 根 ≈ {net['hold_days']} 天，"
                f"总成本 {net['total_cost']}），建议平滑或正交化后再验")
    else:
        base["stage"] = stage
        base["status"] = "abandon"
        base["verdict"] = "abandon"
        base["gate_violations"] = violations
        base["reason"] = base.get("reason") or f"|rank_ic|={abs(gate.get('rank_ic',0)):.4f} 未达门槛 {g['min_abs_ic']}"

    base["template"] = {"id": tmpl["id"], "name": tmpl["name"]} if tmpl else None
    base["template_exact"] = bool(tmpl_exact)
    # 过 lab 但未过项目发布门 → 显式标记（前端/入池据此给出可读原因，不再静默拒绝）
    base["publish_blocked"] = bool(base["status"] == "escalate" and not base["deploy_valid"])
    base["publish_block_reason"] = base["deploy_reason"] if base["publish_blocked"] else ""
    if direction < 0 and base["status"] in ("escalate", "marginal"):
        note = "反向使用（IC 为负 → 做多低值 / 做空高值）"
        base["reason"] = (base["reason"] + "；" if base.get("reason") else "") + note
    return base



def run_pipeline(candidates: list[dict], df: pd.DataFrame, h: Optional[int] = None,
                 registry_exprs: Optional[set] = None,
                 include_templates: bool = True,
                 gates: Optional[dict] = None,
                 cross_validate_data: Optional[dict] = None,
                 reference_exprs: Optional[list] = None,
                 reference_series: Optional[dict] = None,
                 verified_templates: Optional[set] = None,
                 neutralize: bool = True,
                 timeframe: str = "1h",
                 hold_days: float = CRYPTO_LAB["hold_days"],
                 cost_round_trip: float = CRYPTO_LAB["cost_round_trip"],
                 funding_daily: float = CRYPTO_LAB["funding_daily"],
                 oos_ratio: float = CRYPTO_LAB["oos_ratio"],
                 wf_folds: int = CRYPTO_LAB["wf_folds"],
                 max_template_bars: Optional[int] = None) -> list[dict]:
    """对一批候选跑分级验证管线（加密口径）；include_templates 时并入模板候选。

    - reference_exprs：现役池候选表达式；reference_series：内置因子库序列
      （两者合并为参照池，冗余度检查在首轮池子为空时依然有效）
    - verified_templates：已通过验证的模板族 id 集合 → 其族内**变体**走 L1（一次定论），
      模板首见仍走 L2 全验（体系纪律：没在加密数据上验过就不给免检）
    - neutralize：对暴露超标/因此被证伪的候选**自动构造中性化变体**
      （rank(原式) − β·rank(暴露基准)，β 决策段拟合）并复验——
      体系"中性化翻正"动作的机制化，而不是只判不救
    - max_template_bars：数据长度（bar）。模板最大窗口超过它的模板候选
      **跳过不测**（求值必全 NaN，测了也只是误导性"样本不足"），并带 skipped 标记。
    """
    all_cands = list(candidates)
    if include_templates:
        tpls = template_candidates(timeframe, max_bars=max_template_bars)
        all_cands = [t for t in tpls if not t.get("skipped")] + all_cands

    def _grade(c: dict) -> dict:
        return grade_candidate(c, df, h=h, registry_exprs=registry_exprs, gates=gates,
                               cross_validate_data=cross_validate_data,
                               reference_exprs=reference_exprs,
                               reference_series=reference_series,
                               verified_templates=verified_templates,
                               timeframe=timeframe, hold_days=hold_days,
                               cost_round_trip=cost_round_trip,
                               funding_daily=funding_daily,
                               oos_ratio=oos_ratio, wf_folds=wf_folds)

    graded = [_grade(c) for c in all_cands]

    if neutralize:
        seen = {(r.get("expr_norm") or normalize_expression(r.get("expression", "")))
                for r in graded}
        # 2026-10：中性化变体的在轮去重同样用**逻辑键**（来源+暴露），与 L0 跨轮
        # 去重同一口径（β 常量随数据漂移，不能让同源变体在轮内被重复测）
        seen |= {f"neutralized:{r['neutralized_from']}:{r['neutralized_exposure']}"
                 for r in graded
                 if r.get("neutralized_from") and r.get("neutralized_exposure")}
        variants: list[dict] = []
        for r in graded:
            if r.get("status") not in ("falsified", "marginal"):
                continue
            name = r.get("exposure_name")
            if not name:
                continue
            # 2026-10 修复：只有**暴露相关超标**的候选才值得生成中性化变体——
            # 因换手/OOS/短窗塌陷被证伪的候选，中性化救不了，只是污染登记表分母
            exp_corr = r.get("exposure_corr")
            if not (exp_corr is not None
                    and abs(exp_corr) > LAB_GATES["neutral_corr"]):
                continue
            # 秩回归斜率 β：决策段拟合后作为常量嵌入（见 neutralize_expression 注释）
            beta = fit_neutralize_beta(r.get("expression", ""), name, df,
                                       timeframe, hold_days, oos_ratio)
            new_expr = neutralize_expression(r.get("expression", ""), name,
                                             timeframe, beta=beta)
            if not new_expr:
                continue
            norm = normalize_expression(new_expr)
            logic_key = f"neutralized:{r.get('name','x')}:{name}"
            if not norm or norm in seen or logic_key in seen:
                continue
            # 变体与原因子在**秩空间**几乎相同（典型：原因子本身就是该暴露）→ 中性化无意义，丢弃
            try:
                s0 = FactorExecutor(r.get("expression", "")).eval(df).astype(float)
                s1 = FactorExecutor(new_expr).eval(df).astype(float)
                c_same = _series_corr(s0, s1)
                if c_same is not None and abs(c_same) > 0.999:
                    continue
            except Exception:  # noqa: BLE001
                pass
            seen.add(norm)
            v = _grade({
                "name": f"{r.get('name','x')}_neu",
                "title": f"{r.get('title') or r.get('name','')}·中性化",
                "category": r.get("category", "momentum"),
                "expression": new_expr,
                "logic": f"{r.get('logic','')}（对{name}做秩残差中性化："
                         f"rank(原式) − β·rank(暴露基准)，β={beta:.4f}）",
                "neutralized_from": r.get("name", ""),
                "neutralized_exposure": name,
                "neutralize_beta": beta,
            })
            variants.append(v)
        graded.extend(variants)

    graded.sort(key=lambda r: -abs(r.get("rank_ic") or 0.0))
    return graded



def status_counts(results: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in results:
        st = r.get("status", "unknown")
        out[st] = out.get(st, 0) + 1
    return out


def lab_config(timeframe: str = "1h", hold_days: float = CRYPTO_LAB["hold_days"],
               cost_round_trip: Optional[float] = None) -> dict:
    """实验室体系配置（前端展示：周期换算 / 门槛 / 成本 / 样本外与稳健性口径）。"""
    cost = CRYPTO_LAB["cost_round_trip"] if cost_round_trip is None else float(cost_round_trip)
    return {
        "timeframe": timeframe,
        "tf_minutes": tf_minutes(timeframe),
        "days_per_year": DAYS_PER_YEAR,
        "bars_per_day": round(bars_per_day(timeframe), 2),
        "bars_per_year": round(bars_per_year(timeframe), 1),
        "hold_days": hold_days,
        "hold_bars": rebalance_bars(timeframe, hold_days),
        "rebalances_per_year": round(bars_per_year(timeframe) / rebalance_bars(timeframe, hold_days), 1),
        "cost_round_trip": cost,
        "funding_daily": CRYPTO_LAB["funding_daily"],
        "oos_ratio": CRYPTO_LAB["oos_ratio"],
        "wf_folds": CRYPTO_LAB["wf_folds"],
        "high_turnover": LAB_GATES["high_turnover"],
        "lab_gates": dict(LAB_GATES),
        "gates": dict(DEFAULT_GATES),
    }


# ============ 4. 登记表（多重检验分母） ============

def registry_row(result: dict, round_no: int = 1, source: str = "lab") -> dict:
    """把 lab 判定结果转成登记表行（对齐大赛 research-registry 字段，值取加密口径）。

    `row_key` = `名称#轮次`：登记表**行身份**（同名跨轮不再互相串——入池决策按它定位）。
    """
    net = result.get("net") or {}
    name = result.get("name", "")
    return {
        "row_key": f"{name}#{round_no}",
        "name": name,
        "title": result.get("title", result.get("name", "")),
        "category": result.get("category", "momentum"),
        "expression": result.get("expression", ""),
        "expr_norm": result.get("expr_norm") or normalize_expression(result.get("expression", "")),
        "logic": result.get("logic", ""),
        "template_id": (result.get("template") or {}).get("id"),
        "template_name": (result.get("template") or {}).get("name"),
        "template_exact": result.get("template_exact"),
        "neutralized_from": result.get("neutralized_from", ""),
        "neutralized_exposure": result.get("neutralized_exposure", ""),
        # 多模型投票/集成：提出该表达式的模型数与模型档案 id 列表（单模型挖掘为 1/空）
        "ai_votes": result.get("votes", 1) if result.get("votes") else 1,
        "ai_models": result.get("model_sources") or [],
        "stage": result.get("stage", ""),
        "status": result.get("status", ""),
        "verdict": result.get("verdict", ""),
        # 部署口径发布判据（可交易方向的单一真源结论）：入池/入库的硬前置。
        "deploy_valid": result.get("deploy_valid"),
        "deploy_publish_ok": result.get("deploy_publish_ok"),
        "publish_blocked": result.get("publish_blocked"),
        "publish_block_reason": result.get("publish_block_reason", ""),
        "rank_ic": result.get("rank_ic"),
        "icir": result.get("icir"),
        "direction": result.get("direction", 1),
        # 样本外确认（预留尾段，不参与选择）
        "oos_rank_ic": result.get("oos_rank_ic"),
        "oos_ok": result.get("oos_ok"),
        "oos_skipped": result.get("oos_skipped"),
        # 决策段走查 + 体系稳健性证据
        "wf_ics": result.get("wf_ics"),
        "wf_agree": result.get("wf_agree"),
        "wf_ok": result.get("wf_ok"),
        "t_hac": result.get("t_hac"),
        "scale_consistency": result.get("scale_consistency"),
        "segment_agreement": result.get("segment_agreement"),
        "evidence_ok": result.get("evidence_ok"),
        "turnover": net.get("turnover"),
        "turnover_bar": net.get("turnover_bar"),
        "flip_rate": net.get("flip_rate"),
        "annual_cost": net.get("annual_cost"),
        "funding_cost": net.get("funding_cost"),
        "total_cost": net.get("total_cost"),
        "net_excess": net.get("net_excess"),
        "max_corr": result.get("max_corr"),
        "corr_with": result.get("corr_with"),
        "exposure_corr": result.get("exposure_corr"),
        "exposure_name": result.get("exposure_name"),
        "reason": result.get("reason", ""),
        "timeframe": net.get("timeframe"),
        "hold_days": net.get("hold_days"),
        "hold_bars": net.get("hold_bars"),
        "round": round_no,
        "source": source,
        "created_at": _now(),
    }


# ============ 5. 组合层（体系离线闭环"组合模拟"的加密落地） ============

def pool_simulation(rows: list[dict], df: pd.DataFrame,
                    timeframe: str = "1h", hold_days: float = CRYPTO_LAB["hold_days"],
                    cost_round_trip: float = CRYPTO_LAB["cost_round_trip"],
                    funding_daily: float = CRYPTO_LAB["funding_daily"],
                    max_pair_corr: float = 0.70) -> dict:
    """入池组合模拟：等权合成池内因子 → 组合 IC/换手/成本/净额 + 两两相关性体检。

    回答"这几个一起入池，组合到底划不划算"：单因子都过关 ≠ 组合过关
    （冗余的 5 个因子等于 1 个因子 + 4 份成本）。
    成员 = 登记表里 status ∈ {escalate, pooled} 且有表达式的行（按 expr_norm 去重）。
    """
    members, seen = [], set()
    for r in rows:
        if r.get("status") not in ("escalate", "pooled"):
            continue
        expr = str(r.get("expression") or "").strip()
        norm = r.get("expr_norm") or normalize_expression(expr)
        if not expr or not norm or norm in seen:
            continue
        seen.add(norm)
        members.append({"name": r.get("name", ""), "expression": expr,
                        "norm": norm, "row_key": str(r.get("row_key") or ""),
                        "round": int(r.get("round") or 0),
                        "direction": r.get("direction", 1),
                        "status": r.get("status", ""),
                        "net_excess": r.get("net_excess")})
    if not members:
        return {"ok": True, "n": 0, "members": [], "reason": "池内暂无可入池候选（先跑一轮）",
                "suggestion": "先产出 escalate 候选再组合模拟"}

    series = {}
    skipped = []
    for m in members:
        try:
            s = FactorExecutor(m["expression"]).eval(df).astype(float) * int(m["direction"] or 1)
            if int(s.notna().sum()) < LAB_GATES["min_samples"]:
                skipped.append({"name": m["name"], "reason": "样本不足"})
                continue
            # 2026-10 修复：按 **expr_norm** 索引，不再按 name——同名跨轮
            # （row_key 不同、表达式不同）的成员此前被后写覆盖，组合静默丢因子。
            # 登记表行身份是「名称#轮次」，同 name 不同轮 = 两个独立候选。
            # 显示名带 row_key 后缀，避免相关表里同名成员无法区分。
            display = m["name"]
            if m.get("row_key") and str(m["row_key"]) != f"{m['name']}#{m.get('round') or 1}":
                display = f"{m['name']}#{str(m['row_key']).split('#')[-1]}"
            series[m["norm"]] = {"name": m["name"], "display": display,
                                 "series": s, "direction": int(m["direction"] or 1)}
        except Exception as e:  # noqa: BLE001
            skipped.append({"name": m["name"], "reason": str(e)[:60]})
    if not series:
        return {"ok": True, "n": 0, "members": [], "skipped": skipped,
                "reason": "成员均不可计算", "suggestion": "检查表达式/数据长度"}

    # 等权组合（各成员 z 标准化后等权；与 synthesize 的 IC 加权不同：这里模拟"整池等权持有"）
    zs = []
    for m in series.values():
        s = m["series"]
        z = (s - s.mean()) / (s.std() + 1e-12)
        zs.append(z.fillna(0.0))
    comp = sum(zs) / float(len(zs))

    hold_bars = rebalance_bars(timeframe, hold_days)
    net = net_metrics(comp, df["close"], h=hold_bars, timeframe=timeframe,
                      hold_days=hold_days, cost_round_trip=cost_round_trip,
                      funding_daily=funding_daily)
    from .analysis import factor_ic
    ic = factor_ic(comp, df["close"], h=hold_bars, method="rank")

    # 两两相关（冗余体检）：显示名用 display（同名跨轮带轮次后缀）
    keys = list(series)
    pairs, worst = [], None
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            c = _series_corr(series[keys[i]]["series"], series[keys[j]]["series"])
            if c is None:
                continue
            pairs.append({"a": series[keys[i]]["display"], "b": series[keys[j]]["display"],
                          "rho": round(c, 4)})
            if worst is None or abs(c) > abs(worst["rho"]):
                worst = pairs[-1]
    over = [p for p in pairs if abs(p["rho"]) > max_pair_corr]
    avg_corr = round(float(np.mean([abs(p["rho"]) for p in pairs])), 4) if pairs else None

    suggestions = []
    if len(over):
        suggestions.append(f"{len(over)} 对成员 |rho|>{max_pair_corr}（冗余：合成后≈同一个因子，建议只留代表）")
    if net["turnover"] > LAB_GATES["high_turnover"]:
        suggestions.append(f"组合调仓换手 {net['turnover']:.2f} 超上限，等权合成未压低换手")
    if net["net_excess"] is not None and net["net_excess"] <= 0:
        suggestions.append("组合净额非正：单因子过关但合成后被成本吃光")
    if not suggestions:
        suggestions.append("组合体检通过（净额为正 / 相关性可控 / 换手达标）")

    return {
        "ok": True,
        "n": len(series),
        # 2026-10 修复：成员列表按 expr_norm 唯一化输出（同名跨轮各算一个；
        # direction 取自对应 norm 行，不再 next(name) 取第一个同名）
        "members": [{"name": series[k]["name"], "display": series[k]["display"],
                     "direction": series[k]["direction"]} for k in keys],
        "skipped": skipped,
        "composite_rank_ic": ic.get("rank_ic"),
        "composite_icir": ic.get("icir"),
        "net": net,
        "avg_abs_pair_corr": avg_corr,
        "max_pair_corr": worst,
        "pairs_over_threshold": over,
        "suggestion": "；".join(suggestions),
        "threshold": max_pair_corr,
    }


def multiple_testing_threshold(n_candidates: int) -> float:
    """多重检验阈值：p < 0.05 / N（体系纪律：候选数=N 时名义 p 需收紧）。"""
    return round(0.05 / max(n_candidates, 1), 6)


def mt_t_crit(n_candidates: int) -> float:
    """多重检验阈值对应的双侧 |t| 临界值（正态近似，用于展示"当前 N 下的门槛"）。

    注：项目发布门的硬门槛是 analysis.MIN_ABS_T_HAC = 6.0（23808 单元标定）；
    本函数只用于**解释 N 的含义**（N 多大时名义门槛追上硬门槛），不改判据。
    用**未取整**的 α=0.05/N（multiple_testing_threshold 会四舍五入到 6 位，
    N≥1e5 时会被舍成 0，从而把 t 临界值算爆）。
    """
    alpha = 0.05 / max(int(n_candidates), 1)
    p = min(max(alpha / 2.0, 1e-300), 0.4999999)           # 双侧 → 下尾概率
    # Acklam 逆正态近似（避免引入 scipy 依赖）
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    else:
        q = p - 0.5
        r = q * q
        z = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    return round(abs(z), 3)


def _now() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
