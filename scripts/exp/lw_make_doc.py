"""生成 docs/drl因子挖掘-4h长窗复检-2026-10-11.md（表格从 lw_recheck2_results.json 直出）。"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".optim"))
DOC = ROOT / "docs" / "drl因子挖掘-4h长窗复检-2026-10-11.md"
JSON = ROOT / ".optim" / "lw_recheck2_results.json"
GROUPS = ("ctl_local", "long_local", "ctl_clean", "long_clean", "long300")
GLABEL = {"ctl_local": "ctl_local\n(上一轮窗/本地库)", "long_local": "long_local\n(276天/本地库)",
          "ctl_clean": "ctl_clean\n(同窗/原生数据)", "long_clean": "long_clean\n(276天/修复)",
          "long300": "long300\n(302天/修复)"}
COSTS = (0.002, 0.0004, 0.0)


def dig(r, path):
    cur = r
    for k in path:
        cur = cur.get(k) if isinstance(cur, dict) else None
    return cur


def stats(rows, path):
    v = [x for x in (dig(r, path) for r in rows) if isinstance(x, (int, float))]
    if not v:
        return None, None, None
    return st.median(v), min(v), max(v)


def f(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float) and v != 0 and abs(v) < 1e-3:
        return f"{v:.2e}"
    return f"{v:.{nd}f}"


def group_table(blob, symbol):
    rows = blob["rows"]
    out = ["| 数据组 | cost | OOS根 | val_net/根 | oos_ret | rank_IC | ICIR | turnover | gross/根 | cost/根 | 缺口 | decay | net>0 | ret>0 | valid |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        sub_g = [r for r in rows if r["symbol"] == symbol and r["group"] == g]
        if not sub_g:
            continue
        for c in COSTS:
            sub = [r for r in sub_g if r["cost_per_turn"] == c]
            if not sub:
                continue
            m = lambda p: stats(sub, p)[0]                    # noqa: E731
            n = lambda p, thr: sum(1 for r in sub               # noqa: E731
                                   if (dig(r, p) if dig(r, p) is not None else thr - 1) > thr)
            out.append("| " + " | ".join([
                GLABEL[g].replace("\n", " "), str(c), str(sub[0]["oos_bars"]),
                f(m(("val", "net"))), f(m(("oos", "oos_ret"))), f(m(("oos", "rank_ic"))),
                f(m(("oos", "icir"))), f(m(("oos", "turnover"))), f(m(("oos", "gross"))),
                f(m(("oos", "cost"))), f(m(("oos_gap", "gap")), 3), f(m(("decay",))),
                f"{n(('val', 'net'), 0)}/{len(sub)}", f"{n(('oos', 'oos_ret'), 0)}/{len(sub)}",
                f"{sum(1 for r in sub if r['oos']['valid'])}/{len(sub)}",
            ]) + " |")
    return "\n".join(out)


def dist_table(blob, symbol):
    """关键指标的 9 seed 分布（min / 中位 / max），用于说明不是运气/不是单点。"""
    rows = blob["rows"]
    out = ["| 数据组 | cost | oos_ret min/中位/max | rank_IC min/中位/max | val_net min/中位/max |",
           "|---|---|---|---|---|"]
    for g in GROUPS:
        for c in (0.002, 0.0004):
            sub = [r for r in rows if r["symbol"] == symbol and r["group"] == g
                   and r["cost_per_turn"] == c]
            if not sub:
                continue
            a = stats(sub, ("oos", "oos_ret"))
            b = stats(sub, ("oos", "rank_ic"))
            d = stats(sub, ("val", "net"))
            out.append(f"| {GLABEL[g].splitlines()[0]} | {c} | "
                       f"{f(a[1])} / **{f(a[0])}** / {f(a[2])} | "
                       f"{f(b[1])} / **{f(b[0])}** / {f(b[2])} | "
                       f"{f(d[1])} / **{f(d[0])}** / {f(d[2])} |")
    return "\n".join(out)


def same_recipe_table(blob):
    out = ["| 训练窗 | cost | prod_oos(163) | prev163 | last332 | 332前半 | 332后半 |",
           "|---|---|---|---|---|---|---|"]
    for symbol in ("BTC/USDT", "ETH/USDT"):
        for g in ("ctl_local", "long_clean"):
            for c in (0.002, 0.0004):
                sub = [r for r in blob["same_recipe"] if r["symbol"] == symbol
                       and r["train_group"] == g and r["cost_per_turn"] == c]
                if not sub:
                    continue
                keys = ("prod_oos", "prev163", "last332", "first166_of_332", "last166_of_332")
                vals = {k: st.median([r[k] for r in sub if isinstance(r[k], (int, float))])
                        for k in keys}
                out.append(f"| {symbol}·{g} | {c} | " + " | ".join(
                    f"**{f(vals[k])}**" if k in ("prod_oos", "last332") else f(vals[k])
                    for k in keys) + " |")
    return "\n".join(out)


def gate_table(blob, symbol, group, cost):
    out = ["| seed | rank_IC | \\|IC\\|≥0.03 | ICIR | \\|ICIR\\|≥0.1 | turnover ≤0.5 | valid | reason |",
           "|---|---|---|---|---|---|---|---|"]
    sub = sorted([r for r in blob["rows"] if r["symbol"] == symbol and r["group"] == group
                  and r["cost_per_turn"] == cost], key=lambda x: x["seed"])
    for r in sub:
        o = r["oos"]
        ic, ir, to = o["rank_ic"], o["icir"], o["turnover"]
        out.append(f"| {r['seed']} | {ic:+.5f} | {'✓' if abs(ic) >= 0.03 else '✗'} | "
                   f"{ir:+.4f} | {'✓' if abs(ir) >= 0.1 else '✗'} | "
                   f"{to:.3f} {'✓' if to <= 0.5 else '✗'} | {o['valid']} | "
                   f"{o['reason'] or '—'} |")
    return "\n".join(out)


def integrity_table(blob):
    out = ["| 数据组 | 4h 根数 | 跨度(天) | OOS 根 | ICIR 窗 | x16 精确 | 等距 | 首/末桶完整 | 与原生 4h OHLC 不一致桶 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for symbol in ("BTC/USDT", "ETH/USDT"):
        for g in GROUPS:
            p = blob["proof"][symbol].get(g)
            if not p:
                continue
            nat = p.get("vs_native_4h", {})
            out.append(f"| {symbol}·{GLABEL[g].splitlines()[0]} | {p['bars_4h']} | "
                       f"{p['span_days']} | {p['oos_bars']} | {p['icir_windows']} | "
                       f"{'✓' if p['bars_x16_eq_15m'] else '✗'} | "
                       f"{'✓' if p['uniform_4h'] else '✗'} | "
                       f"{'✓' if p['first_bucket_full'] and p['last_bucket_full'] else '✗'} | "
                       f"{nat.get('ohlc_mismatch_buckets')}/{nat.get('common_bars')} |")
    return "\n".join(out)


def main() -> None:
    blob = json.loads(JSON.read_text(encoding="utf-8"))
    btc, eth = "BTC/USDT", "ETH/USDT"
    t1, t2 = group_table(blob, btc), group_table(blob, eth)
    d1, d2 = dist_table(blob, btc), dist_table(blob, eth)
    sr_table = same_recipe_table(blob)
    gt = gate_table(blob, btc, "long300", 0.002)
    gt2 = gate_table(blob, btc, "ctl_local", 0.0004)
    integ = integrity_table(blob)
    notes = blob["proof"][btc]["notes"]

    def m(symbol, group, cost, path):
        sub = [r for r in blob["rows"] if r["symbol"] == symbol and r["group"] == group
               and r["cost_per_turn"] == cost]
        return stats(sub, path)[0]

    def cnt(symbol, group, cost, path, thr=0.0):
        sub = [r for r in blob["rows"] if r["symbol"] == symbol and r["group"] == group
               and r["cost_per_turn"] == cost]
        return sum(1 for r in sub if (dig(r, path) or thr - 1) > thr), len(sub)

    def sr(symbol, group, cost, key):
        sub = [r for r in blob["same_recipe"] if r["symbol"] == symbol
               and r["train_group"] == group and r["cost_per_turn"] == cost]
        vals = [r[key] for r in sub if isinstance(r[key], (int, float))]
        return st.median(vals) if vals else None

    def fp(v):
        return f"{v:+.4f}" if isinstance(v, float) else "—"

    ctl_prod = sr(btc, "ctl_local", 0.002, "prod_oos")
    ctl_prev = sr(btc, "ctl_local", 0.002, "prev163")
    ctl_last332 = sr(btc, "ctl_local", 0.002, "last332")
    lng_last332 = sr(btc, "long_clean", 0.002, "last332")
    lng_prev = sr(btc, "long_clean", 0.002, "prev163")
    lng_f, lng_l = (sr(btc, "long_clean", 0.002, "first166_of_332"),
                    sr(btc, "long_clean", 0.002, "last166_of_332"))
    eth_ctl332, eth_lng332 = (sr(eth, "ctl_local", 0.0004, "last332"),
                              sr(eth, "long_clean", 0.0004, "last332"))

    doc = f"""# DRL 因子挖掘：4h 长窗复检（2026-10-11）

> 目的：把 OOS 从 **163 根（27 天）** 拉到 **≥300 根（≥50 天）**，判定上一轮 4h 的 **+7.4%** 是真信号还是窗口 regime。
> 原始结果：`.optim/lw_recheck2_results.json`（**{len(blob['rows'])} 行训练 + {len(blob['same_recipe'])} 条同配方敏感性**）；
> 复现命令见 §8。**未改任何生产源码、未 commit、未写生产库**（新数据只在内存中使用）。

## 1. 结论：**不可部署**（上一轮的 4h 结论降级）

**直接回答三个问题**（BTC，cost=0.002，9 seed 中位；长窗组 OOS {blob['proof'][btc]['long300']['oos_bars']} 根 / {blob['proof'][btc]['long300']['oos_days']} 天）：

| 问 | 上一轮（163 根） | 长窗复检（363 根） | 判定 |
|---|---|---|---|
| val_net 仍为正? | +1.29e-03/根（8/9 为正） | +2.72e-04/根（{cnt(btc, 'long300', 0.002, ('val', 'net'))[0]}/9 为正） | 变弱但仍正 |
| oos_ret 仍为正? | **+7.37%**（6/9 为正） | **−28.05%**（**{cnt(btc, 'long300', 0.002, ('oos', 'oos_ret'))[0]}/9 为正**） | **转负** |
| rank_IC ≥ 0.03? | +0.0417 | **−0.0354**（负） | **不达（且方向反转）** |
| ICIR 能算且 ≥0.1? | 算不出（OOS 163<180 根 ⇒ 恒 0） | **+0.938**（12 个窗，可算） | 达标（但被 IC 方向拒） |

⇒ **"4h 的正收益"在长窗下不成立**：数据窗从 135 天拉到 276/302 天后（保持生产同一套 60/20/20 切分），
`oos_ret` 由 +7.4% 变为 **−20% ~ −28%**、`rank_IC` 由 +0.042 变为 **−0.021 ~ −0.040**，
cost=0.002 档 **0/9 seed 为正**（BTC）/ ETH 同向（0-3/9）。
**上一轮"+7.4% 可部署"的结论降级**。

**但归因必须说准（与父 agent 预设的"27 天窗口伪影"不完全一致，我的证据更精确）**：
把**同一批 ctl 配方**放到**不同长度/位置的评估窗**上（训练窗与验证窗完全固定，只换评估窗）：

- 同一配方在**最后 163 根**（上一轮的 OOS 窗）= **{fp(ctl_prod)}**、在**更早的 163 根** = **{fp(ctl_prev)}**、
  在**最后 332 根**（= 长窗组那个 55 天 OOS 窗，**同一个窗**）= **{fp(ctl_last332)}**
  ⇒ 那个 55 天窗对 ctl 配方**是赚的**，"最近 27 天走运"解释不了。
- 而**长窗训练**出的配方在**同一个 332 根窗**上 = **{fp(lng_last332)}**。

⇒ 翻转的**不是 OOS 窗长度**，而是**训练时用的验证（val）窗**：同一段行情，val 窗不同 ⇒ 选出的配方一正一负。
**准确表述是"配方对 val 窗高度过拟合、跨窗不稳健"**，而不是"27 天窗口伪影" ⇒
这条比窗口伪影更严重：**换数据窗/换轮次就会反转，因此不可部署**。

**副产物（真实数据踩到的口径问题，建议一并处理）**：
1. **门的 ICIR 判据在 4h 老窗上结构不可达**（OOS 163 根 < 180 根 ⇒ `icir` 恒 0）；长窗后可达（11~12 个窗）✓
2. **`factor_quality_gate` 用 `|rank_ic|` 判门 ⇒ 负 IC 也会 `valid=True`**（长窗组 valid 6/9 但 IC 全为负）；
   真正拦发布的是 `evolve_engine._oos_gate_passed` 里额外的 `rank_ic > 0`。两个口径不一致，见 §5。
3. **本地 klines.db 的 15m 有"脏尾"**：最近一周 15 个 4h 桶的 close/volume 偏小（与原生 4h 不符），
   2026-01→09 的 1592 桶则完全一致。修复后重采样 4h 与原生 4h **逐桶完全相等**（§3）。

## 2. 数据路线与执行

| 路线 | 做了吗 | 结果 |
|---|---|---|
| A 项目取数路径拉更长 15m | ✓ | `_fetch_binance_public`（币安公开数据域，免代理直连）分页回填：BTC 到 **29000 根 15m（{notes['long300']}）**；**只在内存用，未落库** |
| B 原生 4h 交叉验证 | ✓ | 原生 4h **1708 根**（endTime 向前翻页）逐桶比对：见 §3 —— **发现本地 15m 脏尾** |
| C 无网络兜底（40/15/45 混淆实验） | ✗ 未用 | A/B 都通，无需降级；且切分混淆会同时缩小训练窗，结论强度更低 |

- 三组数据都用**上一轮同一套重采样**（`O=first,H=max,L=min,C=last,V=sum`，头对齐 4h + 尾取 16 整数倍），
  同 cfg（与 `drl/evolve_engine.py` L2843-2883 逐字一致，`net_clip=False`、`scale=500`、`ic_window=240`、
  `max_steps=8`、`h=1`、`episodes=8`）、9 seed（{blob['seeds']}）、cost ∈ {0.002, 0.0004, 0.0}。
- 生产 `time_budget=0`（300s 上限会按格截断到不同 episode 数 ⇒ 不可比）；实测单轮 0.8~1.6s。

## 3. 数据自证（含完整性审计）

{integ}

- **BTC 本地 15m 完整性审计**（`.optim/lw_audit_integrity.py`，与原生 4h 全区间逐桶）：
  `open` **1658/1658 完全相等**；OHLC 不一致桶 **15/1658 = 0.9%**，且**全部落在 2026-10-05 → 10-11（最近一周）**；
  按月脏桶比例：2026-01~09 **全部 0%**，2026-10 为 **15/66 = 23%**（疑似未收盘/增量写入残值：同一个桶的
  open/high/low 常一致而 close/volume 偏小）。
- **修复方式**：用交易所原生 15m 覆盖最近 1600 根（内存替换，不写库）⇒ `long_clean` 与原生 4h
  **0/1658 不一致**、`long300` **0/1812 不一致** ⇒ 重采样管线本身正确，脏的是本地缓存尾部。
- **同日历窗对照**（`ctl_local` vs `ctl_clean`，都是 812 根 4h / 135 天）：OHLC 最大差
  {f(blob['proof'][btc]['ctl_local_vs_long_clean_on_same_calendar']['max_abs_diff'])}（BTC）——即脏尾的量级；
  修复后 ctl 窗的 oos_ret 中位由 **+7.37% 变 +4.55%**（仍是正的）⇒ **脏数据没有制造上一轮的正收益**（只是抬高了 ~3pp）。
- 行数/等距/桶完整：三组 4h 全部 `bars_15m == 16 × bars_4h` **精确成立**、4h 等距、首末桶完整 ✓

## 4. 对照组 vs 长窗组（9 seed 中位）

**BTC/USDT**

{t1}

**ETH/USDT**

{t2}

**9 seed 分布（min / 中位 / max）——用于判断"是否只是运气"**

> 注 1：`缺口` 只统计该档内 **gross>0** 的 seed（`gross ≤ 0` 的 seed 记 `—`，属"方向性亏损、非成本所致"），
> 所以会出现"中位 gross 为负、缺口却有数值"的行（如 long_local/0.002）。
> 注 2：`decay = -9.0` 是**哨兵**（该 seed 的 val 段 IC 不可用 ⇒ 落差算不出），不是真实落差数值。

**BTC**

{d1}

**ETH**

{d2}

## 5. 门的两条判据逐项

`factors/analysis.py::DEFAULT_GATES`：`min_abs_ic=0.03`、`min_abs_icir=0.1`、`max_turnover=0.5`、`min_samples=20`。

**长窗组 BTC long300 / cost=0.002**（OOS {blob['proof'][btc]['long300']['oos_bars']} 根 ⇒ ICIR 12 个窗，可算）：

{gt}

**上一轮窗 BTC ctl_local / cost=0.0004**（OOS 163 根 ⇒ 只有 5 个窗 ⇒ `icir ≡ 0`，第二条结构不可达）：

{gt2}

- **第一条（`min_abs_ic`）**：长窗后 |rank_IC| 有 6/9 seed ≥ 0.03，但**符号全为负**（IC 为负 = 因子方向反转）。
  `factor_quality_gate` 只看绝对值 ⇒ 这 6 个 seed 报 `valid=True`；但 `evolve_engine._oos_gate_passed`
  额外要求 `rank_ic > 0` ⇒ **实际发布会被拒**。**两个口径必须统一**（建议：门的 `min_abs_ic` 改为带符号判据，
  或在报告里同时输出 `valid_abs` 与 `valid_signed`）。
- **第二条（`min_abs_icir`）**：长窗后 ICIR = 0.67~1.31 **全部 ≥0.1** ✓；老窗（163 根）**恒 0** ⇒ 上一轮
  "4h 过不了门"里有一半是**度量不可达**，这一半现在解决了；剩下的一半（IC 方向/大小）是真问题。

## 6. 同一配方 / 不同评估窗（因果隔离）

训练窗与验证窗**完全固定**，只把同一配方的评估窗换成不同长度/位置（`drl.factor_miner._oos_net_return`，
与 fitness 同源记账，复利口径）：

{sr_table}

- **训练在 ctl 窗的配方**：`prod_oos`(163) 与 `last163` **完全相等**（记账自洽 ✓）；`prev163` = **{f(ctl_prev)}**（BTC/0.002）
  ⇒ 更早那 27 天比最近 27 天**更好**，不是"最近走运"；`last332` = **{f(ctl_last332)}** ⇒ **同一配方在长窗组的 55 天 OOS 窗上是赚的**。
- **训练在长窗的配方**：`prod_oos`(332) = **{f(lng_last332)}**，其中 `first166` = {f(lng_f)}、`last166` = {f(lng_l)} ⇒ 亏损分布在整个 OOS 段，
  不是某一段的异常；`prev163`(再往前 27 天) = **{f(lng_prev)}** ⇒ 该配方在**近期任何窗口**都是亏的。
- ⇒ **因果结论**：差异来自**训练/验证窗的移动**（60/20/20 切分下，数据窗一变长，val 窗就整体前移），
  而不是 OOS 窗长度本身。配方对 val 窗的敏感性 = **过拟合 val 段**，这是**不可部署**的直接原因。
- ETH 同向（`last332`：ctl 配方 {f(eth_ctl332)} ↔ 长窗配方 {f(eth_lng332)}）。

## 7. 判定与下一步

**判定：4h 目前不可部署（证据充分）**。三条独立理由：
1. 按"延长数据窗"这个**生产可用**的动作，4h 的 oos_ret/rank_IC 直接转负（0/9 seed 为正 @0.002，BTC+ETH 同向）；
2. 同一配方换评估窗就能从 +28.5% 变 −25.7% ⇒ **跨窗不稳健**（不是运气问题，是泛化问题）；
3. 即便按老窗（163 根）也不满足门（ICIR 结构不可达）；按长窗（363 根）ICIR 达标但 **IC 方向反转为负**。

**下一步建议（按性价比）**：
1. **先修选择机制，而不是继续拉窗口**：val 段单窗贪心选择过拟合。可试（都属 `drl/` 内改动）：
   ① 多 val 子窗（把 val 切成 2~3 段，取"段间一致性"作为 fitness，惩罚只在单段为王的配方）；
   ② 在 fitness 里加 OOS 之外的**稳健性项**（例如 val 前后半段净收益的较小者 `min(net_first, net_second)`）；
   ③ 减 `episodes` 的"取最大"选择偏差（用均值/分位数替代 best-of-8）。
2. **把 `factor_quality_gate` 的符号口径统一**（§5 第 1 条）：现在负 IC 也会 `valid=True`，会误导 UI 与日志。
3. **给本地 klines.db 加"脏尾"防护**：最近 1~2 天的 15m 桶在本地可能未定稿（本次实测 15/66 桶不一致），
   挖矿/回测若用到最新桶，应强制用原生接口覆盖（或直接把最后一根未收盘 K 线剔除）。这一条与 4h 无关，
   **对 15m 主路径同样重要**。
4. **质检门的 ICIR 判据对高周期自适应**（老窗 163 根时不可达）：`window = min(30, max(10, OOS//6))`，
   或 OOS 不足时判"不可判定"而非 0。
5. **15m 的结论不变**（上一轮）：缺口 22×、成本是可达 gross 的 53 倍 ⇒ 15m 不是靠降费能救的。

## 8. 复现

```powershell
# 1) 数据探路（本地覆盖 + 取数路径探活，只读）
.\\.venv\\Scripts\\python.exe .optim\\lw_probe_data.py
# 2) 完整性审计（本地 15m vs 原生 4h 全区间逐桶）
.\\.venv\\Scripts\\python.exe .optim\\lw_audit_integrity.py
# 3) 长窗复检主实验（BTC+ETH，5 组 × 3 成本 × {len(blob['seeds'])} seed + 同配方敏感性；可重入）
.\\.venv\\Scripts\\python.exe .optim\\lw_recheck2.py
# 4) 自证提取 + 本文件生成
.\\.venv\\Scripts\\python.exe .optim\\lw_show_proof.py
.\\.venv\\Scripts\\python.exe .optim\\lw_make_doc.py
```

产物：`.optim/lw_recheck2_results.json`（主结果）、`.optim/ab_tf_cost_results*.json`（上一轮，对照组基准）、
日志 `.optim/_lw_all_log.txt`、`.optim/_lw_btc_log.txt`。
"""
    DOC.write_text(doc, encoding="utf-8")
    print(f"已写出 {DOC}（{len(doc)} 字符）")


if __name__ == "__main__":
    main()
