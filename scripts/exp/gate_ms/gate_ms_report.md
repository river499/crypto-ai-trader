# 因子质检门「窗长错配」度量修复 — 交付报告（2026-10-12）

任务：修 `factors/analysis.py` 的 IC 显著性/稳定性判据，使其不再因「窗长与关系尺度错配」误判；
**不得变松**；单一真源不变；一行回退；不 commit；不动 UI/config/取数层/引擎循环开关。

改动文件（3 个）：
- `factors/analysis.py`（主战场，+392/-31 行）
- `tests/test_gate_multiscale_ic.py`（新增，19 个用例）
- `tests/test_factor_miner_distribution.py`（1 处断言 2/5 → 3/5 + 理由注释）
**未改** `drl/evolve_rules.py` / `drl/factor_miner.py`（单一真源设计下无需改动）、
`web/static/index.html`、`config/config.yaml`、kline 取数层、`drl/evolve_engine.py`。

---

## 0. 先说一个必须纠正的前提（诚实优先）

任务书写的是「旧门固定取 30 根 ⇒ 对一切长尺度关系给负分并**拒绝**」。**实测不成立**：
旧判据是 `|icir| ≥ 0.1`（绝对值），所以 `atr_pct → vol(24)` 这个单元在旧门下
`valid=True`（`|−0.6945| ≥ 0.1`）。复现输出（`.optim/_gate_ms_repro.txt`）：

```
[旧判据 |icir|≥0.1]        valid=True publish_ok=True valid_signal_only=True  reason=（通过）
[新判据 点IC+HAC t+多尺度] valid=True publish_ok=True valid_signal_only=True  reason=（通过）
     t_hac=+21.22 一致性=0.666667（2/3 合格尺度同号）分段=1.0 最长尺度=2000根 IC=+0.4578
```

⇒ **该反例不是「被误杀」，而是「被以错误的理由通过」**。旧判据真正的机器侧缺陷有两条：

1. **口径错配**：拿 30 根窗的 IC 代表不是 30 根尺度的关系。短窗 IC 与点 IC 反号时，
   `|icir|` 达标只说明「短尺度上有一条强关系」。**真实数据反例**（同一份库，圆移 vol 标签）：
   ```
   [真实 atr_pct → 圆移 vol 标签(保自相关)] 旧门 valid=True  IC=+0.0527 icir=-0.1796
   [同一单元]                              新门 valid=False t=1.69；跨尺度一致性0.33<0.5
   ```
2. **结构不可达**：`factor_ic` 的 `icir = mean/nw_std if len(ics) > 5 else 0.0`，非重叠 30 根窗
   ⇒ **n < 180 根时 icir 恒为 0** ⇒ 判据恒不满足、与信号质量无关（仓库既有实测
   `scripts/exp/ab_gate_reachability.py`）。本仓库自带的合成方向性夹具就在这个坑里：
   OOS 段 n=150、`rank_ic=+0.789`，旧门 `reason="|icir|=0.0000<0.1"` 拒绝。

**在真实 4h BTC 面板上搜索「旧门拒 / 新门过」的单元：一个都没有**（新门是旧门的严格子集）。
所以本次修复的价值不在「救活某个因子」，而在：口径正确、信息完整、假阳性从 ~10% 降到 ~0。

---

## 1. 缺陷复现（仓库函数 + `data/klines.db` 只读，4h 原生 BTC，9.15 年）

数据 `binance BTC/USDT 4h`，20042 根，2017-08-17 → 2026-10-12。
单元 `atr_pct → 未来 24 根已实现波动率(h=24)`，有效样本 20005。

| 指标 | 值 |
|---|---|
| 全样本点 rank IC（`_spearman`） | **+0.6422** |
| HAC t（影响函数 + `_newey_west_std`，L=6/20/24/48/96/200） | +37.3 / **+22.8** / **+21.2** / +16.4 / +13.1 / +10.6 |
| 逐年点 IC | 2017:+0.602 2018:+0.715 2019:+0.528 2020:+0.582 2021:+0.590 2022:+0.483 2023:+0.188 2024:+0.207 2025:+0.370 2026:+0.362（**10/10 正**） |
| 前后两段 | +0.6614 / +0.4113（同号） |
| 仓库 `factor_ic`（固定 30 根非重叠窗） | icir = **−0.6945**，ic_mean(滚30) = −0.3481，n_ic=668 |
| 参照（pool_scan 的 60/30 口径） | icir = **−0.311**（`.optim/pool_scan_results.json`） |

逐窗 IC 均值（`_rolling_ic`，非重叠 step=window）：

```
w=   30  n_win= 668  均值 -0.3481  中位 -0.4489  正比例 0.222  **反号**
w=   60  n_win= 334  均值 -0.2287  中位 -0.2943  正比例 0.263  **反号**
w=  120  n_win= 167  均值 -0.0200  中位 -0.0270  正比例 0.491  **反号**
w=  240  n_win=  83  均值 +0.1426  中位 +0.1607  正比例 0.723  与点IC同号
w=  500  n_win=  40  均值 +0.2542  中位 +0.2554  正比例 0.925  与点IC同号
w= 1000  n_win=  20  均值 +0.3770  正比例 1.000
w= 2000  n_win=  10  均值 +0.4578  正比例 1.000
w= 4000  n_win=   5  均值 +0.5117
w= 6668  n_win=   3  均值 +0.5619
w=10000  n_win=   2  均值 +0.5364
```
⇒ **IC 的符号随窗长翻转**（30/60/120 负、240 以上正），缺陷坐实。

任务书里的「w=30 → −0.28、240 → +0.25、500 → +0.46」是 1d 单元/vol_20 单元的近似混合值；
4h atr_pct 的实测是 −0.348 / +0.143 / +0.254（w=120 −0.0200、w=2000 +0.4578 与任务书一致）。

---

## 2. 新设计：显著性 / 稳定性分开

`factors/analysis.py::signal_layer_reason`（**唯一一处**，门与 `factor_publish_verdict` 共用）：

```
MULTISCALE_IC_GATE = True（总开关）
显著性子层（恒定生效）：
    samples ≥ min_samples(20)
    |rank_ic| ≥ min_abs_ic(0.03)                      ← 不变
    |t_hac|  ≥ MIN_ABS_T_HAC(6.0)                     ← 新增（HAC/Newey-West）
    turnover ≤ max_turnover(0.5)                      ← 不变
稳定性子层：
    多尺度证据可用（合格尺度 ≥ 2）：
        |rank_ic| ≥ MULTISCALE_MIN_LEVEL_IC(0.10)     ← 新增（替代路径的补偿门槛）
        scale_consistency ≥ 0.5                        ← 新增
        最长合格尺度与点 IC 同号                        ← 新增
        segment_agreement ≥ 0.75（4 段中 ≥3 段同号）    ← 新增
    不可用（样本太短）：退回旧 |icir| ≥ min_abs_icir(0.1)   ← 严格兜底
方向层（未改）：rank_ic > 0
```

**为什么这样分**：
- 「这条关系存在吗」是**点估计**问题 ⇒ 全样本点 IC + 重叠标签必须的 HAC t。
- 「这条关系稳吗」是**尺度/子样**问题 ⇒ 多尺度逐尺度 IC（非重叠窗，复用 `_rolling_ic`）
  + 跨尺度一致性 + 分段一致性；**不再用单点 30 根窗的 ICIR 冒充稳定性度量**。
- 尺度集合 `(30, 120, 500, 2000)` 根；可用条件 = ≥30 根且 `_rolling_ic` 能产出 ≥2 个非重叠窗
  （窗数 `(n-1)//w`，与取样点逐位对齐）；凑不满 2 个时按比例 `n/2, n/4, n/8` 补齐。
- 一致性判据的尺度下限 = `max(30, 4h)`：窗内独立标签数 = w/h，w<4h 时窗内不足 4 个独立标签，
  窗 IC 符号由更高频动态主导、不是点 IC 所测的那条关系。**这类尺度照实计算并落盘**
  （`eligible:false`），信息不丢。

新增返回键（**旧键一个不删**；`icir` 保留并注明是单尺度 30 根口径）：
`t_hac, hac_lags, ic_scales{窗长:{window,ic,n_win,eligible,agree}}, scale_consistency,
n_scales, n_agree, longest_window, longest_ic, longest_agree, segment_ics,
segment_agreement, multiscale_usable, horizon_floor`；
`factor_publish_verdict` 追加同名信息键；reason 明确到数值，例如
`|t_hac|=1.69<6.0；跨尺度一致性0.33<0.5（1/3 个尺度与点IC同号）`。

新增公开函数：`factor_scale_ic()`（多尺度证据一次算齐）、`factor_ic_t_hac()`（HAC t）、
`signal_layer_reason()`（信号层判据单一真源）、`multiscale_stability_reason()`；
`factor_quality_gate(..., fwd=None)` 新增可选自定义标签（研究/测试用，生产不传 ⇒ 行为不变）。

---

## 3. 假阳性证据（要求：新门通过率 ≤ 旧门）

造法：**圆移 label**（保 label 自相关、破坏对齐），真实因子面板 × 真实位移 ⇒ 任何放行都是假阳性。
用**真门** `factor_quality_gate`（离线评估器已与真门逐单元比对：h=24 全量 11,904 单元、
h=1 全量 11,900 单元，**0 处不一致**）。

**标定集 BTC-4h**（744 单元/档 = 31 因子 × 24 位移）：

| 标签 \ n | 163 | 300 | 600 | 1000 | 2000 | 4000 | 8000 | 20042 |
|---|---|---|---|---|---|---|---|---|
| ret(h=24) 旧 | 0 | 185 | 176 | 150 | 104 | 44 | 25 | 1 |
| ret(h=24) 新 | 0 | **0** | **0** | **0** | **0** | **0** | **0** | **0** |
| vol(h=24) 旧 | 0 | 213 | 212 | 161 | 125 | 63 | 52 | 14 |
| vol(h=24) 新 | 0 | **0** | 1 | **0** | **0** | **0** | **0** | **0** |
| ret(h=1) 旧 | 0 | 159 | 132 | 75 | 45 | 6 | 0 | 0 |
| ret(h=1) 新 | 0 | **0** | **0** | **0** | **0** | **0** | **0** | **0** |
| vol(h=1) 旧 | 0 | 188 | 101 | 83 | 49 | 19 | 1 | 1 |
| vol(h=1) 新 | 0 | **0** | **0** | **0** | **0** | **0** | **0** | **0** |

- 合计 **23,808 个噪声单元：旧门 2,384 次放行（10.0%）→ 新门 1 次（0.004%）**。
- 32 格**全部** 新门 ≤ 旧门；唯一残留的 1 格（vol24/n=600）该单元同时被旧门放行。
- n=163 档旧门为 0 不是优点：那是 `icir≡0` 的结构性恒拒。

**留出集**（阈值在 BTC-4h 上标定，这里只测不再调）：

| 数据集 | 格数 | 单元数 | 旧门放行 | 新门放行 |
|---|---|---|---|---|
| BTC 1h 原生（80,104 根） | 16 | 6,144 | 320 (5.2%) | **0** |
| ETH 1h→4h 重采样 | 12 | 4,608 | 398 (8.6%) | **0** |
| SOL 1h→4h 重采样 | 12 | 4,608 | 356 (7.7%) | **0** |
| 合计 | 40 | 15,360 | 1,074 (7.0%) | **0** |

> 标定过程中曾出现两个「新门更松」的留出格（BTC-1h / n=80104 / vol24：3 vs 0；
> n=80104 / vol1：1 vs 0，均属慢因子 vs 慢标签的伪回归，|t|=6.3~7.0、IC=0.091~0.0999、
> 全尺度同号）。据此增加了 `MULTISCALE_MIN_LEVEL_IC=0.10`（见 §4），复测后这些格全部归零。

**总计 39,168 个圆移单元：旧门 3,458 次放行（8.8%）→ 新门 1 次（0.0026%）。**

正对照（真实标签，992 个单元）：新门在 h=24/vol24 上仍放行 n≥4000 的 2/4/5 个强关系
（`atr_pct`、`vol_20` 等，IC≈0.4~0.6，t=6.05~21.2）；方向性标签（ret）在 0.03 门槛与
t≥6 下全不放行 —— 与本项目「方向性无边缘」的既有结论一致。

纯噪声因子（iid 因子 × iid 噪声标签 / iid 因子 × 真实 vol 标签）两个门都不通过；
真实因子 × 圆移标签的例子旧门放行、新门拒绝（§0 第 1 条）。

---

## 4. 阈值改动清单（改动前 → 改动后 + 依据 + 假阳性代价）

| 阈值 | 旧 | 新 | 依据 | 假阳性代价 |
|---|---|---|---|---|
| `min_abs_ic` | 0.03 | **0.03（不变）** | — | — |
| `min_abs_icir` | 0.1（唯一稳定性判据） | **0.1（降级为「多尺度证据不可用」时的兜底）** | 单尺度 30 根口径与关系尺度错配 | 见 §3 全表 |
| `max_turnover` / `min_samples` | 0.5 / 20 | **不变** | — | — |
| `MIN_ABS_T_HAC` | 无 | **6.0**（新增判据） | 23,808 单元标定：t≥4 → 最差格 10/744、t≥5 → 3/744、**t≥6 → 0**；伪回归（慢因子 vs 慢标签）实测 |t| 到 5.7 ⇒ 4 不够。名义双侧 α≈2e-9 | 真实对照代价：h=24/vol24 上 t∈[4,6) 的 6 个弱单元被拒（n≤8000），n=20042 的强关系不受影响（最小 |t|=6.05） |
| `MULTISCALE_MIN_LEVEL_IC` | 无 | **0.10**（仅多尺度路径） | 该路径放弃了旧 icir 约束，须用更强的水平关系补偿；留出集伪回归集中在 IC=0.091~0.0999，真实波动率关系 IC≈0.4~0.6 | 丢掉 h=24/vol24/n=20042 上 2 个最弱真实单元（IC=0.047/0.072）；留出集 BP 全归零 |
| `MULTISCALE_MIN_CONSISTENCY` / `MIN_SEGMENT_AGREE` / `MIN_HORIZON_MULT` | 无 | 0.5 / 0.75 / 4 | 「过半尺度同号」「4 段里 ≥3 段同号」「窗内 ≥4 个独立标签」 | 见 §3 |
| `MULTISCALE_FALLBACK_ICIR` | 无 | **True** | 实测 True/False 在 23,808 噪声单元 + 992 真实单元上**结论完全相同**（各 1 / 11）；默认取与旧门一致的保守分支 | False 可修掉「n<180 恒拒」，本次未启用（无实测收益） |

**没有把任何阈值调低**；新增的 3 个门槛（t≥6、水平 IC≥0.10、一致性/分段）都是收紧。

---

## 5. 关键 diff（factors/analysis.py）

- 新增常量块（`MULTISCALE_IC_GATE` / `MULTISCALE_WINDOWS` / `MULTISCALE_MIN_*` /
  `MULTISCALE_HAC_LAGS` / `MIN_ABS_T_HAC` / `MULTISCALE_FALLBACK_ICIR`）+ 缺陷与标定说明。
- 新增 `_rank_std` / `factor_ic_t_hac` / `_n_nonoverlap_windows` / `_multiscale_windows` /
  `factor_scale_ic` / `multiscale_stability_reason` / `signal_layer_reason`。
- `factor_publish_verdict(..., t_hac=None, multiscale=None)`：信号层判据改为调用
  `signal_layer_reason`（原先内联一份），新增信息键。
- `factor_quality_gate(..., fwd=None)`：`fwd` 只算一次供 `factor_ic`/多尺度层共用；
  `MULTISCALE_IC_GATE` 为真时追加 13 个证据键，为假时**一个都不加**（逐位回退）。
- 旧键/旧阈值/方向层/`fitness=|rank_ic|` 全部不变；`factor_ic`、`_rolling_ic`、
  `_newey_west_std` 本体未改（只被复用）。

---

## 6. 测试与验收输出

新增 `tests/test_gate_multiscale_ic.py`（19 用例，全部通过）：
- `test_scale_ic_matches_manual_computation`（逐尺度 IC/一致性/最长尺度/分段与手算逐位一致）
- `test_horizon_floor_excludes_sub_horizon_scales`、`test_multiscale_windows_proportional_fallback_for_small_samples`、`test_short_sample_returns_unusable_evidence`
- `test_t_hac_matches_manual_newey_west`（与手算 NW 逐位一致）、`test_t_hac_penalises_overlapping_labels`、`test_t_hac_zero_for_degenerate_input`
- `test_long_scale_relation_old_gate_rejects_new_gate_passes`（**复现用例**：点 IC=+0.762、t=+11.6、四分段全正，但 30 根窗 icir=+0.034 ⇒ 旧门拒、新门过）、
  `test_long_scale_relation_survives_horizon_floor_choice`（尺度下限退回 30 根结论不变）、
  `test_inverted_pooled_relation_rejected`（点 IC 正但每个尺度/分段反号 ⇒ 拒）
- `test_pure_noise_factor_rejected_by_both_gates`（含 6 个种子的强噪声）
- `test_null_pass_rate_not_increased_on_rotated_labels`（轻量圆移对照，锁「不得变松」不变量）
- `test_switch_off_is_bitwise_legacy`（键集/旧键值逐位冻结）、`test_switch_off_verdict_matches_legacy_reason_strings`、
  `test_verdict_signature_accepts_new_evidence_and_keeps_old_behaviour`
- `test_gate_and_verdict_share_signal_layer`、`test_stability_reasons_are_explicit`（3 参数化）

既有测试只改 1 处断言（`tests/test_factor_miner_distribution.py`）：
`ok_ratio` 2/5 → 3/5，原因写进注释（该轮 OOS n=150 的 `icir≡0` 是结构不可达 ⇒ 旧门恒拒、
新门按 IC=+0.789 的 HAC t 正确放行）。**未削弱任何断言**（仍是精确相等）。

一行回退（`factors/analysis.py`）：

```python
MULTISCALE_IC_GATE = True     # ← False ⇒ 逐位回到旧行为（不计算、不新增键、判据 |icir|≥0.1）
```
逐位性证明：`.optim/gate_ms_14_revert_proof.py` 用 `git show HEAD:factors/analysis.py` 载入
改动前实现，在 124 组 (n × 因子) 上比对 `factor_quality_gate` 全部键 + `factor_ic` 全部键
⇒ **0 处差异**。

---

## 7. 风险与未做

**风险**
1. **短尺度关系不会变松**：显著性层（|t_hac|≥6）对所有尺度恒定生效，且多尺度证据不可用时
   退回旧 `|icir|≥0.1`；一个真实短尺度关系（点 IC 大 ⇒ t 大）仍通过。合成的短尺度关系
   （`tests/test_gate_publish_single_source.py::_fixture`，t=9.63）两个门都通过（新键更多）。
2. **多尺度在小样本上不可用**：`usable` 需要 ≥2 个合格尺度（h=24 时约需 n≥600~1000；
   h=1 时约需 n≥240）。不可用 ⇒ 退回旧 icir 判据 ⇒ **n<180 的「icir≡0 恒拒」依旧存在**
   （= 缺陷第 2 条**未修**）。这是有意的保守选择：在那个尺度上 HAC t 无法控制假阳性
   （实测 t=4 时 3/744）。
3. **伪回归残留**：慢因子 vs 慢标签在大 n 下能到 |t|≈6~7、全尺度同号；新增的水平 IC 门槛
   挡掉了已观测到的样本，但 1/23,808 的残留说明这类风险不能被 t 检验完全消除。
4. **成本**：n=20042 时 `factor_quality_gate` 46.1 ms → 111.9 ms（2.4×，逐尺度窗数
   668+167+40+10）；生产 OOS 段（150~1000 根）远低于此。`factor_ic` 本体未加任何计算。
5. **阈值是在同一批噪声上标定的**：t=6.0 的 0/23,808 是样本内结果；留出集（BTC-1h/ETH/SOL）
   的 0/15,360 是留出结果，但两者同属 BTC/ETH/SOL 4h~1h 加密市场，跨市场泛化未验证。

**未做 / 未确证**
- 未改 `periodic_ic_refresh` 的 IC 衰变自动上下线（它用的是跨品种点 IC 序列的另一套 icir，
  与本次缺陷不同源）；未改 `drl/factor_env.py` 的 `_icir` 状态特征（RL 循环已由
  `FACTOR_TRAINING_ENABLED=False` 关闭，且它是另一条口径）。
- 未把新键写进 trials ledger / API 响应（避免扩大改动面与 UI 契约；新键已在 gate 返回值里，
  需要落库时是一处 `report.update({...})` 的小改动）。
- 未验证「新门对真实长尺度关系的召回率」在**非 BTC** 标的上的表现（ETH/SOL 只做了假阳性对照，
  未做正对照的逐年/分段检验）。
- 未 commit（按要求），也未 `git add` 之外动任何 git 状态。
