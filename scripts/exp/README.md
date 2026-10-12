# 实验脚本归档：DRL 因子挖掘「周期 × 成本」A/B

这些脚本原在开发期临时目录 `.optim/`（gitignored，会被清理），2026-10-11 归档进仓库以便复现。

## 脚本

| 脚本 | 作用 |
|---|---|
| `ab_tf_cost.py` | 主实验：3 周期（15m/1h/4h）× 3 成本（0.002/0.0004/0）× 9 seed，产出原始 JSON |
| `ab_summary.py` | 从 JSON 直出总表（不手抄数字） |
| `ab_make_doc.py` | 生成交付文档 `docs/drl因子挖掘-周期与成本AB-2026-10-11.md` |
| `ab_4h_window.py` | 4h 数据窗扫描（OOS 150/200/250/300 根 → 质检门可达性） |
| `ab_gate_reachability.py` | 质检门判据在 4h 上的可达性分析 |
| `ab_mechanism.py` | 机制拆解（σ(fwd)、gross、turnover、cost 随周期的变化） |

## 运行

```powershell
# 从仓库根运行（脚本内路径以仓库根为基准；原始输出目录为 .optim/）
.\.venv\Scripts\python.exe scripts\exp\ab_tf_cost.py --full
.\.venv\Scripts\python.exe scripts\exp\ab_summary.py
.\.venv\Scripts\python.exe scripts\exp\ab_4h_window.py
```

> 注意：脚本默认把中间产物写到 `.optim/`（开发期约定）。若该目录不存在，先 `mkdir .optim`；
> 或按需修改各脚本顶部的 `OUT_JSON` 路径常量。归档时**未改动源码**，以保证与实验当时逐字一致。

## 第二批：4h 长窗复检（2026-10-11，判定「不可部署」）

| 脚本 | 作用 |
|---|---|
| `lw_recheck2.py` | 主实验：5 数据组（ctl_local/ctl_clean/long_local/long_clean/long300）× 3 成本 × 9 seed × BTC/ETH + 同配方换窗敏感性 |
| `lw_probe_data.py` | 数据探路（本地库 vs 交易所原生 15m/4h） |
| `lw_audit_integrity.py` | 本地 klines.db 与原生 K 线逐桶完整性审计（查出"最近一周脏尾"） |
| `lw_show_proof.py` | 从结果 JSON 提取自证块（数据来源/跨组一致/门判据） |
| `lw_make_doc.py` | 生成 `docs/drl因子挖掘-4h长窗复检-2026-10-11.md` |
| `lw_4h_recheck.py` | v1（已被 v2 取代，保留首次发现"原生 4h 与重采样不一致"的记录） |

> `lw_recheck2.py` / `lw_4h_recheck.py` 用 `_find_root()` 定位仓库根（位置无关）；
> 其余 4 个归档时由 `parent.parent` 修正为 `parents[2]`（原在 `.optim/` 时正确，搬到本目录后少一层）。

## 关键前提（复现前必读）

- 数据只用 `data/klines.db`（**只读**），1h/4h 由 15m **重采样**（O=first,H=max,L=min,C=last,V=sum），不联网；
  实验内自带重采样自证（行数 `len(1h)×4 == len(15m) == len(4h)×16`、等距、抽样桶 OHLCV 逐位相等）
- 与生产的两处**声明偏差**：`seed` 固定（生产为 None）、`time_budget=0`（生产 300s 上限；实测单轮 0.8~1.6s，不会截断）
- 引擎线上取数走 `load_klines_cached`（可能联网回填），与本实验的 `klines.db` 窗口起点可能不同
  ⇒ **本实验结果不要与线上轮次混着比**
