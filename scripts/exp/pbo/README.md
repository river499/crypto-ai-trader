# PBO / CSCV 体检（冻结分析）——归档说明

来源：`.optim/`（开发期临时目录，会被清理）→ 2026-10-12 归档，以便复现这份**带冻结常量**的分析。
交付文档：[docs/分析-PBO体检-2026-10-12.md](../../../docs/分析-PBO体检-2026-10-12.md)

## 脚本

| 脚本 | 作用 |
|---|---|
| `pbo_cscv.py` | 计算库：CSCV/PBO、DSR、分段相关检验、**逐列循环移位**零假设 |
| `pbo_run.py` | 主运行器（产出 `pbo_results.json`） |
| `pbo_selftest.py` | 实现自检（镜像值/ω 定义等），**可独立运行**：`python scripts\exp\pbo\pbo_selftest.py` |
| `pbo_fidelity.py` | 重建保真度（等权 vs 引擎落库） |
| `pbo_robust.py` | 稳健性（口径/子段数/成本敏感性） |
| `pbo_segcorr.py` | 分段相关性 |
| `pbo_tables.py` | 出表 |
| `pbo_winchk.py` | 数据窗敏感性（窗口终点扫描） |
| `pbo_probe.py` / `pbo_strata2.py` | 样本探查与分层统计 |

## 运行

```powershell
# 从仓库根运行；脚本内部用绝对路径定位仓库根与 .optim/ 输出目录
.\.venv\Scripts\python.exe scripts\exp\pbo\pbo_run.py
```

> 脚本默认读写 `.optim/`（开发期约定）。若该目录不存在，先 `mkdir .optim`，
> 或按需修改脚本顶部 `ROOT` / `OUT` 常量。归档时**未改动任何计算逻辑**，
> 仅修 lint（E402/E702/F841）并把 `perm_block` 的 docstring 更正为实际实现（见下）。

## ⚠️ 复现必读：三个冻结常量 + 一条被否掉的对照

1. **冻结常量**（写在 `pbo_results.json` 的 `config` 里，改数据前必须核对）：
   `window_end_iso = 2026-10-12T04:15:00`、`db_max_round_no = 2040`、`cost_runs = [0, 0.0004, 0.002]`、`S_list = [8,10,12,16]`。
   生产引擎会**持续写入** `data/trader.db` 与 `data/klines.db`（实测本任务期间 klines 尾部在动、round_no 也在涨）
   ⇒ 不冻结就复现不出同一结果（作者为此返工过一次：手工推算的毫秒常量差了 61 天）。
2. **"列标签置换"是空操作，已废弃**：PBO 只依赖「IS 最优列 + 该列 OOS 的相对秩」，
   整体列改名不改变任何统计量（实测 std=0.0000、与真实 PBO 逐位相同）。
   有效对照是 **逐列循环移位**（保留边际分布、打断时间对齐）——见 `pbo_cscv.shuffle_null_pbo`。
3. **不要用"PBO<0.2 就算过"当部署门**：生产成本口径下 PBO 会趋近 0，但那是**口径恒等式**
   （成本对每个配方是时间不变常数 ⇒ 任何子段排序都与全窗一致），测的是换手而非预测能力。
