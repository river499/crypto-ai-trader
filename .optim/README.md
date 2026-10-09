# `.optim/` 目录说明（本机诊断产物，已被 .gitignore 排除）

这个目录**不属于产品代码**，只放"一次性排查 / 实验 / 性能验证"的证据与脚本。
产品代码**没有运行期依赖**（只在注释里引用脚本名作为证据出处）。CI 只把它当**输出目录**
（`coverage_gate.json` / `coverage_html`）。

## 目录约定

| 目录 | 内容 | 可否清理 |
|---|---|---|
| `bughunt/` | 缺陷复现脚本与证据输出（`r2_*.py`、`r2_out_*.txt`、`prefix/postfix_tests.txt`） | 保留（报告引用） |
| `oneoff/` | 一次性探针/实验脚本（未被子报告或产品注释引用） | 可随时清理 |
| `perf/`(并入顶层) | 性能验证与等价性脚本（`verify_nnet_step_flat.py`、`verify_env_perf_identical.py`、`verify_agent_perf_identical.py`、`verify_gae_realistic.py`、`_perf_*.py`） | 保留（性能报告引用） |
| `archive/` | 更早轮次的探针与补丁脚本（historical） | 可清理（有 memory 记录） |
| `ui_check/`、`_shots/` | UI 截图与人工核对脚本 | 保留（报告引用截图） |
| `exp_training/`、`nn_research/`、`llm_hyp/` | 训练/因子/LLM 实验脚本与输出 | 可清理 |
| `echarts_custom/`、`kline5m/`、`kline1h_taker/`、`funding/`、`onchain/`、`perp/`、`dvol/` | 构建缓存与行情数据转储 | 数据按需保留 |
| `head_*.py`、`head/`、`backup*/` | 做 A/B 时临时拷出的 HEAD 版本或备份 | **用完即删** |

## 2026-10 整理记录

- **删除浏览器 profile 垃圾**：`echarts_custom/_udd_*`、`ui_check/_udd_*` 等 30 个
  Chromium/Edge 用户数据目录（无头截图留下的 `LOG.old`/`Bookmarks.bak`/缓存），
  共 **691 MB / 14,095 个文件**（1010.7 MB → 319.5 MB）。
- **归入 `oneoff/`**：顶层 279 个散落 `.py` 中**未被任何已跟踪文件引用**的 **234 个**
  （被 `docs/`、`.workbuddy/memory/` 或产品注释引用的 45 个保留原位，避免文档引用失效）。
- **删除**：`__pycache__/`、A/B 临时副本（`head/`、`backup_r2/`）。

## 维护规矩（避免再次膨胀）

1. 新脚本一律**带前缀放进子目录**（`bughunt/`、`oneoff/`、`perf/`），不要堆在 `.optim/` 顶层。
2. 无头浏览器一律用 `--user-data-dir` 指向**系统临时目录**，不要落在仓库里。
3. 做 A/B 需要临时拷出 HEAD 版本时：先备份、用完删除，并按哈希校验还原（见
   `docs/全量bug搜查修复报告-2026-10-09.md` §九的两次操作事故记录）。
