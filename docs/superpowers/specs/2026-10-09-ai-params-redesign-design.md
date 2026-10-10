# AI 参数设置重设计（阶段一：UI 重设计 + 清单精简 + 默认值校准）

日期：2026-10-09
状态：阶段一已实施（见 docs/superpowers/plans/2026-10-09-ai-params-redesign.md）

## 背景与问题

`config/settings.py` 现有 **71 个 `evolve_*` 参数**，是历轮实验（fitness 口径、
种群、课程学习、walk-forward、GAP-01、长窗回放等）层叠积累的产物。用户痛点
（五选全中）：
1. 参数太多太乱——71 个平铺，很多是历史实验残留，不知道改哪个；
2. 默认值不合理——部分默认值非最优或互相矛盾（费用/训练量不匹配）；
3. 命名/分组不直观——`drlCfg.episodes`/`backbone` 等看不懂影响什么；
4. 参数耦合不清——改一个连带影响别的，界面无提示；
5. UI 展示问题——输入框平铺，无分层/折叠/推荐值。

## 范围（分两步，本次只做阶段一）

- **阶段一（本次）**：参数注册表 + UI 重设计 + 清单精简 + 默认值校准（引擎行为不变）
- **阶段二（后续单独工程）**：基于注册表做字段级全量重命名（`evolve_*` → 分组前缀）
  + 配置迁移映射（旧 config.yaml 兼容）

## 架构

### 1. 参数注册表（新增 `config/ai_params.py`）

声明式单点真源，替代散落的硬编码说明。结构：

```python
AI_PARAM_GROUPS = {
    "factor": {
        "label": "因子挖掘", "icon": "🧬",
        "params": {
            "evolve_factor_miner_episodes": {
                "label": "每轮训练轮数",
                "desc": "每轮进化训练的回合数；越大越稳但越慢",
                "type": "int", "min": 1, "max": 512,
                "recommended": 8, "recommended_note": "★ 已实测（连续训练取小值）",
                "core": True,
                "depends": "evolve_train_time_budget: 训练预算需 ≥ 轮数×单轮耗时",
            },
            ...
        },
    },
    "strategy": {"label": "策略DRL", ...},
    "evolve": {"label": "进化引擎", ...},
    "risk": {"label": "风控", ...},
    "advanced": {"label": "高级", ...},
}
```

每个参数：中文标签、一句话说明、类型、取值范围、推荐值（含校准依据标注）、
是否核心（核心≈10 个默认展开）、依赖提示（改 A 影响 B）。

### 2. UI 重设计（`web/static/index.html` AI 配置面板）

- 按系统分组 5 个折叠卡片（因子/策略/进化/风控/高级）；
- 核心参数默认展开，高级参数默认折叠；
- 每参数：中文标签 + 一句话说明（title/tooltip）+ 推荐值标记（★=已实测校准）；
- 耦合参数在说明中显示"依赖提示"；
- 数据源：后端 `/api/evolve/config` 返回注册表元数据（前端不硬编码 71 个字段）。

### 3. 清单精简

- **归档（不删除，保持引擎行为）**：纯观测类参数（walkforward/gap01/longwindow
  系列）归入"高级"组默认折叠——它们是验证观测项，非用户日常操作项；
- 引擎读取逻辑不动，仅 UI 层级/分组变化。

### 4. 默认值校准（只改有实验证据的）

基于本会话及历史已验证结论：
- 费率：OKX 现货 mk0.08%/tk0.1%、合约 mk0.02%/tk0.05%（已入库 settings）
- `evolve_factor_miner_fitness_mode="net"`（已是最优，成本对齐修复结论）
- `evolve_factor_miner_cost_per_turn=0.002`（0.1%×2，已校准）
- episodes 训练量（DRL 8→128 已有曲线证据，默认 128 合理）
- 杠杆相关默认（leverage=1 现货、contract_short=False）保持

**原则**：只改"有证据"的默认；无证据的保持现状，不做无据猜测。所有校准
在注册表 `recommended_note` 注明依据。

## 数据流

```
config/ai_params.py (注册表元数据)
        │
        ▼
web/api/evolve.py GET /config ──► 元数据 + 当前值
        │
        ▼
index.html AI 面板（分组渲染/折叠/推荐值/依赖提示）
        │
        ▼
POST /config（沿用现有 apply_config，行为不变）
```

## 错误处理

- 注册表完整性校验（测试）：每参数必须有中文标签/说明/类型/范围，缺失即测试失败；
- UI 渲染不因元数据缺失崩溃（缺字段显示参数名兜底）；
- 配置 API 往返兼容：GET 元数据 + POST 改值不破坏现有保存路径。

## 测试

1. `tests/test_ai_params_registry.py`：注册表覆盖 71 个 settings 字段、每参数
   元数据完整、核心参数数量 ≤12、分组无遗漏；
2. `tests/test_ai_params_api.py`：GET /config 返回注册表结构 + 当前值；
   POST 保存后 GET 回读一致（沿用 apply_config 链路）；
3. UI 冒烟：index.html AI 面板渲染 5 组、核心展开/高级折叠、无 JS 错误
   （node 模板检查 + 手动核对）。

## 边界与风险

- **不做**：引擎读取逻辑改动（只动 UI 层/注册表）、字段重命名（阶段二）、
  删除观测参数（只归档折叠）；
- 并行会话 WIP 风险：index.html/web/api/evolve.py 可能被并行会话同时改，
  提交时只 add 自己的文件 + 独立 lint/测试；
- 默认值校准范围克制：无证据不动。

## 阶段二预留（本次不实施）

基于注册表的 `evolve_* → 分组前缀` 重命名 + config.yaml 迁移映射 + 全链路
引用更新。单独 spec/plan/implementation 周期。
