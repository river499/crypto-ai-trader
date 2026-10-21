# AI 多模型档案（多供应商 · 按功能路由 · 失败回退）

> 2026-10 落地。此前只有**一套**全局 AI 配置（`ai_provider` / `ai_base_url` / `ai_api_key` / `ai_model`），
> `ai_model_map` 只能在同一端点上换模型名——无法同时保存"生产 DeepSeek / 本地 Ollama 兜底 /
> 便宜快模型跑轻任务"，供应商故障时也不会自动切换。现在补齐为**多档案 + 路由 + 回退 + 同题对比**。

代码：`ai/profile.py`（注册表与解析）、`ai/client.py`（调用链与回退）、
`web/api/ai.py`（`/api/ai/profiles*`、`/fallbacks`、`/routing`、`/compare`）、
`web/static/index.html`（设置 → AI 服务 →「多模型档案」面板）。

---

## 1. 数据布局（全部走 KV，不新增数据表）

| KV 键 | 内容 |
|---|---|
| `ai_models` | 档案表 `[{id,name,provider,base_url,model,enabled,note}]` —— **不含密钥** |
| `ai_key_<id>` | 每个档案自己的 API Key（Fernet 加密，`kv_set(is_secret=True)`） |
| `ai_active_model` | **当前档案** id（缺省/失效 → 内置 `default`） |
| `ai_fallback_models` | **回退顺序**（JSON list of id，按序尝试） |
| `ai_model_map` | **按功能路由**：`feature → 目标`（三种取值见下） |
| `ai_provider/ai_base_url/ai_model/ai_api_key` | 旧扁平配置 = 内置档案 **`default`**（零配置用户行为不变） |

密钥策略：档案未单独存 Key 时**回落到全局 `ai_api_key`**——一个 Key 用多家 OpenAI 兼容端点时无需重复录入。
接口只回 `has_key`（布尔）与全局 Key 掩码，**任何字段都不会回明文密钥**。

## 2. 路由取值（三种，向后兼容）

| 写法 | 含义 |
|---|---|
| `prod` | 该功能**整体**走 `prod` 档案（用它自己的端点/密钥/模型） |
| `prod:deepseek-reasoner` | 走 `prod` 档案 + 指定模型名 |
| `gpt-4o-mini` | **旧行为**：在**当前**档案上只换模型名（原 `ai_model_map` 语义） |

解析顺序：先整体命中档案 id → 再看 `<档案>:<模型>` → 否则当模型名。
路由指向**不存在**的档案时：运行时告警并回落当前档案；保存时（`sanitize_routing`）
纯字母裸串（如把 id 打错的 `ghost`）直接丢弃，含数字/连字符的模型名保留。

## 3. 调用链与失败回退

```
_load_config()  →  注册表（档案 + 当前 + 回退 + 路由）
        ↓
_call_configs(cfg, feature)  →  [主档案, 备用1, 备用2, ...]（去重、跳过停用、各带解析后的 Key）
        ↓
_post(): 依次尝试；**配置级失败**（无 Key / 4xx / 5xx / 网络 / 重试耗尽）→ 切下一个并 log.warning 留痕
```

- 同档案内的模型名路由**不**产生额外档案（不会为了换模型名而重试一遍）。
- 全部档案失败时抛最后一次错误（不静默降级）。
- 每次调用按档案累计统计（内存）：`calls / errors / last_ms / last_ok_at / last_error / last_model`，
  在档案表格里以「N次 · 失败M」徽标展示（悬停看最近错误）。

## 4. 同题多模型对比

`POST /api/ai/compare {prompt, feature?, profile_ids?}`：多个档案**并发**回答同一提示词，
返回各自 `ok / ms / model / content|error`，并给出成功数与最快档案。上限 6 个档案/次。
不传 `profile_ids` 时对比「当前档案 + 回退档案」。用途：挑"哪个模型适合干这件事"
（因子挖掘要发散、复盘要客观、策略设计要长输出）。

## 4.1 多模型投票/集成挖掘（因子实验室）

`POST /api/factors/mine` 新增可选 `profile_ids`（模型档案 id 列表）：

1. 各档案**并发**用同一 prompt（含登记表反馈/市场描述/现役因子）经 `chat_json_validated`
   生成候选（校验失败按档案独立重试，互不影响）；
2. **归一化去重**：等价书写（别名/空白/数字写法）合并为一条，`votes`=提出它的模型数；
3. **共识标注**：`votes≥2` 进入 `consensus`（多模型互不串通仍共同提出=更可信）；
4. 全部候选（含共识与单模型独有）**一并进入实验室 L0–L3 管线**作同一套分级判定。

客户端支持强制指定档案：`chat_json_validated(..., profile_id=pid)` → `chat_json` → `_post`
→ `_call_configs(profile_id=...)`（跳过按功能路由，单档案链）。

响应附带：`multi_model / n_models / per_model:[{profile_id,profile_name,n,error?}] /
consensus:[{name,votes,models}] / n_consensus`；登记表行持久化 `ai_votes` / `ai_models`，
前端在结果卡片（「共识×N」）与登记表（共识列，悬停看提出模型）展示。

故障隔离：单个档案失败只记 `per_model[i].error`，不拖垮整体；全部失败 → 400。
`profile_ids` 为空 = 原单模型路径（完全向后兼容）。

## 5. 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/ai/profiles` | 档案列表（掩码）+ 当前 + 回退 + 路由 + 功能清单 + 调用统计 |
| POST | `/api/ai/profiles` | 新增/更新档案（`api_key` 非空才覆盖；空=不变） |
| DELETE | `/api/ai/profiles/{pid}` | 删除（连带密钥、回退顺序、指向它的路由；`default` 不可删） |
| POST | `/api/ai/profiles/{pid}/activate` | 设为当前档案 |
| POST | `/api/ai/profiles/{pid}/test` | 用该档案测连接 |
| POST | `/api/ai/profiles/{pid}/models` | 用该档案的端点+Key 拉模型列表 |
| PUT | `/api/ai/fallbacks` | 设置回退顺序（剔除当前档案与停用档案） |
| PUT | `/api/ai/routing` | 设置按功能路由（校验功能名与目标） |
| POST | `/api/ai/compare` | 同题多模型对比 |

旧端点（`/api/ai/settings`、`/test`、`/models`）**保持原样**，仍维护内置 `default` 档案。

## 6. 安全与边界

- 档案名/备注/端点长度受限（40/120/300 字符），档案数上限 20（不含 `default`）。
- `ai_key_<id>` 删除档案时写空串（不是留孤儿密文）。
- 删除档案会清理 `ai_fallback_models` 与 `ai_model_map` 中指向它的项，避免悬空路由。
- 对比/测试接口**不落库**、不打印密钥；错误信息里只有 HTTP 状态与响应片段。
- 速率限制按事件循环隔离（沿用原实现），多档案共用同一条限速链。

## 7. 验证

`tests/test_ai_profiles.py`（20 项）：注册表兜底与脏数据清理、三种路由取值、
回退链顺序/去重/停用跳过、密钥隔离与全局回落、删除清理（密钥/回退/路由/当前档案）、
客户端链解析与旧行为回归、回退实际生效（首个档案失败 → 第二个成功且统计留痕）、
无 Key 时的如实报错、对比保留失败项、API 掩码不回明文、路由校验丢弃笔误、
端点 404/400 边界。

`tests/test_factor_lab_api.py`（多模型挖掘 4 项）：等价书写跨模型合并去重（votes=2 +
共识 1 条 + 登记表 ai_votes/ai_models）、单档案失败隔离（per_model 记 error）与全失败 400、
未知档案 400、`profile_ids` 为空 = 原单模型路径且每档案都收到自己的 profile_id（透传校验）。
