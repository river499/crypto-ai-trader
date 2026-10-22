# 限价单 maker 成交实测（2026-10-22）

## 问题

研究结论（`limit-at-levels.md`）：**限价挂单（挂支撑/阻力位）与市价收益无差异**
（胜 0 / 平 11 / 负 1，平均 −0.09pp）。限价单唯一的潜在优势是**省手续费**
（maker 0.02% vs taker 0.05%）。

但这个优势依赖一个**未被验证的前提**：

> 回测内核对限价单**直接按 maker 费率计费**（`backtest/_matching.py::_order_fee_rate`）
> —— 它**假定**限价单能挂上并以 maker 身份成交。

真实世界里，限价单必须**排进队列**才成交：价格不够贴近盘口就永远不成交，
成交的那部分才是 maker。

## 一、成交质量统计（回测口径，已交付）

`engine/fill_quality.py` + 回测 metrics 输出 `fill_quality`
（maker/taker 占比、限价成交比例均值、挂单超时率、理论省费）。

**实测结果（BTC/USDT 1h，ai_trader martin）**：

| 口径 | maker 占比 | 限价成交比例均值 | 挂单数 |
|---|---|---|---|
| 市价 | **0%**（12 笔全 taker） | — | 0 |
| 关键位限价 | **9%**（4 次挂单只成交 1 笔） | **0.63** | 4 |

⇒ **"限价省手续费"的前提比想象中脆弱**：多数限价单挂不上或只部分成交。
（⚠️ 这是**回测口径**——它衡量的是"内核的 partial 模型挂上去的概率"，不是真实排队。）

## 二、队列惩罚模型（新增，让回测不再"假装没有队列"）

回测的 partial 模型假设"价格碰到限价就成交"，**没有队列** ⇒ 高估限价单价值。
新增 `queue_penalty ∈ [0,1]`（**默认 0 = 不改变既有行为**）：

```python
# backtest/_matching.py::_limit_fill_ratio
queue_factor = 1.0 - qp * (1.0 - depth)   # depth = bar 内触价深度
fill_ratio = fill_ratio * max(0.0, queue_factor)
```

**实测效果（BTC/USDT 1h，关键位限价）**：

| queue_penalty | 限价成交比例 | 理论省费 | 总收益 |
|---|---|---|---|
| 0.0（默认） | 0.630 | 0.1517 | 0.85% |
| 0.3 | 0.560 | 0.1348 | 0.84% |
| 0.6 | 0.490 | 0.1180 | 0.83% |
| 1.0 | 0.397 | 0.0956 | 0.82% |

**结论（重要）**：即便把成交比例打到 0.397（比默认再少 37%），
**总收益几乎不变（0.85% → 0.82%）**。
⇒ 限价单的"省手续费"在收益层面**微不足道**，与"胜 0/平 11/负 1"的结论一致。
⇒ **`limit_at_levels` 保持默认关闭是正确的**，不应因为"能省手续费"就默认开启。

## 三、实测探针（testnet，已交付但**受网络阻塞**）

`engine/maker_probe.py` + `POST /api/exchanges/maker-probe`：

- 在 **testnet 沙箱**挂一张**远离盘口**的被动限价单
  （buy 挂 bid 下方 / sell 挂 ask 上方 ⇒ 不会立刻成交成 taker，真实模拟"排队"）；
- 轮询观察：是否成交、成交比例、成交价、手续费；
- **无论成功失败必撤单**（已成交的不撤——撤已成交单会报错）；
- `probe_maker_fill_rate()` 批量测多个价格档位 ⇒ 给出**各档成交率**。

**安全约束**（有测试锁住）：

- 请求模型**没有 `testnet` 字段**（`extra="forbid"`）⇒ **不存在打真单的入口**；
- 端点内 `testnet=True` 硬编码；
- 数量上限 0.01、观察时长上限 120s、offset 上限 0.2；
- 异常路径也必须撤单（`test_maker_probe.py::test_order_is_cancelled_even_when_exchange_errors_midway`）。

## 四、内置加速器：网络问题已解决（曾打通）

**2026-10-22 17:38 实测**：用项目内置的加速器
（`net/proxy_client.py` hysteria2 客户端）拉起本地 SOCKS5：

- **12/12 节点**全部能通过 SOCKS5 访问 `www.okx.com`；
- OKX API 正常返回 `{"code":"0","data":[{"ts":"1792661706531"}]}`；
- **实时行情取到**：BTC/USDT last=82517.8, bid=82517.8, ask=82676.0；
- ccxt 走代理链路验证通过（`socksProxy` 正确识别 `socks5h://`）。

**顺带修掉的坑**：`settings.resolved_proxy` 优先读 `data/proxy_config.json`
（前端选的节点），**其次才是 `.env` 的 `PROXY_URL`** ⇒ 只改 `.env` 完全不生效。
已写入正确槽位并保留 `bin/hy2_client_<port>.json` ⇒ 重启时
`web/main.py` 的 `rearm_local_proxy()` 能**自动恢复**（实测：杀掉进程后 rearm 成功拉起）。

## 五、当前的阻塞（外部线路，非代码问题）

18:38 起线路中断，诊断结果：

| 检查 | 结果 |
|---|---|
| 直连 `api.agnes-ai.cn` / `github.com` | ✅ 正常（46ms / 92ms） |
| 直连 `www.okx.com` / `www.binance.com` | ❌ Timeout |
| 直连机场节点 IP（TCP 443/50000/20000） | ❌ 全部 Timeout |
| hysteria 隧道 | ✅ 能连上节点，但隧道内 → okx 不通（`no connection is alive`） |

⇒ **本地网络对境外 IP 的整体阻断在生效**（国内服务正常、境外全断）。
代码侧已无可做；`schedule-2a000f8d` 每 17 分钟自动重试，线路恢复即自动执行实测。

### 附带解决的真问题：密钥与环境绑定

实测发现 **OKX 的 API Key 与所请求环境绑定**，实盘 key 跑 testnet 报
`APIKey does not match current environment` (50101)。此前项目只有**一套凭据槽**
⇒ 要做模拟盘实测就得**覆盖实盘 key**（危险且不便）。

已修：

- **独立模拟盘凭据槽**（`exchange_<ex>_testnet_*`）+ `POST /api/exchanges/testnet-credentials`；
  `maker-probe` / `contract-query` 在 testnet 时**优先用模拟盘槽**，不覆盖实盘；
- `exchange/key_env.py` **密钥环境自检** + `GET /api/exchanges/key-environment`
  （实测输出：`environment=live, live_ok=true, testnet_ok=false` + 明确提示）。

## 结论

1. 回测口径的成交质量**已可观测**，且立刻揭示"限价省费"的前提脆弱
   （maker 占比 9%、成交比例 0.63）。
2. 队列惩罚模型已落地：即便成交比例再降 37%，**总收益几乎不变**
   ⇒ 限价单的价值不在手续费，**保持默认关闭是对的**。
3. **实测探针已就绪**，但需线路恢复 + 一套 OKX 模拟盘 key 才能真正执行；
   在那之前，**不应**把"限价单更省手续费"写进任何策略默认值。
