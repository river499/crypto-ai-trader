# 限价单 maker 成交实测（2026-10-22）

## 问题

研究结论（`limit-at-levels.md`）：**限价挂单（挂支撑/阻力位）与市价收益无差异**
（胜 0 / 平 11 / 负 1，平均 −0.09pp）。限价单唯一的潜在优势是**省手续费**
（maker 0.02% vs taker 0.05%）。

但这个优势依赖一个**未被验证的前提**：

> 回测内核对限价单**直接按 maker 费率计费**（`backtest/_matching.py::_order_fee_rate`）
> —— 它**假定**限价单能挂上并以 maker 身份成交。

真实世界里，限价单必须**排进队列**才成交：价格不够贴近盘口就永远不成交，
成交的那部分才是 maker。⇒ 需要**实测**。

## 本次交付

### 1. 成交质量统计（回测口径可观测）

`engine/fill_quality.py` + 回测 metrics 输出 `fill_quality`：

| 字段 | 含义 |
|---|---|
| `maker_fills` / `taker_fills` | 成交笔数（按订单类型） |
| `maker_share` | maker 占比 |
| `limit_orders` / `limit_expire_rate` | 挂单数 / 挂单超时率 |
| `limit_fill_ratio_avg` | 限价单平均成交比例（partial 模型下 <1 = 部分成交） |
| `maker_fee_saved` | 按 taker−maker 费率差估算的**理论**节省 |

**实测结果（BTC/USDT 1h，ai_trader martin）**：

| 口径 | maker 占比 | 限价成交比例均值 | 挂单数 |
|---|---|---|---|
| 市价 | **0%**（12 笔全 taker） | — | 0 |
| 关键位限价 | **9%**（4 次挂单只成交 1 笔） | **0.63** | 4 |

⇒ **"限价省手续费"的前提比想象中脆弱**：多数限价单挂不上或只部分成交。
（⚠️ 这是**回测口径**——它衡量的是"内核的 partial 模型挂上去的概率"，
不是真实排队。）

### 2. maker 成交实测探针（testnet）

`engine/maker_probe.py` + `POST /api/exchanges/maker-probe`：

- 在 **testnet 沙箱**挂一张**远离盘口**的被动限价单
  （buy 挂 bid 下方 / sell 挂 ask 上方 ⇒ 不会立刻成交成 taker，模拟"排队"）；
- 轮询观察：是否成交、成交比例、成交价、手续费；
- **无论成功失败必撤单**（已成交的不撤——撤已成交单会报错）；
- `probe_maker_fill_rate()` 批量测多个价格档位 ⇒ 给出**各档成交率**。

**安全约束**（有测试锁住）：

- 请求模型**没有 `testnet` 字段**（`extra="forbid"`）⇒ **不存在**打真单的入口；
- 端点内 `testnet=True` 硬编码；
- 数量上限 0.01、观察时长上限 120s、offset 上限 0.2；
- 异常路径也必须撤单（`test_maker_probe.py::test_order_is_cancelled_even_when_exchange_errors_midway`）。

## 当前阻塞：网络

实测跑不通，原因是**网络环境**，不是代码：

| 目标 | 直连 | 代理 |
|---|---|---|
| github.com:443 | ✅ | — |
| api.agnes-ai.cn:443 | ✅ | — |
| **www.okx.com:443** | ❌ Timeout | ❌ |
| **www.binance.com:443** | ❌ Timeout | ❌ |

本地代理 `127.0.0.1:7890`（`.env` 的 `PROXY_URL`）**未监听**；
`hysteria` 在 7893 监听但**握手被重置**（WinError 10054）。

**凭据是齐的**：DB 的 KV 里 `exchange_okx_api_key/secret/password` **均已配置**。
⇒ 网络一恢复即可直接跑：

```bash
.venv/Scripts/python .optim/testnet_readonly_check.py      # 只读连通性
curl -X POST http://127.0.0.1:8000/api/exchanges/maker-probe \
  -H "X-API-Token: $(cat data/api_token.txt)" \
  -H "Content-Type: application/json" \
  -d '{"exchange":"okx","symbol":"BTC/USDT","side":"buy","offset_pct":0.005,"wait_sec":20,"amount":0.0001}'
```

## 结论

1. 回测口径的成交质量**已可观测**，并且立刻揭示"限价省费"的前提脆弱
   （maker 占比 9%、成交比例 0.63）。
2. **实测探针已就绪**，但当前**无法执行**（交易所域名不可达）——
   这是环境问题，不是实现问题；恢复网络后即可获得真实 maker 成交率。
3. 在拿到实测值之前，**不应**把"限价单更省手续费"当作既得结论写进策略默认值。
