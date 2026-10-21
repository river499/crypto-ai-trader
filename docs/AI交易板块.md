# AI 交易板块（2026-10-19）

> 入口：前端「AI 交易」标签页；后端 `web/api/ai_trading.py`；策略 `strategies/ai_trading.py`。
> 一句话：**AI 负责选模式/调参数/风控覆盖，执行走确定性策略** —— 因此可回测、可复现、可被统一风控约束。

## 一、四套策略 + 一个总控

| 策略 | 名称 | 适用 | 核心机制 | 防抗单设计 |
|---|---|---|---|---|
| 轻度进取型 | `ai_light` | 震荡 | 区间内按档距分批建仓（多空对称），默认止盈分批平仓 | 区间**破位动态止损**一次性离场；建仓时锚点绝不下移 |
| 趋势 AI | `ai_trend` | 趋势 | 均线多头 + 趋势强度 (MA快−MA慢)/ATR + 价格在快线上方；浮盈金字塔 | ATR **吊灯追踪止损**只上移；强反转才离场 + 平仓冷却 |
| 网格 AI | `ai_grid` | 震荡/网格 | ATR 自适应间距 + 越跌买得越少（库存感知） | **破位/回撤双动态止损**：触发即离场并重置网格（原版网格无止损、越跌越买） |
| AI 马丁 | `ai_martin` | 超卖反弹 | RSI 超卖分批倍投（默认 1.3×/2 次，偏保守） | 三道刹车：强逆势禁加仓、总敞口上限、**自首单回撤熔断** |
| AI 总控 | `ai_trader` | 全自动 | 按趋势强度/带宽自动切换四者（仅空仓切换） | 继承子策略止损；AI 可锁定单一模式 |

所有策略实现 `protective_levels()`：把动态止损交给撮合内核做**盘中触价**成交，回测与实盘止损同口径。

## 二、真实历史行情验证（本地 K 线 3000 根，fee 0.1% + 滑点 0.05%）

| 策略 | BTC 1h | BTC 15m | ETH 1h | ETH 15m | 为正 |
|---|---|---|---|---|---|
| `ai_light` | +0.53% (0.80) | +0.30% (0.18) | +1.05% (0.40) | −0.76% (1.33) | 3/4 |
| `ai_trend` | +1.48% (3.28) | −0.93% (1.93) | −0.55% (3.30) | −0.11% (1.77) | 1/4 |
| `ai_grid` | +0.99% (0.38) | +0.46% (0.33) | +0.15% (1.15) | +0.32% (0.33) | **4/4** |
| `ai_martin` | +2.54% (0.95) | −0.13% (1.22) | +2.01% (1.49) | −0.59% (1.95) | 2/4 |
| **`ai_trader`** | **+4.45% (2.43)** | **+0.71% (1.14)** | **+1.03% (2.87)** | **+0.15% (2.62)** | **4/4** |
| `grid`（原版） | +0.04% | 0.00% | 0.00% | 0.00% | ≈0（无止损） |

括号内为最大回撤。复现：
```
.venv\Scripts\python.exe .optim\ai_trading_backtest.py     # 全表
.venv\Scripts\python.exe .optim\ai_trading_sweep.py        # 参数扫描（选默认值）
```
**结论**：`ai_trader`（自动总控）与 `ai_grid` 在四个数据集上全部为正、回撤 <2.9%；原版网格四组≈0 且无止损（抗单风险）。
收益量级为"125 天 / 1h 周期"的保守结果，不构成收益承诺。

## 三、API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/ai-trading/catalog` | 5 个策略的标题/卖点/风险提示/默认参数/schema |
| GET | `/api/ai-trading/state` | 接管开关状态、当前策略与参数、引擎是否运行 |
| POST | `/api/ai-trading/takeover` | `{enabled, mode}` 开/关 AI 接管（开启即切 `ai_trader` 并落 KV，重启仍生效） |
| POST | `/api/ai-trading/backtest` | `{name,symbol,timeframe,limit,start_cash,params}` 用真实 K 线模拟，返回 metrics + 净值曲线 |
| POST | `/api/ai-trading/decide` | `{dry_run}`：AI 分析→选模式→（可应用）；AI 不可用时**确定性降级**并在 `degraded` 字段明示 |

策略选择/参数热更复用既有 `POST /api/trading/strategies/select`、`PUT /api/trading/strategies/params`。

## 四、盘中使用

1. 前端「AI 交易」→ 选卡片「启用」，或打开「AI 全权接管」选模式；
2. 「真实历史行情模拟」先在目标标的/周期上验证；
3. 「让 AI 决策」预览模式选择，确认后「决策并应用」；
4. 每次决策留痕在 KV `ai_trading_state.last_decision`。

## 五、已知边界（诚实声明）

1. `ai_trader` 的 auto 切换是**确定性规则**（趋势强度/带宽），不是 LLM 逐笔决策；LLM 参与的是 `/decide` 的模式选择与参数建议。
2. `ai_trend` 在 15m 与 ETH 上仍偏弱（胜率低），建议 1h 以上使用。
3. 动态止损依赖撮合内核消费 `protective_levels()`；实盘侧由引擎的 protective stop 服务端兜底，两条路径都走触价成交。
4. 训练标的池（`engine_symbols`）与实盘标的无关；实盘启动可能把训练池写窄，测试前请确认 `config/config.yaml`。

## 六、回滚

- 移除注册：删 `strategies/__init__.py` 中 5 行注册即可（策略文件保留）。
- 移除 API：`web/main.py` 的 include_router 去掉 `ai_trading_router`。
- 前端：`web/static/index.html` 中删除「AI 交易」标签页与相关方法后重新 `python scripts/build_frontend.py`。
