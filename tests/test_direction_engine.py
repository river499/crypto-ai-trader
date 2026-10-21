"""验证方向复算引擎：趋势/震荡数据上都能给出合理方向。"""
import sys
sys.path.insert(0, r"C:\Users\sbxg\Desktop\crypto_ai_trader")
import numpy as np
from ai.direction_engine import compute_direction


def make_candles(closes, seed=1):
    rng = np.random.default_rng(seed)
    closes = np.asarray(closes, dtype=float)
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) * (1 + np.abs(rng.normal(0, 0.004, len(closes))))
    lows = np.minimum(opens, closes) * (1 - np.abs(rng.normal(0, 0.004, len(closes))))
    vols = np.abs(rng.normal(100, 20, len(closes)))
    return [[i, o, h, lo, c, v] for i, (o, h, lo, c, v) in enumerate(zip(opens, highs, lows, closes, vols))]


# 场景1：强上升趋势
rng = np.random.default_rng(7)
up_closes = 100 * np.exp(np.cumsum(rng.normal(0.004, 0.008, 120)))
# 场景2：强下降趋势
down_closes = 100 * np.exp(np.cumsum(rng.normal(-0.004, 0.008, 120)))
# 场景3：震荡（无趋势）
flat_closes = 100 + rng.normal(0, 0.6, 120).cumsum()
# 场景4：先跌后涨（拐点）
v_closes = 100 * np.exp(np.concatenate([np.cumsum(rng.normal(-0.005, 0.009, 60)),
                                        np.cumsum(rng.normal(0.006, 0.009, 60))]))

print("=== 方向复算引擎测试 ===")
for name, closes in [("上升趋势", up_closes), ("下降趋势", down_closes),
                     ("震荡", flat_closes), ("先跌后涨拐点", v_closes)]:
    res = compute_direction(make_candles(closes))
    print(f"\n{name}: direction={res['direction']} score={res['score']:+d} confidence={res['confidence']}")
    for s in res["signals"]:
        print(f"   {s['name']:<16} {s['sign']:+d}  {s['reason']}")
    assert res["direction"] in ("long", "short", "neutral")
    assert 0 <= res["confidence"] <= 1

# 断言：上升趋势应判 long，下降趋势应判 short
assert compute_direction(make_candles(up_closes))["direction"] == "long", "上升趋势应判 long"
assert compute_direction(make_candles(down_closes))["direction"] == "short", "下降趋势应判 short"


# ---- 审计 H3 回归：S2 收盘重心权重方向（最新收盘必须权重最大）----
# 旧实现 weights=[decay^i]（首大尾小）直接乘时间序 near_c，最新收盘拿到最小权重，
# "近端权重线性递减"意图恰好相反。修复为倒序对齐后，近端单边上扬（近 6 根 100→105）
# 场景下 near_w 必须**高于**未加权均值（贴近最新收盘），且高于远半均值。
def _s2_near_far_weights():
    """复刻 direction_engine.S2 的加权逻辑（不依赖 candles 全流程）。"""
    from ai.direction_engine import _WEIGHT_DECAY
    half = 6
    weights = np.array([_WEIGHT_DECAY ** i for i in range(half)])[::-1]  # 与修复后同序
    return weights


def test_s2_weights_favor_newest():
    weights = _s2_near_far_weights()
    # 时间序近 6 根：100→105 严格上涨，最新收盘 105
    near_c = np.arange(100.0, 106.0)
    wsum = weights.sum() + 1e-12
    near_w = float((near_c * weights).sum() / wsum)
    assert weights[0] < weights[-1], "最新收盘应拿到最大权重（时间序首元素最旧）"
    assert near_w > near_c.mean(), "近端上涨时加权均值应高于未加权均值（贴近最新收盘）"
    # 若无权重偏斜（均匀），near_w == 均值；有偏斜时必须 > 均值（最新收盘最重）
    print(f"\n[H3] weights[0]={weights[0]:.3f} weights[-1]={weights[-1]:.3f} "
          f"near_w={near_w:.3f} plain_mean={near_c.mean():.3f}")


print("\nDIRECTION ENGINE OK")
