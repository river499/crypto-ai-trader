"""决定性实验的数据探路（只读、不落库）：本地 15m 覆盖 + 交易所是否可回填 + 原生 4h 交叉验证。

输出：
  * 本地 klines.db BTC/USDT 15m 的根数/起止；
  * 一次 `_fetch_binance_public` 探活（15m 与 4h 各一小批，带超时）；
  * 若可达：可回填到多早（向前翻页 2 页试），以及原生 4h 能覆盖到多早。
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "exp"))

from backtest import kline_store                              # noqa: E402
from backtest.data_loader import _fetch_binance_public        # noqa: E402

OUT = ROOT / ".optim" / "_de4h_data_probe.txt"
L = []


def say(s=""):
    print(s)
    L.append(str(s))


async def main() -> None:
    local = kline_store.load_df("binance", "BTC/USDT", "15m", 0)
    say(f"[local] 15m 根数={len(local)} 起={local.index[0]} 止={local.index[-1]}")
    say(f"[local] 折合 4h ≈ {len(local) / 16:.1f} 根")
    # 探活：拉本地起点之前的一小批 15m（向前翻页）
    end_ms = int(local.index[0].timestamp() * 1000) - 1
    try:
        batch = await asyncio.wait_for(
            _fetch_binance_public("BTC/USDT", "15m", None, 1000, end_ms=end_ms), 20)
    except Exception as e:  # noqa: BLE001
        say(f"[net] 15m 拉取失败/超时: {type(e).__name__}: {e}")
        batch = None
    if batch:
        say(f"[net] 15m OK：{len(batch)} 根，最早={batch[0][0]} 最晚={batch[-1][0]}")
        say(f"[net] 最早时间 = {__import__('pandas').to_datetime(batch[0][0], unit='ms', utc=True)}")
        # 再向前一页，看还能回溯多少
        try:
            older = await asyncio.wait_for(
                _fetch_binance_public("BTC/USDT", "15m", None, 1000,
                                      end_ms=int(batch[0][0]) - 1), 20)
            if older:
                say(f"[net] 再向前 1000 根 OK，最早="
                    f"{__import__('pandas').to_datetime(older[0][0], unit='ms', utc=True)}")
        except Exception as e:  # noqa: BLE001
            say(f"[net] 向前翻页失败: {type(e).__name__}: {e}")
    else:
        say("[net] 15m 不可达（无网络/被限流）")
    # 原生 4h 交叉验证可用性
    try:
        nat = await asyncio.wait_for(
            _fetch_binance_public("BTC/USDT", "4h", None, 1000,
                                  end_ms=int(local.index[-1].timestamp() * 1000)), 20)
    except Exception as e:  # noqa: BLE001
        say(f"[net] 原生 4h 拉取失败/超时: {type(e).__name__}: {e}")
        nat = None
    if nat:
        say(f"[net] 原生 4h OK：{len(nat)} 根，最早={nat[0][0]} 最晚={nat[-1][0]}")
    else:
        say("[net] 原生 4h 不可达（交叉验证将只能自证：行数/等距/桶完整/抽样逐位）")
    OUT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
