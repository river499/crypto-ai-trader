"""运行时资源调节（启动最早期调用，须早于 numpy 导入）。

背景（2026-10 占用优化专项）：程序此前不限制 BLAS/OMP 线程数——numpy 会按逻辑核数
开线程（本机 16 核实测：默认 16 线程）。训练/因子计算期间这些线程与 asyncio 交易循环
抢 CPU，造成行情处理与风控检查的抖动。

实测（16 核，程序典型负载：300×(8×64² 小矩阵乘 + 2048×128@128×64)）：
    默认 16 线程：0.132s ；限 4 线程：0.140s（+6%）；限 1 线程：0.280s（+112%）
    ＞大矩阵（800²×20 次）：0.092s / 0.103s(+12%) / 0.339s(+268%)
即成对取舍：限 4 牺牲约 6~12% 的纯 BLAS 吞吐，把 12 个核让给交易主循环与其他管线，
对本程序（大量小矩阵、极小网络）是净收益；仍可用环境变量按机器调整。

用法：在入口模块**最顶部**（任何 numpy 相关 import 之前）调用 install_thread_limits()。
"""
import os
from collections.abc import MutableMapping

# BLAS/OMP 家族：numpy(OpenBLAS/MKL)、numexpr、numba 各读各的变量
_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")
_DEFAULT_THREADS = 4


def _resolve_threads(env: MutableMapping[str, str] | None = None) -> int:
    """解析目标线程数：CAT_BLAS_THREADS > 默认 min(4, cpu)。非法值回退默认。"""
    e = os.environ if env is None else env
    raw = (e.get("CAT_BLAS_THREADS") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    cpu = os.cpu_count() or 1
    return max(1, min(_DEFAULT_THREADS, cpu))


def install_thread_limits(env: MutableMapping[str, str] | None = None) -> int:
    """设置 BLAS/OMP 线程上限（已显式设置的环境变量不覆盖），返回生效线程数。

    幂等：重复调用只补未设置的变量。必须在 numpy 首次导入前执行才生效。
    """
    e = os.environ if env is None else env
    threads = str(_resolve_threads(e))
    for var in _THREAD_ENV_VARS:
        if not (e.get(var) or "").strip():
            e[var] = threads
    return int(threads)


def freeze_gc() -> int:
    """把启动期长生命周期对象移入 GC 永久代（返回冻结对象数）。

    长时间运行的服务（本程序：常驻 Web + 引擎 + 进化训练线程）每次分代回收都要扫描
    存活对象；启动预热完成后调用 gc.freeze() 可让这些**永不回收**的对象退出扫描集合，
    降低 GC 停顿与 CPU 占用。对象仍由引用计数负责释放（freeze 只影响循环回收扫描）。
    异常自吞（GC 行为属优化项，不应影响启动）。
    """
    try:
        import gc
        gc.collect()          # 先清理启动期垃圾，避免把垃圾一起冻结
        gc.freeze()
        return int(gc.get_freeze_count())
    except Exception:  # noqa: BLE001
        return 0
