"""占用优化专项回归测试：BLAS/OMP 线程上限 + 备份保留期清理增强。"""
import importlib.util
import time
from pathlib import Path

import pytest

from core.runtime_tuning import _resolve_threads, freeze_gc, install_thread_limits

# ---------------- 线程上限 ----------------

def test_default_threads_capped_at_four():
    """默认 min(4, 核数)：16 核机器给 4（实测小矩阵仅慢 6%，让出 12 核给交易循环）。"""
    assert _resolve_threads({}) == min(4, __import__("os").cpu_count() or 1)


def test_env_override_and_invalid_fallback():
    assert _resolve_threads({"CAT_BLAS_THREADS": "8"}) == 8
    assert _resolve_threads({"CAT_BLAS_THREADS": "0"}) == min(4, __import__("os").cpu_count() or 1)
    assert _resolve_threads({"CAT_BLAS_THREADS": "abc"}) == min(4, __import__("os").cpu_count() or 1)


def test_install_sets_all_vars_and_keeps_existing():
    env = {"OPENBLAS_NUM_THREADS": "12"}   # 用户显式设置：不得覆盖
    n = install_thread_limits(env)
    assert env["OPENBLAS_NUM_THREADS"] == "12"
    assert env["OMP_NUM_THREADS"] == str(n) == "4"
    assert env["MKL_NUM_THREADS"] == "4" and env["NUMEXPR_NUM_THREADS"] == "4"
    # 幂等：再调一次不改变
    assert install_thread_limits(env) == n
    assert env["OMP_NUM_THREADS"] == "4"


# ---------------- 备份保留期清理 ----------------

def _load_db_backup():
    spec = importlib.util.spec_from_file_location(
        "db_backup_mod", Path(__file__).resolve().parent.parent / "scripts" / "db_backup.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def backup_dir(tmp_path, monkeypatch):
    mod = _load_db_backup()
    monkeypatch.setattr(mod, "BACKUP_DIR", tmp_path)
    return mod, tmp_path


def _touch(p: Path, age_days: float) -> None:
    p.write_bytes(b"x")
    ts = time.time() - age_days * 86400
    import os
    os.utime(p, (ts, ts))


def test_clean_old_removes_expired_with_companions(backup_dir):
    mod, d = backup_dir
    _touch(d / "klines_old.db", 10)
    _touch(d / "klines_old.db-wal", 10)
    _touch(d / "klines_old.db-shm", 10)
    _touch(d / "klines_new.db", 1)
    _touch(d / "klines_new.db-wal", 1)
    removed = mod.clean_old(keep_days=7)
    assert "klines_old.db" in removed
    assert "klines_old.db-wal" in removed and "klines_old.db-shm" in removed
    assert not (d / "klines_old.db").exists()
    assert (d / "klines_new.db").exists() and (d / "klines_new.db-wal").exists()


def test_clean_old_prunes_orphan_companions_and_verify_leftovers(backup_dir):
    """无主 -wal/-shm（备份早已删除）与遗留 _verify_* 临时库（超期）一并回收。"""
    mod, d = backup_dir
    _touch(d / "klines_gone.db-wal", 30)      # 同名 .db 不存在
    _touch(d / "klines_gone.db-shm", 30)
    _touch(d / "_verify_trader.db", 30)
    _touch(d / "_verify_trader.db-wal", 30)
    removed = mod.clean_old(keep_days=7)
    assert set(removed) >= {"klines_gone.db-wal", "klines_gone.db-shm",
                            "_verify_trader.db", "_verify_trader.db-wal"}
    assert not any(d.iterdir())


def test_clean_old_dry_run_keeps_files(backup_dir):
    mod, d = backup_dir
    _touch(d / "klines_old.db", 10)
    removed = mod.clean_old(keep_days=7, dry_run=True)
    assert "klines_old.db" in removed
    assert (d / "klines_old.db").exists()      # dry_run 不删


# ---------------- GC 冻结（启动预热后缩小扫描集合） ----------------

def test_freeze_gc_moves_objects_to_permanent_generation():
    """freeze_gc 后永久代对象数 > 0（长生命周期对象退出 GC 扫描）。

    2026-10-21 治理修：原实现依赖"调用瞬间进程里恰好有可跟踪对象"——
    在干净进程或特定执行顺序下 `gc.get_freeze_count()` 合法地就是 0
    （与本函数正确性无关），使本测试成为全量门禁里唯一的随机红点
    （连续多轮全量回归中约 2/3 通过）。现在先显式制造一批可跟踪对象，
    断言与运行顺序、进程状态无关。
    """
    import gc
    # 2026-10-21 治理修（第二版）：跨文件状态污染才是真凶——前序测试可能已 free/unfreeze
    # 过 GC，导致 freeze 计数在两次调用之间变化。**从已知状态开始**跑，彻底隔离。
    gc.enable()
    gc.collect()
    gc.unfreeze()
    assert gc.get_freeze_count() == 0, "unfreeze 后冻结数应归零（若不为 0，说明解释器状态异常）"
    payload = [[i] for i in range(2000)]      # 保证有可跟踪（容器）对象
    frozen = freeze_gc()
    assert gc.get_freeze_count() == frozen, (
        f"返回值应与 GC 实际冻结数一致：frozen={frozen} actual={gc.get_freeze_count()}")
    assert frozen > 0, f"存在可跟踪对象时，freeze 后永久代数必须 > 0（实测 {frozen}）"
    assert len(payload) == 2000               # 防止被优化掉
