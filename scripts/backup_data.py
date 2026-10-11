"""数据与模型本地快照：SQLite 一致性快照 + 模型/报告增量镜像。

为什么不用拷文件：应用运行中 `trader.db` / `klines.db` 有活跃 WAL（实测 WAL 达 4MB），
直接 copy 会得到**撕裂副本**（缺最新事务或页损坏）。这里对每个 .db 走 SQLite backup API
（在线一致性快照，自动含已提交的 WAL 内容），并在拷完后对副本做 integrity_check 与
关键表行数核对；其余文件（模型/报告/截图）按 (size, mtime) 增量镜像。

默认排除：logs/（体积大、可再生）、backups/（本身就是备份）、models_tmp/、*.db-wal/*.db-shm。

用法：
    python scripts/backup_data.py                 # 增量快照到默认目标
    python scripts/backup_data.py --dry-run       # 只报告将要做什么
    python scripts/backup_data.py --dest D:\\bak  # 指定目标（换盘）
    python scripts/backup_data.py --include-logs  # 连 logs/ 一起镜像
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data"
DEFAULT_DEST = ROOT.parent / "crypto_ai_trader_data_backup"

# 排除目录（相对 data/）：体积大或可再生/本身即备份
EXCLUDE_DIRS = {"logs", "backups", "models_tmp", "__pycache__"}
# 排除文件后缀/名：SQLite 侧文件由备份 API 合并进主库，不得单独镜像
EXCLUDE_GLOBS = ("*.db-wal", "*.db-shm", "*.db-journal", "*.tmp")

# 快照后做完整性核对的关键表（存在则查）
CHECK_TABLES = ("evolve_rounds", "trades", "klines", "kv_store")


def _sha256(p: Path, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def _src_state(db: Path) -> dict:
    """源库状态指纹：主库 + WAL/SHM 的 (size, mtime)。用于判断"值不值得重做快照"。"""
    out: dict = {}
    for p in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm")):
        if p.exists():
            st = p.stat()
            out[p.name] = [st.st_size, int(st.st_mtime)]
    return out


def snapshot_db(src_db: Path, dst_db: Path, dry: bool, prev: dict | None = None) -> dict:
    """SQLite 在线一致性快照 + 校验。返回记录。

    前置短路：源库（含 WAL/SHM）的 (size, mtime) 与上次清单完全一致且目标存在 ⇒ 跳过。
    没有这道判断，klines.db（58MB）每次都会整份重做，而它多数时间并无新数据。
    """
    rec: dict = {"file": src_db.name, "kind": "sqlite", "src_bytes": src_db.stat().st_size}
    state = _src_state(src_db)
    rec["src_state"] = state
    if (not dry and dst_db.exists() and prev
            and prev.get("action") == "snapshot" and prev.get("src_state") == state):
        rec["action"] = "skip-unchanged"
        rec["table_rows"] = prev.get("table_rows")
        rec["integrity_check"] = prev.get("integrity_check")
        rec["sha256"] = prev.get("sha256")
        return rec
    if dry:
        rec["action"] = "would-snapshot"
        return rec

    dst_db.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_db.with_suffix(dst_db.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()

    # 只读连接源库（不改动生产库）；backup API 会读到一致的事务快照
    src = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True, timeout=30)
    try:
        dst = sqlite3.connect(str(tmp))
        try:
            src.backup(dst)                        # 在线一致性快照
            dst.execute("PRAGMA journal_mode=DELETE")   # 副本不带 WAL 侧文件，便于整体搬运
            dst.commit()
        finally:
            dst.close()
    finally:
        src.close()

    # 校验副本：完整性 + 关键表行数
    con = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)
    try:
        ic = con.execute("PRAGMA integrity_check").fetchone()[0]
        rec["integrity_check"] = ic
        assert ic == "ok", f"{src_db.name} 快照完整性校验失败: {ic}"
        counts = {}
        for t in CHECK_TABLES:
            try:
                counts[t] = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            except sqlite3.Error:
                pass
        rec["table_rows"] = counts
    finally:
        con.close()

    tmp.replace(dst_db)                            # 原子替换，避免半成品覆盖上一份好快照
    rec["action"] = "snapshot"
    rec["dst_bytes"] = dst_db.stat().st_size
    rec["sha256"] = _sha256(dst_db)
    return rec


def mirror_file(src: Path, dst: Path, dry: bool) -> dict:
    rel = src.relative_to(SRC).as_posix()
    st = src.stat()
    rec = {"file": rel, "kind": "file", "src_bytes": st.st_size}
    if dst.exists():
        d = dst.stat()
        if d.st_size == st.st_size and int(d.st_mtime) == int(st.st_mtime):
            rec["action"] = "skip-unchanged"
            return rec
        rec["action"] = "would-update" if dry else "update"
    else:
        rec["action"] = "would-copy" if dry else "copy"
    if dry:
        return rec
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    rec["dst_bytes"] = dst.stat().st_size
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="data/ 本地快照（SQLite 一致性 + 增量镜像）")
    ap.add_argument("--dest", default=str(DEFAULT_DEST), help=f"目标目录（默认 {DEFAULT_DEST}）")
    ap.add_argument("--dry-run", action="store_true", help="只报告，不写盘")
    ap.add_argument("--include-logs", action="store_true", help="连 logs/ 一起镜像（体积大）")
    args = ap.parse_args()

    dest = Path(args.dest).resolve()
    excludes = set(EXCLUDE_DIRS)
    if args.include_logs:
        excludes.discard("logs")

    print(f"源: {SRC}")
    print(f"目标: {dest}{'（dry-run）' if args.dry_run else ''}")
    print(f"排除目录: {sorted(excludes)}\n")

    records: list[dict] = []
    # 上次清单：用于库快照的"源未变则跳过"判断（文件镜像自带 size/mtime 比较）
    mp = dest / "_snapshot_manifest.json"
    prev_index: dict[str, dict] = {}
    if mp.exists():
        try:
            raw = json.loads(mp.read_text(encoding="utf-8"))
            prev_index = {r.get("file", ""): r for r in raw.get("records", [])}
        except (OSError, ValueError):
            prev_index = {}
    for p in sorted(SRC.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(SRC)
        if any(part in excludes for part in rel.parts[:-1]) or rel.parts[0] in excludes:
            continue
        if any(p.match(g) for g in EXCLUDE_GLOBS):
            continue
        out = dest / rel
        if p.suffix == ".db":
            records.append(snapshot_db(p, out, args.dry_run, prev_index.get(rel.as_posix())))
        else:
            records.append(mirror_file(p, out, args.dry_run))

    by_action: dict[str, int] = {}
    for r in records:
        by_action[r["action"]] = by_action.get(r["action"], 0) + 1
    copied_bytes = sum(r.get("dst_bytes", 0) for r in records
                       if r["action"] in ("copy", "update", "snapshot"))

    print("动作统计:")
    for k in sorted(by_action):
        print(f"  {k:16s} {by_action[k]}")

    if not args.dry_run:
        manifest = {
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "src": str(SRC),
            "dest": str(dest),
            "records": records,
        }
        mp = dest / "_snapshot_manifest.json"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n清单: {mp}")

    print(f"\n本次写入约 {copied_bytes / 1e6:.1f} MB；快照文件总数 {len(records)}")
    dbs = [r for r in records if r["kind"] == "sqlite"]
    for r in dbs:
        rows = ", ".join(f"{k}={v}" for k, v in (r.get("table_rows") or {}).items())
        print(f"  [db] {r['file']:16s} {r['action']:14s} 完整性={r.get('integrity_check')} {rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
