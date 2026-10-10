"""dump 71 个参数的生效值（按新名），供重命名前后比对。

必须用 getattr(settings, <新名>) 读取——这正是"实际生效值"（含 config.yaml 覆盖）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.migrate_param_names import SHORT_MAP  # noqa: E402

FIELDS = sorted(SHORT_MAP.values())


def dump() -> dict[str, object]:
    """新名 -> 生效值（JSON 可序列化）。"""
    from config.settings import settings
    out: dict[str, object] = {}
    for name in FIELDS:
        value = getattr(settings, name)
        if isinstance(value, (list, tuple)):
            value = list(value)
        out[name] = value
    return out


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    data = dump()
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
        print(f"已写入 {target}（{len(data)} 项）")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
