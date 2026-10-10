"""重命名的硬门槛：71 个参数的生效值与改名前的基线逐项相等。

这是"没有任何一处 getattr 漏改"的证据——漏改会静默回退内联兜底值，导致值变化。
"""
import json
from pathlib import Path

BASELINE = Path(__file__).resolve().parent / "fixtures" / "param_values_baseline.json"


def test_effective_values_unchanged_after_rename():
    from config.settings import settings
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert len(baseline) == 71, "基线应含 71 项"
    diffs = {}
    for name, expected in baseline.items():
        actual = getattr(settings, name)
        if isinstance(actual, (list, tuple)):
            actual = list(actual)
        if actual != expected:
            diffs[name] = {"before": expected, "after": actual}
    assert not diffs, f"生效值发生变化（说明有 getattr 漏改或默认值漂移）: {diffs}"
