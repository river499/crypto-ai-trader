"""/api/ops/overview 的前端构建清单路径必须与 CWD 无关。

修复前 web/api/ops.py 用 Path("web")/"static"/"build_manifest.json"（相对 CWD）：
从非项目根目录启动（服务管理器 / 另建 shell）时 overview 报 manifest_exists=false、
前端版本凭空消失 —— 而该文件是源码树里的固定产物，与启动目录无关。

（日志/DB 大小仍用相对 CWD 路径，这是**正确**的：运行时配置本身是相对的
 LOG_DIR=./data/logs、DATABASE_URL=..././data/trader.db，文件真实位置随 CWD 变。）
"""
import types


def _fake_engine():
    return types.SimpleNamespace(status=lambda: {"running": True, "mode": "paper"})


def test_manifest_is_project_absolute():
    from web.api import ops
    assert ops._MANIFEST.is_absolute()
    assert ops._MANIFEST.name == "build_manifest.json"


async def test_frontend_version_visible_from_other_cwd(monkeypatch, tmp_path):
    from web.api import ops
    assert ops._MANIFEST.is_file(), "构建清单应存在于源码树（tests/test_build_frontend 同源）"
    monkeypatch.chdir(tmp_path)
    out = await ops.ops_overview(engine=_fake_engine(), db=None)
    assert out["frontend"]["manifest_exists"] is True, \
        "从其它目录启动时前端清单丢失（相对 CWD 路径）"
    assert out["frontend"]["version"], "前端版本号不应为空"
    assert out["health"] is True
