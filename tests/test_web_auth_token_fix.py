"""AuthMiddleware：非 ASCII 的 X-API-Token 必须是干净的 401，而不是 500。

修复前 web/main.py 用 `hmac.compare_digest(str, str)` 直接比较 header：客户端发来
含非 ASCII 的 token（curl -H 'X-API-Token: 中文'，Starlette 按 latin-1 解码原始
UTF-8 字节）时 compare_digest 抛 TypeError → 未授权请求变成 500 + 日志堆栈。
"""
from fastapi.testclient import TestClient


def _client():
    from web.main import app
    # raise_server_exceptions=False：让未捕获异常表现为真实 HTTP 500（与线上一致）
    return TestClient(app, raise_server_exceptions=False)


def test_valid_and_wrong_ascii_token():
    from web.main import API_TOKEN
    c = _client()
    url = "/api/logs/sources"      # 不依赖 app.state，只经过 AuthMiddleware
    assert c.get(url, headers={"X-API-Token": API_TOKEN}).status_code == 200
    r = c.get(url, headers={"X-API-Token": "wrong"})
    assert r.status_code == 401 and "未授权" in r.text


def test_non_ascii_token_is_401_not_500():
    c = _client()
    url = "/api/logs/sources"
    # 原始 UTF-8 字节（等价于 curl -H 'X-API-Token: 中文'）
    r = c.get(url, headers={"X-API-Token": "中文".encode("utf-8")})
    assert r.status_code == 401, f"非 ASCII token 应 401，实际 {r.status_code}: {r.text[:80]}"
    assert "未授权" in r.text


def test_missing_token_still_rejected():
    r = _client().get("/api/logs/sources")
    assert r.status_code == 401
