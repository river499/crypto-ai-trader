"""Round 3 回归：**注册漏斗的返回值必须被判定**（第 51 批，收尾轮）。

两处真实缺陷（此前都是"假成功"）：

1. `web/api/strategy_repo.py::save_params`：`register_dynamic(name, new_spec)` 的返回值被忽略 ——
   漏斗拒收时**注册表仍是旧参数**，而下面的 DB 写入照旧落库 ⇒ 注册表与 DB 分叉，接口还回"保存成功"。
   现在：拒收 ⇒ 400，且**不碰 DB**。
2. `strategies/repository.py::register_repository_strategies`：无论成功与否都把名字 append 进返回值 ⇒
   调用方（启动日志/前端列表）看到"已注册"的假象。现在只报真正注册成功的，失败记 warning。
"""
from __future__ import annotations

import inspect

import pytest

import strategies.repository as repo_mod
import web.api.strategy_repo as api_mod
from strategies import get_dynamic, register_dynamic, remove_dynamic


def _mk(name: str, **extra):
    if get_dynamic(name):
        remove_dynamic(name)
    return register_dynamic(name, {"name": name, "executor": "dual_ma",
                                   "params": {"fast_period": 10}, **extra})


def test_save_params_checks_the_registration_result():
    src = inspect.getsource(api_mod.save_params)
    assert "if not register_dynamic(" in src, "save_params 又忽略注册返回值了"
    assert "status_code=400" in src


@pytest.mark.asyncio
async def test_save_params_rejects_and_leaves_db_untouched(monkeypatch):
    """行为用例：漏斗拒收 ⇒ 400，且**根本没有打开 DB 会话**（不留半写状态）。"""
    name = _mk("r3_save_params")
    opened = {"n": 0}

    class _DB:
        def session(self):
            opened["n"] += 1
            raise AssertionError("被拒时不该碰数据库")

    # 让漏斗拒收：executor 非法（与 register_dynamic 的校验一致）
    monkeypatch.setattr(api_mod, "register_dynamic", lambda *a, **k: None, raising=True)
    body = api_mod.SaveParamsIn(name=name, params={"fast_period": 12})
    try:
        with pytest.raises(api_mod.HTTPException) as ei:
            await api_mod.save_params(body=body, db=_DB(), engine=None)
        assert ei.value.status_code == 400
        assert opened["n"] == 0, "被拒时不应打开 DB 会话"
    finally:
        remove_dynamic(name)


def test_repository_only_reports_real_registrations(monkeypatch):
    """仓库模板：注册失败的**不得**出现在返回列表里。"""
    calls = {"n": 0}

    def _fake_register(name, spec, **kw):
        calls["n"] += 1
        return None if name.endswith("_will_fail") else name

    class _T(dict):
        pass

    monkeypatch.setattr(repo_mod, "REPOSITORY",
                        [_T(name="ok_one", title="t", description="d", logic="l",
                            default_params={}, risk_tips=[]),
                         _T(name="bad_will_fail", title="t", description="d", logic="l",
                            default_params={}, risk_tips=[])])
    import strategies
    monkeypatch.setattr(strategies, "register_dynamic", _fake_register, raising=True)
    got = repo_mod.register_repository_strategies()
    assert got == ["ok_one"], f"返回列表混入了未注册成功的名字：{got}"
    assert calls["n"] == 2, "两个模板都尝试注册"
