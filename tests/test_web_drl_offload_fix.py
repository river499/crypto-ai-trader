"""DRL 端点的同步取数/读文件必须放线程池，不得占住事件循环。

修复前：
  - web/api/drl.py::_load_df 的 demo/csv 分支直接调用 generate_demo/load_csv
    （CSV 文件读取 + pandas 解析，15MB 实测 ~420ms），而 /mine-factor 直接在该协程里
    调用它；
  - GET /api/drl/models/{name}（model_detail）在协程里 open()+json.load()，
    模型文件可达数 MB（data/models/factor_miner.json 2.2MB）。

注：json 解析本身受 GIL 限制（C 扫描器不释放 GIL），to_thread 只能把**文件读取**
移出事件循环；这里断言的是"同步工作不再直接跑在事件循环上"这一行为契约。
"""
import asyncio
import json
import time

from web.api import drl


async def _max_loop_stall(coro_factory, tick=0.005):
    stalls, stop = [], False

    async def beat():
        last = time.perf_counter()
        while not stop:
            await asyncio.sleep(tick)
            now = time.perf_counter()
            stalls.append(now - last)
            last = now

    hb = asyncio.create_task(beat())
    await asyncio.sleep(0.02)
    try:
        await coro_factory()
    finally:
        stop = True
        await hb
    return max(stalls or [0.0])


async def test_load_df_csv_does_not_block_loop(monkeypatch):
    import backtest.data_loader as dl

    def _slow_load_csv(path):           # 模拟大 CSV 的读取+解析
        time.sleep(0.5)
        return dl.generate_demo(n=100)

    monkeypatch.setattr(dl, "load_csv", _slow_load_csv)
    monkeypatch.setattr(drl, "resolve_data_path", lambda p: p)
    body = drl.TrainIn(data_source="csv", csv_path="dummy.csv", limit=100)

    stall = await _max_loop_stall(lambda: drl._load_df(body))
    assert stall < 0.25, f"_load_df(csv) 阻塞事件循环 {stall * 1000:.0f}ms"


async def test_load_df_demo_runs_off_loop(monkeypatch):
    """demo 分支同理：generate_demo 是同步 pandas 计算。"""
    import backtest.data_loader as dl
    orig = dl.generate_demo

    def _slow_demo(*a, **k):
        time.sleep(0.5)
        return orig(n=100)

    monkeypatch.setattr(dl, "generate_demo", _slow_demo)
    body = drl.TrainIn(data_source="demo", limit=100)
    stall = await _max_loop_stall(lambda: drl._load_df(body))
    assert stall < 0.25, f"_load_df(demo) 阻塞事件循环 {stall * 1000:.0f}ms"


async def test_model_detail_does_not_block_loop(monkeypatch, tmp_path):
    """GET /api/drl/models/{name}：模型 JSON 读取必须在工作线程。"""
    (tmp_path / "runtime.json").write_text(json.dumps({"state_dim": 5, "n_actions": 5}),
                                           encoding="utf-8")
    monkeypatch.setattr(drl, "MODEL_DIR", tmp_path.resolve())

    real_load = json.load

    def _slow_json_load(*a, **k):       # 模拟大模型文件的解析耗时
        time.sleep(0.5)
        return real_load(*a, **k)

    monkeypatch.setattr(json, "load", _slow_json_load)
    stall = await _max_loop_stall(lambda: drl.model_detail("runtime"))
    assert stall < 0.25, f"model_detail 阻塞事件循环 {stall * 1000:.0f}ms"


async def test_evaluate_oos_reads_model_off_loop(monkeypatch, tmp_path):
    """evaluate_oos 的模型文件读取同样在线程内（json.load 被拖慢后循环仍空闲）。"""
    from drl.agent import ACAgent
    agent = ACAgent(15, 5, seed=1)
    (tmp_path / "oos_offload.json").write_text(json.dumps(agent.to_dict()), encoding="utf-8")
    monkeypatch.setattr(drl, "MODEL_DIR", tmp_path.resolve())

    real_load = json.load
    seen = {"n": 0}

    def _slow_json_load(*a, **k):
        seen["n"] += 1
        time.sleep(0.4)
        return real_load(*a, **k)

    monkeypatch.setattr(json, "load", _slow_json_load)
    body = drl.OosEvalIn(data_source="demo", limit=200)

    async def _call():
        await drl.evaluate_oos("oos_offload", body)

    stall = await _max_loop_stall(_call)
    assert seen["n"] >= 1, "模型文件应被读取（测试替身未生效）"
    assert stall < 0.25, f"evaluate_oos 阻塞事件循环 {stall * 1000:.0f}ms"


def test_read_model_json_helper_reads_utf8(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"名称": "测试", "state_dim": 5}, ensure_ascii=False),
                 encoding="utf-8")
    assert drl._read_model_json(p)["名称"] == "测试"
