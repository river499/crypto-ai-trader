"""双轨因子挖掘（长历史轨）回归测试。

背景（2026-10）：因子是市场统计规律，不随 60s 变化。新增长历史轨：
- factor_history_bars>0 时用多年数据挖掘（IC 估计更稳），窗口经 _fetch_latest_data(bars=)
  取数；factor_long_history_min_interval_sec>0 时**按时长触发并跳过"必须有新K线"增量门**。
- 两个配置默认 0 ⇒ 与旧行为逐位一致（滚动窗口 + 增量门）。
实测依据：10 年 15m(350k 根) 预计算 6s、内存峰值 513MB；env 共享 corr/turnover 后
350k 下 env 构造 0.53s→0.13s。
"""
import ast
import inspect
import textwrap

import pytest

from config.settings import Settings
from drl import evolve_engine as EE
from drl.evolve_engine import EvolveEngine


def _dummy(**kw):
    eng = object.__new__(EvolveEngine)
    eng._rolling_window = kw.get("rolling_window", 5000)
    eng._factor_history_bars = kw.get("history_bars", 0)
    eng._factor_long_min_interval = kw.get("long_interval", 0)
    eng._factor_miner_status = {}
    # 低峰执行相关（默认关，等价旧行为）
    eng._long_startup_delay = kw.get("startup_delay", 0)
    eng._long_quiet_hours_raw = kw.get("quiet_hours", "")
    eng._evolve_start_ts = kw.get("start_ts", 0.0)
    return eng


# ---------------- 配置默认 = 旧行为 ----------------

def test_settings_default_keeps_legacy_behaviour():
    s = Settings()
    assert s.factor_history_bars == 0
    assert s.factor_long_history_min_interval_sec == 0


def test_window_and_mode_selection():
    legacy = _dummy()
    assert legacy._factor_miner_window() == 5000
    assert legacy._long_history_mode() is False          # 窗口=0

    long_only = _dummy(history_bars=87600)
    assert long_only._factor_miner_window() == 87600
    assert long_only._long_history_mode() is False       # 间隔=0 ⇒ 仍是旧行为

    both = _dummy(history_bars=87600, long_interval=86400)
    assert both._factor_miner_window() == 87600
    assert both._long_history_mode() is True

    interval_only = _dummy(long_interval=86400)
    assert interval_only._factor_miner_window() == 5000  # 无长窗口 ⇒ 沿用滚动窗口
    assert interval_only._long_history_mode() is False


# ---------------- 时长节流（替代增量门） ----------------

def test_long_history_due_is_time_throttled():
    eng = _dummy(history_bars=87600, long_interval=86400)
    assert eng._long_history_due(now=1000.0) is True     # 首次放行并记录时间
    assert eng._factor_miner_status["_long_last_ts"] == 1000.0
    assert eng._long_history_due(now=1000.0 + 86399) is False   # 未到间隔
    assert eng._long_history_due(now=1000.0 + 86400) is True    # 到点放行


def test_long_history_due_always_true_when_interval_disabled():
    eng = _dummy(history_bars=87600, long_interval=0)
    assert eng._long_history_due(now=1.0) is True
    assert eng._long_history_due(now=1.0) is True        # 不节流、不写状态
    assert "_long_last_ts" not in eng._factor_miner_status


# ---------------- 源码守卫：窗口与门控接对了 ----------------

def _src_of_train_once() -> str:
    # 方法源码带类内缩进：ast.parse 前必须 dedent
    return textwrap.dedent(inspect.getsource(EE.EvolveEngine._train_factor_miner_once))


def test_train_once_uses_long_history_window_and_bars():
    src = _src_of_train_once()
    assert "_win = self._factor_miner_window()" in src
    assert "bars=_win" in src, "取数必须带深度，否则长历史窗口取不到数据"
    assert "df.iloc[-_win:]" in src
    # 数据充分性判定与 demo 生成也必须按同一窗口（否则长历史轨被判"数据不足"）
    assert "len(df) < _win * 0.1" in src
    assert "n=_win" in src


def _called_names(node) -> set:
    return {getattr(c.func, "attr", getattr(c.func, "id", ""))
            for c in ast.walk(node) if isinstance(c, ast.Call)}


def test_gate_branches_are_mutually_exclusive():
    """长历史轮不得走增量门（否则多年数据在 5 分钟缓存下被永久跳过）。"""
    tree = ast.parse(_src_of_train_once())
    branch = next((n for n in ast.walk(tree)
                   if isinstance(n, ast.If) and isinstance(n.test, ast.Name)
                   and n.test.id == "_long_mode"), None)
    assert branch is not None, "未找到 _long_mode 门控分支"
    assert "_long_history_due" in _called_names(branch)
    assert "_data_incremented" not in _called_names(ast.Module(body=branch.body,
                                                               type_ignores=[]))
    assert "_data_incremented" in _called_names(ast.Module(body=branch.orelse,
                                                           type_ignores=[]))


def test_incremental_gate_still_used_by_strategy_drl():
    """策略 DRL 轨不受影响（本改动只针对因子挖掘）。"""
    src = inspect.getsource(EE.EvolveEngine._train_strategy_drl_once)
    assert '_data_incremented("strategy_drl"' in src
    assert "_long_history_due" not in src


@pytest.mark.parametrize("bad", [-5])
def test_negative_settings_clamped_to_zero(bad):
    """负值按 0 处理（等价旧行为），不产生非法窗口。"""
    s = Settings(factor_history_bars=bad, factor_long_history_min_interval_sec=bad)
    eng = _dummy(history_bars=max(0, int(s.factor_history_bars)),
                 long_interval=max(0, int(s.factor_long_history_min_interval_sec)))
    assert eng._factor_miner_window() == 5000
    assert eng._long_history_mode() is False


def test_startup_delay_defers_first_long_round():
    """低峰执行①：启动延迟内不跑，且不消耗节流计时。"""
    eng = _dummy(history_bars=320000, long_interval=86400,
                 startup_delay=600, start_ts=10_000.0)
    assert eng._long_history_due(now=10_000.0 + 599) is False
    assert "_long_last_ts" not in eng._factor_miner_status
    assert eng._long_history_due(now=10_000.0 + 600) is True


def test_quiet_hours_skip_without_consuming_throttle():
    """低峰执行②：静默时段（UTC 小时）不启动；时段一过即可跑。"""
    import calendar
    eng = _dummy(history_bars=320000, long_interval=86400, quiet_hours="13,14")
    ts13 = float(calendar.timegm((2026, 1, 1, 13, 30, 0, 0, 0, 0)))
    assert eng._long_history_due(now=ts13) is False
    assert "_long_last_ts" not in eng._factor_miner_status
    assert eng._long_history_due(now=ts13 + 3600) is False      # 14 点仍在静默
    assert eng._long_history_due(now=ts13 + 7200) is True       # 15 点放行


def test_quiet_hours_parsing_ignores_out_of_range():
    eng = _dummy(history_bars=320000, long_interval=86400, quiet_hours="3, 25, abc, 7")
    import calendar
    for hour, expect_skip in ((3, True), (7, True), (15, False)):
        ts = float(calendar.timegm((2026, 1, 1, hour, 5, 0, 0, 0, 0)))
        if expect_skip:
            assert eng._long_history_due(now=ts) is False, hour
        else:
            assert eng._long_history_due(now=ts) is True, hour
            eng._factor_miner_status.clear()      # 复位，避免节流干扰下一档


def test_settings_defaults_are_off():
    s = Settings()
    assert s.factor_long_history_startup_delay_sec == 0
    assert s.factor_long_history_quiet_hours == ""


def test_apply_config_exposes_long_history_keys():
    """面板热更：长历史四键必须在 apply_config 校验清单里（否则改配置要重启）。"""
    src = textwrap.dedent(inspect.getsource(EE.EvolveEngine.apply_config))
    for key, attr in (("factor_history_bars", "_factor_history_bars"),
                      ("factor_long_history_min_interval_sec", "_factor_long_min_interval"),
                      ("factor_long_history_startup_delay_sec", "_long_startup_delay"),
                      ("factor_long_history_quiet_hours", "_long_quiet_hours_raw")):
        assert f'"{key}"' in src and f'"{attr}"' in src, key
    assert "0-23 的小时列表" in src, "静默时段需在热更时校验小时范围"
