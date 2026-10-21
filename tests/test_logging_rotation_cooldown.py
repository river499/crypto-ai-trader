"""回归：日志轮转失败**不得自我繁殖**（曾把 trader.log.1 撑到 2.33 GB）。

真实事故（2026-10）：`ResilientRotatingFileHandler` 只吞掉轮转异常，但轮转失败后
文件依旧超限 ⇒ 下一次 emit 的 `shouldRollover()` 仍为真 ⇒ 再试、再失败、再告警……
**每写一行日志就重试并告警一次**，于是"日志轮转失败"这一句自我繁殖到 GB 级，
真实业务日志（含风控拦截原因）被彻底淹没。

修复：失败后进入冷却期（期间 `shouldRollover()` 恒 False），且同一失败最多每
`_warn_interval_sec` 提示一次。本测试锁死这两条。
"""
import logging
import time
from logging.handlers import RotatingFileHandler

from core.logging_config import ResilientRotatingFileHandler


def _boom(self):  # noqa: ANN001
    raise PermissionError(32, "另一个程序正在使用此文件，进程无法访问")


def test_failed_rollover_enters_cooldown_and_warns_once(tmp_path, monkeypatch, caplog):
    h = ResilientRotatingFileHandler(str(tmp_path / "t.log"), maxBytes=100,
                                     backupCount=2, encoding="utf-8")
    monkeypatch.setattr(RotatingFileHandler, "doRollover", _boom)

    with caplog.at_level(logging.WARNING, logger="logging_config"):
        h.doRollover()          # 第一次失败

    assert h._rollover_blocked_until > time.time(), "轮转失败后必须进入冷却期"
    warns = [r for r in caplog.records if "日志轮转失败" in r.getMessage()]
    assert len(warns) == 1, f"首次失败应提示一次，实际 {len(warns)} 次"

    # 冷却期内：即使文件远超 maxBytes，也不得再尝试轮转（否则每行日志都重试一次）
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "m" * 300, None, None)
    assert h.shouldRollover(rec) is False, "冷却期内 shouldRollover 必须为 False"

    # 冷却期内的再次失败：不重复告警（限流）
    with caplog.at_level(logging.WARNING, logger="logging_config"):
        h.doRollover()
    warns = [r for r in caplog.records if "日志轮转失败" in r.getMessage()]
    assert len(warns) == 1, f"同一失败原因应限流，实际累计 {len(warns)} 次"

    # 冷却结束 → 恢复尝试（不能永久放弃轮转）。
    # 注意：Python 3.13 起基类有 gh-116263 守卫「空文件永不轮转」（`if not pos: return False`），
    # 所以必须先真实写入一条让文件非空，否则这里永远为 False（曾误判为代码问题）。
    h.emit(rec)                       # 冷却期内写入一条（此时不会触发轮转）
    h._rollover_blocked_until = 0.0
    assert bool(h.shouldRollover(rec)), "冷却结束后必须恢复轮转尝试"


def test_successful_rollover_clears_cooldown(tmp_path, monkeypatch):
    h = ResilientRotatingFileHandler(str(tmp_path / "t.log"), maxBytes=100,
                                     backupCount=2, encoding="utf-8")
    h._rollover_blocked_until = time.time() + 60      # 假装正处于冷却
    monkeypatch.setattr(RotatingFileHandler, "doRollover", lambda self: None)  # 成功
    h.doRollover()
    assert h._rollover_blocked_until == 0.0, "轮转成功后必须清除冷却"
