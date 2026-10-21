# 项目常用任务（跨平台薄壳；权威门禁是 scripts/verify_all.py，这里只做便捷入口）
#
# 规矩：提交前 `make quick`，合入前 `make full`。CI 与 pre-commit hook 跑的是同一套 verify_all，
# 所以本地绿 = CI 绿（本项目历史上吃过"本地绿、CI 红"的亏，不要另写一套检查）。

PY ?= .venv/bin/python
ifeq ($(OS),Windows_NT)
PY := .venv/Scripts/python.exe
endif

.PHONY: help quick fast full lint test build docs run

help:               ## 显示可用目标
	@echo "make quick   # 提交前（~20s）：verify_all 去掉 pytest 与双引擎基线回测"
	@echo "make fast    # 稍大一步（~3min）：+ pytest 覆盖率门"
	@echo "make full    # 合入/发布前（~7min）：全量含双引擎基线回测"
	@echo "make run     # 启动 web（:8000）"

quick:              ## 提交前必跑（等价 pre-commit hook 的全量版）
	$(PY) scripts/verify_all.py --skip-pytest --skip-backtest

fast:               ## + pytest 与覆盖率门
	$(PY) scripts/verify_all.py --skip-backtest

full:               ## 全量（合入/发布前）
	$(PY) scripts/verify_all.py

lint:
	$(PY) -m ruff check .

test:
	$(PY) -m pytest tests -q

build:
	$(PY) scripts/build_frontend.py

docs:
	$(PY) scripts/check_doc_sync.py

run:
	$(PY) run.py web --port 8000
