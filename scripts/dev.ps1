# 本地一键质量门（PowerShell 7）——**薄壳包装既有 scripts/verify_all.py**，不重复造轮子。
#
# 为什么是薄壳：项目的权威门禁是 `scripts/verify_all.py`（CI、pre-commit hook、本脚本共用同一套步骤），
# 在这里再手写一遍 ruff/JS/构建步骤，迟早会与它漂移（本项目已吃过"本地绿、CI 红"的亏）。
#
# 用法：
#   pwsh scripts/dev.ps1 -Quick   # 提交前（≈20s）：verify_all 去掉 pytest 与双引擎基线回测
#   pwsh scripts/dev.ps1 -Fast    # 稍大一步（≈3min）：只跳过双引擎基线回测，含 pytest + 覆盖率门
#   pwsh scripts/dev.ps1 -Full    # 合入/发布前（≈7min）：全量（含双引擎基线回测）
#   pwsh scripts/dev.ps1 -List    # 只打印会执行哪些步骤，不执行
#
# 与 pre-commit hook 的关系：hook 跑的是 `verify_all.py --skip-pytest --skip-backtest --staged`
# （只查暂存文件）；本脚本查**整个工作区**，用于"提交前自检"和"接手别人改动后先摸一遍"。

param(
    [switch]$Quick,
    [switch]$Fast,
    [switch]$Full,
    [switch]$List
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$verify = Join-Path $root "scripts\verify_all.py"

if ($List) {
    Write-Host "QUICK : verify_all --skip-pytest --skip-backtest"
    Write-Host "FAST  : verify_all --skip-backtest"
    Write-Host "FULL  : verify_all"
    exit 0
}

# 默认按 Quick（最常用），显式 -Fast/-Full 才升级
$argsList = @()
if ($Full) { }
elseif ($Fast) { $argsList = @("--skip-backtest") }
else { $argsList = @("--skip-pytest", "--skip-backtest") }

Write-Host ("=== 质量门：verify_all.py " + ($argsList -join " ")) -ForegroundColor Cyan
Push-Location $root
try {
    & $py $verify @argsList
    $code = $LASTEXITCODE
}
finally { Pop-Location }

if ($code -ne 0) {
    Write-Host ""
    Write-Host "门禁未通过（exit=$code）。常见修复：" -ForegroundColor Red
    Write-Host "  · ruff      → & `"$py`" -m ruff check --fix <文件>"
    Write-Host "  · 前端产物  → & `"$py`" scripts/build_frontend.py"
    Write-Host "  · 文档同步  → & `"$py`" scripts/check_doc_sync.py --help"
    exit $code
}
Write-Host "门禁通过 ✅" -ForegroundColor Green
