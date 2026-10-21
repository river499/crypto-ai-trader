# 本地一键质量门（PowerShell 7）——与 CI 同源，先本地过再提交
#
# 用法：
#   pwsh scripts/dev.ps1 -Quick    # 提交前必跑（ruff + JS + 前端构建 + 文档同步 + 编码），约 20s
#   pwsh scripts/dev.ps1 -Fast     # 稍大一步（+ pytest -m "not slow"），约 2-4min
#   pwsh scripts/dev.ps1 -Full     # 合入/发布前（+ 全量 pytest + 覆盖率门），约 6-8min
#
# 设计原则（2026-10-21 治理补齐）：
#   1. 单一入口：不再让人记 6 个 scripts/check_*.py 的名字；
#   2. 失败即停：任一门红就退出，并打印**可直接复制的修复命令**；
#   3. 与 CI 同源：CI 跑什么，这里就跑什么，避免"本地绿 CI 红"。

param(
    [switch]$Quick,
    [switch]$Fast,
    [switch]$Full
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$failed = @()
function Step($name, $block) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $block
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAIL: $name (exit=$LASTEXITCODE)" -ForegroundColor Red
        $script:failed += $name
    } else {
        Write-Host "OK: $name" -ForegroundColor Green
    }
}

Push-Location $root
try {
    # ---- 必跑：静态与构建 ----
    Step "ruff（语法/正确性/未用导入）" { & $py -m ruff check . }
    Step "JS 语法检查" { & $py scripts/check_js.py }
    Step "前端构建链（check-only：JS/CSS/静态引用）" { & $py scripts/build_frontend.py }
    Step "文档同步检查" { & $py scripts/check_doc_sync.py }
    Step "编码检查" { & $py scripts/check_encoding.py }

    if ($Fast -or $Full) {
        if ($Full) {
            Step "pytest 全量" { & $py -m pytest tests -q }
            Step "覆盖率门（模块级）" { & $py scripts/coverage_gate.py }
        } else {
            Step 'pytest 快路径（-m "not slow"）' { & $py -m pytest tests -q -m "not slow" }
        }
    }

    Write-Host ""
    if ($failed.Count -gt 0) {
        Write-Host ("门禁未通过：" + ($failed -join "、")) -ForegroundColor Red
        Write-Host "提示：ruff 问题可直接 `& $py -m ruff check --fix <文件>`；前端产物请重跑 build_frontend.py。"
        exit 1
    }
    Write-Host "全部门禁通过 ✅" -ForegroundColor Green
}
finally { Pop-Location }
