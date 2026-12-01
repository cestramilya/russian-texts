# Resume everything after a reboot / power loss. Safe to run any time: every step skips finished work.
# No non-ASCII characters in this file: Windows PowerShell 5.1 reads BOM-less .ps1 files in the ANSI code page.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot          # .../baselines
$py   = "C:\Users\Azim\AppData\Local\Python\pythoncore-3.11-64\python.exe"
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$logDir = Join-Path $root "runs\_cpu_logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$resumeLog = Join-Path $logDir "resume.log"
Add-Content $resumeLog "[$stamp] resume_all started (root=$root)"

function Running($pattern) {
  Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -match $pattern }
}

# 1. GPU queue runner (sequential jobs from runs/queue.txt; marks DONE/FAILED lines; drivers resume themselves)
if (-not (Running "run_queue\.py")) {
  Start-Process -FilePath $py -ArgumentList "scripts/run_queue.py","--wait" -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root "runs\queue_runner.out") -RedirectStandardError (Join-Path $root "runs\queue_runner.err")
  Add-Content $resumeLog "[$stamp] queue runner started"
}

# 2. CPU extractive pipeline (tuning, extractive + indicative runs, reference stats); idempotent
if (-not (Running "12_run_extractive_all|10_run_extractive|11_tune_extractive|13_run_indicative")) {
  Start-Process -FilePath $py -ArgumentList "scripts/12_run_extractive_all.py" -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $logDir "extractive_$stamp.out") -RedirectStandardError (Join-Path $logDir "extractive_$stamp.err")
  Add-Content $resumeLog "[$stamp] extractive pipeline started"
}

# 3. Progress file runs/PROGRESS.md every 10 minutes
if (-not (Running "99_status\.py")) {
  Start-Process -FilePath $py -ArgumentList "scripts/99_status.py","--watch","600" -WorkingDirectory $root -WindowStyle Hidden
  Add-Content $resumeLog "[$stamp] status writer started"
}
