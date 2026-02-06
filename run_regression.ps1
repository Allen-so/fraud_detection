param(
  [switch]$SkipApi,
  [switch]$Verbose,
  [int]$KeepRuns = 3,
  [string]$Python = ""
)

Set-StrictMode -Version Latest

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Resolve-Python {
  param([string]$Py)
  if ($Py) { return $Py }
  $venvPy = Join-Path $Root ".venv\Scripts\python.exe"
  if (Test-Path $venvPy) { return $venvPy }
  return "python"
}

$PyExe = Resolve-Python $Python

function Run-Step {
  param(
    [string]$Name,
    [string[]]$CmdArgs
  )

  Write-Host "`n[$Name]"
  if ($Verbose) { Write-Host ("  " + $PyExe + " " + ($CmdArgs -join " ")) }

  $old = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $out = & $PyExe @CmdArgs 2>&1
    $code = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $old
  }

  if ($code -ne 0) {
    Write-Host "  FAIL" -ForegroundColor Red
    $out | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
    return $false
  }

  Write-Host "  OK" -ForegroundColor Green
  if ($Verbose -and $out) { $out | ForEach-Object { Write-Host "  $_" } }
  return $true
}

function Wait-Http {
  param(
    [string]$Url,
    [int]$TimeoutSec = 20
  )
  $deadline = (Get-Date).AddSeconds($TimeoutSec)
  while ((Get-Date) -lt $deadline) {
    try {
      $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
      if ($r.StatusCode -ge 200 -and $r.StatusCode -lt 500) { return $true }
    } catch {}
    Start-Sleep -Milliseconds 500
  }
  return $false
}

$ok = $true

$ok = $ok -and (Run-Step "syntax" @("-m","tools.qa.check_syntax"))
$ok = $ok -and (Run-Step "datasets" @("-m","tools.qa.check_datasets"))

$ok = $ok -and (Run-Step "phase2 smoke" @("-m","tools.qa.smoke_phase2"))

$ok = $ok -and (Run-Step "phase3 smoke" @("-m","tools.qa.smoke_phase3"))
$ok = $ok -and (Run-Step "phase3 artifacts" @("-m","tools.qa.check_phase3_artifacts"))

$ok = $ok -and (Run-Step "phase4 export" @("run_phase4.py","--export-only","--keep-runs", "$KeepRuns"))
$ok = $ok -and (Run-Step "phase4 artifacts" @("-m","tools.qa.check_phase4_artifacts"))
$ok = $ok -and (Run-Step "phase4 smoke" @("-m","tools.qa.smoke_phase4"))

if (-not $SkipApi) {
  Write-Host "`n[phase4 api]"
  $api = Start-Process -FilePath $PyExe -ArgumentList @("run_phase4.py","--keep-runs", "$KeepRuns") -PassThru -NoNewWindow

  try {
    $ready = Wait-Http -Url "http://127.0.0.1:8000/model_info" -TimeoutSec 25
    if (-not $ready) {
      Write-Host "  FAIL: server not ready" -ForegroundColor Red
      $ok = $false
    } else {
      $ok = $ok -and (Run-Step "phase4 api check" @("-m","tools.qa.check_phase4_api","--url","http://127.0.0.1:8000","--timeout","30"))
    }
  } finally {
    try { Stop-Process -Id $api.Id -Force -ErrorAction SilentlyContinue } catch {}
  }
} else {
  Write-Host "`n[phase4 api] SKIPPED"
}

Write-Host "`n=============================="
if ($ok) {
  Write-Host "PASS" -ForegroundColor Green
  exit 0
} else {
  Write-Host "FAIL" -ForegroundColor Red
  exit 1
}
