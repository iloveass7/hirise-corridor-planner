# Starts scripts/run_mae_v2.sh (MAE v2 pretraining, E037 / D044) in its own window so a Claude terminal
# reset cannot kill it (K031). Set the parameters in this PowerShell session before running; the new
# window inherits them. Note: in PowerShell `$env:X = ""` DELETES X (it does not set it to empty).
#   MAE2_EPOCHS    REQUIRED  D044 as amended 2026-10-31: 200 (max 280 = ~8 h at 99 s/epoch); < 20 = ask the owner
#   MAE2_RUN_NAME  default mae_v2_s42
#   MAE2_BATCH     default 16 (8 if 16 ran out of memory in the smoke run)
#   MAE2_ALLOW_UNDER_20  1 = accept MAE2_EPOCHS in 1..19, only after the owner approved that count
# Output is tee'd into results/logs/<run>.console.log by the runner. A health stop (exit 3) and a
# deterministic refusal (exit 5) are not retried.
# Before launching: nothing else heavy on the machine (K030) and Windows sleep set to "never" on mains power.
# Usage (repo root):  $env:MAE2_EPOCHS = "200"; powershell -ExecutionPolicy Bypass -File scripts\start_mae_v2_window.ps1
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
$run = if ($env:MAE2_RUN_NAME) { $env:MAE2_RUN_NAME } else { "mae_v2_s42" }
$batch = if ($env:MAE2_BATCH) { $env:MAE2_BATCH } else { "16" }
if (-not $env:MAE2_EPOCHS) {
  Write-Error "MAE2_EPOCHS is required (D044 as amended 2026-10-31: 200); not starting."
  exit 1
}
$allowUnder20 = if ($env:MAE2_ALLOW_UNDER_20) { $env:MAE2_ALLOW_UNDER_20 } else { "0" }
if ($allowUnder20 -ne "0" -and $allowUnder20 -ne "1") {
  Write-Error "MAE2_ALLOW_UNDER_20 must be 0 or 1, got '$allowUnder20'; not starting."
  exit 1
}
$minEpochs = if ($allowUnder20 -eq "1") { 1 } else { 20 }
$epochs = 0
if (-not [int]::TryParse($env:MAE2_EPOCHS, [ref]$epochs) -or $epochs -lt $minEpochs -or $epochs -gt 280) {
  Write-Error "MAE2_EPOCHS must be an integer in $minEpochs..280 (below 20 only with MAE2_ALLOW_UNDER_20=1 after the owner approved it), got '$env:MAE2_EPOCHS'; not starting."
  exit 1
}
if ($epochs -lt 20) {
  Write-Host "OWNER OVERRIDE: MAE2_ALLOW_UNDER_20=1, MAE2_EPOCHS=$epochs (< 20, below the plan's minimum); the runner echoes this into results/logs/<run>.console.log"
}
$b = 0
if (-not [int]::TryParse($batch, [ref]$b) -or $b -lt 1) {
  Write-Error "MAE2_BATCH must be a positive integer, got '$batch'; not starting."
  exit 1
}
if ($run -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$' -or $run -match 'smoke') {
  Write-Error "MAE2_RUN_NAME must be a valid run name without 'smoke', got '$run'; not starting."
  exit 1
}
$env:MAE2_RUN_NAME = $run
$env:MAE2_BATCH = $batch
Write-Host "starting $run | epochs $env:MAE2_EPOCHS | batch $batch | log results/logs/$run.console.log"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'bash scripts/run_mae_v2.sh; rc=`$?; echo runner exited with code `$rc, press Enter to close; read -r _'"
