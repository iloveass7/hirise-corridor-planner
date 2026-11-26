# Starts scripts/run_cnn_native.sh (cnn native training run) in its own window so a Claude terminal
# reset cannot kill it (K031). Set the parameters in this PowerShell session before running; the new
# window inherits them. Note: in PowerShell `$env:X = ""` DELETES X (it does not set it to empty).
#   CN_RUN_NAME  default cnn_native_s42
#   CN_BATCH     default 4  (CN_BATCH x CN_ACCUM must be 8)
#   CN_ACCUM     default 2
# Output is tee'd into results/logs/<run>.console.log by the runner. Before launching: nothing else
# heavy on the machine (K030) and Windows sleep set to "never" on mains power.
# Usage (repo root):  powershell -ExecutionPolicy Bypass -File scripts\start_cnn_native_window.ps1
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
$run = if ($env:CN_RUN_NAME) { $env:CN_RUN_NAME } else { "cnn_native_s42" }
$batch = if ($env:CN_BATCH) { $env:CN_BATCH } else { "4" }
$accum = if ($env:CN_ACCUM) { $env:CN_ACCUM } else { "2" }
$b = 0; $a = 0
if (-not [int]::TryParse($batch, [ref]$b) -or -not [int]::TryParse($accum, [ref]$a) -or ($b * $a) -ne 8) {
  Write-Error "CN_BATCH x CN_ACCUM must be 8 (effective batch of A), got '$batch' x '$accum'; not starting."
  exit 1
}
$env:CN_RUN_NAME = $run
$env:CN_BATCH = $batch
$env:CN_ACCUM = $accum
Write-Host "starting $run | batch $batch x accum $accum | log results/logs/$run.console.log"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'bash scripts/run_cnn_native.sh; rc=`$?; echo runner exited with code `$rc, press Enter to close; read -r _'"
