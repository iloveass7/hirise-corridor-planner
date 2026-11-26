# Starts scripts/run_map_quality_b.sh in its own window so a Claude terminal reset cannot kill it (K031).
# Device / threads / shards: set MQB_DEVICE (cuda|cpu|auto, default cuda — CPU CNN floats fail the node-mean
# check), MQB_THREADS (default 2), MQB_SHARDS (default 5) in this PowerShell session before running; the new
# window inherits them. Note: in PowerShell `$env:X = ""` DELETES X (it does not set it to empty).
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'scripts/run_map_quality_b.sh 2>&1 | tee -a results/logs/map_quality_b_runner.console.log'"
