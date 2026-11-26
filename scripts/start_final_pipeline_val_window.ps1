# Starts scripts/run_final_pipeline_val.sh (D046, final-pipeline val runs) in its own window so a Claude
# terminal reset cannot kill it (K031). Restartable: run it again after a stop; finished stages are skipped.
#   powershell -ExecutionPolicy Bypass -File scripts/start_final_pipeline_val_window.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/start_final_pipeline_val_window.ps1 -AdScales "0p5 2p0 4p0"
# -AdScales / -UnScales override the runner's AD_SCALES / UN_SCALES (record a dropped scale in D046 first).
param([string]$AdScales = "", [string]$UnScales = "")
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
if ($AdScales -ne "") { $env:AD_SCALES = $AdScales }
if ($UnScales -ne "") { $env:UN_SCALES = $UnScales }
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'scripts/run_final_pipeline_val.sh 2>&1 | tee -a results/logs/fp_val_runner.console.log'"
