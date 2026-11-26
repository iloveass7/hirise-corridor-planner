# Starts scripts/run_native_val.sh (cnn native val pipeline, gated on results/tables/cnn_native_val_decision.json)
# in its own window so a Claude terminal reset cannot kill it (K031). Restartable: run it again after a stop;
# finished stages are skipped. The runner refuses (exit 3) unless the decision says accept_new_cnn.
#   powershell -ExecutionPolicy Bypass -File scripts\start_native_val_window.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\start_native_val_window.ps1 -Smoke   (7 tiles, smoke_ names; the readout stage is skipped, a 7-tile run cannot be paired with A's full run)
# Check first without running anything:  DRY_RUN=1 bash scripts/run_native_val.sh
# A launch from here is always a real run (or the real smoke with -Smoke) on the default decision path:
# DRY_RUN and FN_DECISION are removed from the launched process's environment (and unset again in its bash line).
# Console output is tee'd into results/logs/native_val_runner.console.log (smoke_ prefix with -Smoke).
param([switch]$Smoke)
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
foreach ($v in @("DRY_RUN", "FN_DECISION", "SMOKE")) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
$pre = ""
$log = "results/logs/native_val_runner.console.log"
if ($Smoke) { $pre = "SMOKE=1 "; $log = "results/logs/smoke_native_val_runner.console.log" }
Write-Host "starting native val runner | smoke=$($Smoke.IsPresent) | console log $log"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'unset DRY_RUN FN_DECISION SMOKE; ${pre}bash scripts/run_native_val.sh 2>&1 | tee -a $log; rc=`${PIPESTATUS[0]}; echo runner exited with code `$rc, press Enter to close; read -r _'"
