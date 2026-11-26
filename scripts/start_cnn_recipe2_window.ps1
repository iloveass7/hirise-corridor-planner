# Starts scripts/run_cnn_recipe2.sh (recipe-v2 CNN run, D043) in its own window so a Claude terminal
# reset cannot kill it (K031). Set the parameters in this PowerShell session before running; the new
# window inherits them. Note: in PowerShell `$env:X = ""` DELETES X (it does not set it to empty).
#   CR2_AUX_WEIGHT  REQUIRED  lambda from scripts/aux_grad_balance.py / D043 (no default)
#   CR2_RUN_NAME    default cnn_recipe2_s42 (imagenet) / cnn_recipe2_maev2_s42 (mae)
#   CR2_INIT        imagenet (default, candidate A / E035) | mae (candidate B)
#   CR2_MAE_CKPT    REQUIRED iff CR2_INIT=mae, e.g. checkpoints/mae_v2_s42_last.pt
# Output is tee'd into results/logs/<run>.console.log by the runner. Before launching: nothing else
# heavy on the machine (K030) and Windows sleep set to "never" on mains power.
# Usage (repo root):  $env:CR2_AUX_WEIGHT = "0.1"; powershell -ExecutionPolicy Bypass -File scripts\start_cnn_recipe2_window.ps1
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
$init = if ($env:CR2_INIT) { $env:CR2_INIT } else { "imagenet" }
$defaultRun = if ($init -eq "mae") { "cnn_recipe2_maev2_s42" } else { "cnn_recipe2_s42" }
$run = if ($env:CR2_RUN_NAME) { $env:CR2_RUN_NAME } else { $defaultRun }
if (-not $env:CR2_AUX_WEIGHT) {
  Write-Error "CR2_AUX_WEIGHT is required (lambda from scripts/aux_grad_balance.py / D043); not starting."
  exit 1
}
if ($init -ne "imagenet" -and $init -ne "mae") {
  Write-Error "CR2_INIT must be imagenet or mae, got '$init'; not starting."
  exit 1
}
if ($init -eq "mae" -and -not $env:CR2_MAE_CKPT) {
  Write-Error "CR2_INIT=mae needs CR2_MAE_CKPT (e.g. checkpoints/mae_v2_s42_last.pt); not starting."
  exit 1
}
if ($init -eq "imagenet" -and $env:CR2_MAE_CKPT) {
  Write-Error "CR2_MAE_CKPT is only used with CR2_INIT=mae; clear it with: Remove-Item Env:CR2_MAE_CKPT (PowerShell) / unset CR2_MAE_CKPT (bash); not starting."
  exit 1
}
$lambda = 0.0
if (-not [double]::TryParse($env:CR2_AUX_WEIGHT, [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$lambda) -or $lambda -le 0) {
  Write-Error "CR2_AUX_WEIGHT must be a number > 0 (0 would switch the aux head off = not recipe v2), got '$env:CR2_AUX_WEIGHT'; not starting."
  exit 1
}
$env:CR2_RUN_NAME = $run
$env:CR2_INIT = $init
Write-Host "starting $run | init $init | aux weight $env:CR2_AUX_WEIGHT | MAE ckpt $(if ($env:CR2_MAE_CKPT) { $env:CR2_MAE_CKPT } else { 'none' }) | log results/logs/$run.console.log"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'bash scripts/run_cnn_recipe2.sh; rc=`$?; echo runner exited with code `$rc, press Enter to close; read -r _'"
