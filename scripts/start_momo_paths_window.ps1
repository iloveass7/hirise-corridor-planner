# Starts scripts/run_momo_paths.sh (E043 paths, D045 + Amendment 2) in its own window so a Claude terminal reset
# cannot kill it (K031). Parameters: set MP_CNN_SET (default recipe2), MP_GRAPH_DIR (default
# data/processed/graphs_recipe2), MP_MOMO_CKPT (default checkpoints/momo_vitb16_s42_best.pt), MP_PREFIX
# (default results/tables/momo_paths_val), MP_SHARDS (default 3), MP_DEVICE (cuda|cpu|auto, default cuda - CPU
# floats can fail the node-mean check), MP_THREADS (default 2), MP_TRAIN_LOG (default
# results/logs/momo_vitb16_s42.log; the runner refuses while it lacks "Stage 3 training complete.") in this
# PowerShell session before running; the
# new window inherits them. Note: in PowerShell `$env:X = ""` DELETES X (it does not set it to empty).
# Usage (repo root):  powershell -ExecutionPolicy Bypass -File scripts\start_momo_paths_window.ps1
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'scripts/run_momo_paths.sh 2>&1 | tee -a results/logs/momo_paths_runner.console.log'"
