# Starts scripts/run_judge_train.sh in its own window so a Claude terminal reset cannot kill it (K031).
# K030: start it only when nothing else runs on the GPU (idea-B and judge candidate generation finished).
# Stages / device / threads: set JT_STAGES (default "subset mlp gnn nounc k3"; drop k3, then nounc, if the
# time box is short), JT_DEVICE (cuda|cpu|auto, default cuda), JT_THREADS (default 4), JT_PREFIX,
# JT_CKPT_DIR, JT_NPZ_DIR, JT_OUTCOMES_PREFIX in this PowerShell session before running; the new window
# inherits them. Note: in PowerShell `$env:X = ""` DELETES X (it does not set it to empty).
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'scripts/run_judge_train.sh 2>&1 | tee -a results/logs/judge_train_runner.console.log'"
