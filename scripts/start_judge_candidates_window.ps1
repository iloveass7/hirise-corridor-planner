# Starts scripts/run_judge_candidates.sh in its own window so a Claude terminal reset cannot kill it (K031).
# Restart after a crash or a stop: run this again with the SAME settings. Every shard resumes from its
# <shard>_parts/ dir (finished chunks are kept); a changed setting or code file makes the shard exit 4
# (run identity mismatch) and the runner stops, so runs are never mixed.
# Device / threads / shards / pairs: set JC_DEVICE (cuda|cpu|auto, default cuda - CPU CNN floats fail the
# node-mean check), JC_THREADS (default 2), JC_SHARDS (default 5; 1-2 if the commit limit is tight),
# JC_CHUNK (default 50 tiles per resumable chunk), JC_TRAIN_PAIRS (default 5; 3 under the Task 4 Step 5
# subsample rule), JC_SETS (default "val train") in this PowerShell session before running; the new window
# inherits them. Note: in PowerShell `$env:X = ""` DELETES X.
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'scripts/run_judge_candidates.sh 2>&1 | tee -a results/logs/judge_candidates_runner.console.log'"
