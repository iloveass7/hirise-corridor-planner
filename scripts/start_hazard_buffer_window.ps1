# Starts scripts/run_hazard_buffer.sh in its own window so a Claude terminal reset cannot kill it (K031).
# Restart after a crash or a stop: run this again with the SAME settings; each set resumes from its
# <prefix>_<set>_parts/ dir (finished chunks are kept). A changed setting or code file makes the plan exit 4
# (run identity mismatch) and the runner stops, so runs are never mixed.
# Settings: HB_DEVICE (default cuda), HB_THREADS (default 2), HB_CHUNK (default 50), HB_SETS (default
# "val train"), set in this PowerShell session before running; the new window inherits them.
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'scripts/run_hazard_buffer.sh 2>&1 | tee -a results/logs/hazard_buffer_runner.console.log'"
