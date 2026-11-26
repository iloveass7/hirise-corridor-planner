# Starts scripts/run_astar_p0c.sh in its own window so a Claude terminal reset cannot kill it (K031).
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'scripts/run_astar_p0c.sh 2>&1 | tee -a results/logs/astar_p0c_runner.console.log'"
