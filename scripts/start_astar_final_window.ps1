# Starts scripts/run_astar_final.sh (D050) in its own window so a Claude terminal reset cannot kill it (K031).
$root = Split-Path -Parent $PSScriptRoot
Start-Process -FilePath "C:\Program Files\Git\bin\bash.exe" -WorkingDirectory $root `
  -ArgumentList "-lc", "'scripts/run_astar_final.sh 2>&1 | tee -a results/logs/astar_final_runner.console.log'"
