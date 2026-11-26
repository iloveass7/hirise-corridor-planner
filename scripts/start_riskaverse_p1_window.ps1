# Starts scripts/run_riskaverse_p1.sh in its own window so a Claude terminal reset cannot kill it (K031).
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'scripts/run_riskaverse_p1.sh 2>&1 | tee -a results/logs/riskaverse_p1_runner.console.log'"
