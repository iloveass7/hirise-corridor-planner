# Starts scripts/run_final_test.sh (D040 frozen final test, result E033) in its own window so a Claude
# terminal reset cannot kill it (K031). Launch ONCE, after the RAM copy test (D040 rule 3). If the run stops,
# launching again resumes it with the same frozen commands (D040 rule 2); finished work is skipped.
#   powershell -ExecutionPolicy Bypass -File scripts/start_final_test_window.ps1
# Check first without running anything:  DRY_RUN=1 bash scripts/run_final_test.sh
# A launch from here is always the real run with the default roots: DRY_RUN, FP_TEST_TABLES and FP_TEST_LOGS
# are removed from the launched process's environment (and unset again in its bash command line).
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
foreach ($v in @("DRY_RUN", "FP_TEST_TABLES", "FP_TEST_LOGS")) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'unset DRY_RUN FP_TEST_TABLES FP_TEST_LOGS; scripts/run_final_test.sh 2>&1 | tee -a results/logs/fp_test_runner.console.log'"
