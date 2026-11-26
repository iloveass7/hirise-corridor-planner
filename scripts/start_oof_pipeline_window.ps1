# Runs scripts/run_oof_pipeline.sh in its own console window, independent of the Claude app's
# Terminal panel (K031: a panel reset at 2026-10-15 21:00 ended the run).
# Optional -WaitPids: process ids to wait for first (e.g. graph builds already running).
# Usage (repo root):  powershell -ExecutionPolicy Bypass -File scripts\start_oof_pipeline_window.ps1 [-WaitPids "123 456"]
param([string]$WaitPids = "")
Set-Location (Split-Path -Parent $PSScriptRoot)
$Host.UI.RawUI.WindowTitle = "PA-GNN OOF pipeline - do not close"
foreach ($p in ($WaitPids -split '[ ,;]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })) {
    if (Get-Process -Id $p -ErrorAction SilentlyContinue) {
        Write-Host "waiting for running process $p to finish ..."
        Wait-Process -Id $p
    }
}
# The profile activates conda "base"; run_oof_cnn.sh would pick base Python (no CUDA torch).
$env:PYTHON = '/c/Users/borsh/anaconda3/envs/research/python.exe'
$env:CONDA_PREFIX = 'C:\Users\borsh\anaconda3\envs\research'
& 'C:\Program Files\Git\bin\bash.exe' -c 'export PATH=/c/Users/borsh/anaconda3/envs/research:/c/Users/borsh/anaconda3/envs/research/Library/bin:/c/Users/borsh/anaconda3/envs/research/Scripts:$PATH; bash scripts/run_oof_pipeline.sh 2>&1 | tee -a results/logs/run_oof_pipeline.console.log'
Write-Host "pipeline exited with code $LASTEXITCODE (see results/logs/run_oof_pipeline.console.log)"
