# Starts scripts/run_momo.sh (E041, D045: full MOMO ViT-B/16 fine-tune, run momo_vitb16_s42) in its own
# window so a Claude terminal reset cannot kill it (K031). Optional parameter, set in this PowerShell
# session before running; the new window inherits it:
#   MOMO_RUN_NAME  default momo_vitb16_s42
# Output is tee'd into results/logs/<run>.console.log by the runner. To resume after an interruption,
# run this script again (the runner resumes from checkpoints/<run>_latest.pt).
# Checks before launching (any failure = not starting):
#   - nvidia-smi sees no other compute process that looks like a training / inference job (WDDM lists
#     desktop apps too, so only python / jupyter / ollama / conda / torch process names count) and
#     at most 3000 MiB of GPU memory is in use (the idle desktop uses about 1.5 GB)
#   - at least 10 GB free on the repo drive (latest ~1 GB, best ~0.35 GB, plus logs)
# Reminder printed: Windows sleep must be "never" on mains power for the whole run.
# Usage (repo root):  powershell -ExecutionPolicy Bypass -File scripts\start_momo_window.ps1
$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
$run = if ($env:MOMO_RUN_NAME) { $env:MOMO_RUN_NAME } else { "momo_vitb16_s42" }
$minFreeGB = 10
$maxUsedMiB = 3000

$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) {
  Write-Error "nvidia-smi not found; cannot check the GPU; not starting."
  exit 1
}
$apps = @(& nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>$null)
$busy = @($apps | Where-Object { $_ -match '(?i)python|jupyter|ollama|conda|torch' })
if ($busy.Count -gt 0) {
  Write-Error ("Another GPU job is running, close it first; not starting:`n  " + ($busy -join "`n  "))
  exit 1
}
$used = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
$usedMiB = 0
if (-not [int]::TryParse(([string]$used).Trim(), [ref]$usedMiB)) {
  Write-Error "Could not read GPU memory use from nvidia-smi ('$used'); not starting."
  exit 1
}
if ($usedMiB -gt $maxUsedMiB) {
  Write-Error "GPU memory in use is $usedMiB MiB (> $maxUsedMiB): something else is using the GPU, close it first; not starting."
  exit 1
}
$driveName = [System.IO.Path]::GetPathRoot($root)
$drive = New-Object System.IO.DriveInfo($driveName)
$freeGB = [math]::Round($drive.AvailableFreeSpace / 1GB, 1)
if ($freeGB -lt $minFreeGB) {
  Write-Error "Only $freeGB GB free on $driveName (need at least $minFreeGB GB for checkpoints and logs); not starting."
  exit 1
}
Write-Host "GPU: no other compute job, $usedMiB MiB in use | disk: $freeGB GB free on $driveName"
Write-Host "REMINDER: set Windows sleep to 'Never' on mains power (Settings > System > Power) and keep the PC plugged in for the whole run."
$env:MOMO_RUN_NAME = $run
Write-Host "starting $run | log results/logs/$run.console.log"
Start-Process -FilePath $bash -WorkingDirectory $root `
  -ArgumentList "-lc", "'bash scripts/run_momo.sh; rc=`$?; echo runner exited with code `$rc, press Enter to close; read -r _'"
