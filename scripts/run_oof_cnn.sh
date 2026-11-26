#!/usr/bin/env bash
# Out-of-fold CNN refits (way2_edge_costs.md R2; D018 → D019 fired; protocol D020).
# 4 location-grouped folds from results/tables/oof_cnn_folds.csv (scripts/make_oof_folds.py),
# sequential on one GPU. Each fold = the E019 command with the fold's locations added to the
# D010/D011 exclusions and run name cnn_v3clean_oof_f<k>_s42.
# Restartable: finished folds ("Stage 3 training complete." in their log) are skipped,
# interrupted ones resume from checkpoints/<run>_latest.pt.
# Run from the repo root:   bash scripts/run_oof_cnn.sh            (all folds)
#                           bash scripts/run_oof_cnn.sh 2 3        (only folds 2 and 3)
set -euo pipefail

FOLDS_CSV=results/tables/oof_cnn_folds.csv
BASE_EXCLUDE="Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307"   # D010, D011
pick_python() {
  if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return; fi
  if [ -n "${CONDA_PREFIX:-}" ]; then
    local cp; cp="$(cygpath -u "$CONDA_PREFIX" 2>/dev/null || echo "$CONDA_PREFIX")"
    if [ -x "$cp/python.exe" ]; then echo "$cp/python.exe"; return; fi
  fi
  if [ -x /c/Users/borsh/anaconda3/envs/research/python.exe ]; then
    echo /c/Users/borsh/anaconda3/envs/research/python.exe; return
  fi
  command -v python || command -v python.exe
}
PYTHON="$(pick_python)"
"$PYTHON" -c "import torch; assert torch.cuda.is_available()" || { echo "Python at $PYTHON lacks CUDA torch; set PYTHON=..."; exit 1; }
export GDAL_DATA="${GDAL_DATA:-$("$PYTHON" -c 'import os,sys;print(os.path.join(sys.prefix,"Library","share","gdal"))')}"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
echo "using $PYTHON"
[ -f "$FOLDS_CSV" ] || { echo "missing $FOLDS_CSV (run scripts/make_oof_folds.py)"; exit 1; }
mkdir -p results/logs

FOLDS=("$@"); [ ${#FOLDS[@]} -gt 0 ] || FOLDS=(0 1 2 3)
for k in "${FOLDS[@]}"; do
  run="cnn_v3clean_oof_f${k}_s42"
  log="results/logs/${run}.log"
  if [ -f "$log" ] && grep -q "Stage 3 training complete." "$log"; then
    echo "skip ${run} (finished)"; continue
  fi
  held_out="$(awk -F, -v k="$k" 'NR > 1 && $3 == k {printf "%s%s", sep, $1; sep=","}' "$FOLDS_CSV")"
  [ -n "$held_out" ] || { echo "fold $k has no locations"; exit 1; }
  # K030: host commit memory is near its limit on this machine; a crash costs at most one
  # epoch because every retry resumes from <run>_latest.pt.
  for attempt in $(seq 1 "${MAX_ATTEMPTS:-10}"); do
    resume=()
    if [ -f "checkpoints/${run}_latest.pt" ]; then
      resume=(--resume)
    else
      # K031: a start that died before its first epoch leaves a log and results/stage3_* but no
      # checkpoint; train_cnn.py refuses to overwrite them, so move them aside (never delete).
      tag="crash$(date +%Y%m%d_%H%M%S)"
      mkdir -p results/logs/crashed
      for f in "results/logs/${run}.log" "results/logs/${run}.console.log" "results/stage3_${run#cnn_}"; do
        if [ -e "$f" ]; then
          b="$(basename "$f")"; mv "$f" "results/logs/crashed/${b%.log}.${tag}$([ "${b%.log}" != "$b" ] && echo .log)"
          echo "moved stale $f -> results/logs/crashed/ (${tag})"
        fi
      done
    fi
    echo "=== ${run} attempt ${attempt} ${resume[*]:-} ($(date)) held out: ${held_out} ==="
    if "$PYTHON" scripts/train_cnn.py --init mae --target v3 \
         --manifest_train data/processed/tile_manifest_physical_v3_train.csv \
         --manifest_val data/processed/tile_manifest_physical_v3_val.csv \
         --exclude_locations "${BASE_EXCLUDE},${held_out}" \
         --seed 42 --run_name "$run" ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "results/logs/${run}.console.log"; then
      break
    fi
    echo "!!! ${run} attempt ${attempt} failed ($(date)); retrying in 60 s"
    sleep 60
  done
  grep -q "Stage 3 training complete." "$log" || { echo "${run} did not finish after ${MAX_ATTEMPTS:-10} attempts"; exit 1; }
done
echo "all OOF folds finished ($(date))"
