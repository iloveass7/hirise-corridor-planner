#!/usr/bin/env bash
# Out-of-fold CNN refits for the recipe-v2 winner (D043 Task 10; protocol D020, as scripts/run_oof_cnn.sh).
# 4 location-grouped folds from results/tables/oof_cnn_folds.csv (scripts/make_oof_folds.py),
# sequential on one GPU. Each fold = the winner's D043 recipe command with the fold's locations added
# to the D010/D011 exclusions and run name cnn_<set>_oof_f<k>_s42 (the names cnn_maps.CNN_SETS expects).
# Environment:
#   CR2_SET         REQUIRED  recipe2 (ImageNet init) | recipe2_maev2 (MAE-v2 init)
#   CR2_AUX_WEIGHT  REQUIRED  aux soft-risk loss weight lambda of the winner (same as its full run)
#   CR2_MAE_CKPT    REQUIRED iff CR2_SET=recipe2_maev2 (e.g. checkpoints/mae_v2_s42_last.pt); refused otherwise
# Restartable: finished folds ("Stage 3 training complete." in their log) are skipped,
# interrupted ones resume from checkpoints/<run>_latest.pt.
# Run from the repo root:   CR2_SET=recipe2 CR2_AUX_WEIGHT=0.1 bash scripts/run_oof_cnn_recipe2.sh        (all folds)
#                           ... bash scripts/run_oof_cnn_recipe2.sh 2 3                                    (only folds 2 and 3)
set -euo pipefail

FOLDS_CSV=results/tables/oof_cnn_folds.csv
BASE_EXCLUDE="Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307"   # D010, D011

[ -n "${CR2_SET:-}" ] || { echo "CR2_SET is required (recipe2 | recipe2_maev2)"; exit 1; }
[ -n "${CR2_AUX_WEIGHT:-}" ] || { echo "CR2_AUX_WEIGHT is required (lambda of the winner's full run)"; exit 1; }
[[ "$CR2_AUX_WEIGHT" =~ ^[0-9]*\.?[0-9]+$ ]] && awk "BEGIN{exit !($CR2_AUX_WEIGHT > 0)}" || { echo "CR2_AUX_WEIGHT must be a number > 0 (0 would switch the aux head off = not recipe v2), got '${CR2_AUX_WEIGHT}'"; exit 1; }
case "$CR2_SET" in
  recipe2)
    [ -z "${CR2_MAE_CKPT:-}" ] || { echo "CR2_MAE_CKPT is only used with CR2_SET=recipe2_maev2; clear it with: unset CR2_MAE_CKPT (bash) / Remove-Item Env:CR2_MAE_CKPT (PowerShell)"; exit 1; }
    init_args=(--init imagenet) ;;
  recipe2_maev2)
    [ -n "${CR2_MAE_CKPT:-}" ] || { echo "CR2_SET=recipe2_maev2 needs CR2_MAE_CKPT (e.g. checkpoints/mae_v2_s42_last.pt)"; exit 1; }
    [ -f "$CR2_MAE_CKPT" ] || { echo "CR2_MAE_CKPT not found: $CR2_MAE_CKPT"; exit 1; }
    init_args=(--init mae --mae_checkpoint "$CR2_MAE_CKPT") ;;
  *) echo "CR2_SET must be recipe2 or recipe2_maev2, got '${CR2_SET}'"; exit 1 ;;
esac

pick_python() {
  if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return; fi
  # the research env first: the login shell of a new window re-activates conda base,
  # so CONDA_PREFIX there points at base (no CUDA torch)
  if [ -x /c/Users/borsh/anaconda3/envs/research/python.exe ]; then
    echo /c/Users/borsh/anaconda3/envs/research/python.exe; return
  fi
  if [ -n "${CONDA_PREFIX:-}" ]; then
    local cp; cp="$(cygpath -u "$CONDA_PREFIX" 2>/dev/null || echo "$CONDA_PREFIX")"
    if [ -x "$cp/python.exe" ]; then echo "$cp/python.exe"; return; fi
  fi
  command -v python || command -v python.exe
}
PYTHON="$(pick_python)"
"$PYTHON" -c "import torch; assert torch.cuda.is_available()" || { echo "Python at $PYTHON lacks CUDA torch; set PYTHON=..."; exit 1; }
export GDAL_DATA="${GDAL_DATA:-$("$PYTHON" -c 'import os,sys;print(os.path.join(sys.prefix,"Library","share","gdal"))')}"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
echo "using $PYTHON | set ${CR2_SET} | aux weight ${CR2_AUX_WEIGHT} | MAE ckpt ${CR2_MAE_CKPT:-none (imagenet)}"
[ -f "$FOLDS_CSV" ] || { echo "missing $FOLDS_CSV (run scripts/make_oof_folds.py)"; exit 1; }
mkdir -p results/logs

FOLDS=("$@"); [ ${#FOLDS[@]} -gt 0 ] || FOLDS=(0 1 2 3)
for k in "${FOLDS[@]}"; do
  run="cnn_${CR2_SET}_oof_f${k}_s42"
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
      # K031: a start that died before its first epoch leaves a log, results/stage3_*, the train-log
      # CSV and possibly _best.pt / _epoch_*.pt (written before _latest.pt) but no _latest.pt;
      # train_cnn.py refuses to overwrite them, so move them aside (never delete).
      tag="crash$(date +%Y%m%d_%H%M%S)"
      mkdir -p results/logs/crashed
      for f in "results/logs/${run}.log" "results/logs/${run}.console.log" "results/stage3_${run#cnn_}" \
               "data/processed/${run}_train_log.csv" "checkpoints/${run}_best.pt" "checkpoints/${run}"_epoch_*.pt; do
        if [ -e "$f" ]; then
          b="$(basename "$f")"; mv "$f" "results/logs/crashed/${b%.log}.${tag}$([ "${b%.log}" != "$b" ] && echo .log)"
          echo "moved stale $f -> results/logs/crashed/ (${tag})"
        fi
      done
    fi
    echo "=== ${run} attempt ${attempt} ${resume[*]:-} ($(date)) held out: ${held_out} ==="
    set +e
    "$PYTHON" scripts/train_cnn.py "${init_args[@]}" --target v3 \
         --manifest_train data/processed/tile_manifest_physical_v3_train.csv \
         --manifest_val data/processed/tile_manifest_physical_v3_val.csv \
         --exclude_locations "${BASE_EXCLUDE},${held_out}" \
         --seed 42 --encoder_lr 1e-4 --loss_on_logits --aux_risk_weight "$CR2_AUX_WEIGHT" \
         --select_on per_location_pr_auc --run_name "$run" ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "results/logs/${run}.console.log"
    rc=${PIPESTATUS[0]}
    set -e
    if [ "$rc" -eq 0 ]; then
      break
    fi
    if [ "$rc" -eq 4 ]; then
      echo "!!! ${run} HEALTH STOP (exit 4): non-finite train loss; inspect ${log}, then resume manually (not retrying: stop and ask the owner) ($(date))"
      exit 4
    fi
    echo "!!! ${run} attempt ${attempt} failed with exit ${rc} ($(date)); retrying in 60 s"
    sleep 60
  done
  grep -q "Stage 3 training complete." "$log" || { echo "${run} did not finish after ${MAX_ATTEMPTS:-10} attempts"; exit 1; }
done
echo "all OOF folds finished ($(date))"
