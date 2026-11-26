#!/usr/bin/env bash
# Recipe-v2 CNN training run (D043): candidate A (ImageNet init, E035) or candidate B (MAE-v2 init).
# Exactly the D043 command on the v3 clean train set; parameters come from environment variables:
#   CR2_AUX_WEIGHT  REQUIRED  aux soft-risk loss weight lambda (from scripts/aux_grad_balance.py / D043)
#   CR2_RUN_NAME    default cnn_recipe2_s42 (imagenet) / cnn_recipe2_maev2_s42 (mae)
#   CR2_INIT        imagenet (default) | mae
#   CR2_MAE_CKPT    REQUIRED iff CR2_INIT=mae (e.g. checkpoints/mae_v2_s42_last.pt); refused otherwise
# Restartable: a finished run ("Stage 3 training complete." in its log) is skipped, an interrupted one
# resumes from checkpoints/<run>_latest.pt (--resume); otherwise the run starts fresh.
# Run from the repo root (normally through scripts/start_cnn_recipe2_window.ps1):
#   CR2_AUX_WEIGHT=0.1 bash scripts/run_cnn_recipe2.sh
set -euo pipefail

INIT="${CR2_INIT:-imagenet}"
# default run name by init: A (imagenet) cnn_recipe2_s42, B (mae) cnn_recipe2_maev2_s42 (the names cnn_maps.CNN_SETS expects)
if [ "$INIT" = mae ]; then RUN="${CR2_RUN_NAME:-cnn_recipe2_maev2_s42}"; else RUN="${CR2_RUN_NAME:-cnn_recipe2_s42}"; fi
BASE_EXCLUDE="Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307"   # D010, D011

[ -n "${CR2_AUX_WEIGHT:-}" ] || { echo "CR2_AUX_WEIGHT is required (lambda from scripts/aux_grad_balance.py / D043)"; exit 1; }
[[ "$CR2_AUX_WEIGHT" =~ ^[0-9]*\.?[0-9]+$ ]] && awk "BEGIN{exit !($CR2_AUX_WEIGHT > 0)}" || { echo "CR2_AUX_WEIGHT must be a number > 0 (0 would switch the aux head off = not recipe v2), got '${CR2_AUX_WEIGHT}'"; exit 1; }
case "$INIT" in
  imagenet)
    [ -z "${CR2_MAE_CKPT:-}" ] || { echo "CR2_MAE_CKPT is only used with CR2_INIT=mae (got CR2_INIT=imagenet); clear it with: unset CR2_MAE_CKPT (bash) / Remove-Item Env:CR2_MAE_CKPT (PowerShell)"; exit 1; }
    init_args=(--init imagenet) ;;
  mae)
    [ -n "${CR2_MAE_CKPT:-}" ] || { echo "CR2_INIT=mae needs CR2_MAE_CKPT (e.g. checkpoints/mae_v2_s42_last.pt)"; exit 1; }
    [ -f "$CR2_MAE_CKPT" ] || { echo "CR2_MAE_CKPT not found: $CR2_MAE_CKPT"; exit 1; }
    init_args=(--init mae --mae_checkpoint "$CR2_MAE_CKPT") ;;
  *) echo "CR2_INIT must be imagenet or mae, got '${INIT}'"; exit 1 ;;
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
echo "using $PYTHON | run ${RUN} | init ${INIT} | aux weight ${CR2_AUX_WEIGHT} | MAE ckpt ${CR2_MAE_CKPT:-none (imagenet)}"
mkdir -p results/logs

log="results/logs/${RUN}.log"
if [ -f "$log" ] && grep -q "Stage 3 training complete." "$log"; then
  echo "skip ${RUN} (finished)"; exit 0
fi
# K030: host commit memory is near its limit on this machine; a crash costs at most one epoch
# because every retry resumes from <run>_latest.pt.
for attempt in $(seq 1 "${MAX_ATTEMPTS:-10}"); do
  resume=()
  if [ -f "checkpoints/${RUN}_latest.pt" ]; then
    resume=(--resume)
  else
    # K031: a start that died before its first epoch leaves a log, results/stage3_*, the train-log
    # CSV and possibly _best.pt / _epoch_*.pt (written before _latest.pt) but no _latest.pt;
    # train_cnn.py refuses to overwrite them, so move them aside (never delete).
    tag="crash$(date +%Y%m%d_%H%M%S)"
    mkdir -p results/logs/crashed
    for f in "results/logs/${RUN}.log" "results/logs/${RUN}.console.log" "results/stage3_${RUN#cnn_}" \
             "data/processed/${RUN}_train_log.csv" "checkpoints/${RUN}_best.pt" "checkpoints/${RUN}"_epoch_*.pt; do
      if [ -e "$f" ]; then
        b="$(basename "$f")"; mv "$f" "results/logs/crashed/${b%.log}.${tag}$([ "${b%.log}" != "$b" ] && echo .log)"
        echo "moved stale $f -> results/logs/crashed/ (${tag})"
      fi
    done
  fi
  echo "=== ${RUN} attempt ${attempt} ${resume[*]:-} ($(date)) ==="
  set +e
  "$PYTHON" scripts/train_cnn.py "${init_args[@]}" --target v3 \
       --manifest_train data/processed/tile_manifest_physical_v3_train.csv \
       --manifest_val data/processed/tile_manifest_physical_v3_val.csv \
       --exclude_locations "$BASE_EXCLUDE" \
       --seed 42 --encoder_lr 1e-4 --loss_on_logits --aux_risk_weight "$CR2_AUX_WEIGHT" \
       --select_on per_location_pr_auc --run_name "$RUN" ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "results/logs/${RUN}.console.log"
  rc=${PIPESTATUS[0]}
  set -e
  if [ "$rc" -eq 0 ]; then
    break
  fi
  if [ "$rc" -eq 4 ]; then
    echo "!!! ${RUN} HEALTH STOP (exit 4): non-finite train loss; inspect ${log}, then resume manually (not retrying: stop and ask the owner) ($(date))"
    exit 4
  fi
  echo "!!! ${RUN} attempt ${attempt} failed with exit ${rc} ($(date)); retrying in 60 s"
  sleep 60
done
grep -q "Stage 3 training complete." "$log" || { echo "${RUN} did not finish after ${MAX_ATTEMPTS:-10} attempts"; exit 1; }
echo "${RUN} finished ($(date))"
