#!/usr/bin/env bash
# cnn native training run (plan 2026-11-08-cnn-native): A's recipe (E035 / D043) with the 2x-resolution
# image (1024^2 input -> 512^2 output, --arch deeplab_mbv3_native2). Only differences from A: the input
# and batch 4 x grad_accum 2 (effective 8). Parameters come from environment variables:
#   CN_RUN_NAME  default cnn_native_s42
#   CN_BATCH     default 4   (CN_BATCH x CN_ACCUM must be 8)
#   CN_ACCUM     default 2
#   DRY_RUN=1    print the training command and exit 0 (no CUDA / busy check; missing manifests only warned)
# Needs the native manifests data/processed/tile_manifest_physical_v3_{train,val}_native2.csv
# (scripts/make_native_tiles.py, owner-run). Refuses to start if another train_cnn.py / corridor_p0.py /
# precompute_graphs.py python process is alive.
# Restartable: a finished run ("Stage 3 training complete." in its log) is skipped, an interrupted one
# resumes from checkpoints/<run>_latest.pt (--resume); otherwise the run starts fresh.
# Run from the repo root (normally through scripts/start_cnn_native_window.ps1):
#   bash scripts/run_cnn_native.sh
set -euo pipefail

RUN="${CN_RUN_NAME:-cnn_native_s42}"
BATCH="${CN_BATCH:-4}"
ACCUM="${CN_ACCUM:-2}"
BASE_EXCLUDE="Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307"   # D010, D011
MAN_TRAIN="data/processed/tile_manifest_physical_v3_train_native2.csv"
MAN_VAL="data/processed/tile_manifest_physical_v3_val_native2.csv"
DRY_RUN="${DRY_RUN:-0}"

[[ "$BATCH" =~ ^[0-9]+$ && "$ACCUM" =~ ^[0-9]+$ ]] || { echo "CN_BATCH and CN_ACCUM must be integers, got '${BATCH}' / '${ACCUM}'"; exit 1; }
[ $((BATCH * ACCUM)) -eq 8 ] || { echo "CN_BATCH x CN_ACCUM must be 8 (effective batch of A), got ${BATCH} x ${ACCUM}"; exit 1; }
[[ "$RUN" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "CN_RUN_NAME must be [A-Za-z0-9_.-]+, got '${RUN}'"; exit 1; }

for m in "$MAN_TRAIN" "$MAN_VAL"; do
  if [ ! -f "$m" ]; then
    if [ "$DRY_RUN" = "1" ]; then echo "!!! DRY_RUN: native manifest missing: $m (the real run would refuse)"
    else echo "native manifest missing: $m (build it with scripts/make_native_tiles.py); not starting"; exit 1; fi
  fi
done

train_cmd=(scripts/train_cnn.py --arch deeplab_mbv3_native2 --init imagenet --target v3
  --manifest_train "$MAN_TRAIN" --manifest_val "$MAN_VAL"
  --exclude_locations "$BASE_EXCLUDE"
  --seed 42 --encoder_lr 1e-4 --loss_on_logits --aux_risk_weight 0.1
  --select_on per_location_pr_auc --batch_size "$BATCH" --grad_accum "$ACCUM" --run_name "$RUN")

if [ "$DRY_RUN" = "1" ]; then
  echo "DRY_RUN: python ${train_cmd[*]} [--resume if checkpoints/${RUN}_latest.pt exists]"
  exit 0
fi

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
echo "using $PYTHON | run ${RUN} | batch ${BATCH} x accum ${ACCUM}"
mkdir -p results/logs

log="results/logs/${RUN}.log"
if [ -f "$log" ] && grep -q "Stage 3 training complete." "$log"; then
  echo "skip ${RUN} (finished)"; exit 0
fi
# busy check (as scripts/run_final_test.sh): another train_cnn / corridor_p0 / precompute_graphs python job
"$PYTHON" scripts/fp_busy_check.py || { echo "machine busy (see reasons above); not starting"; exit 1; }

# K030: host commit memory is near its limit on this machine; a crash costs at most one epoch
# because every retry resumes from <run>_latest.pt.
for attempt in $(seq 1 "${MAX_ATTEMPTS:-10}"); do
  resume=()
  if [ -f "checkpoints/${RUN}_latest.pt" ]; then
    resume=(--resume)
  else
    # K031: a start that died before its first epoch leaves a log, results/stage3_*, the train-log
    # CSV and possibly _best.pt / _epoch_*.pt but no _latest.pt; train_cnn.py refuses to overwrite
    # them, so move them aside (never delete).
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
  "$PYTHON" "${train_cmd[@]}" ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "results/logs/${RUN}.console.log"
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
