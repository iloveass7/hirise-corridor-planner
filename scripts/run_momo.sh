#!/usr/bin/env bash
# E041 (D045): full MOMO ViT-B/16 + UNetFormer fine-tune on the v3 clean train set, run on the owner's
# RTX 3060 Ti 8 GB (batch 4 x grad_accum 2 = effective 8). Exactly the D045 command; the argument list
# below is the only copy, scripts/check_momo_launch.py checks it against the D045 E041 values before the
# first attempt. Parameters come from environment variables (all optional):
#   MOMO_RUN_NAME  default momo_vitb16_s42
#   MAX_ATTEMPTS   default 10
#   PYTHON         interpreter override (default: the momo env, which has timm)
# Restartable: a finished run ("Stage 3 training complete." in its log) is skipped, an interrupted one
# resumes from checkpoints/<run>_latest.pt (--resume); otherwise the run starts fresh.
# Run from the repo root (normally through scripts/start_momo_window.ps1):
#   bash scripts/run_momo.sh
set -euo pipefail

RUN="${MOMO_RUN_NAME:-momo_vitb16_s42}"
BASE_EXCLUDE="Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307"   # D010, D011

pick_python() {
  if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return; fi
  # the momo env first (timm + CUDA torch): the login shell of a new window re-activates conda base,
  # so CONDA_PREFIX there points at base (no CUDA torch, no timm)
  if [ -x /c/Users/borsh/anaconda3/envs/momo/python.exe ]; then
    echo /c/Users/borsh/anaconda3/envs/momo/python.exe; return
  fi
  if [ -n "${CONDA_PREFIX:-}" ]; then
    local cp; cp="$(cygpath -u "$CONDA_PREFIX" 2>/dev/null || echo "$CONDA_PREFIX")"
    if [ -x "$cp/python.exe" ]; then echo "$cp/python.exe"; return; fi
  fi
  command -v python || command -v python.exe
}
PYTHON="$(pick_python)"
"$PYTHON" -c "import torch, timm; assert torch.cuda.is_available()" || { echo "Python at $PYTHON lacks CUDA torch or timm (the momo env); set PYTHON=..."; exit 1; }
export GDAL_DATA="${GDAL_DATA:-$("$PYTHON" -c 'import os,sys;print(os.path.join(sys.prefix,"Library","share","gdal"))')}"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
echo "using $PYTHON | run ${RUN}"
mkdir -p results/logs

log="results/logs/${RUN}.log"
if [ -f "$log" ] && grep -q "Stage 3 training complete." "$log"; then
  echo "skip ${RUN} (finished)"; exit 0
fi

# The ONE copy of the D045 E041 argument list (without --resume).
train_args=(--arch momo_vitb16 --momo_weights checkpoints/external/momo_vitb16_tensors.pt --init imagenet
            --target v3
            --manifest_train data/processed/tile_manifest_physical_v3_train.csv
            --manifest_val data/processed/tile_manifest_physical_v3_val.csv
            --exclude_locations "$BASE_EXCLUDE"
            --seed 42 --encoder_lr 1e-4 --layer_decay 0.65 --decoder_lr 1e-3
            --loss_on_logits --select_on per_location_pr_auc
            --batch_size 4 --grad_accum 2 --periodic_every 0 --run_name "$RUN")
"$PYTHON" scripts/check_momo_launch.py "${train_args[@]}" || { echo "!!! D045 pre-launch check failed; not starting ${RUN}"; exit 1; }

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
  "$PYTHON" scripts/train_cnn.py "${train_args[@]}" ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "results/logs/${RUN}.console.log"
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
