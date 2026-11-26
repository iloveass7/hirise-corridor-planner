#!/usr/bin/env bash
# MAE v2 pretraining run (E037, D044): scripts/train_mae_v2.py with the §3 defaults on the clean train
# tiles. Parameters come from environment variables:
#   MAE2_EPOCHS    REQUIRED  epoch count (D044 as amended 2026-10-31: 200; max 280 = ~8 h at 99 s/epoch);
#                            below 20, stop and ask the owner (the runner refuses < 20 unless
#                            MAE2_ALLOW_UNDER_20=1, set only after the owner approved the count)
#   MAE2_ALLOW_UNDER_20  1 = accept MAE2_EPOCHS in 1..19 (owner override; echoed into the console log)
#   MAE2_RUN_NAME  default mae_v2_s42
#   MAE2_BATCH     default 16 (8 if 16 ran out of memory in the smoke run)
# Restartable: a finished run ("MAE v2 pretraining complete." in its log) is skipped, an interrupted one
# resumes from checkpoints/<run>_latest.pt (--resume); otherwise the run starts fresh. A health stop
# (exit 3: NaN loss, monitor loss not falling, encoder not moving) is NOT retried: stop and ask the owner.
# Neither is a deterministic refusal (exit 5: outputs exist / run finished, --resume flags differ, bad
# flags, export check failed), nor a finished-but-unmarked run (<run>_last.pt without the log marker).
# Run from the repo root (normally through scripts/start_mae_v2_window.ps1):
#   MAE2_EPOCHS=200 bash scripts/run_mae_v2.sh
set -euo pipefail

RUN="${MAE2_RUN_NAME:-mae_v2_s42}"
BATCH="${MAE2_BATCH:-16}"

[ -n "${MAE2_EPOCHS:-}" ] || { echo "MAE2_EPOCHS is required (D044 as amended 2026-10-31: 200)"; exit 1; }
ALLOW_UNDER_20="${MAE2_ALLOW_UNDER_20:-0}"
[ "$ALLOW_UNDER_20" = 0 ] || [ "$ALLOW_UNDER_20" = 1 ] || { echo "MAE2_ALLOW_UNDER_20 must be 0 or 1, got '${ALLOW_UNDER_20}'"; exit 1; }
MIN_EPOCHS=20; [ "$ALLOW_UNDER_20" = 1 ] && MIN_EPOCHS=1
[[ "$MAE2_EPOCHS" =~ ^[0-9]+$ ]] && [ "$MAE2_EPOCHS" -ge "$MIN_EPOCHS" ] && [ "$MAE2_EPOCHS" -le 280 ] || { echo "MAE2_EPOCHS must be an integer in ${MIN_EPOCHS}..280 (below 20 only with MAE2_ALLOW_UNDER_20=1 after the owner approved it), got '${MAE2_EPOCHS}'"; exit 1; }
OVERRIDE_NOTE=""
if [ "$MAE2_EPOCHS" -lt 20 ]; then
  OVERRIDE_NOTE="OWNER OVERRIDE: MAE2_ALLOW_UNDER_20=1, MAE2_EPOCHS=${MAE2_EPOCHS} (< 20, below the plan's minimum)"
fi
[[ "$BATCH" =~ ^[0-9]+$ ]] && [ "$BATCH" -ge 1 ] || { echo "MAE2_BATCH must be a positive integer, got '${BATCH}'"; exit 1; }
[[ "$RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "MAE2_RUN_NAME is not a valid run name: '${RUN}'"; exit 1; }
[[ "$RUN" != *smoke* ]] || { echo "MAE2_RUN_NAME contains 'smoke': the full run needs a non-smoke name"; exit 1; }
[ -z "$OVERRIDE_NOTE" ] || echo "$OVERRIDE_NOTE"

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
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
echo "using $PYTHON | run ${RUN} | epochs ${MAE2_EPOCHS} | batch ${BATCH}"
mkdir -p results/logs

log="results/logs/${RUN}.log"
if [ -f "$log" ] && grep -q "MAE v2 pretraining complete." "$log"; then
  echo "skip ${RUN} (finished)"; exit 0
fi
if [ -f "checkpoints/${RUN}_last.pt" ]; then
  echo "!!! checkpoints/${RUN}_last.pt exists but ${log} has no completion marker (finished but unmarked, e.g. a failed export check); not retrying: stop and ask the owner"
  exit 5
fi
# K030: host commit memory is near its limit on this machine; a crash costs at most one epoch
# because every retry resumes from <run>_latest.pt.
for attempt in $(seq 1 "${MAX_ATTEMPTS:-10}"); do
  resume=()
  if [ -f "checkpoints/${RUN}_latest.pt" ]; then
    resume=(--resume)
  else
    # K031: a start that died before its first epoch leaves a log and results/mae_v2/<run> but no
    # checkpoint; train_mae_v2.py refuses to overwrite them, so move them aside (never delete).
    tag="crash$(date +%Y%m%d_%H%M%S)"
    mkdir -p results/logs/crashed
    for f in "results/logs/${RUN}.log" "results/logs/${RUN}.console.log" "results/mae_v2/${RUN}" \
             "data/processed/${RUN}_log.csv"; do
      if [ -e "$f" ]; then
        b="$(basename "$f")"
        case "$b" in
          *.log) dst="results/logs/crashed/${b%.log}.${tag}.log" ;;
          *.csv) dst="results/logs/crashed/${b%.csv}.${tag}.csv" ;;
          *)     dst="results/logs/crashed/${b}.${tag}" ;;
        esac
        mv "$f" "$dst"
        echo "moved stale $f -> ${dst}"
      fi
    done
  fi
  echo "=== ${RUN} attempt ${attempt} ${resume[*]:-} ($(date)) ===" | tee -a "results/logs/${RUN}.console.log"
  [ -z "$OVERRIDE_NOTE" ] || echo "$OVERRIDE_NOTE" | tee -a "results/logs/${RUN}.console.log"
  set +e
  "$PYTHON" scripts/train_mae_v2.py --run_name "$RUN" --epochs "$MAE2_EPOCHS" --batch_size "$BATCH" \
       --seed 42 ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "results/logs/${RUN}.console.log"
  rc=${PIPESTATUS[0]}
  set -e
  if [ "$rc" -eq 0 ]; then
    break
  fi
  if [ "$rc" -eq 3 ]; then
    echo "!!! ${RUN} HEALTH STOP (exit 3, see ${log}); not retrying: stop and ask the owner ($(date))"
    exit 3
  fi
  if [ "$rc" -eq 5 ]; then
    echo "!!! ${RUN} FATAL (exit 5: deterministic refusal or failed export check, see ${log} / console log); not retrying: stop and ask the owner ($(date))"
    exit 5
  fi
  echo "!!! ${RUN} attempt ${attempt} failed with exit ${rc} ($(date)); retrying in 60 s"
  sleep 60
done
grep -q "MAE v2 pretraining complete." "$log" || { echo "${RUN} did not finish after ${MAX_ATTEMPTS:-10} attempts"; exit 1; }
echo "${RUN} finished ($(date))"
