#!/usr/bin/env bash
# Corridor-judge training runs (D038, plan Task 6 Step 5), ONE GPU job at a time, in this order:
#   subset  --mode subset                                   -> ${PREFIX}_k3_subset.json            (CPU, seconds)
#   mlp     --mode cv --model mlp, then fit mlp main  s42 s123 s7   (E*_mlp from the CV json)
#   gnn     --mode cv --model gnn, then fit gnn main  s42 s123 s7   (E*_gnn)      -> day-4 GNN gate
#   nounc   fit gnn nounc s42 s123 s7                       (E*_gnn)
#   k3      fit gnn k3    s42 s123 s7                       (E*_gnn, subset of ${PREFIX}_k3_subset.json)
# Restartable: a step whose final output exists is skipped (subset json; CV json; a fit's val scores CSV).
# A fit whose checkpoint exists but whose scores CSV does not (crash after training) is scored with
# --mode score (scoring is never a reason to retrain). CV csv without json = partial: stop and inspect.
# Seed-failure rule (D038): a fit that ends WITHOUT a checkpoint and with exit 3 (non-finite train loss) or
# 5 (exception inside the training loop) - both decided before any val access, both leave a FAILED json -
# is a failed training; it is recorded as one line in <logs>/judge_train_fit_<model>_<tag>_s<seed>.failures
# and retrained ONCE with the same seed and settings; a second failure marks the seed "NOT TRAINED" and the
# runner moves on (the controller applies the day-4 gate / E032). Any OTHER exit without a checkpoint
# (refusal, bad data, CUDA missing, the python child killed from outside, OOM kill) is NOT counted: the
# runner stops for inspection (review M3). A closed window / power cut is simply re-run on restart.
# Status: after the gnn stage and at the end, train_judge.py --mode status is written to
# <logs>/judge_train_status.txt (older copies rotated) with the GNN GATE line (review M4).
# A failing CV or subset step stops the runner (no fit without E*).
# Launch detached (K030/K031: nothing else on the GPU):  powershell -File scripts/start_judge_train_window.ps1
#
#   JT_STAGES="subset mlp gnn nounc k3"   stages to run, in this order (drop k3, then nounc, if time is short)
#   JT_DEVICE=cuda|cpu|auto  (default cuda; cpu also hides the GPU with CUDA_VISIBLE_DEVICES=)
#   JT_THREADS=4              OMP / MKL / torch threads
#   JT_PREFIX=results/tables/judge   JT_CKPT_DIR=checkpoints/judge
#   JT_NPZ_DIR / JT_OUTCOMES_PREFIX  candidate data (default: train_judge.py defaults results/judge,
#                                    results/tables/judge_cands)
#   JT_LOG_DIR=results/logs   per-step logs and the .failures files
#   JT_ALLOW_BUSY=1          skip the best-effort "another python process holds the GPU" check
set -u
cd "$(dirname "$0")/.."
PREFIX=${JT_PREFIX:-results/tables/judge}
CKPT=${JT_CKPT_DIR:-checkpoints/judge}
DEVICE=${JT_DEVICE:-cuda}
THREADS=${JT_THREADS:-4}
STAGES=${JT_STAGES:-subset mlp gnn nounc k3}
SEEDS="42 123 7"
LOGS=${JT_LOG_DIR:-results/logs}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
if [ "$DEVICE" = "cpu" ]; then export CUDA_VISIBLE_DEVICES=; fi
mkdir -p "$LOGS"
DATA=()
[ -n "${JT_NPZ_DIR:-}" ] && DATA+=(--npz_dir "$JT_NPZ_DIR")
[ -n "${JT_OUTCOMES_PREFIX:-}" ] && DATA+=(--outcomes_prefix "$JT_OUTCOMES_PREFIX")

if [ "$DEVICE" != "cpu" ] && [ "${JT_ALLOW_BUSY:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  busy=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -i python)
  if [ -n "$busy" ]; then
    echo "GPU holds a python process (K030: one GPU job at a time) - not starting:"; echo "$busy"
    echo "(set JT_ALLOW_BUSY=1 if this is a false alarm)"; exit 1
  fi
fi

tj() {   # log_name, args... -> runs train_judge.py with the common options, output to its own log
  local name=$1; shift
  local log="${LOGS}/judge_train_${name}.log"
  [ -f "$log" ] && mv "$log" "${log%.log}.$(date +%Y%m%d_%H%M%S_%N).log"
  echo "  start ${name} $(date)"
  conda run --no-capture-output -n research python scripts/train_judge.py "$@" --out_prefix "$PREFIX" \
    --ckpt_dir "$CKPT" --device "$DEVICE" --threads "$THREADS" "${DATA[@]}" > "$log" 2>&1
  local rc=$?
  echo "  end ${name} $(date) (exit ${rc})"
  return $rc
}

do_subset() {
  if [ -f "${PREFIX}_k3_subset.json" ]; then echo "skip subset (done)"; return 0; fi
  tj subset --mode subset || { echo "subset FAILED - stopping"; exit 1; }
}

do_cv() {   # model
  local m=$1
  if [ -f "${PREFIX}_cv_${m}.json" ]; then echo "skip cv ${m} (done)"; return 0; fi
  if [ -f "${PREFIX}_cv_${m}.csv" ]; then echo "cv ${m}: csv without json (partial) - stopping, inspect"; exit 1; fi
  tj "cv_${m}" --mode cv --model "$m" || { echo "cv ${m} FAILED - stopping (no fit without E*)"; exit 1; }
}

do_fit() {   # model tag seed
  local m=$1 t=$2 s=$3
  local name="${m}_${t}_s${s}"
  local ck="${CKPT}/judge_${name}.pt" sc="${PREFIX}_scores_${name}_val.csv"
  local fails="${LOGS}/judge_train_fit_${name}.failures"
  if [ -f "$sc" ]; then echo "skip fit ${name} (done)"; return 0; fi
  if [ ! -f "$ck" ]; then
    local nf=0
    [ -f "$fails" ] && nf=$(grep -c . "$fails")
    while [ "$nf" -lt 2 ] && [ ! -f "$ck" ]; do
      tj "fit_${name}" --mode fit --model "$m" --tag "$t" --seed "$s"
      local rc=$?
      if [ ! -f "$ck" ]; then
        if [ $rc -ne 3 ] && [ $rc -ne 5 ]; then   # not a D038 training failure: do not count, stop
          echo "fit ${name}: exit ${rc} without checkpoint and not a training failure (3/5) - NOT counted;" \
            "stopping, inspect ${LOGS}/judge_train_fit_${name}.log"
          status; exit 1
        fi
        nf=$((nf + 1))
        echo "fit ${name} attempt failed: exit ${rc} $(date) (see ${LOGS}/judge_train_fit_${name}.log)" >> "$fails"
        echo "fit ${name}: training failure ${nf}/2 (exit ${rc})"
      fi
    done
    if [ ! -f "$ck" ]; then echo "fit ${name}: SEED NOT TRAINED (2 failures, D038) - moving on"; return 0; fi
  fi
  if [ ! -f "$sc" ]; then   # trained (checkpoint exists) but not scored yet: score val once, never retrain
    tj "score_${name}" --mode score --model "$m" --tag "$t" --seed "$s" \
      || { echo "score ${name} FAILED (checkpoint kept; not a seed failure) - stopping, inspect"; exit 1; }
  fi
}

status() {   # train_judge.py --mode status -> <logs>/judge_train_status.txt (never fatal)
  local f="${LOGS}/judge_train_status.txt"
  [ -f "$f" ] && mv "$f" "${f%.txt}.$(date +%Y%m%d_%H%M%S_%N).txt"
  conda run --no-capture-output -n research python scripts/train_judge.py --mode status --out_prefix "$PREFIX" \
    --ckpt_dir "$CKPT" --log_dir "$LOGS" > "$f" 2>&1
  cat "$f"
  return 0
}

echo "judge train start $(date) | device ${DEVICE} | threads ${THREADS} | stages ${STAGES} | prefix ${PREFIX}"
for st in $STAGES; do
  case "$st" in
    subset) do_subset ;;
    mlp) do_cv mlp; for s in $SEEDS; do do_fit mlp main "$s"; done ;;
    gnn) do_cv gnn; for s in $SEEDS; do do_fit gnn main "$s"; done; status ;;
    nounc) do_cv gnn; for s in $SEEDS; do do_fit gnn nounc "$s"; done ;;
    k3) do_subset; do_cv gnn; for s in $SEEDS; do do_fit gnn k3 "$s"; done ;;
    *) echo "unknown stage ${st}"; exit 2 ;;
  esac
done
status
echo "judge train all done $(date)"
