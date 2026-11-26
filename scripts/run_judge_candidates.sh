#!/usr/bin/env bash
# Corridor-judge candidate generation (D038, plan Task 4 Step 6): val shards in parallel, then --mode check
# on val; then train shards in parallel, then --mode check on train.
#
# Restart = rerun this script (or the window launcher). Per shard it asks
# `judge_candidates.py --mode state` and acts on the answer:
#   done              all four final files exist -> skip
#   done_parts_left   final files exist and a stale parts dir is left -> skip, with a warning (inspect it)
#   partial           only SOME final files exist (a merge was interrupted after a rename) -> do NOT start;
#                     the shard's parts dir is still intact: inspect, remove the partial final files, rerun
#   resume            a <shard>_parts/ dir exists and no final file -> rerun the same command: plan skips the
#                     finished chunks (--chunk_tiles tiles each), redoes the chunk in progress, then merges
#   fresh             -> start
# A shard whose run identity differs from its parts dir (other settings, code, data or checkpoints) exits 4
# and the runner stops: runs are never mixed. Any non-zero shard exit stops the runner before the check.
# A set's check runs only when all its shards are complete; _check.json is written only when the check passes
# and is skipped on restart only if its "pass" is true. A failing val check stops the run before train (also
# on every restart, since the check is re-run until it passes).
# JC_VAL_PAIRS / JC_TRAIN_PAIRS must be D038 values (val 10; train 5 or 3): the script refuses others.
# Launch detached (K030/K031: nothing else on the GPU):  powershell -File scripts/start_judge_candidates_window.ps1
#
#   JC_DEVICE=cuda|cpu|auto  (default cuda: CPU CNN floats fail the node-mean check on at least one val tile;
#                             cpu also hides the GPU with CUDA_VISIBLE_DEVICES=)
#   JC_THREADS=2              OMP / MKL / torch threads per shard
#   JC_SHARDS=5               parallel shards per set (1 or 2 if the Windows commit limit is tight)
#   JC_CHUNK=50               tiles per resumable chunk (part of the run identity: keep it fixed across restarts)
#   JC_TRAIN_PAIRS=5          train pairs per tile (3 = Task 4 Step 5 subsample rule, k < 3)
#   JC_VAL_PAIRS=10           val pairs per tile (D038: first 10)
#   JC_SETS="val train"       sets to run, in order
#   JC_PREFIX=results/tables/judge_cands   JC_NPZ_DIR=results/judge   JC_LOG_DIR=results/logs
set -u
cd "$(dirname "$0")/.."
PREFIX=${JC_PREFIX:-results/tables/judge_cands}
NPZ_DIR=${JC_NPZ_DIR:-results/judge}
N=${JC_SHARDS:-5}
DEVICE=${JC_DEVICE:-cuda}
THREADS=${JC_THREADS:-2}
CHUNK=${JC_CHUNK:-50}
LOGS=${JC_LOG_DIR:-results/logs}
SETS=${JC_SETS:-val train}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
if [ "$DEVICE" = "cpu" ]; then export CUDA_VISIBLE_DEVICES=; fi
mkdir -p "$LOGS" "$NPZ_DIR"
PY="conda run --no-capture-output -n research python scripts/judge_candidates.py"

shard_state() {   # set shard -> fresh | resume | done | done_parts_left | partial (last line of --mode state)
  conda run -n research python scripts/judge_candidates.py --mode state --set "$1" --num_shards "$N" \
    --shard_index "$2" --npz_dir "$NPZ_DIR" --out_prefix "$PREFIX" 2>/dev/null | tail -n 1 | tr -d '\r'
}

for SET in $SETS; do
  case "$SET" in
    val) PPT=${JC_VAL_PAIRS:-10} ;;
    train) PPT=${JC_TRAIN_PAIRS:-5} ;;
    *) echo "unknown set ${SET}"; exit 2 ;;
  esac
  echo "${SET} plan start $(date) | device ${DEVICE} | threads ${THREADS} | shards ${N} | chunk ${CHUNK} | pairs/tile ${PPT}"
  # resolve every shard's state BEFORE launching anything, so a stop never orphans running shards
  run=()
  for i in $(seq 0 $((N - 1))); do
    st=$(shard_state "$SET" "$i")
    case "$st" in
      done) echo "skip ${SET} shard ${i} (done)" ;;
      done_parts_left) echo "skip ${SET} shard ${i} (done) - WARNING: a stale parts dir is left beside it" ;;
      partial) echo "${SET} shard ${i}: only some final files exist (interrupted merge) - stopping;"\
                    "inspect, remove the partial final files and rerun (its parts dir is intact)"; exit 1 ;;
      resume) echo "${SET} shard ${i}: will resume from its parts dir"; run+=("$i") ;;
      fresh) echo "${SET} shard ${i}: will start"; run+=("$i") ;;
      *) echo "${SET} shard ${i}: state query failed (got '${st}') - stopping"; exit 1 ;;
    esac
  done
  pids=(); idx=()
  for i in "${run[@]}"; do
    log="${LOGS}/judge_cands_${SET}_shard${i}.log"
    [ -f "$log" ] && mv "$log" "${log%.log}.$(date +%Y%m%d_%H%M%S).log"
    $PY --mode plan --set "$SET" --num_shards "$N" --shard_index "$i" --pairs_per_tile "$PPT" \
      --chunk_tiles "$CHUNK" --device "$DEVICE" --threads "$THREADS" --npz_dir "$NPZ_DIR" \
      --out_prefix "$PREFIX" > "$log" 2>&1 &
    pids+=($!); idx+=("$i")
  done
  fail=0
  for k in "${!pids[@]}"; do
    wait "${pids[$k]}"; rc=$?
    i=${idx[$k]}
    if [ $rc -eq 4 ]; then
      echo "${SET} shard ${i}: RUN IDENTITY MISMATCH or inconsistent parts dir (exit 4) - see ${LOGS}/judge_cands_${SET}_shard${i}.log"
      fail=1
    elif [ $rc -ne 0 ]; then
      echo "${SET} shard ${i}: exit ${rc} - see ${LOGS}/judge_cands_${SET}_shard${i}.log (rerun to resume)"
      fail=1
    fi
  done
  echo "${SET} plan done $(date)"
  if [ $fail -ne 0 ]; then echo "${SET}: shard failures - NOT checking, stopping"; exit 1; fi
  for i in $(seq 0 $((N - 1))); do
    st=$(shard_state "$SET" "$i")
    if [ "$st" != "done" ] && [ "$st" != "done_parts_left" ]; then
      echo "${SET} shard ${i} not complete (state '${st}') - NOT checking, stopping"; exit 1
    fi
  done
  # _check.json is written only on pass (failed checks go to _check_FAILED_<stamp>.json); still verify
  # "pass" before skipping, so a failed gate can never be treated as done (review M1)
  if [ -f "${PREFIX}_${SET}_check.json" ]; then
    if conda run -n research python -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['pass'] is True else 1)" "${PREFIX}_${SET}_check.json"; then
      echo "skip ${SET} check (passed earlier)"
    else
      echo "${SET}: ${PREFIX}_${SET}_check.json exists but did not pass - stopping"; exit 1
    fi
  else
    echo "${SET} check start $(date)"
    $PY --mode check --set "$SET" --npz_dir "$NPZ_DIR" --out_prefix "$PREFIX" \
      > "${LOGS}/judge_cands_${SET}_check.log" 2>&1
    rc=$?
    echo "${SET} check done $(date) (exit $rc)"
    if [ $rc -ne 0 ]; then echo "${SET} check FAILED - stopping"; exit $rc; fi
  fi
done
echo "all done $(date)"
