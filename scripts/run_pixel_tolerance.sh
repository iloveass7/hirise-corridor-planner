#!/usr/bin/env bash
# D052: hazard tolerance in route pixels (post-hoc).   bash scripts/run_pixel_tolerance.sh val|test
# test is refused until the val outputs exist and docs/decision_log.md contains a line starting with "D052".
# DRY_RUN=1 prints every command and runs nothing. Finished stages are skipped; a half-written shard stops the run.
set -uo pipefail
cd "$(dirname "$0")/.."
SPLIT=${1:-}
case "$SPLIT" in val|test) ;; *) echo "usage: bash scripts/run_final_d049.sh val|test" >&2; exit 2 ;; esac
DRY_RUN=${DRY_RUN:-0}
LOG_FILE=${D052_LOG:-docs/decision_log.md}          # tests only
TAB=${D052_TABLES:-results/tables}                  # tests only
if [ "$DRY_RUN" != 1 ] && { [ "$LOG_FILE" != docs/decision_log.md ] || [ "$TAB" != results/tables ]; }; then
  echo "D052_LOG / D052_TABLES are for DRY_RUN tests only" >&2; exit 2; fi
N=5
PY=(conda run --no-capture-output -n research python)
FT=(); if [ "$SPLIT" = test ]; then FT=(--final_test); fi
ZP="$TAB/fp_pixtol"
LOGD=results/logs
if ! grep -q "^D052" "$LOG_FILE"; then echo "refused: $LOG_FILE has no D052 entry" >&2; exit 3; fi
if [ "$SPLIT" = test ]; then
  for f in "${ZP}_val_summary.csv" "${ZP}_val_readout.json"; do
    [ -f "$f" ] || { echo "refused: run 'val' first (missing $f)" >&2; exit 3; }; done
fi
run() { # logfile, command...
  local log=$1; shift
  echo "RUN $*"
  if [ "$DRY_RUN" = 1 ]; then return 0; fi
  "$@" >> "$log" 2>&1 || { echo "FAILED (see $log)" >&2; exit 1; }
}
if [ "$DRY_RUN" != 1 ]; then
  mkdir -p "$LOGD"
  exec > >(tee -a "$LOGD/d052_${SPLIT}_runner.console.log") 2>&1
  "${PY[@]}" scripts/fp_busy_check.py || { echo "refused: another python pipeline job is running" >&2; exit 3; }
fi
echo "[$(date '+%F %T')] D052 split=$SPLIT"
pids=()
for ((i=0;i<N;i++)); do
  pre="${ZP}_${SPLIT}_shard${i}of${N}"
  if [ -f "${pre}_meta.json" ] && [ -f "${pre}_per_pair.csv" ]; then echo "skip shard $i (done)"; continue; fi
  if [ -f "${pre}_per_pair.csv" ]; then echo "STOP: shard $i is half written; look at it before rerunning" >&2; exit 1; fi
  cmd=("${PY[@]}" scripts/route_pixel_tolerance.py --mode plan --split "$SPLIT" ${FT[@]+"${FT[@]}"} --num_shards $N --shard_index $i --out_prefix "$ZP")
  echo "RUN ${cmd[*]}"
  if [ "$DRY_RUN" = 1 ]; then continue; fi
  "${cmd[@]}" >> "$LOGD/d052_${SPLIT}_shard${i}.log" 2>&1 &
  pids+=($!)
done
bad=0; for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done
[ $bad -eq 0 ] || { echo "a shard failed (see $LOGD/d052_${SPLIT}_shard*.log)" >&2; exit 1; }
if [ -f "${ZP}_${SPLIT}_summary.csv" ]; then echo "skip aggregate (done)"; else
  run "$LOGD/d052_${SPLIT}_aggregate.log" "${PY[@]}" scripts/route_pixel_tolerance.py --mode aggregate --split "$SPLIT" ${FT[@]+"${FT[@]}"} --num_shards $N --out_prefix "$ZP"; fi
echo "[$(date '+%F %T')] D052 $SPLIT done"
