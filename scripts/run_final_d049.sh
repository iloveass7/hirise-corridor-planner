#!/usr/bin/env bash
# D049: final CNN A results (map scores, caution zones, tolerance).   bash scripts/run_final_d049.sh val|test
# test is refused until the val outputs exist and docs/decision_log.md contains a line starting with "D049".
# DRY_RUN=1 prints every command and runs nothing. Finished stages are skipped; a half-written shard stops the run.
set -uo pipefail
cd "$(dirname "$0")/.."
SPLIT=${1:-}
case "$SPLIT" in val|test) ;; *) echo "usage: bash scripts/run_final_d049.sh val|test" >&2; exit 2 ;; esac
DRY_RUN=${DRY_RUN:-0}
LOG_FILE=${D049_LOG:-docs/decision_log.md}          # tests only
TAB=${D049_TABLES:-results/tables}                  # tests only
if [ "$DRY_RUN" != 1 ] && { [ "$LOG_FILE" != docs/decision_log.md ] || [ "$TAB" != results/tables ]; }; then
  echo "D049_LOG / D049_TABLES are for DRY_RUN tests only" >&2; exit 2; fi
N=5
PY=(conda run --no-capture-output -n research python)
FT=(); if [ "$SPLIT" = test ]; then FT=(--final_test); fi
ZP="$TAB/fp_caution"; MP="$TAB/final_map"
LOGD=results/logs
if ! grep -q "^D049" "$LOG_FILE"; then echo "refused: $LOG_FILE has no D049 entry; copy section 3 of docs/drafts/D049_caution_zones_draft.md first" >&2; exit 3; fi
if [ "$SPLIT" = test ]; then
  for f in "${ZP}_val_summary.csv" "${ZP}_val_readout.json" "${MP}_val_summary.csv"; do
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
  exec > >(tee -a "$LOGD/d049_${SPLIT}_runner.console.log") 2>&1
  "${PY[@]}" scripts/fp_busy_check.py || { echo "refused: another python pipeline job is running" >&2; exit 3; }
fi
echo "[$(date '+%F %T')] D049 split=$SPLIT"
if [ -f "${MP}_${SPLIT}_summary.csv" ]; then echo "skip map scores (done)"; else
  run "$LOGD/d049_${SPLIT}_map.log" "${PY[@]}" scripts/final_map_metrics.py --split "$SPLIT" ${FT[@]+"${FT[@]}"} --out_prefix "${MP}_${SPLIT}"; fi
pids=()
for ((i=0;i<N;i++)); do
  pre="${ZP}_${SPLIT}_shard${i}of${N}"
  if [ -f "${pre}_meta.json" ] && [ -f "${pre}_per_pair.csv" ]; then echo "skip shard $i (done)"; continue; fi
  if [ -f "${pre}_per_pair.csv" ] || [ -f "${pre}_zones.csv" ]; then echo "STOP: shard $i is half written; look at it before rerunning" >&2; exit 1; fi
  cmd=("${PY[@]}" scripts/route_caution_zones.py --mode plan --split "$SPLIT" ${FT[@]+"${FT[@]}"} --num_shards $N --shard_index $i --out_prefix "$ZP")
  echo "RUN ${cmd[*]}"
  if [ "$DRY_RUN" = 1 ]; then continue; fi
  "${cmd[@]}" >> "$LOGD/d049_${SPLIT}_shard${i}.log" 2>&1 &
  pids+=($!)
done
bad=0; for p in ${pids[@]+"${pids[@]}"}; do wait "$p" || bad=1; done
[ $bad -eq 0 ] || { echo "a shard failed (see $LOGD/d049_${SPLIT}_shard*.log)" >&2; exit 1; }
if [ -f "${ZP}_${SPLIT}_summary.csv" ]; then echo "skip aggregate (done)"; else
  run "$LOGD/d049_${SPLIT}_aggregate.log" "${PY[@]}" scripts/route_caution_zones.py --mode aggregate --split "$SPLIT" ${FT[@]+"${FT[@]}"} --num_shards $N --out_prefix "$ZP"; fi
echo "[$(date '+%F %T')] D049 $SPLIT done"
