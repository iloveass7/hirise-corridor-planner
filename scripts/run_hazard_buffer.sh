#!/usr/bin/env bash
# Idea A hazard-buffer sweep (D041): val then train plans (one process per set, each resumable in chunks;
# HB_PARALLEL=1 runs both sets at once, ~2.5 GB commit each), then --mode check per set (none == E026
# sp_k1), then --mode aggregate.
#
# Restart = rerun this script (or the window launcher) with the SAME settings: a finished set prints "done"
# and is skipped by plan itself; an unfinished one resumes from <prefix>_<set>_parts/ (finished chunks kept).
# A plan that exits non-zero (4 = run identity differs from its parts dir: other settings, code, data or
# checkpoints) stops the runner before any check. A check is re-run on every restart until it passes; the
# aggregate runs only when both checks pass and refuses to overwrite its outputs.
# Launch detached (K031):  powershell -File scripts/start_hazard_buffer_window.ps1
#
#   HB_DEVICE=cuda            CNN device (CPU CNN floats fail the node-mean check)
#   HB_THREADS=2              OMP / MKL / torch threads per process
#   HB_CHUNK=50               tiles per resumable chunk (part of the run identity: keep it fixed)
#   HB_SETS="val train"       sets to plan, in this order
#   HB_PARALLEL=0             1 = plan the sets at the same time (only with enough free commit memory)
#   HB_PREFIX=results/tables/hazard_buffer   HB_LOG_DIR=results/logs
set -u
cd "$(dirname "$0")/.."
PREFIX=${HB_PREFIX:-results/tables/hazard_buffer}
DEVICE=${HB_DEVICE:-cuda}
THREADS=${HB_THREADS:-2}
CHUNK=${HB_CHUNK:-50}
SETS=${HB_SETS:-val train}
LOGS=${HB_LOG_DIR:-results/logs}
PARALLEL=${HB_PARALLEL:-0}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
mkdir -p "$LOGS"
PY="conda run --no-capture-output -n research python scripts/hazard_buffer.py"

echo "hazard buffer start $(date) | device ${DEVICE} | threads ${THREADS} | chunk ${CHUNK} | sets ${SETS} |"\
     "parallel ${PARALLEL} | prefix ${PREFIX}"
pids=()
fail=0
wait_all() {   # waits for every launched plan; returns 1 if any exited non-zero
  for ps in "${pids[@]}"; do
    local pid=${ps%%:*} set_name=${ps#*:}
    wait "$pid"; local rc=$?
    echo "  end plan ${set_name} $(date) (exit ${rc})"
    [ "$rc" -ne 0 ] && fail=1
  done
  pids=()
  [ "$fail" -eq 0 ]
}
for SET in $SETS; do
  log="${LOGS}/hazard_buffer_${SET}.log"
  [ -f "$log" ] && mv "$log" "${log%.log}.$(date +%Y%m%d_%H%M%S).log"
  echo "  start plan ${SET} $(date)"
  $PY --mode plan --set "$SET" --device "$DEVICE" --threads "$THREADS" --chunk_tiles "$CHUNK" \
    --out_prefix "$PREFIX" > "$log" 2>&1 &
  pids+=("$!:${SET}")
  [ "$PARALLEL" = "1" ] || wait_all || break
done
wait_all
if [ "$fail" -ne 0 ]; then echo "a plan FAILED - stopping before the checks (rerun to resume)"; exit 1; fi

for SET in $SETS; do
  if grep -q '"pass": true' "${PREFIX}_${SET}_check.json" 2>/dev/null; then echo "skip check ${SET} (passed)"; continue; fi
  echo "  check ${SET} $(date)"
  $PY --mode check --set "$SET" --out_prefix "$PREFIX" > "${LOGS}/hazard_buffer_${SET}_check.log" 2>&1 \
    || { echo "check ${SET} FAILED - stopping (see ${LOGS}/hazard_buffer_${SET}_check.log)"; exit 1; }
done

if [ -f "${PREFIX}_picks.json" ]; then echo "skip aggregate (done)"; else
  echo "  aggregate $(date)"
  $PY --mode aggregate --out_prefix "$PREFIX" > "${LOGS}/hazard_buffer_aggregate.log" 2>&1 \
    || { echo "aggregate FAILED - stopping (see ${LOGS}/hazard_buffer_aggregate.log)"; exit 1; }
fi
echo "hazard buffer all done $(date)"
