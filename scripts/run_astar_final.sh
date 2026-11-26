#!/usr/bin/env bash
# D050: compiled A* vs corridor. val count -> val timing -> val aggregate -> test count -> test timing -> test aggregate.
# Restartable: finished shards / steps are skipped. Stops at the first failure. ASF_PARALLEL shards at a time.
# Launch detached (K031): powershell -ExecutionPolicy Bypass -File scripts/start_astar_final_window.ps1
set -u
cd "$(dirname "$0")/.." || exit 1
P=results/tables/astar_final; L=results/logs; N=10; PAR=${ASF_PARALLEL:-2}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONIOENCODING=utf-8
PY=(conda run --no-capture-output -n research python scripts/astar_final.py)
stop () { echo "!!! $(date '+%F %T') STOPPED: $1"; exit 1; }
for S in val test; do
  F=(); [ "$S" = test ] && F=(--final_test)
  echo "=== $(date '+%F %T') $S count start"
  i=0
  while [ $i -lt $N ]; do
    for ((j = 0; j < PAR && i < N; j++, i++)); do
      [ -f "${P}_${S}_shard${i}of${N}_per_pair.csv" ] && { echo "skip $S shard $i"; continue; }
      "${PY[@]}" --mode count --set $S "${F[@]}" --num_shards $N --shard_index $i --out_prefix $P > "$L/astar_final_${S}_shard$i.log" 2>&1 &
    done
    wait
  done
  for ((i = 0; i < N; i++)); do [ -f "${P}_${S}_shard${i}of${N}_per_pair.csv" ] || stop "$S shard $i missing, see $L/astar_final_${S}_shard$i.log"; done
  echo "=== $(date '+%F %T') $S timing start"
  [ -f "${P}_${S}_timing.json" ] || "${PY[@]}" --mode timing --set $S "${F[@]}" --out_prefix $P > "$L/astar_final_${S}_timing.log" 2>&1 || stop "$S timing"
  echo "=== $(date '+%F %T') $S aggregate start"
  [ -f "${P}_${S}_readout.json" ] || "${PY[@]}" --mode aggregate --set $S "${F[@]}" --num_shards $N --out_prefix $P > "$L/astar_final_${S}_aggregate.log" 2>&1 || stop "$S aggregate"
done
echo "=== $(date '+%F %T') ALL DONE"
