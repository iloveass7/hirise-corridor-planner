#!/usr/bin/env bash
# Corridor P0 full runs (D026): val then train, 5 CPU shards each; restartable (finished shards skipped).
# Launch detached (K031):  powershell -File scripts/start_corridor_p0_window.ps1
set -u
cd "$(dirname "$0")/.."
PREFIX=results/tables/corridor_p0
N=5
run_set () {
  local set=$1
  for i in $(seq 0 $((N - 1))); do
    if [ -f "${PREFIX}_${set}_shard${i}of${N}_per_pair.csv" ]; then
      echo "skip ${set} shard ${i} (done)"; continue
    fi
    conda run --no-capture-output -n research python scripts/corridor_p0.py --mode plan --set "$set" \
      --num_shards $N --shard_index $i --out_prefix $PREFIX > "results/logs/corridor_p0_${set}_shard${i}.log" 2>&1 &
  done
  wait
}
echo "val start $(date)"
run_set val
echo "val done $(date)"
while [ ! -f results/pairs/pairs_train_oof_p0.csv ]; do echo "waiting for train pairs"; sleep 60; done
echo "train start $(date)"
run_set train
echo "train done $(date)"
