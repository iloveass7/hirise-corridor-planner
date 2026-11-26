#!/usr/bin/env bash
# Pixel A* baseline full runs (D034 / E030): 5 parallel CPU shards of --mode count (val), then --mode timing
# ALONE (nothing else running). Restartable: finished shards / finished timing are skipped.
# Launch detached (K031):  powershell -File scripts/start_astar_p0c_window.ps1
set -u
cd "$(dirname "$0")/.."
PREFIX=results/tables/astar_p0c
N=5
mkdir -p results/logs
echo "count start $(date)"
for i in $(seq 0 $((N - 1))); do
  if [ -f "${PREFIX}_val_shard${i}of${N}_per_pair.csv" ]; then
    echo "skip count shard ${i} (done)"; continue
  fi
  conda run --no-capture-output -n research python scripts/astar_p0c.py --mode count --set val \
    --num_shards $N --shard_index $i --out_prefix $PREFIX > "results/logs/astar_p0c_count_shard${i}.log" 2>&1 &
done
wait
echo "count done $(date)"
for i in $(seq 0 $((N - 1))); do
  if [ ! -f "${PREFIX}_val_shard${i}of${N}_per_pair.csv" ]; then
    echo "count shard ${i} missing - NOT starting timing (see results/logs/astar_p0c_count_shard${i}.log)"; exit 1
  fi
done
if [ -f "${PREFIX}_timing.json" ]; then
  echo "skip timing (done)"
else
  echo "timing start $(date)"
  conda run --no-capture-output -n research python scripts/astar_p0c.py --mode timing --set val \
    --out_prefix $PREFIX > results/logs/astar_p0c_timing.log 2>&1
  echo "timing done $(date)"
fi
