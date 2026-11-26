#!/usr/bin/env bash
# Risk-averse planning full run (D028): val, 5 CPU shards; restartable (finished shards skipped).
# Launch detached (K031):  powershell -File scripts/start_riskaverse_p1_window.ps1
set -u
cd "$(dirname "$0")/.."
PREFIX=results/tables/riskaverse_p1
N=5
echo "val start $(date)"
for i in $(seq 0 $((N - 1))); do
  if [ -f "${PREFIX}_val_shard${i}of${N}_per_pair.csv" ]; then echo "skip shard ${i} (done)"; continue; fi
  conda run --no-capture-output -n research python scripts/riskaverse_p1.py --mode plan \
    --num_shards $N --shard_index $i --out_prefix $PREFIX > "results/logs/riskaverse_p1_val_shard${i}.log" 2>&1 &
done
wait
echo "val done $(date)"
