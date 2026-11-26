#!/usr/bin/env bash
# Idea B full run (D036 / E031): 5 parallel shards of --mode plan (val), then --mode aggregate.
# Restartable: a shard whose four outputs (_per_pair.csv, _per_tile.csv, _hist.npz, _meta.json) exist is
# skipped; all four are written under temp names and renamed together at the end (per_pair last), so a
# crashed shard leaves no final file. Aggregate runs only when all shards are complete, never overwrites,
# and (full run) exits before writing anything unless cnn_full reproduces D014 to 1e-4 (Ruling 20).
# Launch detached (K031):  powershell -File scripts/start_map_quality_b_window.ps1
#
# CNN inference device (5 CUDA processes once hit the Windows commit limit in the A* run; lower MQB_SHARDS if so):
#   MQB_DEVICE=cuda|cpu|auto  (default cuda: CPU CNN floats fail load_tile's node-mean check, 1.011e-3 > 1e-3
#                             on Canyon Walls_059382_r0_c3840 -- the stored graphs come from GPU (TF32) inference;
#                             cpu also hides the GPU with CUDA_VISIBLE_DEVICES=)
#   MQB_THREADS=2              OMP / MKL / torch threads per shard
#   MQB_SHARDS=5  MQB_PREFIX=results/tables/map_quality_b
set -u
cd "$(dirname "$0")/.."
PREFIX=${MQB_PREFIX:-results/tables/map_quality_b}
N=${MQB_SHARDS:-5}
DEVICE=${MQB_DEVICE:-cuda}
THREADS=${MQB_THREADS:-2}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
if [ "$DEVICE" = "cpu" ]; then export CUDA_VISIBLE_DEVICES=; fi
mkdir -p results/logs
done_shard() {
  local b="${PREFIX}_val_shard${1}of${N}"
  [ -f "${b}_per_pair.csv" ] && [ -f "${b}_per_tile.csv" ] && [ -f "${b}_hist.npz" ] && [ -f "${b}_meta.json" ]
}
echo "plan start $(date) | device ${DEVICE} | threads ${THREADS} | shards ${N}"
for i in $(seq 0 $((N - 1))); do
  if done_shard "$i"; then echo "skip shard ${i} (done)"; continue; fi
  b="${PREFIX}_val_shard${i}of${N}"
  if [ -f "${b}_per_pair.csv" ] || [ -f "${b}_per_tile.csv" ] || [ -f "${b}_hist.npz" ] || [ -f "${b}_meta.json" ]; then
    echo "shard ${i}: partial outputs exist - NOT restarting it (inspect ${b}_*)"; continue
  fi
  log="results/logs/map_quality_b_shard${i}.log"
  [ -f "$log" ] && mv "$log" "${log%.log}.$(date +%Y%m%d_%H%M%S).log"
  conda run --no-capture-output -n research python scripts/map_quality_b.py --mode plan \
    --num_shards "$N" --shard_index "$i" --device "$DEVICE" --threads "$THREADS" \
    --out_prefix "$PREFIX" > "$log" 2>&1 &
done
wait
echo "plan done $(date)"
for i in $(seq 0 $((N - 1))); do
  if ! done_shard "$i"; then
    echo "shard ${i} incomplete - NOT aggregating (see results/logs/map_quality_b_shard${i}.log)"; exit 1
  fi
done
if [ -f "${PREFIX}_readout.json" ]; then
  echo "skip aggregate (done)"
else
  echo "aggregate start $(date)"
  conda run --no-capture-output -n research python scripts/map_quality_b.py --mode aggregate \
    --out_prefix "$PREFIX" > results/logs/map_quality_b_aggregate.log 2>&1
  rc=$?
  echo "aggregate done $(date) (exit $rc)"
  exit $rc
fi
