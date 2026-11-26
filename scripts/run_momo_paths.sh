#!/usr/bin/env bash
# E043 paths (D045 + Amendment 2, MOMO plan Task 10): N parallel shards of scripts/momo_paths.py --mode plan
# (val, sp_k1, keys cnn / momo / ens_mean / ens_logit / ens_max), then --mode aggregate. Runs in the momo env
# (timm). Restartable: a shard whose three outputs (_per_pair.csv, _per_tile.csv, _meta.json) exist is
# skipped; they are written under temp names and renamed at the end (per_pair last), so a crashed shard leaves
# no final file. Aggregate runs only when all shards are complete, never overwrites, and exits 1 before
# writing anything unless cnn|success reproduces the corridor_p0 sp_k1|success of the same CNN set on every
# pair (replication guard). For --cnn_set recipe2 that needs results/tables/corridor_p0_recipe2_val_shard*_per_pair.csv
# (precompute_graphs + corridor_p0 for recipe2, owner-run) before the aggregate.
# Launch detached (K031):  powershell -File scripts/start_momo_paths_window.ps1
#
# Parameters (environment, all optional):
#   MP_CNN_SET=recipe2                         pipeline CNN set (D043; recipe2 = candidate A)
#   MP_GRAPH_DIR=data/processed/graphs_recipe2  stored graphs of that set (node-mean check in load_tile)
#   MP_MOMO_CKPT=checkpoints/momo_vitb16_s42_best.pt
#   MP_PREFIX=results/tables/momo_paths_val
#   MP_SHARDS=3        smoke: ~1.4 s / tile / process, ~0.7 GB CUDA allocated per process (8 GB GPU;
#                      5 CUDA processes once hit the Windows commit limit in the A* run)
#   MP_DEVICE=cuda     cpu floats can fail load_tile's node-mean check (stored graphs come from GPU inference)
#   MP_THREADS=2       OMP / MKL / torch threads per shard
#   MP_TRAIN_LOG=results/logs/momo_vitb16_s42.log   E041 log: if it exists without "Stage 3 training complete."
#                      (training still running), the runner refuses to start
# Each shard records sha256 + epoch + best_metric of both checkpoints before loading them; aggregate requires
# the same identity in every shard.
set -u
cd "$(dirname "$0")/.."
CNN_SET=${MP_CNN_SET:-recipe2}
GRAPH_DIR=${MP_GRAPH_DIR:-data/processed/graphs_recipe2}
MOMO_CKPT=${MP_MOMO_CKPT:-checkpoints/momo_vitb16_s42_best.pt}
PREFIX=${MP_PREFIX:-results/tables/momo_paths_val}
N=${MP_SHARDS:-3}
DEVICE=${MP_DEVICE:-cuda}
THREADS=${MP_THREADS:-2}
TRAIN_LOG=${MP_TRAIN_LOG:-results/logs/momo_vitb16_s42.log}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
if [ "$DEVICE" = "cpu" ]; then export CUDA_VISIBLE_DEVICES=; fi
mkdir -p results/logs
# E041 still training (its log exists without the end marker) -> the _best.pt may still change: refuse
if [ -f "$TRAIN_LOG" ] && ! grep -q "Stage 3 training complete." "$TRAIN_LOG"; then
  echo "$TRAIN_LOG has no 'Stage 3 training complete.' (MOMO training still running or crashed) - not starting"; exit 1
fi
if [ ! -f "$MOMO_CKPT" ]; then echo "MOMO checkpoint $MOMO_CKPT not found - not starting"; exit 1; fi
if [ ! -d "$GRAPH_DIR/val" ]; then echo "graph dir $GRAPH_DIR/val not found (precompute_graphs for $CNN_SET) - not starting"; exit 1; fi
if [ "$CNN_SET" = "e019" ]; then ref_glob="results/tables/corridor_p0_val_shard*of5_per_pair.csv"
else ref_glob="results/tables/corridor_p0_${CNN_SET}_val_shard*_per_pair.csv"; fi
# shellcheck disable=SC2086
if ! ls $ref_glob > /dev/null 2>&1; then
  echo "WARNING: no replication reference ($ref_glob); the plan shards run, the aggregate will exit 1 until it exists"
fi
done_shard() {
  local b="${PREFIX}_val_shard${1}of${N}"
  [ -f "${b}_per_pair.csv" ] && [ -f "${b}_per_tile.csv" ] && [ -f "${b}_meta.json" ]
}
echo "plan start $(date) | cnn_set ${CNN_SET} | graphs ${GRAPH_DIR} | momo ${MOMO_CKPT} | device ${DEVICE} | threads ${THREADS} | shards ${N}"
for i in $(seq 0 $((N - 1))); do
  if done_shard "$i"; then echo "skip shard ${i} (done)"; continue; fi
  b="${PREFIX}_val_shard${i}of${N}"
  if [ -f "${b}_per_pair.csv" ] || [ -f "${b}_per_tile.csv" ] || [ -f "${b}_meta.json" ]; then
    echo "shard ${i}: partial outputs exist - NOT restarting it (inspect ${b}_*)"; continue
  fi
  log="results/logs/momo_paths_shard${i}.log"
  [ -f "$log" ] && mv "$log" "${log%.log}.$(date +%Y%m%d_%H%M%S).log"
  conda run --no-capture-output -n momo python scripts/momo_paths.py --mode plan \
    --num_shards "$N" --shard_index "$i" --cnn_set "$CNN_SET" --graph_dir "$GRAPH_DIR" \
    --momo_ckpt "$MOMO_CKPT" --device "$DEVICE" --threads "$THREADS" \
    --out_prefix "$PREFIX" > "$log" 2>&1 &
done
wait
echo "plan done $(date)"
for i in $(seq 0 $((N - 1))); do
  if ! done_shard "$i"; then
    echo "shard ${i} incomplete - NOT aggregating (see results/logs/momo_paths_shard${i}.log)"; exit 1
  fi
done
if [ -f "${PREFIX}_readout.json" ]; then
  echo "skip aggregate (done)"
else
  echo "aggregate start $(date)"
  conda run --no-capture-output -n momo python scripts/momo_paths.py --mode aggregate \
    --cnn_set "$CNN_SET" --out_prefix "$PREFIX" > results/logs/momo_paths_aggregate.log 2>&1
  rc=$?
  echo "aggregate done $(date) (exit $rc; see results/logs/momo_paths_aggregate.log)"
  exit $rc
fi
