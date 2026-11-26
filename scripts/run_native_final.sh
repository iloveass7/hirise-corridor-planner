#!/usr/bin/env bash
# Separate final-test evaluation for native epoch 8. Does not touch E050/epoch-38 artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=(conda run --no-capture-output -n research python)
CKPT=checkpoints/cnn_native_s42_epoch_0008.pt
BASE_MAN=data/processed/tile_manifest_physical_v3_test.csv
NMAN=data/processed/tile_manifest_physical_v3_test_native_final.csv
MAN=data/processed/tile_manifest_physical_v3_test_native_final_base.csv
GDIR=data/processed/graphs_native_final_ad_s0p5
PAIRS=results/pairs/pairs_native_final_test.csv
PREFIX=results/tables/fp_native_final_test_ad_s0p5_base
TIMING=results/tables/fp_timing_native_final_test_ad_s0p5_base
AREF_PREFIX=results/tables/fp_native_final_A
AREF=${AREF_PREFIX}_test_filtered_per_pair.csv
READOUT=results/tables/fp_readout_native_final_test_vs_A
TABLES=results/tables
EXCLUDE=Gullies_005943

echo "NATIVE FINAL TEST | checkpoint=$CKPT | excluded=$EXCLUDE"
echo "This consumes the test split once. Stop if any output below already exists."
for p in "$PAIRS" "${PREFIX}_test_shard0of5_per_pair.csv" \
         "${TIMING}_timing.json" "$TABLES/bennu_threshold_native_final_test_summary.csv" \
         "$AREF" "${READOUT}_summary.csv"; do
  if [ -e "$p" ]; then echo "refusing: output exists: $p" >&2; exit 3; fi
done
if [ ! -f "$CKPT" ]; then echo "missing checkpoint $CKPT" >&2; exit 2; fi

# 1. Build only the pre-approved eligible test sites as 1024x1024 native inputs.
if [ ! -f "$NMAN" ]; then
  "${PY[@]}" scripts/make_native_tiles.py --split test --tag native_final --exclude_locations "$EXCLUDE" --workers 3
else
  echo "reusing existing native test manifest $NMAN"
fi
if [ ! -f "$TABLES/native_tiles_check_test_native_final.csv" ]; then
  "${PY[@]}" scripts/make_native_tiles.py --split test --tag native_final --check 20 --exclude_locations "$EXCLUDE"
else
  echo "reusing existing tile registration check"
fi
if [ ! -f "$MAN" ]; then
  "${PY[@]}" scripts/filter_manifest.py --input "$BASE_MAN" --output "$MAN" --split test \
    --exclude_locations "$EXCLUDE"
else
  echo "reusing existing filtered 512 px graph manifest $MAN"
fi

# 2. Build and check test graphs using the same frozen 0.5x adaptive graph settings.
"${PY[@]}" scripts/precompute_graphs.py --cnn_ckpt "$CKPT" --cnn_image_manifest "$NMAN" \
  --manifest "$MAN" --split test --final_test --out_dir "$GDIR" \
  --stats_csv "$GDIR/graph_stats_test.csv" --budget_scale 0.5 --allocation adaptive --device cuda
"${PY[@]}" scripts/check_graphs.py "$GDIR"
if [ ! -f "$GDIR/graph_stats_test_combined.csv" ]; then
  "${PY[@]}" scripts/fp_merge_graph_stats.py --graph_dir "$GDIR" --split test --manifest "$MAN" \
    --out "$GDIR/graph_stats_test_combined.csv"
fi

# 3. Preserve the exact already-frozen D040 test pairs for paired comparison, dropping only the excluded site.
if [ ! -f "$PAIRS" ]; then
  "${PY[@]}" scripts/filter_pairs.py --input results/pairs/pairs_test.csv --output "$PAIRS" \
    --exclude_locations "$EXCLUDE"
fi
if [ ! -f "$AREF" ]; then
  "${PY[@]}" scripts/filter_pair_results.py --prefix results/tables/fp_test_ad_s0p5_base \
    --split test --pairs "$PAIRS" --out "$AREF"
fi

# 4. Corridor planning and timing. Five shards are sequential here for safe resumability.
for i in 0 1 2 3 4; do
  "${PY[@]}" scripts/corridor_p0.py --mode plan --set test --final_test --cnn_set native_final \
    --manifest "$MAN" --pairs "$PAIRS" --graph_dir "$GDIR" --num_shards 5 --shard_index "$i" \
    --keys oracle,px,sp_k1,grid_k1 --cost_family base --cost_knob 1.0 --setting_name base \
    --out_prefix "$PREFIX"
done
"${PY[@]}" scripts/corridor_p0.py --mode timing --set test --final_test --cnn_set native_final \
  --manifest "$MAN" --pairs "$PAIRS" --graph_dir "$GDIR" --cost_family base --cost_knob 1.0 \
  --setting_name base --timing_per_location 50 --repeats 3 --out_prefix "$TIMING"

# 5. Thresholded map metrics, test allowed only by explicit final-test flag.
"${PY[@]}" scripts/bennu_threshold_metrics.py --final_test --ckpt "$CKPT" --manifest "$NMAN" \
  --reference_csv results/tables/cnn_native_ep0008_val_per_location.csv --reference_model new \
  --out_prefix "$TABLES/bennu_threshold_native_final_test"

# 6. Paired route readout versus the existing 512-input A test results, on identical retained pair IDs.
"${PY[@]}" scripts/pipeline_readout.py --runs "A=$AREF_PREFIX,native_final=$PREFIX" --reference A --split test \
  --n_boot 2000 --boot_seed 0 --out_prefix "$READOUT"

echo "NATIVE FINAL TEST COMPLETE. Preserve every output; do not rerun with changed settings."
