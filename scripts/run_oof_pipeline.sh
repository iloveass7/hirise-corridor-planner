#!/usr/bin/env bash
# OOF pipeline (D019 → D020) followed by the D016 node runs. Unattended, restartable:
# every stage is skipped when its outputs exist / its runs are finished.
#   1. 4 OOF CNN folds              scripts/run_oof_cnn.sh            (~4 × 3.5–4.6 h GPU)
#   2. OOF train graphs             precompute_graphs.py per fold     → data/processed/graphs_v3cnn_oof/train
#   3. val graphs                   hard links to graphs_v3cnn/val    → data/processed/graphs_v3cnn_oof/val
#   4. check_graphs.py (leak assertion, D017)
#   5. R2 repeated on OOF maps      scripts/r2_cnn_train_val_gap.py (D020 d; reported, not deciding)
#   6. D016: 9 node runs (MLP, reference GNN, anti-oversmoothing × 42/123/7, flags as E017)
# K030: nothing else may run on this machine while stages 1 and 6 train.
# Run from the repo root:  bash scripts/run_oof_pipeline.sh
# (stage 2 builds at most 2 folds at a time; stages 1 and 6 retry with --resume after a crash, K030)
set -euo pipefail

P=/c/Users/borsh/anaconda3/envs/research/python.exe
[ -x "$P" ] || P="$(command -v python)"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
OOF=data/processed/graphs_v3cnn_oof
FOLDS_CSV=results/tables/oof_cnn_folds.csv
mkdir -p results/logs
stamp() { echo "[$(date '+%F %T')] $*"; }

# ---- 1. OOF CNN folds
stamp "stage 1: OOF CNN folds"
bash scripts/run_oof_cnn.sh
for k in 0 1 2 3; do
  [ -f "checkpoints/cnn_v3clean_oof_f${k}_s42_best.pt" ] || { stamp "missing fold $k checkpoint"; exit 1; }
done

# ---- 2. OOF train graphs (one process per fold, 2 at a time; no CNN training is running now)
stamp "stage 2: OOF train graphs"
pids=()
for k in 0 1 2 3; do
  locs=()
  while IFS= read -r a; do locs+=("$a"); done < <(awk -F, -v k="$k" 'NR > 1 && $3 == k {print $1}' "$FOLDS_CSV")
  log="results/logs/graphs_v3cnn_oof_train_f${k}.log"
  if [ -f "$log" ] && grep -q "Graph precomputation complete" "$log" && grep -q "Failed   : 0" "$log"; then
    stamp "skip graphs fold $k (done)"; continue
  fi
  "$P" scripts/precompute_graphs.py --cnn_ckpt "checkpoints/cnn_v3clean_oof_f${k}_s42_best.pt" \
    --manifest data/processed/tile_manifest_physical_v3_train.csv --split train \
    --include_locations "${locs[@]}" --out_dir "$OOF" \
    --stats_csv "$OOF/graph_stats_train_f${k}.csv" >> "$log" 2>&1 &
  pids+=($!)
  sleep 5
  if [ "${#pids[@]}" -ge 2 ]; then                # K030: at most 2 build processes at a time
    for p in "${pids[@]}"; do wait "$p"; done; pids=()
  fi
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
n_train=$(ls "$OOF/train" | wc -l)
[ "$n_train" -eq 16345 ] || { stamp "OOF train graphs: $n_train != 16345"; exit 1; }

# ---- 3. val graphs = hard links to the full-CNN val graphs (D020 c)
stamp "stage 3: val graph links"
"$P" - <<'EOF'
import os
from pathlib import Path
src, dst = Path("data/processed/graphs_v3cnn/val"), Path("data/processed/graphs_v3cnn_oof/val")
dst.mkdir(parents=True, exist_ok=True)
n = 0
for f in sorted(src.glob("*.pt")):
    t = dst / f.name
    if not t.exists():
        os.link(f, t); n += 1
print(f"linked {n} new, {len(list(dst.glob('*.pt')))} total val graphs")
EOF

# ---- 4. integrity + leak assertion
stamp "stage 4: check_graphs"
"$P" scripts/check_graphs.py "$OOF" | tee results/logs/graphs_v3cnn_oof_check.log

# ---- 5. R2 on OOF maps (reported, not deciding)
stamp "stage 5: R2 repeat on OOF maps"
if [ ! -f results/tables/r2_oof_train_val_gap_decision.json ]; then
  "$P" scripts/r2_cnn_train_val_gap.py --oof_folds "$FOLDS_CSV" \
    --oof_ckpt_pattern "checkpoints/cnn_v3clean_oof_f{fold}_s42_best.pt" \
    --train_graph_dir "$OOF" --out_prefix results/tables/r2_oof_train_val_gap \
    > results/logs/r2_oof_train_val_gap.log 2>&1
fi

# ---- 6. D016 node runs (same flags as E017 / scripts/run_phase3_ablation.sh)
stamp "stage 6: D016 node runs"
EXCLUDE=(--exclude_locations Volcanic_006712 "Canyon Walls_067718" "Canyon Walls_036307")
declare -A FLAGS=(
  [gnn_v3oof]=""
  [mlp_v3oof]="--model_type mlp"
  [gnnas_v3oof]="--model_type gatv2_anti_smooth --residual_output"
)
for name in gnn_v3oof mlp_v3oof gnnas_v3oof; do
  for seed in 42 123 7; do
    run="${name}_s${seed}"
    log="results/logs/d016_${run}.log"
    if [ -f "$log" ] && grep -q "Training complete" "$log"; then stamp "skip ${run} (finished)"; continue; fi
    for attempt in $(seq 1 10); do            # K030: resume after a memory crash
      resume=()
      if [ -f "checkpoints/${run}_latest.pt" ]; then resume=(--resume); fi
      stamp "=== ${run} attempt ${attempt} ${resume[*]:-} ==="
      # shellcheck disable=SC2086
      if "$P" scripts/train_gnn.py --graph_dir "$OOF" --seed "$seed" --run_name "$run" \
           ${FLAGS[$name]} "${EXCLUDE[@]}" ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "$log"; then
        break
      fi
      stamp "!!! ${run} attempt ${attempt} failed; retrying in 60 s"; sleep 60
    done
    grep -q "Training complete" "$log" || { stamp "${run} did not finish"; exit 1; }
  done
done
stamp "OOF pipeline + D016 runs finished"
