#!/usr/bin/env bash
# Phase 3 ablation ladder (fix plan 3.1–3.5; docs/RUN_COMMANDS.md Step 2).
# 6 variants × 3 seeds, sequential (one GPU). Run from the repo root in the
# `research` env after Step 1 (train relabel). Restartable: finished runs
# ("Training complete" in their log) are skipped, interrupted ones resume.
set -euo pipefail

GRAPHS=data/processed/graphs_physical_v3
# Interpreter, in order: $PYTHON if set; the active conda env ($CONDA_PREFIX);
# the `research` env; python on PATH. (On this machine an MSYS2 python without
# torch comes first on PATH, and Git Bash may not see conda's `python`.)
pick_python() {
  if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return; fi
  if [ -n "${CONDA_PREFIX:-}" ]; then
    local cp; cp="$(cygpath -u "$CONDA_PREFIX" 2>/dev/null || echo "$CONDA_PREFIX")"
    if [ -x "$cp/python.exe" ]; then echo "$cp/python.exe"; return; fi
  fi
  if [ -x /c/Users/borsh/anaconda3/envs/research/python.exe ]; then
    echo /c/Users/borsh/anaconda3/envs/research/python.exe; return
  fi
  command -v python || command -v python.exe
}
PYTHON="$(pick_python)"
"$PYTHON" -c "import torch, torch_geometric" || { echo "Python at $PYTHON lacks torch/torch_geometric; set PYTHON=... and retry"; exit 1; }
echo "using $PYTHON"
EXCLUDE=(--exclude_locations Volcanic_006712 "Canyon Walls_067718" "Canyon Walls_036307")   # D010, D011 / K022
mkdir -p results/logs

declare -A FLAGS=(
  [gnn_v3]=""
  [mlp_v3]="--model_type mlp"
  [gnnres_v3]="--residual_output"
  [gnnas_v3]="--model_type gatv2_anti_smooth --residual_output"
  [gnnase_v3]="--model_type gatv2_anti_smooth --residual_output --edge_features"
  [gnnases_v3]="--model_type gatv2_anti_smooth --residual_output --edge_features --loss_mode soft_bce_weighted"
)
ORDER=(gnn_v3 mlp_v3 gnnres_v3 gnnas_v3 gnnase_v3 gnnases_v3)

for name in "${ORDER[@]}"; do
  for seed in 42 123 7; do
    run="${name}_s${seed}"
    log="results/logs/phase3_${run}.log"
    if [ -f "$log" ] && grep -q "Training complete" "$log"; then
      echo "skip ${run} (finished)"; continue
    fi
    resume=()
    if [ -f "checkpoints/${run}_latest.pt" ]; then resume=(--resume); fi   # interrupted run
    echo "=== ${run} ${resume[*]:-} ($(date)) ==="
    # shellcheck disable=SC2086
    "$PYTHON" scripts/train_gnn.py --graph_dir "$GRAPHS" --seed "$seed" --run_name "$run" \
      ${FLAGS[$name]} "${EXCLUDE[@]}" ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "$log"
  done
done
echo "all Phase 3 runs finished ($(date))"
