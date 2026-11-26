# Phase 3 run plan

**Status 2026-10-12:** decisions made — hazard limits 20° / 2.0 m (D007), motivation A (D009, 3.6 dropped), train locations Volcanic_006712 and Canyon Walls_067718 excluded (D010). Use `docs/RUN_COMMANDS.md` and `scripts/run_phase3_ablation.sh`; the text below is the original plan.

Code for 3.1–3.5 is implemented and unit-tested (tests/test_gnn_variants.py) and
every variant completed a 2-epoch smoke run. No training run has been started,
because it needs three owner decisions first:

1. **Hazard limits X / Y** (D001; placeholders 20° / 2.0 m). Labels for training
   depend on them.
2. **Train-split relabel** (fix plan 0.7: "ask before the full rebuild"). No CNN or
   SLIC rerun is needed (graph structure does not depend on labels, E006):
   ~10 min relabel + ~10 min graph relabel, ~24 GB tiles + ~10 GB graphs (157 GB free).
3. **Motivation A or B** (only 3.6, the timing study, depends on it).

Budget: E002–E004 took ~2 h per 100-epoch run → 6 variants × 3 seeds ≈ 36 GPU-h.

## Commands

```bash
python scripts/relabel.py --rule physical_v3 --split train --tiles
python scripts/relabel_graphs.py --split train --src_dir data/processed/graphs_noleak_e7 --manifest data/processed/tile_manifest_physical_v3_train.csv --out_dir data/processed/graphs_physical_v3
```

Ablation ladder (one change per row, seeds 42 / 123 / 7, all on graphs_physical_v3):

| Row | Flags | run_name |
|---|---|---|
| GNN (reference, v3 labels) | (none) | gnn_v3_s{S} |
| MLP (3.1) | `--model_type mlp` | mlp_v3_s{S} |
| GNN + residual (3.2) | `--residual_output` | gnnres_v3_s{S} |
| + anti-oversmoothing (3.3) | `--model_type gatv2_anti_smooth --residual_output` | gnnas_v3_s{S} |
| + edge features (3.4) | `--model_type gatv2_anti_smooth --residual_output --edge_features` | gnnase_v3_s{S} |
| + soft target (3.5) | `... --edge_features --loss_mode soft_bce_weighted` | gnnases_v3_s{S} |

```bash
python scripts/train_gnn.py --graph_dir data/processed/graphs_physical_v3 --seed 42 --run_name gnn_v3_s42
```

Evaluation for the 3.7 table (val only):

```bash
python scripts/eval_nodes_val.py --graph_dir data/processed/graphs_physical_v3 --models gnn=checkpoints/gnn_v3_s42.pt,checkpoints/gnn_v3_s123.pt,checkpoints/gnn_v3_s7.pt mlp=checkpoints/mlp_v3_s42.pt,checkpoints/mlp_v3_s123.pt,checkpoints/mlp_v3_s7.pt --out_prefix results/tables/phase3_val_nodes_ablation
python scripts/eval_paths_oracle.py --graph_dir data/processed/graphs_physical_v3 --manifest data/processed/tile_manifest_physical_v3_val.csv --pairs results/pairs/pairs_val.csv --reuse_oracle results/tables/phase2_val_per_pair.csv --gnn_ckpts checkpoints/gnn_v3_s42.pt checkpoints/gnn_v3_s123.pt checkpoints/gnn_v3_s7.pt --out_prefix results/tables/phase3_val_paths_gnn_v3
```

Notes
- Early stopping monitors val_AUC (configs/gnn.yaml); val AUC is computed on the
  v3 binary truth for v3 graphs.
- `gatv2_anti_smooth` fits z-score statistics on TRAIN graphs only and stores them
  in the checkpoint.
- Edge features never use labels (tests/test_gnn_variants.py
  TestEdgeFeatures.test_no_label_information_used).
- Decision rule (owner): keep the GNN as a contribution only if it beats the
  baseline on val by more than the seed spread, location CIs exclude zero, and
  Phase 2 path metrics improve.
