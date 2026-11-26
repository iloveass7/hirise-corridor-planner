# Commands for the owner (big runs)

Run from the repo root in the `research` conda env
(`C:\Users\borsh\anaconda3\envs\research\python.exe`, or `conda activate research`).
Each step lists what it does, what it writes, and roughly how long it takes on
the RTX 3060 Ti machine. Nothing here overwrites existing files: every step
writes new files or directories, and the scripts refuse to overwrite their own
outputs unless you pass `--overwrite`.

When a step finishes, send me its final log lines (or tell me it's done) and I
will check the outputs, run the evaluations and update the registry.

---

## Step 1: Relabel the TRAIN split with the final hazard rule (≈ 20 min, ≈ 34 GB)

**What it does.** The current train labels use the old, inconsistent rule
(K001). This step recomputes risk and hazard for the 29 train DEMs with the
final rule: slope ≥ 20° (Mars 2020 rover limit) OR roughness ≥ 2.0 m. It
excludes NoData pixels from node labels, cuts tiles on exactly the same grid as
before, and writes copies of the train graphs with the new node labels.

**What it does not do.** No CNN or SLIC rerun is needed, because graph
structure doesn't depend on labels (verified bitwise in E006). It does not
touch `data/processed/labels`, `tiles`, `graphs_noleak_e7` or `checkpoints/`.

**Writes:**
- `data/processed/labels_physical_v3/` (29 more DEMs)
- `data/processed/tiles_physical_v3/train/`
- `data/processed/tile_manifest_physical_v3_train.csv`
- `data/processed/graphs_physical_v3/train/`

```bash
python scripts/relabel.py --rule physical_v3 --split train --tiles
```

```bash
python scripts/relabel_graphs.py --split train --src_dir data/processed/graphs_noleak_e7 --manifest data/processed/tile_manifest_physical_v3_train.csv --out_dir data/processed/graphs_physical_v3
```

Check: the first command's last line should say `0 validity mismatches`.

## Step 2: Phase 3 ablation training (6 variants × 3 seeds ≈ 36 GPU-hours)

Run one at a time; the GPU has 8 GB. All runs exclude the three train locations
with failed DTMs (decisions D010, D011). Each run writes `checkpoints/<run_name>.pt`
plus `_latest`, `_epoch_XXXX` and a train log. Order matters only for reading
the table; any order works.

```bash
bash scripts/run_phase3_ablation.sh
```

That script runs, for seeds 42, 123 and 7:

| Row | run_name | Flags |
|---|---|---|
| GNN (reference) | gnn_v3_s{S} | (none) |
| MLP, no message passing (3.1) | mlp_v3_s{S} | `--model_type mlp` |
| + residual output (3.2) | gnnres_v3_s{S} | `--residual_output` |
| + anti-oversmoothing (3.3) | gnnas_v3_s{S} | `--model_type gatv2_anti_smooth --residual_output` |
| + edge features (3.4) | gnnase_v3_s{S} | `... --edge_features` |
| + soft target (3.5) | gnnases_v3_s{S} | `... --edge_features --loss_mode soft_bce_weighted` |

To run a single job by hand:

```bash
python scripts/train_gnn.py --graph_dir data/processed/graphs_physical_v3 --seed 42 --run_name gnn_v3_s42 --exclude_locations Volcanic_006712 "Canyon Walls_067718" "Canyon Walls_036307"
```

If a run is interrupted, re-run the same command with `--resume`. Note that the
RNG state is not restored (as in E004).

## Step 3: Evaluation on val (I can run this, ≈ 2 h total)

Tell me when Step 2 is done and I'll run these:

- node metrics: `scripts/eval_nodes_val.py`
- path metrics: `scripts/eval_paths_oracle.py --reuse_oracle results/tables/phase2_val_per_pair.csv`
- uncertainty: `scripts/eval_uncertainty.py`

Then I'll fill the 3.7 ablation table and apply the decision rule (GNN kept
only if it beats the baseline by more than the seed spread, location CIs
exclude zero, and path metrics improve).

## Step 4: Final TEST run (only after you commit; once)

1. Commit the working tree.
2. Relabel test the same way as Step 1, with `--split test` and the test
   manifest. Apply the pre-registered DTM-quality criterion (D010 c) to the
   test locations **before** looking at any metric.
3. Tell me, and I'll write the one-shot final script. Same settings as val,
   outputs to `results/tables/final_test_*.csv`, registry entry, no changes
   afterwards. The thesis must say that test was already viewed during
   development (E005 and earlier).
