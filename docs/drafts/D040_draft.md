# D040 draft: frozen final-test protocol (for owner confirmation)

Status: **FROZEN 2026-11-07 as D040 in docs/decision_log.md (owner confirmed). Previously DRAFT, not in the decision log yet.** When the owner confirms it, it is appended to
`docs/decision_log.md` as one D040 line. After that, nothing below changes. Source: D047 (owner_decision,
2026-11-07), plan `docs/superpowers/plans/2026-11-02-final-pipeline-and-test.md` Tasks 6–7, D042, D046.

## What is fixed

| Item | Frozen value |
|---|---|
| CNN | candidate A, `checkpoints/cnn_recipe2_s42_best.pt`, sha256 `f1c732b240cb338e1dce28bf534d22e5eb16d35cd9c3a0d6c2347a29c3228b42`; `--cnn_set recipe2` |
| Test tiles | `data/processed/tile_manifest_physical_v3_test.csv` from `relabel.py --rule physical_v3 --split test --tiles` (expected 9,741 tiles, 14 locations). Any exclusion (e.g. a broken DTM found in QC) needs the owner's own D-number **before** graphs are built |
| Graph | budget scale ×0.5, allocation adaptive, configs/gnn.yaml graph section unchanged, leak-free (`use_target_for_slic=False`) → `data/processed/graphs_A_ad_s0p5/test`; `check_graphs.py` must report 0 bad / 0 leaky, and `make_pairs.py` checks one graph per manifest tile |
| Pairs | `make_pairs.py --split test --final_test --seed 0 --n_per_tile 20 --min_dist 200` on the ×0.5 test graphs → `results/pairs/pairs_test.csv`, built once, used by every test run |
| Corridor settings | all four, as in plan §0.3.3: dist (scale ×0.5), base, safe (scale ×4.0), unc (ucb_mc κ 1.0, 10 MC passes, seed 0) |
| Planner keys | oracle, px (full 512×512 pixel search, the main baseline), sp_k1 (ours), grid_k1; straight start–goal segment from the pairs file as a reference |
| Corridor runs | `corridor_p0.py --mode plan --set test --final_test --cnn_set recipe2 --graph_dir data/processed/graphs_A_ad_s0p5 --keys oracle,px,sp_k1,grid_k1 --num_shards 5` → `results/tables/fp_test_ad_s0p5_<setting>`. No E015 oracle cross-check exists for test (val only) |
| Timing | `corridor_p0.py --mode timing --set test --final_test` for each of the four settings on the ×0.5 test graphs, 50 tiles per location (700), 3 repeats, default_rng(0), alone on the machine (busy check recorded). Reported: the lean pipeline `pipeline_lean_s` (partition only, no GNN features; partition checked equal to `build_graph` on every timed tile) and the full-build `pipeline_s`; CNN on GPU and on 1 CPU thread; full-map pixel search with the same engine |
| Map metrics | `bennu_threshold_metrics.py --final_test --ckpt checkpoints/cnn_recipe2_s42_best.pt --manifest data/processed/tile_manifest_physical_v3_test.csv --out_prefix results/tables/fp_test_bennu` (D030 threshold metrics + per-location AUROC) |
| Readout | `pipeline_readout.py --split test --runs dist,base,safe,unc --reference base --drop_locations "Canyon Walls_074900,Valleys_029246" --n_boot 2000 --boot_seed 0` → `results/tables/fp_readout_test_settings`; graph stats and timing jsons for every run |
| Scopes | every number for all 14 test sites, plus the D042 sensitivity row without the two misregistered test sites |
| Not on test | the graph-size curve and adaptive vs uniform (E045) are val results only |

## Rules
1. **Run once. Report every number.** No re-runs with changed settings, no thresholds, no verdicts.
2. **Resuming is allowed:** if the run stops (crash, power, RAM), it is resumed with the same frozen commands.
   A fix that needs a code change is recorded as a D040 amendment before the run continues.
3. RAM copy test (0 flips in 12 min) before launch.
4. Disclosed with the results:
   - the settings and graph size were chosen on val (D047);
   - the test split was viewed early in the project (E005);
   - one CNN seed;
   - the timing machine (RTX 3060 Ti, Ryzen 5 5600X).

## Estimated time
- graphs about 1 h;
- pairs about 0.5 h;
- 4 corridor runs about 7 h;
- 4 timing runs about 3–4 h;
- map metrics and readout under 0.5 h.

**Total about 12–13 h**, after the test tiles exist.
