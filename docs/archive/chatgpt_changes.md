# ChatGPT Changes: Native CNN Epoch 8 Evaluation

## Requested outcome

Evaluate `checkpoints/cnn_native_s42_epoch_0008.pt` through the native-resolution pipeline and include a held-out test evaluation. Do not start any training or evaluation process as part of this change request.

## Repository inspection

- The epoch 8 checkpoint exists.
- The CNN-only epoch 8 versus baseline comparison exists at `results/tables/cnn_native_ep0008_val_*`.
- Native image manifests and tile construction currently support only `train` and `val`.
- `src/data/native_tiles.py` explicitly rejects `test`; `scripts/make_native_tiles.py` documents no test mode.
- Native CNN evaluation rejects the test split, and `scripts/precompute_graphs.py` refuses `--final_test` when `--cnn_image_manifest` is supplied.
- `scripts/run_native_val.sh` is specifically registered as a validation-only native evaluation. Its checkpoint, decision gate, graph paths, table paths, and `cnn_set` all target the epoch 38 `cnn_native_s42_best.pt` experiment.
- The native-resolution plan (`docs/superpowers/plans/2026-11-08-cnn-native.md`) says native test evaluation is prohibited and identifies a concrete data limitation: the test orthophoto for `Gullies_005943` is only 1 m, so the planned 2x native-resolution test cannot be constructed consistently.
- Follow-up check: `Gullies_005943` is present in `data/splits/test.txt`; its test manifest reports a 1.0015 m DTM pixel size, and the alignment table reports 1.0 m source imagery. This is a native-input-resolution limitation, not evidence that the DEM itself is faulty. A 1024x1024 array made from that source would require interpolation and would not provide the intended 2x spatial sampling.
- The final-test runner (`scripts/run_final_test.sh`) has a frozen protocol and guards its test outputs. It uses the 512-input recipe2 checkpoint and existing 512-resolution graph artifacts; it is not an epoch 8 native test pipeline.

## User decision (2026-11-22)

The user authorized an epoch 8 `native_final` evaluation, requested exclusion of faulty DEMs, and confirmed exclusion of `Gullies_005943` due to its inadequate source-image resolution. Keep the 1024x1024 native input for remaining eligible test sites.

## Changes made

No training or evaluation command was run. Existing checkpoints and prior result artifacts were not modified.

1. `src/data/native_tiles.py`: allowed `test` in the explicit tagged tile/manifest path helpers; default `native2` naming remains unchanged.
2. `scripts/make_native_tiles.py`: added `--tag native_final`, explicit `--exclude_locations`, and test split support only under `native_final`. The native-final test builder requires excluding `Gullies_005943`; ordinary `native2` test construction remains refused.
3. `src/evaluation/cnn_maps.py`: registered `native_final` to `checkpoints/cnn_native_s42_epoch_0008.pt`, routes its test imagery through the `native_final` manifest, and allows this named set on test. The existing `native` set remains test-refused.
4. `scripts/precompute_graphs.py`: removed the blanket refusal for a native image manifest with `--final_test`; native final test requires split `test`.
5. `scripts/corridor_p0.py`: added optional manifest and pair-file overrides for isolated evaluation inputs; existing defaults are unchanged.
6. `scripts/run_native_final.sh`: added a separate runner using epoch 8 and `native_final` artifact prefixes. It builds/checks tiles and graphs, filters the existing D040 pair CSV to preserve start/goal pairs for retained sites, runs corridor planning, timing, threshold metrics, and a paired route readout versus A.
7. `scripts/filter_pairs.py`: added a no-overwrite filter that preserves pair IDs and coordinates while excluding the specified site, rather than resampling test pairs after an exclusion.
8. `scripts/filter_pair_results.py`: added a no-overwrite filter for existing A planner shards; it checks that every retained pair ID has a result before writing the comparison input.
9. `scripts/make_native_tiles.py`: corrected an indentation error reported on the first user-launched native-final attempt. The list-append now occurs inside its tile-row loop. The pipeline stopped at this error before completing the manifest-writing step.
10. `scripts/filter_manifest.py`: added a no-overwrite writer for the filtered 512 px manifest used by graph construction; labels and original image paths are retained, and only excluded aliases are removed.
11. `scripts/run_native_final.sh`: fixed the 1024/512 input mix-up found in the user's graph-build traceback. Graph construction now uses a filtered original 512 px manifest; the native 1024 px manifest is passed separately and solely for CNN inference. The threshold-metrics stage uses the native manifest. Tile manifests and registration checks already completed by the user are reused on rerun, as are a filtered graph manifest and filtered pair artifacts when present.
12. `scripts/run_native_final.sh`: corrected the filtered-A readout input filename to include `_test_filtered_per_pair.csv`, matching `pipeline_readout.py`'s discovery pattern.
13. Renamed the completed filtered A route-results CSV from `fp_native_final_A_test_per_pair.csv` to `fp_native_final_A_test_filtered_per_pair.csv` without changing its contents, so the failed final readout can be rerun by itself.

The user's first run stopped at a Python indentation error before the tile builder executed. After that fix, the user-built 8,455 native tiles passed registration checks for all 13 retained sites. The subsequent graph stage attempted to build from the 1024 px native manifest as both CNN input and graph image; all 8,455 maps were 512x512 while the graph image was 1024x1024, so zero graphs were written. The runner was corrected to separate these inputs, and the user reran it: 8,455 graphs passed, all five route shards completed, timing completed (650 tiles), and test threshold metrics completed. The paired readout initially failed because `pipeline_readout.py` did not recognize the filtered-A CSV's filename; the filename was corrected and the user reran the readout successfully. Existing E050 and D040 artifacts remain untouched. No test suite or dry-run has been executed.

## Native-final test outcome (from completed readout)

The test readout contains 169,100 identical retained route pairs over 13 locations. Pooled hazard-free success: native-final px 0.3817 vs A px 0.3772 (delta +0.0046; location-paired bootstrap 95% CI [-0.0050, +0.0182]); native-final sp_k1 0.3809 vs A sp_k1 0.3753 (delta +0.0057; CI [-0.0036, +0.0193]); native-final grid_k1 0.3809 vs A grid_k1 0.3753 (delta +0.0055; CI [-0.0038, +0.0194]). Location-mean deltas are about +0.007 and their intervals also include zero; sp_k1 has 6/13 locations higher and Wilcoxon p=0.735. The oracle is identical across runs at 0.7854 pooled. This is a small, uncertain improvement for 1024 CNN input with 512 graph/planning grid; it is not evidence for 1024-grid planning. Threshold-map test summary: pooled mIoU 0.5623, location-mean mIoU 0.5035, hazard precision 0.4043, hazard recall 0.3803 at p>=0.5. Readout warning: filtered A was supplied as one combined CSV, so shard completeness cannot be checked; the readout did confirm identical pair IDs and 169,100 rows. `without_dropped` duplicates `all` because the excluded Gullies site was removed before both runs.

Expected outputs include the native-final tile manifest and registration CSV; graph files, graph checks, and merged graph statistics; the filtered pair file; epoch 8 planner shards and metadata; timing JSON/CSV; Bennu threshold summary, per-location table, and metadata; filtered A planner results; and the paired route readout summary, per-location, cost, and JSON files. The threshold metric script reports its configured threshold metrics and sampled AUROC; this runner does not calculate test PR-AUC. The existing `eval_cnn_compare.py` is validation-only, so do not mistake the validation PR-AUC for a test PR-AUC.

## Required review before launch

The final test protocol is amended for this new single-use epoch 8 evaluation. Exclusion of `Gullies_005943` is predeclared. The runner filters the existing `pairs_test.csv`, preserving original pair IDs and coordinates for retained locations; no new test pairs are sampled.

## Current epoch 8 validation evidence (from the supplied log)

Against `cnn_recipe2_s42_best.pt`, epoch 8 reports pooled validation PR-AUC 0.6496 vs 0.5975, AUROC 0.8840 vs 0.8530, mean location AUROC 0.8220 vs 0.7813, and recall at 5% FPR 0.5061 vs 0.4583. The location-level Wilcoxon p-value for AUROC is 0.1094 across seven locations. This comparison is validation-only and does not establish downstream route performance. The complete supplied log and its caveats should be preserved with the experiment record.

## Recommended next action

From the repository root in Git Bash, the single launch command is `bash scripts/run_native_final.sh`. It will build/check the eligible native test tiles, precompute/check graphs, preserve the existing test route-pair IDs except Gullies, run corridor route shards, time the pipeline, and produce threshold-map metrics. It is intended as a single-use test run; do not use its test metrics to select another checkpoint or tune settings. No launch has occurred in this session.
