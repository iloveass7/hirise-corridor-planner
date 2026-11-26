# Thesis text drafts (fix plan 5.5, 6.4) — for the owner to edit

Drafted 2026-10-11 by Claude Code. Every number below cites the file it comes
from. Nothing here has been inserted into the thesis.

## 5.5 CNN AUROC: which split?

**Finding (conflicts with the fix plan's premise).** The fix plan says "AUROC 0.80
is a validation number". The repository says otherwise:

- `docs/archive/STAGE2_EVALUATION_REPORT.md` (Stage 3 CNN anchor) labels **0.8016 / 0.3707**
  as *Test* AUROC / PR-AUC of `cnn_best.pt`.
- `PA_GNN_COMPLETE_THESIS_REFERENCE.md` §"Observed Results (sweep over 51 epochs)"
  repeats AUROC 0.8016 / PR-AUC 0.3707 for `cnn_best.pt` without naming the split,
  and gives "Best AUROC 0.8141 (epoch 20)" / "Best PR-AUC 0.4110 (epoch 14)".
- The training log `data/processed/cnn_train_log.csv` (validation split, legacy
  labels) has val AUROC 0.8204 at epoch 14 and 0.8296 at epoch 20 (max 0.8524 at
  epoch 5; 0.8436 at epoch 7). These do not match 0.8016 or 0.8141, so those two
  numbers are probably not validation numbers.
- Registry E001: `cnn_best.pt` (epoch 14) and epoch 10 were selected on TEST
  (the old `scripts/sweep.py` selected by test AUROC); `cnn_epoch_0007.pt` is the
  val-selected checkpoint.
- The same report calls the CNN "DeepLabV3+ with ResNet-50"; the code
  (`src/models/risk_model.py`) is MobileNetV3-Large + DeepLabV3+.

**Suggested text.**
> The CNN checkpoint was selected on the validation split (epoch 7, highest
> training-time validation PR-AUC). On validation it reaches a pixel AUROC of
> [VAL AUROC] and PR-AUC of [VAL PR-AUC] (prevalence [P]) under the physical
> hazard rule (slope ≥ X° or roughness ≥ Y m). Test results are reported once, in
> Section [final test]. Earlier figures of 0.80 AUROC / 0.37 PR-AUC were computed
> on the test split with a test-selected checkpoint and the earlier label rule;
> they are not used for model selection or as validation results.

[VAL AUROC], [VAL PR-AUC], [P]: fill from
`results/tables/phase5_val_pixel_baselines_pooled.csv` (method `cnn`) once the
hazard limits are final. Values with the placeholder rule are in registry E012.

## 6.4 Scope framing

> We present a pipeline that turns orbital imagery into safe rover paths and
> evaluate it on Mars, using HiRISE images with co-registered HiRISE stereo DTMs
> as ground truth. Hazards are defined in physical units (slope in degrees,
> roughness in metres), so the pipeline can be configured for imagery of another
> body by changing the rover limits and the data source. We do not claim that the
> trained models transfer to other bodies; applying the pipeline to the Moon
> (e.g. LROC NAC images with NAC DTMs) is future work.

Limitations to state next to it (from docs/known_issues.md): DEM resolution differs
between locations (1 m vs 2 m, K003); one val location shows a ~15 px image–DTM
offset (K016); DTM interpolation facets create artificial slope edges (K017); the
slope limit is the Mars 2020 rover's ~20° climb limit for cohesive terrain (Ono et al., JPL); sandy terrain (~10°) is not modelled; the roughness limit (2.0 m std of DTM elevation over 7 px) is a DTM-scale ruggedness cap, not a rover obstacle limit, and is not detrended (K021).

## Hazard definition (methods paragraph)

> A pixel is hazardous if its DTM slope is at least 20° or its local roughness
> (standard deviation of elevation in a 7 × 7-pixel window) is at least 2.0 m.
> The slope limit follows the Mars 2020 rover's capability on cohesive terrain
> (≈ 20°; Ono et al.), which treats steeper ground as untraversable. The
> roughness limit is a design choice that flags only very rugged DTM terrain;
> wheel-scale obstacles (~0.5 m) are below the resolution of 1–2 m HiRISE DTMs.
> Results are insensitive to the roughness limit (Supplementary Table [E014]).

Citation to verify on IEEE Xplore before use (venue/year/DOI not confirmed):
M. Ono, B. Rothrock, E. Almeida, A. Ansar, R. Otero, A. Huertas, M. Heverly,
"Data-Driven Surface Traversability Analysis for Mars 2020 Landing Site Selection".
