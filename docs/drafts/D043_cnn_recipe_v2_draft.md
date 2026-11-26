# DRAFT — D043: CNN recipe v2 retrain (pre-registration)

Status: **adopted as D043 on 2026-10-31** (owner), with changes: λ set by a gradient-balance rule, tie margin 0 + owner final call, candidate B (MAE v2 init), stage 2 not run. The decision-log entry is authoritative; this draft is kept for the record. Plan: `docs/superpowers/plans/2026-10-31-cnn-fix.md`.
Original status: draft, nothing implemented or run. Written 2026-10-30 from
`docs/research/cnn_hazard_literature_review_2026-10-30.md` §5. To adopt it: owner approves, then the line
in §3 is appended to `docs/decision_log.md` **before** any code change or training run.

Numbering: D040 / E033 stay reserved for the final test, D041 / E034 for idea A, D042 is taken.
This entry is **D043**; its run is logged as **E035** (the optional stage 2 as **E036**).

## 1. In plain words

- **One retrain changes three things** in the training recipe:
  - encoder learning rate 1e-5 → 1e-4;
  - loss computed on logits;
  - an auxiliary head that regresses the continuous v3 risk.
- **Epoch selection** uses the mean of the 7 per-location PR-AUCs instead of pooled PR-AUC.
- **Unchanged:** data, labels, architecture, train set and everything else.
- **Acceptance:** the D013 rule, unchanged. The new CNN replaces E019 only if its mean per-location val
  AUROC is higher on the same E012 pixels (tie < 0.002 keeps E019). No new pass/fail bar is added.
- **Optional stage 2** (0.5 m input) needs a separate owner OK, because it writes new image tiles under
  `data/processed/`.

## 2. Things to decide before adopting (marked ▲ in the entry)

1. **Order vs D041.**
   - D041 (idea A) is planned on the E019 maps.
   - If D043 runs first and is accepted, D041 runs on the new CNN.
   - If D041 runs first, its numbers stay "on E019" and are not re-run.
   - Default in the draft: **D043 first**, so every later number uses one CNN.
2. **OOF fold CNNs.**
   - The train-side maps (graphs_v3cnn_oof; used by the D041 train calibration and the judge) come from
     4 OOF CNNs, trained with the E019 recipe.
   - Default in the draft: if accepted, the 4 folds are retrained with the same recipe, about 4 × 3.5–4.5 h.
   - Alternative: keep the old OOF CNNs and disclose the recipe mismatch.
3. **Stage 2 (0.5 m input):** yes or no. It needs about 15–18 h, a new tiling run, and batch-size changes.
   Default in the draft: **no**, unless stage 1 finishes with at least 4 days left before the final-test
   date.

## 3. Entry text (decision-log format)

D043 — 2026-10-30 — CNN recipe v2 retrain: design and acceptance rule, written BEFORE any code change or training run (source: docs/research/cnn_hazard_literature_review_2026-10-30.md §4 F1, F3, F5; red flags H1, H2, H3, M2 in docs/cnn_red_flags.md). Lifts D015 ("no CNN rework") for this one pre-registered attempt only, by owner decision ▲date. — PURPOSE: test whether a standard fine-tuning recipe raises the pipeline CNN's within-location ranking. The current CNN's encoder runs at 1e-5 under the false premise of MAE pretraining (C1, H3), saturated wrong pixels get no gradient (M2), and the epoch is chosen on pooled PR-AUC, where 94 % of hazard pixels come from 3 sites (H1, H2). — BASELINE: checkpoints/cnn_v3clean_s42_best.pt (E019/D014), mean per-location val AUROC 0.7221 on the E012 pixels. — RUN (stage 1): run name cnn_recipe2_s42, seed 42, outputs isolated as in docs/cnn_retrain.md §1.3; nothing existing is overwritten. CHANGED vs E019 (only these four): (1) encoder (model.features) LR 1e-5 → 1e-4; decoder 1e-3 unchanged; same warm-up (×0.1 → ×1 over 5 epochs) and cosine to 1e-6. (2) The model returns logits in training; the focal loss (α 0.75, γ 2.0, mean over valid pixels, same hazard_npy == 1 target) is computed on logits (torchvision.ops.sigmoid_focal_loss or an equivalent fp32 implementation); TV 0.01 stays on the sigmoid map; inference still outputs sigmoid probabilities, so cnn_maps.py and precompute_graphs.py consumers see the same kind of map. (3) Auxiliary head: a second 1×1 conv on the shared decoder output regresses the continuous v3 risk_npy (clip(max(slope/20°, roughness/2 m), 0, 1)) with BCE on logits against the soft target, on pixels with valid_npy == 1 and finite risk, weight λ = 0.5 (fixed here, not tuned); the aux head is discarded at inference. (4) Epoch selection and early stopping (patience 15, max 60 epochs) on the unweighted mean of the 7 per-location val PR-AUCs, computed every epoch from the main val pass grouped by location (no second val pass). UNCHANGED: v3 target, clean train set (16,345 tiles / 26 locations, D010/D011 exclusions), val set (3,820 / 7), DeepLabV3+/MobileNetV3-Large, init path (--init mae = ImageNet weights in practice, C1), per-tile min-max input, augmentation, batch 8, AMP, grad clip 1.0, workers 2, cudnn settings. NOT included (reasons): 0.5 m input (stage 2 below); percentile normalisation (M4; needs re-tiling); NoData-ring and roughness label fixes (M1, M3; they change the truth itself); TTA (inference only, can be added afterwards; E031 expects ≈ 0 path gain). — ACCEPTANCE (= D013, reused unchanged): cnn_recipe2_s42_best replaces cnn_v3clean_s42_best as the pipeline CNN ONLY IF its mean per-location val AUROC (v3 truth, 7 val locations, unweighted, E012 pixels: 2,048 valid px per tile, seed 0, 7,823,360 px; scripts/eval_cnn_compare.py on the hazard-head probabilities) is HIGHER than 0.7221; a difference < 0.002 counts as not higher → keep E019. Label: accept_recipe2 / keep_e019. — REPORTED, NOT DECIDING (each with and without Canyon Walls_059382, K016; Polar_057851 separately with its prevalence): per-location AUROC and PR-AUC, pooled AUROC [location-bootstrap CI], recall at 5 % / 10 % FPR, Brier, ECE (15 equal-count bins), E028 threshold metrics at p ≥ 0.5 (mIoU, hazard recall per location), paired Wilcoxon over 7 locations (p floor 0.0156, K019); training curve stats (best epoch, spread of the selection metric over epochs, val loss at the chosen epoch); if accepted, E031-style hazard-free success of the new map with the planner of record (sp_k1, same 38,200 val pairs). — STAGE 2 (optional, separate owner OK ▲): only if stage 1 has finished with ≥ 4 days left before the final test: same recipe as the stage-1 winner, but input re-tiled from the existing orthos at 0.5 m on the same tile footprints (1024² input, logits average-pooled 2× to the 1 m label grid; new folder data/processed/tiles_img05/, no new data source), batch 4 with 2-step gradient accumulation; logged as E036, accepted by the same rule against the stage-1 winner. No further candidates: at most these two runs are compared on val (L12). — DOWNSTREAM IF ACCEPTED (before D040 is written): rebuild val graphs (graphs_<new>/val) and re-run E026 sp_k1 and the E031 cnn_full row on the new map; the OOF fold CNNs are ▲retrained with the same recipe (4 runs) / kept and disclosed. ▲ORDER: D043 runs before D041, so D041 and the final test use the accepted CNN. The final test (D040/E033) uses whichever CNN this entry selects; that choice is fixed here and not revisited after the test. — DISCLOSURES: (a) one seed decides (D013 d); the OOF folds span 0.699–0.767 AUROC and E019's val PR-AUC wandered 0.507–0.573 over epochs, so a margin below about 0.03 is within run-to-run noise and is reported as such. (b) The four changes are bundled, so no gain is attributed to a single change; they are engineering of the pipeline input, not thesis contributions. (c) Both CNNs are selected and compared on the same 7 val locations (shared optimism, D013 f, L12). (d) The new selection metric differs from E019's (mean per-location vs pooled PR-AUC); the acceptance metric is the same for both. — alternatives: keep E019 with no retrain (D015 as is); retrain each change separately (≈ 4 × 4.6 h, rejected for the time left); larger architecture or MOMO encoder (review scores 3/10, large rewrite). — consequences: if keep_e019, E019 stays the pipeline CNN, nothing downstream changes, and the attempt is reported in one line with its numbers; if accept_recipe2, the downstream steps above run before D041 and the final-test protocol.

## 4. Cost

| Item | Estimate | Basis |
|---|---|---|
| Code: LR flag, logits loss, aux head, per-location selection, tests | about half a day | flags with E019-preserving defaults, like the D013 retrain (`tests/test_cnn_retrain.py` pattern) |
| Stage-1 training | 4.5–9 h | E019: 537 s/epoch, 30 epochs (early stop). A higher encoder LR may train longer, up to 60 epochs |
| Evaluation (D013 table, E028 metrics) | ~10 min | E019 Phase 2b 3.2 min; E028 4.0 min |
| If accepted: val graphs, E026/E031 row | ~1–2 h | val only (3,820 of ~20k tiles in E001's 334 min) |
| If accepted and OOF refit chosen | ~14–18 h | 4 folds at the stage-1 recipe |
| Stage 2 (optional) | ~15–18 h plus tiling | ~4× pixels |

## 5. Implementation notes (for later; nothing done now)

- All new behaviour goes behind flags that default to E019 behaviour. Proposed flags:
  `--encoder_lr`, `--loss_on_logits`, `--aux_risk_weight`, `--select_on per_location_pr_auc`.
  A test asserts that the defaults reproduce the July/E019 configuration.
- `risk_npy` is already loaded and augmented in `HazardTargetTilePair`. It is currently thrown away
  after `risk := hazard` (L5). The aux head needs the continuous copy kept before that line.
- The model's `nn.Sigmoid()` sits inside `risk_model.py`. A logits path for training must leave
  `model(x)` at inference returning probabilities, or every downstream caller must be updated. The first
  option is safer.
- `eval_cnn_compare.py` must load the hazard head only. Check that loading `cnn_recipe2_s42_best.pt`
  reproduces the stored val metric before any comparison is reported.
