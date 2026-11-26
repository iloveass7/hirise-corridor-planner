# Verification of the 2026-10-31 fix plans (before adoption)

2026-10-31. The owner asked for every decision to be checked before adoption, because each run happens once. Here, "checked" means read in the code, measured on this machine, or read in the upstream MOMO source. Nothing was trained, and no project code or data was changed. The fixes are applied in:
- `2026-10-31-cnn-fix.md`
- `2026-10-31-mae-fix.md`
- `2026-10-31-momo-integration.md`

## A. Problems found and fixed in the plans

| # | Plan | Problem | Evidence | What would have happened | Fix in the plan |
|---|---|---|---|---|---|
| 1 | CNN, MAE, MOMO | `eval_cnn_compare.py` always checks the "old" CNN against E016 Step 1 (the July CNN) | `eval_cnn_compare.py:249-252` | Every D043 / D045 evaluation with E019 as "old" would `sys.exit` | `--old_expected` + `--old_expected_model new` against the D014 table (columns verified). A full-size E019 self-check runs **before** the 5–9 h run (CNN Task 8 Step 6) |
| 2 | CNN, MAE, MOMO | The default panel folder already holds E019's panels; `save_panels` raises after all metrics are computed and before any table is written | `eval_cnn_compare.py:151, 347`; folder exists | Each evaluation would crash at the end and write nothing | Every evaluation command gets its own `--panel_dir`. Panel titles no longer say "cnn_epoch_0007" for every old model |
| 3 | CNN | `validate_per_location` (every 5 epochs) would feed probabilities into a logits loss | `train_cnn.py:376-396` | Wrong per-location val losses in the logs (selection unaffected) | Pass `on_logits` through; added a test |
| 4 | CNN | Per-location metrics are dicts; the history row and CSV expect scalars | `train_cnn.py:615-617`, `write_log_csv` | Unreadable CSV columns, possible type errors | Flatten into `val_pr_auc_<alias>` / `val_auroc_<alias>`; added a test |
| 5 | CNN | Aux weight λ = 0.5 was never checked. The soft-risk BCE gradient likely dwarfs the γ = 2 focal gradient | loss definitions; `compute_risk_label` | The shared decoder might mostly learn the auxiliary regression | λ set by a gradient-balance rule measured on train batches before the run (CNN Task 8 Step 7); one λ for both candidates; written into D043 |
| 6 | CNN, MOMO | `corridor_p0.load_tile` picks the CNN checkpoint itself | `corridor_p0.py:96` | The path rerun for a new CNN would still map E019, or fail its node-mean check | `load_tile(..., cnn_set=...)` |
| 7 | MAE | LR 2e-4 for all parameters, from scratch-style MAE practice | — | Either wipes the ImageNet init early, or (with MAE's linear scaling, ≈ 1e-5) leaves the encoder nearly frozen, the H3 failure again | Two groups: encoder 1e-4, decoder + mask tokens 1e-3. Encoder drift logged per epoch. Health stops at epoch 5 |
| 8 | MAE | The frozen probe would compare ImageNet BN stats (RGB photos) with MAE v2 BN stats (HiRISE) | design | The probe would partly measure BN-statistics fit, not features | BN recalibration on the probe's train tiles for every CNN encoder |
| 9 | MAE | The expected load message said "174/174" | measured: `features` has **308** state entries (170 params + BN buffers) | A correct run might have been stopped, or a wrong one passed | "308/308, 0 missing, 0 unexpected" |
| 10 | MOMO | `global_pool=True` deletes `encoder.norm`, which UNetFormer needs | upstream `models/models_vit.py` | Crash, or a wrong model | `global_pool=False` pinned; allowed missing keys = `head.*` only |
| 11 | MOMO | "No unexpected keys" would fail if the checkpoint carries MAE-decoder weights | upstream loader asserts only on missing keys | A correct load refused | Unexpected keys allowed only with `decoder_` / `mask_token` prefixes, and listed |
| 12 | MOMO | Upstream preprocessing rounds to uint8 before normalising | upstream `segmentation.py`, `transforms.py` | An "exact match" test would fail | Float path documented (≤ 0.0088 difference after normalisation); test tolerance set to that |
| 13 | MOMO | Cosine `eta_min = 1e-6` is above the lowest layer-decay LRs (≈ 3.7e-7) | `CosineAnnealingLR` formula | The LR of early ViT layers would *rise* during training | `eta_min = 0` for momo |
| 14 | MOMO | Per-epoch checkpoints of ~1 GB each | measured CNN latest 141 MB; ViT-B + AdamW ≈ 1 GB | Up to ~60 GB on the teammate's disk; the run could die on a full disk | `--periodic_every 0` (latest still every epoch); disk check before launch |
| 15 | MOMO | The teammate env was a clone of `research` (GDAL etc.) | training import chain read: torch, torchvision, numpy, sklearn, matplotlib, yaml only | Fragile or failing env creation on another PC | Exact minimal pip list with the owner's versions; the verify script checks every version and CUDA |
| 16 | MOMO | timm 0.6.12 predates numpy 2; `research` has numpy 2.4.4 | installed versions | Import failure discovered late | Compatibility smoke is the first step of the MOMO plan, with a stop |
| 17 | MOMO | `eval_cnn_compare.py` applies `_abs()` to `--new_ckpt` and `torch.load`s it for metadata | `eval_cnn_compare.py:212-215` | `ens:` specs would crash | `ckpt_meta(spec)` handles specs; members resolved inside the loader |
| 18 | MOMO | A CNN run on the teammate's PC would download the ImageNet MobileNetV3 weights | torch hub cache path measured | A different machine might get different bytes, or have no network | The cached `.pth` ships in the package (`TORCH_HOME`), sha256-checked |
| 19 | All | Long Windows runs can be paused by sleep | — | A stalled overnight run | "Sleep = never on mains" before every long launch |

## B. Decisions re-checked and kept (with the evidence)

| Decision | Check | Result |
|---|---|---|
| E019 baseline 0.7221 | `results/tables/cnn_retrain_val_decision.json` | 0.72214; matches. **Changed after review (owner, 2026-10-31):** D013's 0.002 tie margin becomes **0** for D043 and D045. The rule only recommends, and the owner makes the final call after seeing the table, before D040. `eval_cnn_compare.py` gets `--tie_margin` (default 0.002 keeps D013/D014 reproducible) |
| E019 config to keep fixed (batch 8, 60 epochs, patience 15, focal α 0.75 / γ 2, TV 0.01, AMP, workers 2) | `results/stage3_v3clean_s42/run_meta.json` | matches the plan; GPU RTX 3060 Ti 8 GB, torch 2.5.1+cu121, cuDNN 9.1 |
| Clean train set 16,345 tiles / 26 locations; val 3,820 / 7 | same file | matches |
| `--init mae` ≡ ImageNet weights → candidate A uses `--init imagenet` | audit A1c | weights identical; only BN running stats differ, and they wash out in epoch 1 |
| Focal loss on logits keeps the same α convention | torchvision `sigmoid_focal_loss`: α_t = α·y + (1−α)(1−y) | same as `losses.focal_loss` |
| Soft risk target for the aux head | `hazard_rule.compute_risk_label` | risk = 1.0 exactly on hazard pixels, < 1 elsewhere, NaN at NoData; the aux loss masks `valid & isfinite` |
| Per-location tagging needs no loader-order assumption | `label_generation.py:94` | `TilePair` already returns `"alias"` |
| Per-location PR-AUC is measurable at Polar (prevalence 0.56 %) | D014 table; subsample 20,000 px/batch | ≈ 1 M Polar pixels/epoch → thousands of positives |
| New checkpoints still load in `precompute_graphs.py` / `cnn_maps.py` | both use `build_risk_model()` + `load_state_dict(ck["model"])` | aux keys must be stripped from `"model"`; Task 7 + test |
| Pairs don't depend on the CNN | `src/evaluation/pairs.py` | sampled from truth only (valid & non-hazard) |
| MobileNetV3 taps for MAE v2 | forward pass at 512² | [3] 24@128², [6] 40@64², [12] 112@32², [16] 960@16² |
| No hidden-pixel leak despite squeeze-excite global pooling | design | the fill uses only visible pixels; the Task 3 bit-identity test proves it |
| OOF fold 0 for the probes | `results/tables/oof_cnn_folds.csv` | 7 locations, one per terrain type; folds 1–3 = 19 locations |
| Disk on the owner's PC | `df` | D: 122 GB free → 2 CNN runs at ~8.5 GB each + 4 OOF folds fit |
| MOMO weights, loader, decoder, pins, license | upstream README, `models_finetune.py`, `models/unetformer.py`, `models/models_vit.py`, `utils/pos_embed.py`, `pyproject.toml` | as written in the MOMO plan §1.2; torch 2.5.1 fits the `<2.6` pin |
| Handoff size | measured tile sizes | 2.62 MB per tile (image f32, risk f32, hazard u8, valid u8) → ~60 GB; `TilePair` always loads risk, so it can't be dropped |

## C. What cannot be checked before running (and how each is contained)

| Unknown | Containment |
|---|---|
| Whether recipe v2 / MAE v2 / MOMO actually improve AUROC | That is the experiment. The D013-form rules decide; numbers are reported either way |
| MOMO checkpoint key layout (inside a 330 MB pickle) | Task 2 converts it to tensors only; the Task 3 load-report test fails loudly on anything unexpected |
| MOMO's pretraining images may include our val/test sites | Not checkable; disclosed in D045 |
| Exact runtimes on each GPU | Smoke runs extrapolate first; the MAE plan has an 8 h cap with an owner stop below 20 epochs |
| GPU numeric differences between the two machines | Task 8 of the MOMO plan re-measures on the owner's PC (≤ 1e-3 expected); the owner-PC numbers are reported |
| Single seed for every decision | Disclosed in each plan; extra seeds offered (MAE plan Task 9) with their own pre-registration |
