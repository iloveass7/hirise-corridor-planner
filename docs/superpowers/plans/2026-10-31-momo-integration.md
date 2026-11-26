# MOMO Integration (ViT hazard segmenter + CNN ensemble, two machines) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune the MOMO Mars foundation model (ViT-B/16 + UNetFormer) as a second hazard segmenter on the teammate's RTX 3060 12 GB. Then test, on val and under a rule written in advance, whether the equal-weight average of the pipeline CNN and MOMO is a better hazard map. Path safety is reported next to the map result.

**Architecture:**
- **Vendored code, no new pipeline.** MOMO's model code is copied (MIT) into `third_party/momo/` and wrapped by `src/models/momo_seg.py`. The wrapper speaks the same interface as `RiskEstimator`: (B,1,512,512) in [0,1] → probabilities, plus `forward_logits` and `forward_train`.
- **Same training path as the CNN.** Training goes through `scripts/train_cnn.py --arch momo_vitb16`, so data, splits, run guards, the logits loss and per-location selection are shared with the CNN plan.
- **Same loader and evaluation scripts.** Checkpoints load through `load_segmenter` (CNN plan, Task 2). An `ens:` path syntax there forms the ensemble, so `eval_cnn_compare.py` and the planner harness score MOMO and the ensemble with no new evaluation code beyond one path script.
- **Two machines, one frozen package.** Work is split across the two machines through a checksummed handoff package.

**Tech Stack:**
- A separate conda env `momo`: a clone of `research` (Python 3.12, PyTorch 2.5.1, torchvision 0.20.1) plus `timm==0.6.12` (MOMO's exact pin) and `einops`. The `research` env is not changed.
- `huggingface_hub` 1.22 is already installed.

**Spec:**
- `docs/research/momo_ensemble_assessment_2026-10-31.md`: our CNN's errors, MOMO's errors, the expected value, the frozen-probe idea.
- `docs/research/cnn_hazard_literature_review_2026-10-30.md` (F7).
- This conversation (2026-10-31): the teammate trains MOMO on a 3060 12 GB while the owner runs the MAE and CNN fixes; checkpoints move as `.pt` files; the ensemble runs on the owner's PC.
- Upstream code checked on 2026-10-31:
  - `kerner-lab/MOMO` `README.md`, `models_finetune.py`, `models/unetformer.py`, `pyproject.toml`;
  - weights at HuggingFace `Mirali33/MOMO`.

**Sibling plans:**
- From `2026-10-31-cnn-fix.md`: `load_segmenter` + `ARCH_BUILDERS` (Task 2), `focal_loss_logits` (Task 4), per-location selection and the recipe flags (Tasks 6–7), `CNN_SETS` (Task 10), and the pipeline-CNN decision (Task 11).
- From `2026-10-31-mae-fix.md`: `frozen_probe.py` + `PROBE_ENCODERS` (Task 7).
- CNN plan Tasks 2–8 must be done before Task 4 here. MAE plan Task 7 must be done before Task 6 here.

---

## 1. What we know before starting

### 1.1 Our CNN's errors (measured, val, E031 per-pair data, planner sp_k1, 38,200 pairs)

| Finding | Number | Meaning for an ensemble |
|---|---|---|
| Path success: pipeline CNN / 5-CNN average / true map | 0.458 / 0.460 / **0.764** | The most a perfect map could add is +0.306 |
| CNN failures where the **true map also fails** | **47.8 %** | About half the failures are not map errors; no model fixes them |
| Canyon Walls_059382 (misregistered, K016) | success 0.004; another CNN fixes 0.7 % | An image model cannot fix a label shifted 15 px |
| How alike the 5 CNN maps' failure sets are (Jaccard / φ) | **0.84 / 0.78** | Same-architecture members fail together |
| 5-map average vs pipeline CNN, pairs fixed / broken | Craters 313/308, Valleys 351/422, Volcanic 222/243, Dunes 461/344 | Averaging moves failures around; net +0.002 |
| Best of 5 maps per pair (an oracle picks) | **0.560** | Diversity exists, but only choosing per pair captures it; the learned judge got +0.008 (E032) |
| Cautious combination (mean + κ·std) | success 0.390 → 0.330 as κ goes 0.5 → 8 (E027) | "Take the most pessimistic model" hurt |
| Where the map-caused gap sits | missed small / under-drawn hazards; hazard recall at p ≥ 0.5 is 3–16 % at rare sites (E028) | MOMO would need to be *better* at small hazards to move paths |

### 1.2 MOMO (published evidence and code)

| Finding | Evidence | Relevance |
|---|---|---|
| Weak on small objects | Boulder mIoU **0.20** (ImageNet 0.16, TerraFM 0.21) | Our costly errors are small missed hazards |
| Weak on fine-grained classes | Crater multi-class mIoU **0.12** | Our label is a fine physical limit (20°, 2 m) |
| Coarse by design | ViT-B patch 16 → a 32×32 token grid at 512². The UNetFormer decoder works at 4× the token grid (128²), then bilinear ×4. **No high-resolution image skip**; our CNN has a stride-4 skip | Detail below 16 px must come from tokens. Blurring the *true* map by σ 4 px drops success 0.764 → 0.589 (E031) |
| U-Net beats transformer decoders on Mars segmentation | Mars-Bench (NeurIPS 2025 D&B) | Don't expect the ViT alone to beat our CNN |
| Small gain over ImageNet | −0.01 to +0.04 mIoU over 5 Mars tasks | Our location-held-out split is harder |
| Upstream facts (checked 2026-10-31) | Weights `Mirali33/MOMO`, file `vit-b-16/momo.pth` (merged model); the loader reads `checkpoint['model']`, deletes a mismatched `head`, calls `interpolate_pos_embed`, then `load_state_dict(strict=False)`. `Segmentation_ViT_UNetFormer(encoder, encoder_output_dim=768, num_classes=1, decoder_channels=64, window_size=8, dropout=0.1)` uses **only the final normed token sequence** (drops CLS), outputs **raw logits** resized to the input H×W. Pins: `timm==0.6.12`, `torch>=2.4,<2.6`. License MIT | Our torch 2.5.1 fits. timm and einops are new dependencies, so they go into a separate env |
| Preprocessing (**verified 2026-10-31** in upstream `datasets_finetune/segmentation.py` and `utils/transforms.py`) | Per-image min-max to 0–255, cast to **uint8**, `.convert("RGB")` (3 identical channels), then `A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])` (divides by 255 first). No resize. Train augmentation: h/v flips + `RandomRotate90(p=0.33)` | Ours: the same steps in float, **without the uint8 rounding**, so values differ from upstream by ≤ 0.5/255 before normalisation (≤ 0.0088 after). We keep our own augmentation (same as the CNN) so both ensemble members see identical training data |
| ViT construction (**verified**: upstream `models/models_vit.py`, `models_finetune.py`, `utils/pos_embed.py`) | `vit_customized` subclasses timm 0.6.12 `VisionTransformer`, with `norm_layer=LayerNorm(eps=1e-6)`, `qkv_bias=True`. With `global_pool=True` it **deletes `self.norm`**, which `Segmentation_ViT_UNetFormer` needs, so segmentation must use `global_pool=False`. `interpolate_pos_embed` keeps the CLS token and resizes the grid **bicubically** (align_corners False) from the checkpoint's grid to 32×32 | Pin `global_pool=False` and `drop_path_rate=0.1` (the MAE ViT-B fine-tuning default; train-mode only, so MC-dropout inference is unaffected) |

### 1.3 What the assessment expects (judgement, not measured)

| Outcome | Estimate |
|---|---|
| CNN + MOMO average beats the pipeline CNN on mean per-location AUROC | ~50 %, +0.02 to +0.06 |
| Path success +0.01 or more | **~10 %** |
| Path success +0.03 or more | < 5 % |

The case for MOMO: architecture and pretraining differ, so its mistakes should differ more from the CNN's than another CNN's would (Gontijo-Lopes et al. ICLR 2022; Raghu et al. 2021).

The case against moving paths: averaging turns disagreement into middle values, so a hazard one model sees becomes ~0.5 and the planner crosses it. The pairs MOMO might fix are small or thin hazards, which its patch-16 design handles worse.

**The assessment's recommendation was not to do this for the thesis.** The owner chose to plan it anyway (2026-10-31). This plan keeps the cost bounded:
- the frozen probe comes first (Task 6);
- one full run (Task 7);
- fold runs only on a separate yes (Task 11).

### 1.4 Two-machine workflow (owner's idea, 2026-10-31, with the conditions that make it work)

| Machine | Runs |
|---|---|
| Owner's PC (8 GB GPU) | MAE plan, CNN plan, ensemble and path evaluation (Tasks 9–10) |
| Teammate's RTX 3060 12 GB | MOMO frozen probe (Task 6, optional here), MOMO full fine-tune (Task 7), MOMO folds (Task 11, if approved). Optionally the CNN OOF folds and extra seeds from the other plans |

A `.pt` file moves between machines without problems. What has to be identical is everything *around* it, and Tasks 5 and 8 enforce that:
1. **Same code.** Nothing is committed, so the package carries `CODE_STATE.txt` (HEAD 6ccd0d7 + `git status --porcelain`) and sha256 sums of every file.
2. **Same environment.** `conda env export -n momo --no-builds` + `pip freeze`, recreated on the teammate's PC. Versions are checked by the verify script.
3. **Same data and splits.** The v3 train/val manifests and tiles, `oof_cnn_folds.csv`, and the D010/D011 exclusions on the command line. **No test tile is ever packaged.**
4. **Weights.** Saved as a `state_dict` inside our checkpoint dict. Loaded with `torch.load(..., weights_only=True)`. MOMO's own loader uses `weights_only=False`; we don't.
5. **"Doing well" is not judged by eye.** The teammate's run is scored with *our* `eval_cnn_compare.py` on *our* E012 pixels. The ensemble is evaluated whatever MOMO alone scores, and the D045 rule decides. Selecting on a look at the val number would be selection on val.
6. **Numbers differ slightly across GPUs.** Record GPU, driver, torch / CUDA / cuDNN per run. Reproduce the teammate's stored val metric on the owner's PC within 1e-3 (Task 8) and report the difference.

## 2. Pre-registered rule (D045, written in Task 1 before any MOMO number exists)

- **E040 — frozen probe.** Fold-0 train locations; MOMO ViT-B vs ImageNet ViT-B; linear head (MAE plan, Task 7).
  - Descriptive. The owner says go or no-go for E041 with the numbers in hand.
  - No val tiles are used.
- **E041 — MOMO full fine-tune**, `momo_vitb16_s42`.
  - Clean train set (D010/D011 excluded), seed 42, selection on mean per-location val PR-AUC, focal loss on logits (α 0.75, γ 2) + TV 0.01, no aux head.
  - Optimiser: AdamW, encoder base LR 1e-4 with layer-wise decay 0.65, decoder LR 1e-3, weight decay 0.05, warm-up 5 epochs then cosine to **0** (layer decay puts the lowest groups below 1e-6), max 60 epochs, patience 15.
  - Model: `global_pool=False`, `drop_path_rate=0.1`, UNetFormer `decoder_channels=64, window_size=8, dropout=0.1`.
  - Batch 4 × gradient accumulation 2 (effective 8, as E019), AMP, grad clip 1.0 per optimiser step, no per-epoch checkpoints (`--periodic_every 0`).
  - Augmentation: the CNN's.
- **E043 — ensemble, deciding.**
  - `ens_mean` = (p_CNN + p_MOMO) / 2. p_CNN is the pipeline CNN chosen by D043 (E019, A or B). The weights are fixed now: **no weight, temperature or threshold is fitted on val.**
  - The rule **recommends** `ens_mean` iff its mean per-location val AUROC is **higher** than the pipeline CNN's (margin 0, owner decision 2026-10-31; same E012 pixels, `eval_cnn_compare.py --tie_margin 0`). Otherwise it recommends keeping the CNN.
  - **Final call: the owner**, after seeing the Task 9 and Task 10 tables (map and path numbers), recorded as `owner_confirmed` / `owner_override:<choice>` **before D040 is written**. Disclosed like D043: chosen on val, test run once afterwards.
  - Labels: `accept_cnn_momo_ens` / `keep_cnn`.
  - Only this one candidate is decided. MOMO alone is reported but is not a candidate.
- **Reported, not deciding.**
  - MOMO alone and `ens_max` = max(p_CNN, p_MOMO): per-location AUROC / PR-AUC, recall at 5 % / 10 % FPR, Brier, ECE (15 equal-count bins), each with and without Canyon Walls_059382, Polar separately.
  - E031-style val path success (sp_k1, the same 38,200 pairs) for CNN, MOMO, `ens_mean` and `ens_max`:
    - pairs fixed / broken versus the CNN;
    - failure-set Jaccard between CNN and MOMO (next to the 0.84 among CNNs);
    - best-of-2 per-pair ceiling;
    - location-bootstrap CIs and Wilcoxon (floor 0.0156).
- **E042 — OOF folds.** Only if `accept_cnn_momo_ens` **and** the owner wants train-side consumers (OOF train graphs, the judge, D041 calibration) on the ensemble map. Otherwise not run, and the thesis says the ensemble applies to val/test maps only.
- **Disclosures.**
  - One seed.
  - External pretrained weights: MOMO is trained on public Mars orbital imagery. This overrides the owner's 2026-10-30 "no new data sources" preference, by explicit owner decision on `<date>`.
  - Val shared with every other selection (L12).
  - MOMO's own pretraining corpus may include HiRISE images of our val or test sites. Unknown and not checkable here; disclose as a possible leak.

## Global Constraints

- **Environments.**
  - The CNN and research code runs as `conda run -n research python <file>`.
  - Anything that imports `third_party/momo` runs as `conda run -n momo python <file>`.
  - The `research` env is never modified.
  - Tests: `conda run -n momo python -m unittest tests.<module> -v`.
- **Git.** No commits and no destructive git. This plan has **no commit steps**.
- **Never overwrite.** No existing checkpoint, table, graph or log is overwritten. New run names only; partial runs need `smoke` in the name or prefix.
- **Splits.** Val only. The test split is never read, packaged or copied.
- **Downloads.** Each one is approved by the owner in chat beforehand, with file name, source and size:
  - the MOMO weights;
  - timm's ImageNet ViT-B weights (probe baseline);
  - the upstream source files.
- **Untrusted files.** Downloaded files go into their own new folder (`external/downloads/<name>/`). Scripts that read them run with `python -I` from outside that folder. A pickle (`weights_only=False`) is opened only once, in Task 2, after its sha256 matches the value HuggingFace lists.
- **Pre-registration.** D045 goes into the decision log before E040. Register every run with machine name (`owner_pc` / `teammate_3060`), GPU, driver, torch / CUDA / cuDNN, seed, code-state hash, runtime and checkpoint sha256.
- **K030 / K031.** One heavy job per machine. Long runs go through a detached launcher window.
- **IDs.**
  - D045: this rule.
  - E040: probe. E041: full run. E042: folds. E043: ensemble (maps + paths).
  - K037 onwards for issues.
  - If any is taken, use the next free one and fix cross-references.
- **Wording.** Lead with the number. No pass/fail bars: the margin-0 rule recommends, and the owner decides.
- **API questions.** Check timm 0.6.12 and torch.load behaviour with Context7 if uncertain.

## Review Focus

1. **Pretrained weights silently don't load.** `strict=False` hides missing keys.
   - With `global_pool=False`, the only missing keys allowed are `head.weight` and `head.bias`.
   - Unexpected keys are allowed **only** if they belong to an MAE pretraining decoder (prefixes `decoder_`, `mask_token`), and they are listed in the load report.
   - One block's `attn.qkv.weight` and `norm.weight` must equal the checkpoint tensors bit for bit.
   - Test in Task 3.
2. **Position embeddings for the wrong grid.** Pretraining used a different image size than 512. After loading, `pos_embed` must have shape (1, 1 + 32·32, 768), and interpolating 32 → 32 must be the identity. Test in Task 3.
3. **Input scaling differs from MOMO's.** Our tiles are per-tile min-max in [0,1] with 1 channel; MOMO expects 3 channels with ImageNet normalisation. The wrapper must give the same tensor as MOMO's transform on the same tile (vendored function as reference) and three identical channels. Test in Task 3.
4. **Test tiles enter the handoff package.** The package script must refuse any manifest row with split ≠ train/val and any path under a `test` folder. Test in Task 5.
5. **Ensemble members don't line up.** Shapes differ, a member is in train mode (BN or dropout active), or a member returns logits instead of probabilities. `ens:` must return the exact mean of the members' eval-mode probabilities. Test in Task 4.

---

### Task 1: Owner decisions and pre-registration (D045)

**Files:** Modify `docs/decision_log.md` (D045) and `docs/START_HERE.md` (one status line).

- [ ] **Step 1: Ask the owner for an explicit yes on each item** and record the answers with the date:
  - (a) Use external pretrained weights. This overrides the 2026-10-30 "no new data sources" preference for MOMO only.
  - (b) Download `Mirali33/MOMO` `vit-b-16/momo.pth`. Read the size from the HuggingFace file page first and state it; the assessment estimated ~330 MB.
  - (c) Download timm's ImageNet ViT-B/16 weights for the probe baseline: `timm.create_model("vit_base_patch16_224", pretrained=True)` under timm 0.6.12, about 330 MB. Check the exact file name via Context7 or the timm 0.6.12 docs.
  - (d) Download four upstream source files for vendoring (Task 2).
  - (e) Create the new conda env `momo` with `timm==0.6.12` and `einops`.
  - (f) Use the teammate's PC, the person who runs it, and the transfer medium. The package is about **60 GB**: train 19,075 + val 3,820 tiles × (image 1.05 + risk 1.05 + hazard 0.26 + valid 0.26 MB). `TilePair` loads `risk_npy` even when it is unused, so risk can't be left out.
- [ ] **Step 2: Append D045** with the §2 text, the answers to (a)–(f), and the §1.3 expectations verbatim as the prior.
- [ ] **Step 3: Verify.** Run `grep -c "^D045" docs/decision_log.md`. Expected: `1`.

### Task 2: The `momo` env, vendored code and a tensors-only weight file

**Files:**
- Create: `third_party/momo/LICENSE` (upstream MIT text), `third_party/momo/UPSTREAM.md` (repo URL, commit SHA, date, file list, local patches).
- Create: `third_party/momo/models_vit.py`, `third_party/momo/unetformer.py`, `third_party/momo/pos_embed.py`, `third_party/momo/transforms_ref.py`. The last is the preprocessing function from upstream `utils/transforms.py`, kept only as the test reference.
- Create: `third_party/__init__.py`, `third_party/momo/__init__.py`.
- Create: `scripts/convert_momo_ckpt.py`
- Create: `env/momo_env.yml`, `env/momo_pip_freeze.txt`.
- Test: `tests/test_momo_seg.py`, first part.

**Interfaces:**
- `third_party.momo.models_vit.vit_customized(...)`.
- `third_party.momo.unetformer.Segmentation_ViT_UNetFormer(encoder, encoder_output_dim, num_classes=1, decoder_channels=64, window_size=8, dropout=0.1)`.
- `third_party.momo.pos_embed.interpolate_pos_embed(model, checkpoint_model)`.
- `checkpoints/external/momo_vitb16_tensors.pt` holds `{"model": {name: Tensor}, "source_sha256": str, "source": "Mirali33/MOMO vit-b-16/momo.pth"}` and loads with `weights_only=True`.

- [ ] **Step 1: Create the env (owner PC).** Run `conda create -n momo --clone research`, then `conda run -n momo pip install timm==0.6.12 einops`.
  - Expected: `conda run -n research python -c "import timm"` still fails (research unchanged).
  - **Compatibility smoke, before anything else in this plan.** `research` has numpy 2.4.4 and torch 2.5.1, while timm 0.6.12 predates numpy 2. Upstream ran timm 0.6.12 with torch < 2.6, but numpy 2 is untested.
    - Run `scripts/momo_env_smoke.py` (new, a scratch-level check): `import timm, einops`, then `timm.models.vision_transformer.VisionTransformer(img_size=512, patch_size=16, embed_dim=768, depth=12, num_heads=12)` and one CPU forward pass of a (1, 3, 512, 512) zero tensor.
    - Expected output shape: (1, 1000).
    - If the import or the forward pass fails, **stop and report it**. Don't downgrade numpy in a clone of `research`: its GDAL / rasterio builds depend on it. The fallback, decided then with the owner, is a fresh minimal env as in Step 1b.
- [ ] **Step 1b: Write the teammate's env as an exact, minimal pip list**, `env/momo_teammate_requirements.txt`. Training needs only: python 3.12, `torch==2.5.1+cu121` and `torchvision==0.20.1+cu121` (index `https://download.pytorch.org/whl/cu121`), and numpy, scikit-learn, matplotlib, pyyaml, scipy at the owner's exact versions (2.4.4 / 1.7.1 / 3.10.9 / 6.0.3 / 1.17.1 on 2026-10-31), plus `timm==0.6.12` and `einops`.
  - Why not a clone of `research`: the training import chain (`train_cnn.py` → `label_generation`, `manifest_dataset`, `augmentations`, `risk_model`, `losses`, `trainer`, `atomic_save`) uses only these packages. Verified 2026-10-31. A GDAL-laden conda export is fragile to recreate on another Windows PC.
  - Also export `env/momo_env.yml` and `env/momo_pip_freeze.txt` from the owner's `momo` env, as a record.
  - The teammate's NVIDIA driver must support CUDA 12.1 (driver ≥ 530). The verify script checks `torch.cuda.is_available()`.
- [ ] **Step 2: Vendor the files.**
  - Download the four files at one pinned commit into `external/downloads/momo_src/`.
  - **Read each file in full** before copying.
  - Copy only the classes and functions used.
  - Rewrite the imports to `third_party.momo.*`.
  - Drop the unused imports in `unetformer.py` (`models_pretrain`, `models.models_vit`, `utils.pos_embed` are not used by `Segmentation_ViT_UNetFormer`).
  - Record every local patch in `UPSTREAM.md`.
- [ ] **Step 3: Download and convert the weights.**
  - Download `vit-b-16/momo.pth` with `hf_hub_download` into `external/downloads/momo_weights/`.
  - Compare its sha256 with the LFS sha256 on the HuggingFace file page. If they differ, stop.
  - Run `conda run -n momo python -I scripts/convert_momo_ckpt.py --src <file> --sha256 <expected> --out checkpoints/external/momo_vitb16_tensors.pt`. It first tries `weights_only=True`. Only if that raises, it loads once with `weights_only=False`, keeps `checkpoint["model"]` tensors only, and writes the tensors-only file. It refuses to overwrite.
- [ ] **Step 4: Write and run the test** `test_tensors_file_loads_weights_only`: `torch.load(..., weights_only=True)` succeeds, and every value is a Tensor. Run `tests.test_momo_seg`. Expected: PASS.

### Task 3: `MomoSegmenter` — wrapper, preprocessing and verified weight loading

**Files:**
- Create: `src/models/momo_seg.py`
- Modify: `src/models/load_segmenter.py`, registering `"momo_vitb16"` in `ARCH_BUILDERS`.
- Modify: `src/models/probe_encoders.py`, registering `"vitb16_momo:<path>"` and `"vitb16_imagenet"` in `PROBE_ENCODERS`.
- Test: `tests/test_momo_seg.py`

**Interfaces:**
- `momo_preprocess(x: Tensor (B,1,H,W)) -> Tensor (B,3,H,W)`: per-image min-max with an `1e-6` floor on the range, repeated to 3 channels, then `(x − IMAGENET_MEAN) / IMAGENET_STD` with mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225). Confirm these constants against `transforms_ref.py`.
- `class MomoSegmenter(nn.Module)`: `__init__(self, weights: str | None, img_size: int = 512, imagenet_timm: bool = False, dropout: float = 0.1)`.
  - Attributes: `encoder` (ViT-B/16 from `vit_customized(img_size=512, patch_size=16, in_chans=3, num_classes=0 or 1)` with `head = nn.Identity()`) and `seg` (`Segmentation_ViT_UNetFormer`).
  - `forward(x) -> probabilities (B,1,H,W)`.
  - `forward_logits(x) -> logits`.
  - `forward_train(x) -> tuple[logits, None]`.
  - `load_report: dict` with the `missing` and `unexpected` key lists from loading.
- `build_momo(run_meta: dict) -> MomoSegmenter`, registered as `ARCH_BUILDERS["momo_vitb16"]`. It builds with `weights=None`; the state then comes from our checkpoint's `"model"`.
- `VitTokenEncoder(name)` for the probe: frozen, eval mode, returns the final normed tokens reshaped to (B, 768, 32, 32), `out_channels = 768`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_weights_load_completely(self):
    m = MomoSegmenter(TENSORS)
    self.assertTrue(set(m.load_report["missing"]) <= {"head.weight", "head.bias"})
    self.assertTrue(all(k.startswith(("decoder_", "mask_token")) for k in m.load_report["unexpected"]))
    ck = torch.load(TENSORS, weights_only=True)["model"]
    torch.testing.assert_close(m.encoder.blocks[0].attn.qkv.weight, ck["blocks.0.attn.qkv.weight"], rtol=0, atol=0)
    torch.testing.assert_close(m.encoder.norm.weight, ck["norm.weight"], rtol=0, atol=0)
def test_pos_embed_grid_512(self):
    self.assertEqual(tuple(MomoSegmenter(TENSORS).encoder.pos_embed.shape), (1, 1 + 32 * 32, 768))
def test_pos_embed_identity_when_same_grid(self):   # interpolate_pos_embed on a 32x32 checkpoint leaves pos_embed bit-identical
def test_preprocess_matches_upstream_reference(self):     # same tile: momo_preprocess vs transforms_ref (uint8 path) -> max |diff| <= 0.5/255/0.224 + 1e-6
def test_preprocess_channels_identical(self):     # undo the per-channel normalisation: all 3 channels equal the min-max image
    y = momo_preprocess(torch.rand(2, 1, 64, 64)); un = y * STD.view(1, 3, 1, 1) + MEAN.view(1, 3, 1, 1)
    torch.testing.assert_close(un[:, 0], un[:, 1]); torch.testing.assert_close(un[:, 0], un[:, 2])
def test_output_shape_and_sigmoid(self):
    m = MomoSegmenter(None).eval(); x = torch.rand(1, 1, 512, 512)
    self.assertEqual(m(x).shape, (1, 1, 512, 512)); torch.testing.assert_close(m(x), torch.sigmoid(m.forward_logits(x)))
def test_load_segmenter_dispatches_momo(self):            # tmp ckpt {"model": m.state_dict(), "run_meta": {"arch": "momo_vitb16"}} -> MomoSegmenter, eval mode
def test_probe_vit_encoder_frozen(self):                  # out (1,768,32,32); no param requires grad
```

  The ImageNet-mean check in `test_preprocess_channels_identical` compares the un-normalised channels; any equivalent assertion will do.
- [ ] **Step 2: Run them to see them fail.** Run `conda run -n momo python -m unittest tests.test_momo_seg -v`.
- [ ] **Step 3: Implement.**
  - Build the encoder as `vit_customized(img_size=512, patch_size=16, in_chans=3, num_classes=0, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, global_pool=False, drop_path_rate=0.1)`; ViT-B values from upstream `models_finetune.py`.
  - Weight loading mirrors upstream `create_finetune_model_vit`: delete a mismatched `head.*`, call `interpolate_pos_embed`, `load_state_dict(strict=False)` on the encoder, store the report, then raise if the report breaks Review Focus item 1.
  - Then `encoder.head = nn.Identity()` and wrap with `Segmentation_ViT_UNetFormer(encoder, 768, num_classes=1, decoder_channels=64, window_size=8, dropout=0.1)`. Window 8 divides the 32×32 token grid; window 4 divides the 128² stage.
  - `imagenet_timm=True` loads `timm.create_model("vit_base_patch16_224", pretrained=True)` weights into the same `vit_customized` encoder, with the same interpolation and report checks. Used only by the probe baseline.
    - In timm 0.6.12 this is the **supervised AugReg ImageNet-21k → 1k** ViT-B (an `.npz` from Google Cloud Storage), not an ImageNet MAE model. Disclose it as such in E040.
    - Check the exact weight tag and URL with Context7 / the timm 0.6.12 source before asking the owner for the download (Task 1 c).
- [ ] **Step 4: Run the tests again.** Expected: PASS.

### Task 4: Training through `train_cnn.py --arch momo_vitb16`, plus the `ens:` loader syntax

**Files:**
- Modify: `scripts/train_cnn.py`. Add `--arch`, `--momo_weights`, `--decoder_lr`, `--layer_decay`, `--batch_size`, `--grad_accum`; model and optimiser construction dispatch on arch.
- Modify: `src/training/trainer.py`. `train_one_epoch(..., grad_accum: int = 1)`.
- Modify: `src/models/load_segmenter.py`. Add the `ens:` / `ensmax:` syntax.
- Test: `tests/test_momo_seg.py` and `tests/test_cnn_recipe2.py`.

**Interfaces:**
- New flags, each with an E019-preserving default:
  - `--arch {deeplab_mbv3, momo_vitb16}`, default `deeplab_mbv3`;
  - `--momo_weights PATH`, required iff arch is momo;
  - `--decoder_lr 1e-3`;
  - `--layer_decay 1.0` (1.0 = no decay; MOMO uses 0.65);
  - `--batch_size` (default: the config's 8);
  - `--grad_accum 1`.
  - All six go into `run_meta` and `_RESUME_MUST_MATCH`, and `run_meta["arch"]` is always written.
  - `--arch momo_vitb16` with `--aux_risk_weight > 0` raises `ValueError` (no aux head).
  - For `momo_vitb16`, `--init` must be `imagenet`, and anything else raises. The weights come from `--momo_weights`, and `run_meta["init_mode"]` records `"momo_weights"`.
- `vit_param_groups(encoder: nn.Module, base_lr: float, layer_decay: float, weight_decay: float) -> list[dict]`:
  - layer id 0 = `patch_embed`, `cls_token`, `pos_embed`; `blocks.i` → i + 1; `norm` → 13;
  - lr = base_lr · layer_decay^(13 − id);
  - weight_decay = 0 for parameters with `ndim <= 1`, and for `pos_embed` and `cls_token`.
- `load_segmenter("ens:<a.pt>+<b.pt>")` → `EnsembleMean([...])`, whose forward is the mean of member probabilities (all eval mode). `"ensmax:..."` → elementwise max. Member paths are resolved like single checkpoints.
- `eval_cnn_compare.py` must accept these spec strings. Today it applies `_abs()` to `--new_ckpt` and reads `torch.load(new_ckpt)` for its metadata (`eval_cnn_compare.py:212-215`), and both fail on `"ens:..."`.
  - Add `ckpt_meta(spec: str) -> dict`: one checkpoint → its `epoch` / `monitor` / `best_metric` / `run_meta`; a spec → `{"kind": "ens_mean"|"ens_max", "members": [ckpt_meta(m) for m in members]}`.
  - Resolve member paths with `_abs` inside the loader, not on the whole string.
- **LR schedule for momo:** `CosineAnnealingLR` has one absolute `eta_min` (1e-6) for all groups. With layer decay, the lowest groups start **below** 1e-6 (patch_embed: 1e-4 · 0.65^13 ≈ 3.7e-7), so cosine would *raise* their LR toward 1e-6. For `--arch momo_vitb16`, use `eta_min = 0`. The CNN keeps 1e-6, unchanged.
- **Gradient accumulation:** the optimiser steps every `grad_accum` micro-batches. Each micro-batch loss is divided by `grad_accum` before `scaler.scale(...).backward()`. `unscale_` + `clip_grad_norm_(1.0)` + `scaler.step` run once per optimiser step. Leftover micro-batches at epoch end are discarded (`zero_grad`), and their count is logged; with 16,345 tiles / batch 4, drop_last gives 4,086 batches, so there are 0 leftovers.
- `--periodic_every 0` (CNN plan, Task 7) is **required** for momo. A full momo checkpoint (ViT-B + decoder + AdamW state) is about 1 GB, so per-epoch files would need up to ~60 GB on the teammate's disk.

- [ ] **Step 1: Write the failing tests.**

```python
def test_layer_decay_lrs(self):            # block 11 lr = base*0.65**2, patch_embed lr = base*0.65**13, norm lr = base
def test_no_decay_on_pos_cls_and_1d(self):
def test_grad_accum_equals_big_batch(self):   # tiny conv net without BN, SGD: 2x accumulation of batch 4 == one step of batch 8 (atol 1e-6)
def test_momo_with_aux_is_refused(self):
def test_defaults_unchanged(self):            # parse_args([]): arch deeplab_mbv3, decoder_lr 1e-3, layer_decay 1.0, grad_accum 1
def test_ens_is_mean_of_member_probs(self):   # two tiny saved deeplab ckpts: ens(x) == (m1(x) + m2(x)) / 2 exactly; both members .training is False
def test_ensmax(self):
def test_ckpt_meta_for_spec(self):            # "ens:a+b" -> kind ens_mean, two member metas; a plain path -> epoch/monitor keys
def test_momo_cosine_eta_min_zero(self):      # after the full schedule, every momo group's lr <= its starting lr; no group ends above its base lr
def test_grad_accum_leftover_discarded(self): # 5 micro-batches, accum 2 -> 2 optimiser steps, 1 discarded and logged
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - For `deeplab_mbv3`, the optimiser stays exactly as in the CNN plan: features at `--encoder_lr`, decoder at `--decoder_lr`.
  - For momo: `vit_param_groups(model.encoder, encoder_lr, layer_decay, 0.05)` + `{"params": model.seg.decoder-side params, "lr": decoder_lr}`. Build the parameter list from the names not in the encoder, so every parameter is in exactly one group, and assert that.
- [ ] **Step 4: Run the tests again.** Run `tests.test_momo_seg`, `tests.test_cnn_recipe2`, `tests.test_cnn_retrain` and `tests.test_load_segmenter` in env `momo`; then the last three again in env `research`. Expected: all PASS. Code that doesn't import `third_party.momo` must still work in `research`.
- [ ] **Step 5: Smoke run** on the owner's PC:

```bash
conda run -n momo python scripts/train_cnn.py --arch momo_vitb16 --momo_weights checkpoints/external/momo_vitb16_tensors.pt --init imagenet --target v3 --exclude_locations "Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307" --seed 42 --encoder_lr 1e-4 --layer_decay 0.65 --decoder_lr 1e-3 --loss_on_logits --select_on per_location_pr_auc --batch_size 4 --grad_accum 2 --periodic_every 0 --max_train_tiles 32 --max_val_tiles 70 --max_epochs 1 --run_name momo_smoke_ownerpc
```

  Expected:
  - one epoch finishes, and peak memory is logged (`torch.cuda.max_memory_allocated`);
  - the best checkpoint loads through `load_segmenter`;
  - `eval_cnn_compare.py --smoke --new_ckpt checkpoints/momo_smoke_ownerpc_best.pt` runs under `conda run -n momo`.
  - If batch 4 doesn't fit on 8 GB here, that is fine. The real run is on the 12 GB card; repeat the smoke there in Task 7.

### Task 5: Handoff package for the teammate's machine

**Files:**
- Create: `scripts/make_handoff_package.py`, `scripts/verify_handoff_package.py`.
- Test: `tests/test_handoff_package.py`

**Interfaces:**
- `make_handoff_package.py --out DIR [--with_ckpt PATH ...]`. DIR must not exist. It writes:
  - code: `src/ scripts/ tests/ configs/ third_party/ env/` and `docs/superpowers/plans/2026-10-31-*.md`;
  - tables: `results/tables/oof_cnn_folds.csv`, `results/tables/cnn_retrain_val_per_location.csv`, and the pipeline CNN's per-location table;
  - `checkpoints/external/momo_vitb16_tensors.pt`, plus any `--with_ckpt` files (e.g. the pipeline CNN, for OOF CNN work);
  - `env/torch_home/hub/checkpoints/mobilenet_v3_large-5c1a4163.pth`, copied from the owner's torch cache. The teammate sets `TORCH_HOME=<package>/env/torch_home`, so any CNN run there (`--init imagenet`) loads the identical ImageNet weights without downloading. The verify script compares this file's sha256 with the owner's;
  - manifests: `data/processed/tile_manifest_physical_v3_{train,val}.csv`, **rewritten** so every `*_npy` path is relative (`data/processed/<orig subfolder>/<split>/<file>`), and the matching tiles copied to those relative paths;
  - `CODE_STATE.txt`: `git rev-parse HEAD`, `git status --porcelain`, the date, the owner PC's GPU and env versions;
  - `MANIFEST.sha256`: sha256 of every file in the package.
- Pure helpers, which the tests cover: `relativise_row(row: dict, root: Path) -> dict`; `assert_no_test(rows: list[dict]) -> None`, which raises `ValueError` on split ∉ {train, val} or any `\test\` / `/test/` path component.
- `verify_handoff_package.py --root DIR`:
  - recomputes every sha256 (any mismatch → exit 1);
  - checks that every package version in the active env equals `env/momo_teammate_requirements.txt`, and that `torch.cuda.is_available()`;
  - runs `tests.test_momo_seg`, `tests.test_cnn_recipe2` and `tests.test_load_segmenter`;
  - prints the GPU name and free memory.

- [ ] **Step 1: Write the failing tests.**

```python
def test_relativise_row(self):       # "D:\...\pa-gnn\data\processed\tiles\train\X_image.npy" -> "data/processed/tiles/train/X_image.npy"
def test_test_rows_refused(self):
def test_test_paths_refused(self):
def test_out_dir_must_not_exist(self):
def test_sha_manifest_roundtrip(self):   # tiny fake package: verify passes; flip one byte -> verify fails
```

- [ ] **Step 2: Run them, implement, run them again.** Expected: PASS.
- [ ] **Step 3: Build the package** onto the transfer drive, after Task 4's smoke run passes on the owner's PC. Log the total size; expected about 60 GB plus checkpoints.

### Task 6: E040 — frozen probe, MOMO vs ImageNet ViT-B (cheap go / no-go)

Either machine; ViT-B frozen inference fits on 8 GB. It needs MAE plan Task 7 (`frozen_probe.py`).

- [ ] **Step 1: Run both encoders.**

```bash
conda run -n momo python scripts/frozen_probe.py --encoder vitb16_imagenet --test_fold 0 --out_prefix results/tables/frozen_probe_f0_vitb16_imagenet
conda run -n momo python scripts/frozen_probe.py --encoder "vitb16_momo:checkpoints/external/momo_vitb16_tensors.pt" --test_fold 0 --out_prefix results/tables/frozen_probe_f0_vitb16_momo
```

- [ ] **Step 2: Read out (E040).**
  - Per fold-0 location: AUROC for both encoders, and the delta.
  - Mean delta with a location-bootstrap CI.
  - Next to these, the MAE plan's `mbv3_imagenet` probe number, as context for how a frozen CNN encoder compares.
  - Disclose: ~6–7 locations; a linear probe on 32×32 tokens can't show small-hazard detail, so a low score is partly by design.
- [ ] **Step 3: Owner says go or no-go** for E041, recorded as a D045 follow-up line. No-go → this plan stops here, and E040 is reported in one line in the thesis.

### Task 7: E041 — full MOMO fine-tune on the teammate's 3060

- [ ] **Step 1: Teammate restores the package.**
  - Copy the package to a local SSD with at least 75 GB free (60 GB package + run outputs).
  - `conda create -n momo python=3.12`.
  - `conda run -n momo pip install -r env/momo_teammate_requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121`.
  - Set `TORCH_HOME=<package>\env\torch_home` for the session.
  - `conda run -n momo python scripts/verify_handoff_package.py --root .`. Expected: all sha256 OK, versions equal to the requirements file, CUDA available, tests PASS.
- [ ] **Step 2: Smoke on the 3060.** Run the Task 4 Step 5 command with `--run_name momo_smoke_teammate`. Record peak memory and seconds per step, and extrapolate one epoch.
  - If batch 4 × accum 2 leaves more than 4 GB free, keep it anyway. The effective batch is fixed at 8 by D045.
- [ ] **Step 3: Full run**, detached, nothing else on the GPU:

```bash
conda run -n momo python scripts/train_cnn.py --arch momo_vitb16 --momo_weights checkpoints/external/momo_vitb16_tensors.pt --init imagenet --target v3 --manifest_train data/processed/tile_manifest_physical_v3_train.csv --manifest_val data/processed/tile_manifest_physical_v3_val.csv --exclude_locations "Volcanic_006712,Canyon Walls_067718,Canyon Walls_036307" --seed 42 --encoder_lr 1e-4 --layer_decay 0.65 --decoder_lr 1e-3 --loss_on_logits --select_on per_location_pr_auc --batch_size 4 --grad_accum 2 --periodic_every 0 --run_name momo_vitb16_s42
```

  Expected: about 10–20 h (assessment estimate; replace it with the Step 2 extrapolation). If interrupted, resume with `--resume` and the same flags.
  - Before launching: Windows sleep set to "never" on mains power, and at least 10 GB free on the checkpoint drive (latest ≈ 1 GB, best ≈ 0.35 GB, plus logs).
  - After epoch 1, the teammate sends the log head to the owner: the load report (missing = head only), the param-group count, a finite loss, and `val_pr_auc_loc_mean`. The owner confirms before the run is left alone overnight.
- [ ] **Step 4: Return to the owner:**
  - `checkpoints/momo_vitb16_s42_best.pt`, with its sha256;
  - `data/processed/momo_vitb16_s42_train_log.csv`;
  - `results/stage3_momo_vitb16_s42/run_meta.json`;
  - `results/logs/momo_vitb16_s42.log` and the console log.
  - No other files come back.

### Task 8: Cross-machine verification on the owner's PC

**Files:** Modify `docs/experiment_registry.md` (E041).

- [ ] **Step 1: Check the transfer.** Verify the sha256 of the returned checkpoint. Load it with `load_segmenter` (weights_only=True path, momo env).
- [ ] **Step 2: Reproduce the stored metric.** Run `validate_one_epoch(..., on_logits=True, per_location=True)` on the full val set on the owner's PC. Compare `pr_auc_per_location` with the checkpoint's stored `val_metrics`.
  - Expected: every |Δ| ≤ 1e-3.
  - If larger, record K037 with the numbers (GPU / cuDNN numeric differences or AMP) and continue. The owner-PC numbers are the ones reported.
- [ ] **Step 3: Write E041** in the registry with: both machines' environments, runtime, best epoch, the spread of the selection metric over epochs, val loss at the chosen epoch, and the checkpoint sha256.

### Task 9: E043 (maps) — MOMO, `ens_mean` and `ens_max` against the pipeline CNN

Runs after D043 has named the pipeline CNN (CNN plan, Task 11). `<cnn>` below is that checkpoint, and `<cnn_table>` is its own per-location table from `eval_cnn_compare.py`.

- [ ] **Step 1: Deciding comparison.**

```bash
conda run -n momo python scripts/eval_cnn_compare.py --old_ckpt <cnn> --old_expected <cnn_table> --old_expected_model new --tie_margin 0 --new_ckpt "ens:<cnn>+checkpoints/momo_vitb16_s42_best.pt" --panel_dir results/diagnostics/momo_ens_mean_panels --out_prefix results/tables/momo_ens_mean_val
```

- [ ] **Step 2: Reported comparisons.** Same command with `--new_ckpt checkpoints/momo_vitb16_s42_best.pt` (prefix `momo_alone_val`, panels `momo_alone_panels`) and with `--new_ckpt "ensmax:<cnn>+checkpoints/momo_vitb16_s42_best.pt"` (prefix `momo_ens_max_val`, panels `momo_ens_max_panels`).
- [ ] **Step 3: Apply D045.** Write the recommendation (`accept_cnn_momo_ens` / `keep_cnn`) into the decision log, with the mean per-location AUROC of the CNN and `ens_mean`, the Δ, its location-bootstrap CI and the Wilcoxon p. The owner's final call follows after Task 10's path numbers.

### Task 10: E043 (paths) — val path success for CNN, MOMO, `ens_mean`, `ens_max`

**Files:**
- Create: `scripts/momo_paths.py`
- Create: `scripts/run_momo_paths.sh` and `scripts/start_momo_paths_window.ps1` (pattern: `run_map_quality_b.sh` and its window script).
- Test: `tests/test_momo_paths.py`

**Interfaces:**
- `momo_paths.py --mode {plan,aggregate} --num_shards N --shard_index i --cnn_ckpt <cnn> --momo_ckpt PATH --graph_dir DIR --device cuda --out_prefix PREFIX`.
- It reuses, without changing them:
  - `scripts.corridor_p0.load_tile`, which keeps the node-mean check against the pipeline CNN's graphs in `--graph_dir`;
  - `scripts.map_quality_b.read_val`, `select_stems`, `refuse_existing` and the atomic writers;
  - `src.evaluation.path_scoring.pixel_cost_grid` and `score_path`;
  - `src.planning.corridor.build_coarse_graph`, `coarse_path`, `polyline`, `regions_on_points`, `corridor_mask` and `mcp_search`.
- Map keys: `cnn` (= `T["prob"]`), `momo`, `ens_mean`, `ens_max`.
  - The cost mask for every key is `isfinite(map)`, as for the CNN maps in E031 (Ruling 4).
  - The partition is the `--graph_dir` partition for all keys, the same as E031.
  - Pairs: the first 10 per val tile of `results/pairs/pairs_val.csv` (38,200).
- `aggregate` writes:
  - `<prefix>_summary.csv`: pooled pair-weighted success per key, location-bootstrap CI, Wilcoxon vs `cnn`;
  - `<prefix>_per_location.csv`;
  - `<prefix>_pairs_diff.csv`: fixed / broken counts per location versus `cnn`, failure-set Jaccard CNN–MOMO, best-of-2 ceiling.
- `load_tile` is called with `cnn_set=<pipeline set>` (CNN plan, Task 10), so `T["prob"]` is the pipeline CNN's map and the node-mean check runs against that CNN's graphs.
- **Replication guard:** before writing any summary, `cnn|success` per pair must equal the reference exactly, on the same pairs (first 10 per tile):
  - if the pipeline CNN is E019: `sp_k1|success` from the E026 per-pair files (`results/tables/corridor_p0_val_shard*of5_per_pair.csv`), which E031's `check` mode showed equal to `cnn_full|success`;
  - otherwise: `sp_k1|success` from the CNN plan's Task 10 rerun (`results/tables/corridor_p0_<winner>_*_per_pair.csv`).
  - Any difference → exit 1.

- [ ] **Step 1: Write the failing tests.**

```python
def test_fixed_broken_counts(self):        # synthetic per-pair success vectors -> known counts
def test_jaccard_of_failures(self):
def test_best_of_two(self):
def test_replication_guard_trips(self):    # one flipped pair -> SystemExit
```

- [ ] **Step 2: Run them, implement, run them again.** Expected: PASS.
- [ ] **Step 3: Smoke run** with `--max_tiles 7` and a `smoke` prefix. Check that the replication guard passes on those tiles.
- [ ] **Step 4: Full run** detached (K031), then `--mode aggregate`. Expected runtime: below E031's, since there are 4 maps instead of 26.
- [ ] **Step 5: Write E043** (maps + paths) in the registry. Report, numbers first:
  - the success of each key with CI;
  - fixed / broken pairs;
  - the CNN–MOMO failure Jaccard next to the 0.84 among CNNs;
  - the best-of-2 ceiling next to best-of-5's 0.560.

### Task 11 (conditional): E042 — MOMO OOF folds

Run only if Task 9 says `accept_cnn_momo_ens` **and** the owner wants train-side consumers on the ensemble map. Ask first, and state the cost: 4 runs × 10–20 h on the 3060, then OOF train graphs and the reruns of whichever train-side experiments are wanted.

- [ ] **Step 1: Teammate runs the folds.** Run `scripts/run_oof_momo.sh`, a copy of `scripts/run_oof_cnn.sh` with the E041 flags and run names `momo_vitb16_oof_f{k}_s42`, on the same `results/tables/oof_cnn_folds.csv`. Return and verify each fold as in Tasks 7–8.
- [ ] **Step 2: Add the map set.** Add `CNN_SETS["cnn_momo_ens"]`:
  - val → `"ens:<cnn>+momo_vitb16_s42_best.pt"`;
  - train fold k → `"ens:<cnn fold k>+momo_vitb16_oof_f{k}_s42_best.pt"`.
  - Test: train routing never pairs a fold CNN with a MOMO that saw that location.
- [ ] **Step 3: Rebuild the OOF train maps and graphs.** Only for the consumers the owner names; each gets its own registry entry.

### Task 12: Readout and thesis text

**Files:** Modify `docs/drafts/thesis_text_drafts.md` and `docs/START_HERE.md`.

- [ ] **Step 1: Write the MOMO paragraph, numbers first.**
  - E040 probe deltas.
  - E041 per-location AUROC of MOMO alone.
  - E043 `ens_mean` vs CNN: AUROC Δ with CI, the D045 label, path success with CI, fixed/broken pairs, failure Jaccard.
  - Every §2 disclosure: one seed, external weights (owner override), possible overlap of MOMO's pretraining images with our sites, shared val (L12).
- [ ] **Step 2: Compare with the prior in §1.3**, as written. State plainly whether the result fell inside or outside the expected range. Don't re-frame it.
- [ ] **Step 3: Update `docs/START_HERE.md`.** Record which map D040 / E033 uses: the pipeline CNN, or `ens_mean` if accepted. That choice is fixed before the test run.

---

## Schedule sketch (both machines; final test ~25 Nov 2026)

| Window | Owner PC (8 GB) | Teammate 3060 (12 GB) |
|---|---|---|
| Days 1–2 | CNN plan Tasks 1–8 (code); MAE plan Tasks 1–5 (code) | — |
| Day 2–3 | CNN E035 (5–9 h); MOMO Tasks 1–5 (code, package) | — |
| Day 3–4 | MAE E037 (≤ 8 h); probes E038 + E040 (~2–4 h) | package restore + verify; smoke |
| Days 4–6 | CNN E039 (5–9 h); CNN plan Task 11 (decision) | E041 MOMO full (10–20 h) |
| Days 6–8 | Task 8 verification; Tasks 9–10 (ensemble maps + paths) | optional: CNN OOF folds (CNN plan Task 10) or extra seeds (MAE plan Task 9) |
| after | D040 test protocol, written with the chosen map | E042 only if approved |
