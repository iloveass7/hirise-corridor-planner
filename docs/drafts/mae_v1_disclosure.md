# Draft: disclosure of the MAE v1 defect (K035) in README, supervisor report and thesis reference

Status: DRAFT, 2026-10-31. **The owner applies these edits.** The MAE fix plan does not edit `README.md`, `docs/archive/PA_GNN_Supervisor_Report.md` or `PA_GNN_COMPLETE_THESIS_REFERENCE.md`.

Evidence: `docs/mae_audit.md` (A1-A9), K035 in `docs/known_issues.md`, D044 in `docs/decision_log.md` (Stage 0 v2 design), plan `docs/superpowers/plans/2026-10-31-mae-fix.md`.

## What is true today

- Stage 0 v1 never trained the MobileNetV3 backbone (A1) and leaked the masked patches to the decoder (A2). `checkpoints/mae_best.pt` holds the ImageNet V2 backbone bit for bit, and stage 3 `--init mae` loads the same weights as ImageNet init.
- No measured number changes. E019, the OOF CNNs and E026-E034 were ImageNet-initialised in practice.
- The method claim "MAE-pretrained encoder" is invalid for every result produced so far.
- Stage 0 v2 is pre-registered (D044) and not yet run at the time of writing. Its outcome (E037-E039) is unknown.

## Two replacement phrasings

- **R1, for every result that predates v2:** "ImageNet-initialised (the original MAE stage was defective, K035)".
- **R2, for the v2 encoder:** "MAE v2, see E037-E039". Fill in after Task 8 with the measured numbers (monitor loss, E038 probe deltas with CI, E039 under the D043 rule), whichever way they go.

Apply R1 now. Apply R2 only after E037-E039 are registered. If B is not better than A under D043, the thesis states that and drops the "improves convergence / hazard recall" wording; it does not keep it.

Lines marked **skip** in the greps are mean absolute error, not the masked autoencoder, and need no change: `docs/archive/PA_GNN_Supervisor_Report.md` L175 and L525, `PA_GNN_COMPLETE_THESIS_REFERENCE.md` L748 and L806.

Line numbers are those of 2026-10-31 (`grep -n -i "mae" <file>`). Edit from the bottom of each file upward so the numbers stay valid.

---

## 1. `README.md` (6 hits)

| Line | Current text | Proposed replacement |
|---|---|---|
| 15 | `1. **CNN-Driven Risk Estimation (Stage 3):** A weakly-supervised DeepLabV3+ with MAE-initialized MobileNetV3 backbone predicts pixel-level hazard maps from orbital imagery.` | `1. **CNN-Driven Risk Estimation (Stage 3):** A weakly-supervised DeepLabV3+ with an ImageNet-initialised MobileNetV3 backbone (the original MAE stage was defective, K035) predicts pixel-level hazard maps from orbital imagery.` |
| 27 | `*   **Stage 0 (Self-Supervised Pretraining):** Masked Autoencoder (MAE) with a MobileNetV3-Large backbone trained on unlabelled MurrayLab CTX tiles to learn robust Martian terrain representations.` | `*   **Stage 0 (Self-Supervised Pretraining):** The original MAE stage (v1, MurrayLab CTX tiles) was defective and trained nothing that reaches the CNN (K035, docs/mae_audit.md). Stage 0 v2, dense masked pretraining of the MobileNetV3-Large encoder on label-free train-split HiRISE tiles, is pre-registered (D044); results: MAE v2, see E037-E039 [fill in after Task 8].` |
| 31 | `*   **Stage 3 (CNN Risk Estimator):** Weakly-supervised DeepLabV3+ with MAE-initialized MobileNetV3. Predicts a semantic hazard mask ($H_{learned}$) directly used as the primary risk map.` | `*   **Stage 3 (CNN Risk Estimator):** Weakly-supervised DeepLabV3+ with an ImageNet-initialised MobileNetV3 (the original MAE stage was defective, K035). Predicts a semantic hazard mask ($H_{learned}$) directly used as the primary risk map.` |
| 90 | `# Train Stage 0 (MAE Pretraining)` | `# Stage 0 v1 (MAE pretraining): DEFECTIVE (K035), kept for the record. Stage 0 v2 is src/models/mae_dense.py` |
| 91 | `python scripts/train_mae.py` | Keep the command only if v1 is still to be runnable; otherwise replace by the v2 launcher named in the final plan. Do not present it as a step the pipeline needs. |
| 122 | `├── models/               # MAE, GATv2, and CNN architectures` (tree comment) | `├── models/               # MAE v1 (defective, K035) and v2, GATv2, and CNN architectures` |


---

## 2. `docs/archive/PA_GNN_Supervisor_Report.md` (hits; L175 and L525 skip)

| Line | Current text | Proposed replacement |
|---|---|---|
| 68 | `#### Contribution C1 — Self-Supervised Domain Adaptation via MAE Pretraining (Stage 0)` | `#### Contribution C1 — Dense Masked Pretraining of the CNN Encoder (Stage 0 v2; the original MAE stage was defective, K035; v2 pre-registered in D044, result pending)` |
| 70 | `**What:** A Masked Autoencoder (MAE) with a MobileNetV3-Large backbone pretrained on unlabelled MurrayLab CTX orbital tiles using 75% random patch masking.` | `**What:** The original MAE stage (v1, MurrayLab CTX tiles, 75% patch masking) never trained the backbone and leaked the masked patches (K035). Stage 0 v2 masks 32x32-px patches (ratio 0.6) of the label-free train-split HiRISE tiles and runs the MobileNetV3-Large encoder on the masked image (D044). Its result: MAE v2, see E037-E039 [fill in after Task 8].` |
| 72 | `**Why Novel:** Bridges the ImageNet → Mars domain gap *without any Martian labels*. The MAE learns robust texture representations (albedo patterns, crater morphology, dune ripple periodicity) through self-supervised reconstruction. These representations then initialise the CNN risk estimator, dramatically improving convergence and hazard recall compared to ImageNet-only or random initialisation.` | `**Hypothesis (not a result):** Self-supervised reconstruction on in-domain tiles could adapt the encoder to Martian imagery without Martian labels. No improvement from MAE initialisation has been measured: every result so far is ImageNet-initialised (K035). Whether v2 helps is tested by CNN candidate B against candidate A under the D043 rule (E039); the prior, written before the run, is that v2 is about equal to ImageNet or worse (D044).` |
| 75 | `- Patch size: 16×16 → 1024 patches per 512×512 tile` | `- v2 (pre-registered, D044): patch size 32×32 → 256 patches per 512×512 tile (v1 used 16×16, 1024 patches)` |
| 76 | `- Mask ratio: 75% (768 patches masked per forward pass)` | `- v2: mask ratio 0.6 (154 of 256 patches masked per image); masked pixels filled with the visible-pixel mean` |
| 77 | `- Decoder: 4-layer MLP reconstruction head` | `- v2: light U-Net decoder over four backbone taps (stride 4/8/16/32) with a learned mask token per tap (v1: per-token MLP, which leaked the masked patch)` |
| 78 | `- Loss: MSE on masked patches only, with per-patch normalisation` | keep; add `(computed in fp32; predicting 0 everywhere gives 1.0)` |
| 79 | ``- Architecture: `MAEEncoder` (MobileNetV3-Large backbone + patch embedding stem) + `MAEDecoder` `` | ``- Architecture (v2): `DenseMaskedAutoencoder` in src/models/mae_dense.py (MobileNetV3-Large `features` + U-Net decoder). v1 `MAEEncoder` / `MAEDecoder` are defective and kept for the record (K035)`` |
| 85 | `**What:** A DeepLabV3+ semantic segmentation network with an MAE-pretrained MobileNetV3-Large encoder that predicts pixel-level hazard maps ...` | `**What:** A DeepLabV3+ semantic segmentation network with an ImageNet-initialised MobileNetV3-Large encoder (the original MAE stage was defective, K035; MAE v2 is candidate B, E039) that predicts pixel-level hazard maps ...` |
| 172 | `\| **E1: MAE Pretraining Ablation** \| C1 \| Hazard Recall, mIoU, CNN convergence speed \| Compare: MAE init vs. ImageNet init vs. Random init on Stage 3 CNN. 3 seeds × 3 conditions. \|` | `\| **E1: MAE Pretraining Ablation** \| C1 \| per-location AUROC (D043 rule), E038 frozen-probe deltas \| Candidate B (MAE v2 init, E039) vs candidate A (ImageNet init, E035), same recipe, seed 42. One seed; no random-init arm (D015, D044). \|` |
| 180 | `\| **E9: Ablation Matrix** \| All \| ΔHCR per ablation \| Remove each contribution individually: no MAE, no physics attention, ...` | change `no MAE` to `ImageNet init instead of MAE v2 (E035 vs E039)`; the "no MAE" row exists only if E039 was run |
| 198 | `S0["Stage 0<br/>MAE Self-Supervised<br/>Pretraining"]` | `S0["Stage 0 v2<br/>Dense Masked<br/>Pretraining (D044)"]` |
| 201 | `S0 -->\|"Encoder weights<br/>(MobileNetV3-Large)"\| S3_init["MAE-Initialised<br/>Backbone"]` | `S3_init["ImageNet-initialised<br/>Backbone (MAE v2 =<br/>candidate B)"]` |
| 286 | `#### 5.2.1 Stage 0 — MAE Self-Supervised Pretraining` | `#### 5.2.1 Stage 0 — Dense Masked Pretraining (v1 defective, K035; v2 per D044)` |
| 288-310 | The boxed diagram "Input: Unlabelled CTX grayscale tiles (512×512)", "Masked Autoencoder (MAE)", "Patchify (16×16 = 1024 patches)", "Random mask 75% (768 patches removed)", "Encoder: MobileNetV3-Large + Patch Embedding Stem", "operates on 256 visible patches only", "Latent: 64-dim per-patch embeddings", "Decoder: 4-layer MLP (64→256→...→768=16×16×3)" | Replace the whole block with the v2 pipeline: `Input: label-free train-split HiRISE tiles (1×512×512) → mask 154 of 256 32×32 patches, fill with visible mean → MobileNetV3-Large features (taps s4/s8/s16/s32, mask token per tap) → U-Net decoder + PixelShuffle(4) → norm-pix MSE on masked patches`. Add the sentence: "The v1 block described here (75% masking, patch embedding stem, per-token MLP) is what the code did not do: the backbone received no gradient (K035-A1)." Note the v1 diagram also showed 16×16×3 outputs while the data are 1-channel. |
| 318 | `│  DeepLabV3+ with MAE-Pretrained MobileNetV3-Large          │` | `│  DeepLabV3+ with ImageNet-initialised MobileNetV3-Large    │` (keep the box width) |
| 535 | `\| Self-Supervised Pretraining \| MAE (He et al., CVPR 2022) \| Domain adaptation: ImageNet → Mars \|` | `\| Self-Supervised Pretraining \| Dense masked autoencoding (He et al., CVPR 2022; SparK-style) \| Stage 0 v2, pre-registered (D044); effect unmeasured \|` |
| 556 | `\| He et al., "Masked Autoencoders Are Scalable Vision Learners," CVPR 2022 \| MAE pretraining (Stage 0) \|` | Keep the reference (it is a real method reference). Change the role to `MAE method reference (Stage 0 v2)`. If SparK (arXiv 2301.03580) and ConvNeXt V2 (arXiv 2301.00808) are added, verify their metadata from the source first (CLAUDE.md: no unverified citations). |

---

## 3. `PA_GNN_COMPLETE_THESIS_REFERENCE.md` (hits; L748 and L806 skip)

| Line | Current text | Proposed replacement |
|---|---|---|
| 17 | `4. [Stage 0: MAE Self-Supervised Pretraining](#4-stage-0-mae-self-supervised-pretraining)` | `4. [Stage 0: Dense Masked Pretraining (v1 defective)](#4-stage-0-dense-masked-pretraining-v1-defective)` (anchor must match the new L166 heading) |
| 86 | `### Contribution C1: Self-Supervised Domain Adaptation via MAE Pretraining (Stage 0)` | `### Contribution C1: Dense Masked Pretraining of the CNN Encoder (Stage 0 v2; v1 defective, K035; result pending, E037-E039)` |
| 88 | `**What:** A Masked Autoencoder (MAE) with MobileNetV3-Large backbone pretrained on unlabelled MurrayLab CTX orbital tiles using 75% random patch masking.` | same text as supervisor report L70 |
| 90 | `**Why Novel:** Bridges the ImageNet to Mars domain gap *without any Martian labels*. The MAE learns robust texture representations (...) through self-supervised reconstruction. These representations initialize the CNN risk estimator, improving convergence and hazard recall compared to ImageNet-only or random initialization.` | same text as supervisor report L72 (hypothesis, no result) |
| 94 | `**What:** A DeepLabV3+ with MAE-pretrained MobileNetV3-Large encoder predicting pixel-level hazard maps H_learned in [0,1] ...` | `**What:** A DeepLabV3+ with an ImageNet-initialised MobileNetV3-Large encoder (the original MAE stage was defective, K035; MAE v2 is candidate B, E039) predicting pixel-level hazard maps H_learned in [0,1] ...` |
| 134 | `Unlabelled CTX Tiles --> Stage 0 (MAE Pretrain) --> Encoder Weights` (pipeline diagram) | `Train-split HiRISE tiles (label-free) --> Stage 0 v2 (dense masked pretrain, D044) --> Encoder Weights (candidate B only; all earlier results use ImageNet init, K035)` |
| 166 | `## 4. Stage 0: MAE Self-Supervised Pretraining` | `## 4. Stage 0: Dense Masked Pretraining (v1 defective, K035)` |
| 169 | `Bridge the ImageNet to Mars domain gap without any labelled Martian data. Learns robust terrain texture representations from unlabelled CTX orbital imagery.` (Purpose; no "MAE" in the line but it states the same claim) | `Test whether masked image pretraining on in-domain, label-free HiRISE tiles adapts the encoder better than ImageNet initialisation. v1 did not train the backbone (K035); v2 is pre-registered in D044 and its effect is unmeasured.` |
| 171-201 | "Architecture" block (Steps 1-8: 16×16 patchify, Conv2d(1,64,k=16) patch embedding, 75% mask, project back to 256×256, hooks, 4-layer MLP, loss) and the "Key Implementation Details" table (patch 16×16/1024, mask 75%/768, embedding 64, 4-layer MLP, AdamW 1.5e-4 cosine, batch 64, 200 epochs, 17,298 CTX tiles) | Label the whole block `v1 as coded in src/models/ (DEFECTIVE, K035): the backbone received no gradient and the decoder saw each masked patch's own embedding`. Mark the table values as the v1 specification, not the May run: configs/mae.yaml was never read (A7); the May run used batch 16 and its best epoch was 195 on 17,298 CTX tiles. Add the v2 table from D044: 32×32 patches, ratio 0.6, visible-mean fill, taps features[3]/[6]/[12]/[16], U-Net decoder + PixelShuffle(4), norm-pix MSE on masked patches, AdamW encoder 1e-4 / decoder 1e-3, 40 epochs or fewer, batch 16, seed 42, 16,018 pretrain + 327 monitor train tiles. |
| 203 | `### How MAE Weights Transfer to Stage 3` | `### How the Stage 0 weights transfer to Stage 3` and add: `v1: mae_best.pt contains the ImageNet backbone (K035-A1b), so the transfer was ImageNet init. v2: same key format; no loader change.` |
| 205 | `After pretraining, only the MobileNetV3 backbone (self.backbone.features) weights are kept. ... prefixed with "backbone.features." ...` | keep as the description of the v1 key format; add `v2 exports the same key format.` |
| 208 | `- **Model**: src/models/mae.py -- MaskedAutoencoder (assembles encoder + decoder)` | append ` -- DEFECTIVE v1 (K035); v2 is src/models/mae_dense.py -- DenseMaskedAutoencoder` |
| 209 | `- **Encoder**: src/models/encoder.py -- MAEEncoder (MobileNetV3 + patch embed + mask token)` | append ` -- DEFECTIVE v1 (K035)` |
| 210 | `- **Decoder**: src/models/decoder.py -- MAEDecoder (4-layer MLP) + mae_loss() + patchify()/unpatchify()` | append ` -- DEFECTIVE v1 (K035)` |
| 211-212 | `- **Training script**: scripts/train_mae.py` / `- **Config**: configs/mae.yaml` | `scripts/train_mae.py -- DEFECTIVE v1 (K035)`; `configs/mae.yaml -- v1 spec only, never read by the code (audit A7)` |
| 225 | `\| **CTX Orbital** \| ~6 m/px \| MAE pretraining data (unlabelled) \|` | `\| **CTX Orbital** \| ~6 m/px \| v1 MAE pretraining data (unlabelled); not used by v2 (domain gap, A9) \|` |
| 269 | `### Architecture: DeepLabV3+ with MAE-Pretrained MobileNetV3-Large` | `### Architecture: DeepLabV3+ with MobileNetV3-Large (ImageNet-initialised; MAE v2 = candidate B, E039)` |
| 310 | `\| Learning rate \| Differential: encoder 1e-5, decoder 1e-3 \| Preserve MAE features while training decoder \|` | `\| Learning rate \| Differential: encoder 1e-5, decoder 1e-3 (E019; recipe v2 raises the encoder to 1e-4, D043) \| Reasoning at the time: preserve pretrained features. The encoder was ImageNet-initialised, not MAE (K035), and the low LR barely adapted it (H3) \|` |
| 311 | `\| Schedule \| 5-epoch linear warmup --> cosine annealing to 1e-6 \| Gentle warmup prevents destroying MAE initialization \|` | `... \| Gentle warmup prevents destroying the pretrained (ImageNet) initialisation \|` |
| 317 | `\| Weight init priority \| MAE checkpoint --> ImageNet --> Random \| MAE is thesis requirement \|` | `\| Weight init \| ImageNet in every result so far; the `--init mae` checkpoint v1 loaded the same ImageNet weights (K035). MAE v2 checkpoint = candidate B (E039) \| MAE is no longer a thesis requirement; it is tested, and kept only if the evidence supports it \|` |
| 692 | `### Stage 0 (MAE): Reconstruction Loss` | `### Stage 0 (MAE v2): Reconstruction Loss` and under the formula add `v2 computes it in fp32 and the target has population variance per 32x32 patch (D044). v1 used the same formula but 16x16 patches and a leaking decoder (K035).` |
| 803 | `\| **E1: MAE Pretraining Ablation** \| C1 \| Hazard Recall, mIoU, convergence speed \| MAE vs. ImageNet vs. Random init. 3 seeds x 3 conditions. \|` | `\| **E1: MAE Pretraining Ablation** \| C1 \| per-location AUROC (D043), E038 probe deltas \| Candidate B (MAE v2, E039) vs candidate A (ImageNet, E035), seed 42, one seed (D015, D044). \|` |
| 874 | `\|   \|-- mae.yaml           # Stage 0: MAE pretraining configuration` | append ` (v1 spec; never read by the code, K035-A7)` |
| 882 | `\|   \|   \|-- ctx_pretrain/  # Processed CTX tiles for MAE` | `# Processed CTX tiles for MAE v1 (not used by v2)` |
| 893 | `\|   \|   \|-- ctx_loader.py       # CTX tile loader (for MAE)` | `# CTX tile loader (MAE v1 only)`; add the new `ssl_tiles.py` row once Task 2 exists |
| 905-907 | `mae.py # MaskedAutoencoder (Stage 0)`, `encoder.py # MAEEncoder (MobileNetV3 + patch embed)`, `decoder.py # MAEDecoder (4-layer MLP) + mae_loss + patchify` | append ` -- DEFECTIVE v1 (K035)`; add `mae_dense.py # DenseMaskedAutoencoder (Stage 0 v2)` once Task 3 exists |
| 947 | `\|-- train_mae.py            # Stage 0 training` | `# Stage 0 v1 training -- DEFECTIVE (K035)` |
| 963 | `\|-- checkpoints/           # Model checkpoints (cnn_best.pt, gnn_best.pt, mae_best.pt, etc.)` | `... mae_best.pt (v1: ImageNet backbone, K035) ...` |
| 989 | `### mae.yaml: Stage 0` | `### mae.yaml: Stage 0 (v1 spec, never read by the code, K035-A7)` |
| 996 | `- MAE checkpoint path` (under cnn.yaml) | `- MAE checkpoint path (v1 checkpoint = ImageNet backbone; v2 checkpoint for candidate B)` |
| 1019 | `\| Self-Supervised Pretraining \| MAE (He et al., CVPR 2022) \| Domain adaptation: ImageNet to Mars \|` | same replacement as supervisor report L535 |
| 1039 | `\| He et al., "Masked Autoencoders Are Scalable Vision Learners," CVPR 2022 \| MAE pretraining (Stage 0) \|` | same as supervisor report L556 |

Also check by eye after applying: any "convergence speed" or "robust Martian terrain representations" wording that has no "MAE" in the line but credits the pretraining (the greps above for `pretrain` and `self-supervised` found only the lines already listed, plus the domain-gap rows `Supervisor L18` and `Thesis L50`, which talk about ImageNet backbones and are not MAE claims).

---

## 4. Wording rules for the rewrite

- Lead with the number. Where a sentence used to say "improves", it now says what E037-E039 measured (once registered) or that the effect is unmeasured.
- Keep apart: literature (He et al. MAE, SparK, ConvNeXt V2, MOMO) / project observation (K035 audit) / hypothesis (v2 may adapt the encoder) / result (E037-E039, when they exist).
- Do not write "MAE-pretrained" for any result that predates v2. Use R1.
- If v2 ties or loses against ImageNet (the prior in D044 expects this), say so in one sentence and keep the ImageNet-initialised CNN as the pipeline CNN. That is a result, not a failure of the write-up.
