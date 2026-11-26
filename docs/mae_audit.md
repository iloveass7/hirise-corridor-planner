# MAE stage (Stage 0) audit

2026-10-30. Report only: **no code, config, data or checkpoint was changed.**
- **Method:** systematic-debugging. Code read end to end; every finding reproduced with read-only CPU
  scripts kept in the session scratchpad (`mae_audit.py`, `mae_audit2.py`, `mae_audit3.py`).
- **Files read:** `src/models/{mae,encoder,decoder,risk_model}.py`, `scripts/train_mae.py`,
  `src/data/ctx_loader.py`, `configs/mae.yaml`, `configs/datasets/ctx.yaml`, `checkpoints/mae_best.pt`,
  and the May run report `results/result_anals/stage0_results.md` (deleted in the working tree; read
  from git HEAD).
- **Relation to earlier work:** extends red flags C1 and C2 in `cnn_red_flags.md`, and agrees with both.

## Verdict

**The MAE stage is not correct. It learned nothing that reaches the CNN.**

- **The backbone was never trained.** The MobileNetV3 backbone never receives a gradient, so
  `mae_best.pt` holds ImageNet weights. Stage 3 `--init mae` is ImageNet init: 170 of 170 weight tensors
  are identical.
- **The pretext task is broken.** The decoder is handed each masked patch's own embedding, so the task
  reduces to compressing each patch on its own. The training loss matches what a 64-component per-patch
  PCA achieves.

**What this does and doesn't affect:**
- **No measured number changes.** E019, the OOF CNNs, E026, E031 and E032 were all produced with what is
  in practice ImageNet init. The bug never fed anything into them.
- **What breaks is the claim.** README.md, `archive/PA_GNN_Supervisor_Report.md` ("Contribution C1 —
  Self-Supervised Domain Adaptation via MAE Pretraining") and the thesis reference (34 mentions) describe
  an MAE-pretrained encoder that does not exist.

## Findings

| ID | Severity | Status | Finding | Evidence |
|---|---|---|---|---|
| A1 (= C1) | Critical | **Reproduced** | The backbone gets no gradient. `MaskedAutoencoder.forward` discards the backbone output (`mae.py:67`); the loss depends only on `patch_embed`, `pos_embed` and the decoder | T1: one backward pass. `encoder.backbone` 174/174 tensors have grad = None; so do `_proj_to_1ch` and `mask_token`. Only patch_embed (3), pos_embed (1) and the decoder (15) get gradients |
| A1b | Critical | **Measured** | `mae_best.pt` backbone = torchvision ImageNet V2 (with the same 3→1 averaging) | T3: 174/174 weights and biases are bit-identical. All 138 BN buffers differ (max abs diff 196.7), because forward passes in train mode updated running stats on the synthetic input |
| A1c | Info | **Measured** | Stage 3 `--init mae` ≡ ImageNet init | T4: `build_risk_model(mae)` vs `RiskEstimator(ImageNet)`, features weights 170/170 identical. BN momentum is 0.01, so the altered running stats keep weight 1.2e-9 after one E019 epoch (2,043 steps). Any effect ends within epoch 1 |
| A2 (= C2) | Critical | **Reproduced** | Masking leak: the encoder returns `patches` (before masking, `encoder.py:324`), not `patches_masked`. The decoder is a per-token MLP, so each masked patch is reconstructed from its own embedding | T2: replacing **every other patch** with noise changes the masked patch's prediction by **0.000**; changing **only that patch** changes it by **2.58** |
| A2b | Critical | **Measured** | The training loss is what per-patch compression gives | 64-component PCA on per-patch-normalised CTX patches (fit on 300 tiles, scored on 100 others): **0.337** held-out MSE. MAE best loss (May report): **0.3515**. No information: 0.994. The 64-d bottleneck explains the loss; no context was learned |
| A3 | High | **Measured** | `mask_token` is never trained | grad None in T1; std in checkpoint 0.0223 ≈ init N(0, 0.02) |
| A4 | High (design) | Code | Even with gradients, the backbone input does not transfer: a 32×32 token grid upsampled to 256² and projected to one channel (`encoder.py:306-317`), not an image | Stage 3 feeds real 512² HiRISE tiles |
| A5 | Medium | Code | The May verification panels prove nothing: they un-normalise predictions with the **target** patch's own mean and variance (`train_mae.py:106-108`), and with A2 the prediction already contains the patch | the report's "terrain structure visible" conclusion is invalid |
| A6 | Low | Code | `ids_restore` passed to the decoder is unused; `MaskedAutoencoder(mask_ratio=…)` and `encoder(x, mask_ratio=…)` are ignored (class constant 0.75 is used) | harmless at 0.75 |
| A7 | Low | Code | `configs/mae.yaml` is never read (`train_mae.py` uses its own defaults; the May run used batch 16, the config says 64); no seed; weight decay hits pos_embed and LayerNorm; "best" = lowest training loss (no held-out split) | — |
| A8 | Low | Code | The MAEEncoder hook labels are wrong: "stride-4" is `features[1]` = stride 2 (16 ch); "stride-32" is the 160-ch block. Stage 3 uses its own correct hooks (`features[2]`, `features[-1]`) | T5 shapes (1,16,256,256), (1,160,16,16) |
| A9 | Info (only if fixed) | Measured | Domain gap between the corpora: CTX is ~6 m/px, scaled /255 (median tile std 0.050); Stage 3 HiRISE is 1–2 m, per-tile min-max | the CTX corpus itself is clean: 0.2 % of tiles have > 30 % extreme pixels |

**Consistency check: the checkpoint really is this code.** The BN `num_batches_tracked` in
`mae_best.pt` (946,971) minus the ImageNet value (736,176) = **210,795 = 195 epochs × 1,081 batches**. That
is batch 16 on 17,298 tiles, matching the May report's "best epoch 195, batch 16". The code has not changed
since that commit (57ddc42).

**Checked and correct:**
- `random_masking` masks exactly 75 %.
- `patchify` and `mae_loss` (masked mean, per-patch normalisation as in He et al.) are correct.
- `ctx_loader` loads all 17,298 tiles as (1, 512, 512) in [0, 1].
- The Stage 3 loader refuses a checkpoint without backbone keys.

## Options

Scores out of 10 are my confidence that the option improves your results, not a measurement.

| Option | What | Effect on results | Cost | Score |
|---|---|---|---|---|
| **O1 (recommended)** | Retire the MAE claim. Describe the CNN as ImageNet-initialised. Report the MAE bug as an implementation finding (A1, A2) or drop Stage 0 from the method | **None.** All numbers stay as they are, since they already are ImageNet-init numbers | wording in README, supervisor report and thesis; one decision-log line | 10 (cannot hurt) |
| O2 | Fix MAE properly, then test it: mask real image patches at 512², run the backbone on the masked image, decode from stride-32 plus skip features, loss on masked patches only. This is the dense-CNN variant of SparK (arXiv 2301.03580) / ConvNeXt V2 FCMAE (arXiv 2301.00808); MAE: arXiv 2111.06377. Pretrain on the **train-split HiRISE tiles** (domain match, no leakage) or CTX. Then a CNN run against ImageNet init | Likely ≈ 0 or negative. MOMO (arXiv 2604.02719, Table 3): sensor-specific MAE fell **below ImageNet on 5 of 5** Mars tasks with ~4 M HiRISE crops (CTX-only on 3 of 5). Ours would have ~17 k tiles. SparK reports that plain dense masking (no sparse conv) is weaker than its sparse version | ~1 day of code + ~4.5 h pretraining + a 4.6 h CNN run + another val-selected candidate (L12) | **2** |

**Effect on D043 (CNN recipe v2 draft):** none required.
- `--init mae` and ImageNet init give identical weights; only BN running stats differ, and those wash out
  in epoch 1.
- Option 1: keep `--init mae` in D043 for exact comparability with E019.
- Option 2: switch to an explicit `--init imagenet` (cleaner wording), with a one-line disclosure.
- Either way, D043's "init path" line should say "ImageNet weights (MAE stage defective, docs/mae_audit.md)".
