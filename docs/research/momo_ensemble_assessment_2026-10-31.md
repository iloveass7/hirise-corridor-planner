# Is MOMO worth ensembling with our CNN? (no training run)

2026-10-31. Report only: **nothing was trained, and no code, data or checkpoint was changed.**
- **Our side:** existing per-pair val results of E031 (38,200 pairs, 7 locations, 7 CNN maps, the planner
  of record sp_k1). Analysed read-only with a scratchpad script (`ens_diversity.py`).
- **MOMO side:** the paper, its released fine-tuning code, Mars-Bench, and literature on ensemble diversity.
- **Type:** targeted narrative review by one reviewer, not a systematic review.

## Verdict

**Not worth it for the thesis.**

**Why paths would barely move:**
- About half of our path failures cannot be fixed by *any* map.
- The map-caused remainder is mostly missed small hazards. MOMO's segmentation design is structurally
  weaker at exactly that.
- Our own data show that averaging maps leaves path success flat: the 5-CNN average fixed about as many
  pairs as it broke (+0.002 net).

**What it could do:** a modest map-score (AUROC) gain is plausible. MOMO would make more *different*
mistakes than our fold CNNs. My estimate is +0.02 to +0.06 per-location AUROC, not measured. It would cost
5 MOMO trainings plus a downstream rerun.

## 1. Our CNN's mistakes (measured, val, E031 per-pair data)

| Finding | Number | What it means for any ensemble |
|---|---|---|
| Path success of the pipeline CNN / 5-CNN average / true map | 0.458 / 0.460 / **0.764** | Most a perfect map could add is **+0.306** |
| CNN-map failures where the **true map also fails** (same planner) | **47.8 %** | About half of the failures are not map errors. No model can fix them |
| Canyon Walls (misregistered, K016): pipeline CNN fails 99.6 % of pairs; another CNN fixes **0.7 %** | 0.004 success | An image model cannot fix a label that is shifted 15 px |
| How similar the 5 CNN maps' failures are (pairwise Jaccard / φ) | **0.84 / 0.78** | Members trained on different locations still fail on the same pairs |
| 5-map average: pairs fixed vs broken against the pipeline CNN | Craters 313 / 308; Valleys 351 / 422; Volcanic 222 / 243; Dunes 461 / 344 | Averaging moves failures around; the net is ≈ 0 (success +0.002) |
| Best of the 5 maps per pair (oracle pick) | **0.560** (vs 0.458) | Diversity exists, but only **choosing** per pair captures it. Averaging doesn't, and the learned judge got +0.008 of that +0.10 (E032) |
| AUROC spread vs success spread across the 7 CNN maps, same location | Polar AUROC 0.33–0.80 → success 0.79–0.82; Gullies 0.65–0.79 → 0.59–0.61 | Better ranking barely changes paths |
| Where the map-caused gap sits | Craters 0.169 vs 0.565 (AUROC already 0.886); Valleys 0.31 vs 0.92; Volcanic 0.58 vs 0.95 | Paths cross hazards the map scores low: under-drawn and small hazards (E031 "erode" / "miss_small" families; E028 hazard recall at 0.5 is 3–16 % at rare sites) |
| A cautious combination (mean + κ·std, a step toward "max of models") | success 0.390 → 0.330 as κ 0.5 → 8 (E027) | Taking the most pessimistic model where they disagree **hurt**. A "max" rule is not a free fix either |

## 2. MOMO's typical mistakes (published evidence and code)

| Finding | Evidence | Relevance to us |
|---|---|---|
| **Weak on small objects** | Boulder (HiRISE, 25+ small objects per image): mIoU **0.20** (ImageNet 0.16, TerraFM 0.21); ViT-Small beat larger ViTs there (overfitting, 39 training images) | Our costly errors are small missed hazards |
| **Weak on fine-grained classes** | Crater multi-class mIoU **0.12**; the authors say it struggles with morphological types | Our label (slope / roughness near a limit) is a fine distinction, not a visible class |
| **Coarse spatial detail by design** | Released segmentation model: ViT-B patch 16 → 32×32 tokens → UNetFormer decoder upsamples to 128² → **bilinear ×4** to 512². **No high-resolution skip** from the image (our CNN has a stride-4 skip) | Detail below 16 px (16–32 m on our grid) must be recovered from tokens. In E031, blurring the *true* map by σ 4 px drops success 0.764 → 0.589. Blur is an expensive error type for us |
| **Transformer decoders lose to a CNN U-Net on Mars segmentation** | Mars-Bench (NeurIPS 2025 D&B): U-Net "outperforms both transformer-based models (SegFormer and DPT) on nearly all datasets", and DPT is unstable | Points against expecting a ViT to beat a CNN on our maps |
| **Small gain over ImageNet** | MOMO vs ImageNet: −0.01 to +0.04 mIoU over 5 Mars segmentation tasks; downstream splits not described as site-disjoint | Our split is location hold-out, which is harder |
| **Visible-feature tasks only** | All MOMO tasks are visible classes (boulders, cones, craters, landslides) | Our labels come from a DTM, and part of them can't be seen in the image (Driver et al. sit at mIoU ~52 like us) |
| Input pipeline is compatible | per-image min-max, 3× grayscale, ImageNet mean/std (`datasets_finetune/segmentation.py`, `utils/transforms.py`) | Easy to plug in. Note: their loader uses `torch.load(..., weights_only=False)`, so load the weights with `weights_only=True` |

## 3. The case *for* MOMO (fairly stated)

- **Its mistakes should be more different from our CNN's.** Models that differ more in training method
  (architecture, pretraining data) make less-correlated errors and gain more from ensembling
  (Gontijo-Lopes et al., ICLR 2022). ViT and CNN representations differ substantially (Raghu et al. 2021).
  Our fold CNNs share architecture and init and still disagree on some pairs, so MOMO would add more
  disagreement than any extra CNN.
- **That makes an AUROC gain likely.** Our same-architecture 5-CNN average already gained +0.044 AUROC, so
  a ViT + CNN average plausibly gains at least as much.

**Why that doesn't carry to paths:** averaging turns disagreement into middle values. A hazard one model
sees and the other misses becomes 0.5 instead of high, and the planner crosses it. That is what the
fixed-vs-broken counts above show. The pairs MOMO might fix are mostly small or thin hazards, which its
patch-16 design handles worse, not better.

## 4. Expected value (judgement, not measured)

| Outcome | Estimate | Basis |
|---|---|---|
| CNN + MOMO average beats the pipeline CNN on per-location AUROC beyond noise | ~50 % (+0.02 to +0.06) | 5-CNN average +0.044; greater diversity; MOMO's small-object weakness |
| Path success +0.01 or more | **~10 %** | averaging net ≈ 0 on paths (E031); 47.8 % of failures not map-fixable; MOMO's error type overlaps ours |
| Path success +0.03 or more | < 5 % | — |
| Cost | ViT plus decoder integration ~2–3 days; 5 trainings for leak-free train maps (one full, 4 location-held-out folds) at ~10–20 h each on 8 GB; downstream rerun 1–3 days | MOMO repo; E019 timings |

## 5. Recommendation

1. **Don't ensemble MOMO for this thesis.** The likely gain is a map-score number, not path safety, at a
   cost of about a week of GPU and integration time.
2. **Put the time into D043 (the CNN recipe fix).** It addresses the CNN's own defects. It is one run, with
   the same D013 protection.
3. **The finding worth writing up is already in hand:** "maps differ per pair (best-of-5 = 0.560), but
   averaging captures none of it and a learned selector little (+0.008)". That supports the thesis story
   that map error, not planning, limits path safety.
4. **If you still want a go / no-go signal on MOMO before committing:** the cheapest test is a
   frozen-encoder probe.
   - Download the MOMO checkpoint (about 330 MB; needs your OK).
   - Freeze it and train only a 1×1 linear head on a few hundred train tiles.
   - Compare per-location val AUROC with a frozen ImageNet ViT on the same head.

   If MOMO's frozen features don't clearly beat ImageNet's, stop there. This is a few hours, not a week,
   but it is still a small training run.

## Sources

| Source | Checked |
|---|---|
| Purohit et al., MOMO: Mars Orbital Model, arXiv 2604.02719 (2026) | HTML: Tables 1–7, fine-tuning protocol, limitations |
| kerner-lab/MOMO (GitHub, MIT) | `models_finetune.py`, `models/unetformer.py`, `datasets_finetune/segmentation.py`, `utils/transforms.py`, `utils/statistics.json` |
| Purohit et al., Mars-Bench, NeurIPS 2025 D&B, arXiv 2510.24010 | HTML: Table 1 (datasets), §5.1 (U-Net vs SegFormer / DPT). Segmentation results are given as plots, not tables |
| Gontijo-Lopes, Dauphin, Cubuk, No One Representation to Rule Them All, ICLR 2022, arXiv 2110.12899 | arXiv abstract |
| Raghu et al., Do Vision Transformers See Like Convolutional Neural Networks?, arXiv 2108.08810 | arXiv abstract |
| Fort, Hu, Lakshminarayanan, Deep Ensembles: A Loss Landscape Perspective, arXiv 1912.02757 | arXiv abstract (background) |
| Driver et al. 2023, arXiv 2301.13254 | see `cnn_hazard_literature_review_2026-10-30.md` |
| Our results | `results/tables/map_quality_b_*` (E031), registry E027, E028, E032 |

**Method support.** The review followed the literature-review skill (Kassis, Agarwal, He, Patel,
Brueckner, *Scientific Agent Skills*, arXiv:2609.00065, 2026).

**Limits.**
- MOMO was never run on our data. Every MOMO statement comes from the paper's tasks, which use visible
  labels and splits not stated to be site-disjoint.
- The 47.8 % "not map-fixable" share is specific to the planner of record (sp_k1) and the E026 success
  definition.
- Fold CNNs are a lower bound on diversity. MOMO's real disagreement with our CNN is unmeasured.
