# Map quality vs path safety (idea B): E031, verdict D037

**What was measured.** Each of 26 risk maps was used for planning, and every path was scored on the true map.
- **Planner:** the planner of record, a 1-ring superpixel corridor + pixel MCP (`sp_k1`, E026).
- **Maps (26):** the true v3 risk map; 18 controlled corruptions of it, from 7 families; 7 real CNN maps.
- **Data:** val only, the first 10 pairs per tile: 38,200 pairs, 3,820 tiles, 7 locations. Test was never touched.
- **Rules:** fixed in advance in D036. Numbers and run details are in E031.
- **Aggregation:** all-location values are equal-weight means of the 7 location values. CIs are 95 % location-bootstrap intervals (2,000 resamples, seed 0). Global AUROC uses the E012 sample (2,048 px per tile); corridor AUROC uses all valid pixels within 8 px of the tile's oracle paths.
- **Paths found:** every planner found a path for every pair (found = 1.0).

Figure: `results/figures/map_quality_b_success_vs_auroc.png`.

## Results (all 7 locations)

| Map | Success [95 % CI] | Global AUROC | Corridor AUROC |
|---|---|---|---|
| true | 0.764 [0.545, 0.941] | 1.000 | 1.000 |
| noise σ 0.1 / 0.2 / 0.4 | 0.736 / 0.701 / 0.631 | 0.982 / 0.956 / 0.859 | 0.987 / 0.964 / 0.871 |
| blur σ 2 / 4 / 8 px | 0.647 / 0.589 / 0.526 | 0.975 / 0.955 / 0.936 | 0.977 / 0.957 / 0.936 |
| shift 5 / 10 / 15 px | 0.483 / 0.438 / 0.416 | 0.851 / 0.822 / 0.806 | 0.844 / 0.810 / 0.797 |
| miss_small < 16 / 64 / 256 px | 0.465 / 0.452 / 0.449 | 0.914 / 0.869 / 0.841 | 0.904 / 0.862 / 0.844 |
| miss_large 25 % / 50 % | 0.750 / 0.738 | 0.969 / 0.921 | 0.982 / 0.955 |
| erode r 2 / 4 | 0.449 / 0.448 | 0.758 / 0.733 | 0.791 / 0.778 |
| dilate r 2 / 4 | 0.759 / 0.709 | 0.932 / 0.881 | 0.948 / 0.903 |
| cnn_july | 0.432 [0.232, 0.635] | 0.691 | 0.660 |
| cnn_full (pipeline CNN) | 0.458 [0.248, 0.670] | 0.722 | 0.681 |
| cnn_f0 / f1 / f2 / f3 | 0.442 / 0.456 / 0.459 / 0.449 | 0.699 / 0.767 / 0.719 / 0.762 | 0.669 / 0.732 / 0.685 / 0.734 |
| cnn_ens (5-CNN mean) | 0.460 [0.249, 0.677] | 0.766 | 0.729 |

The success CIs of the corrupted maps are about as wide as these (about ±0.2); they are in `results/tables/map_quality_b_summary.csv`, which, with `map_quality_b_per_location.csv`, also holds PR-AUC, hazard length and relative regret.

**Pair-pooled vs equal-weight success.** The cnn_full success of 0.458 is an equal-weight location mean. The pair-pooled mean of the same per-pair results is 0.3873, the D033/E027 value. They differ because locations differ in pair count and success: Craters has 8,390 pairs at success 0.169, Canyon Walls 6,630 pairs at 0.004, Polar 2,910 pairs at 0.822.

## Readouts (D036 rules, D037)

**B1: does the error type matter at equal global AUROC? `error_type_matters`.**
- At L = 0.80 only erode brackets L (success 0.503), so that level does not count.
- At L = 0.90 five families reach L. Interpolated success: dilate 0.727, noise 0.661, erode 0.634, shift 0.576, miss_small 0.461. The largest difference is 0.266 (dilate vs miss_small), above the 0.05 bar. Blur and miss_large do not reach 0.90.

**B2: does corridor AUROC predict success better than global AUROC? `corridor_auroc_not_better`.**
- Spearman over 182 map × location points: ρ(success, global AUROC) = 0.446 [0.262, 0.686]; ρ(success, corridor AUROC) = 0.465 [0.289, 0.696].
- Δρ = +0.019, 95 % CI [−0.013, 0.061]; the lower bound is not > 0.

**B3: where do the CNN maps sit relative to the family curves?** (reported only)
- cnn_f1, cnn_f3 and cnn_ens: erode is the only family whose AUROC range brackets their x, so it is "nearest" by construction; the match comes from interpolating erode's curve toward the `true` anchor (residuals −0.0052, −0.0043, +0.0012).
- cnn_july, cnn_full, cnn_f0 and cnn_f2: no family brackets x. Their global AUROC (0.691–0.722) is below every family's lowest level (erode r 4, 0.733).

**Reported, not entering D037:**
- **Corridor AUROC as the B1 x-axis:** error_type_matters. At 0.80, shift 0.422 vs erode 0.463 (difference 0.041); at 0.90 the largest difference is 0.189 (noise 0.653 vs miss_small 0.464).
- **6-location sensitivity** (without Canyon Walls_059382, 31,570 pairs): true success 0.857, cnn_full 0.534; B1 error_type_matters (largest difference at 0.90 = 0.209, noise vs miss_small); B2 Δρ +0.034 [−0.010, 0.075], not better; B3 places the same three CNN maps nearest erode.

## Checks

- **D014 reproduction:** cnn_full global AUROC reproduces D014 at every location (max |Δ| 2.0e-6), checked before any output was written. cnn_july reproduces the old-CNN D014 values (max |Δ| 7.5e-6).
- **Histogram completeness:** exactly 7,823,360 E012 px and 196,961,162 band px per map; 0 non-finite pixels dropped.
- **Per-pair agreement with E027:** cnn_full success equals E027 `base|1|k1` on all 38,200 pairs; cnn_ens equals E027 `mean|1|k1` on all 38,200 pairs.
- **Agreement with E026 (smoke):** true and cnn_full equal E026 `true_k1` and `sp_k1` on all 70 smoke pairs.

## Limits

- B2 pools points across locations, so differences in difficulty between locations confound it.
- 7 locations give wide CIs (true-map success 0.764 [0.545, 0.941]).
- The levels of one family are correlated; the 26 maps are not independent samples.
- The CNN maps carry the D028 val-epoch-selection caveat; cnn_july was trained on the legacy label.
- Canyon Walls is misregistered (K016); the 6-location sensitivity is reported for this reason.
- B1 rests on L = 0.90 alone, because only erode reaches 0.80. No interval was computed for the B1 differences (D036 makes B1 descriptive), and the erode and shift values at 0.90 are interpolated between their highest level and the `true` anchor, not measured at that AUROC. B1 shows that maps of equal global AUROC can differ in path success by error type; it does not show why.
- B3 cannot place 4 of the 7 CNN maps, which lie below every corruption curve in AUROC.
- Operator details fixed before the run but not in D036 (fill value for blur/shift, round-half-up for miss_large, erosion border value with NoData acting as a hazard boundary) are listed in E031.
- Success means no true-hazard pixel on the rasterised path (E026 definition), for these val maps and this planner only.
- The readouts are descriptive; they make no causal claim and no claim of novelty.
