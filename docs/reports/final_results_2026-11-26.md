# Final results: CNN A pipeline (val and test)

Generated 2026-11-26 from the csv files in `results/tables/` by a script; no number was typed by hand. Every route in these runs was re-planned and reproduced the stored E033 / E044 results exactly.

| What | Val | Test | Rule |
|---|---|---|---|
| Map scores, caution zones, tolerance in metres | E051 | E052 | D049 |
| Tolerance in pixels | E056 | E057 | D052 (post-hoc) |
| Compiled A* vs corridor (other session) | E054 | E055 | D050 |

System: CNN A (`cnn_recipe2_s42_best.pt`, 512 × 512) → adaptive superpixels (budget × 0.5) → coarse route → 1-ring corridor → pixel search (`sp_k1`). Test: 9,741 tiles, 14 sites, 194,820 start-goal pairs. Val: 3,820 tiles, 7 sites, 76,400 pairs. Brackets are 95 % location-bootstrap intervals (2,000 resamples, seed 0). **Site mean** weights each site equally; **pooled** weights each pair (or pixel) equally.

## 1. Hazard map (CNN A)

| Split | Metric | Site mean | Pooled | Random map |
|---|---|---|---|---|
| test | AUROC | 0.712 [0.653, 0.766] | 0.808 [0.713, 0.851] | 0.500 |
| test | PR-AUC | 0.269 [0.177, 0.373] | 0.436 [0.202, 0.534] | 0.121 / 0.135 |
| val | AUROC | 0.781 [0.713, 0.848] | 0.853 [0.757, 0.914] | 0.500 |
| val | PR-AUC | 0.347 [0.157, 0.550] | 0.598 [0.318, 0.753] | 0.124 / 0.154 |

Without Canyon Walls_074900 and Valleys_029246 (test): AUROC 0.732 / 0.840, PR-AUC 0.274 / 0.466 (site mean / pooled).  
Without Canyon Walls_059382 (val): AUROC 0.808 / 0.888, PR-AUC 0.331 / 0.665 (site mean / pooled).  

Per test site:

| Site | AUROC | PR-AUC | Hazard share | PR-AUC ÷ hazard share |
|---|---|---|---|---|
| Canyon Walls_074396 | 0.691 | 0.625 | 0.408 | 1.5 |
| Canyon Walls_074900 | 0.540 | 0.159 | 0.129 | 1.2 |
| Craters_010245 | 0.777 | 0.304 | 0.126 | 2.4 |
| Craters_089104 | 0.807 | 0.426 | 0.124 | 3.4 |
| Dunes_020135 | 0.892 | 0.266 | 0.029 | 9.2 |
| Dunes_023106 | 0.738 | 0.077 | 0.030 | 2.6 |
| Gullies_005943 | 0.684 | 0.578 | 0.382 | 1.5 |
| Gullies_025322 | 0.703 | 0.244 | 0.084 | 2.9 |
| Polar_023009 | 0.556 | 0.074 | 0.063 | 1.2 |
| Polar_049106 | 0.544 | 0.015 | 0.011 | 1.3 |
| Valleys_002814 | 0.862 | 0.445 | 0.093 | 4.8 |
| Valleys_029246 | 0.651 | 0.324 | 0.175 | 1.9 |
| Volcanic_060706 | 0.747 | 0.091 | 0.032 | 2.9 |
| Volcanic_064700 | 0.782 | 0.140 | 0.013 | 11.0 |

## 2. Route safety, TEST (E052, E057)

Share of routes with at most this much true hazard on them (pooled over pairs; the strict column is the main score).

| Route | 0 (strict) | ≤ 10 px | ≤ 20 px | ≤ 30 px | ≤ 10 % | ≤ 20 % | ≤ 50 % |
|---|---|---|---|---|---|---|---|
| Straight line | 0.274 | 0.581 | 0.665 | 0.710 | 0.704 | 0.784 | 0.926 |
| Full-map search | 0.331 | 0.631 | 0.694 | 0.730 | 0.728 | 0.806 | 0.941 |
| **Corridor (ours)** | 0.329 | 0.629 | 0.693 | 0.729 | 0.729 | 0.806 | 0.941 |
| Oracle (true map) | 0.716 | 0.832 | 0.874 | 0.900 | 0.916 | 0.954 | 0.996 |

Same, site mean:

| Route | 0 (strict) | ≤ 10 px | ≤ 20 px | ≤ 30 px | ≤ 10 % | ≤ 20 % | ≤ 50 % |
|---|---|---|---|---|---|---|---|
| Straight line | 0.244 | 0.571 | 0.674 | 0.735 | 0.731 | 0.815 | 0.943 |
| Full-map search | 0.298 | 0.633 | 0.719 | 0.765 | 0.766 | 0.838 | 0.958 |
| **Corridor (ours)** | 0.296 | 0.632 | 0.718 | 0.764 | 0.766 | 0.838 | 0.957 |
| Oracle (true map) | 0.748 | 0.862 | 0.900 | 0.923 | 0.937 | 0.967 | 0.996 |

Differences (pooled, with interval):

| Limit | Corridor − straight line | Oracle − corridor | Corridor − full-map search |
|---|---|---|---|
| 0 (strict) | 0.056 [0.028, 0.083] | 0.387 [0.283, 0.523] | -0.002 |
| ≤ 10 px | 0.048 [0.024, 0.083] | 0.203 [0.120, 0.299] | -0.001 |
| ≤ 20 px | 0.028 [0.017, 0.044] | 0.181 [0.080, 0.299] | -0.001 |
| ≤ 30 px | 0.019 [0.013, 0.026] | 0.171 [0.066, 0.295] | -0.001 |
| ≤ 10 % | 0.024 [0.018, 0.031] | 0.187 [0.071, 0.325] | 0.000 |
| ≤ 20 % | 0.022 [0.009, 0.040] | 0.148 [0.046, 0.268] | 0.000 |
| ≤ 50 % | 0.015 [0.003, 0.034] | 0.055 [0.011, 0.121] | 0.000 |

In metres (D049; total hazard length on the route, pooled):

| Route | 0 m | ≤ 5 m | ≤ 10 m |
|---|---|---|---|
| Straight line | 0.274 | 0.450 | 0.547 |
| Full-map search | 0.331 | 0.519 | 0.602 |
| **Corridor (ours)** | 0.329 | 0.518 | 0.601 |
| Oracle (true map) | 0.716 | 0.780 | 0.817 |

Pixels per route:

| Route | Route pixels, mean | median [p10, p90] | Hazard pixels, mean | median [p10, p90] | Routes touching any hazard | Hazard pixels if any (median) | Hazard pixels ÷ route pixels |
|---|---|---|---|---|---|---|---|
| Straight line | 301.7 | 293 [202, 418] | 36.7 | 6 [0, 127] | 0.726 | 16 | 0.122 |
| Full-map search | 313.5 | 303 [208, 436] | 33.5 | 3 [0, 117] | 0.669 | 15 | 0.107 |
| **Corridor (ours)** | 318.8 | 306 [209, 446] | 34.1 | 4 [0, 119] | 0.671 | 15 | 0.107 |
| Oracle (true map) | 365.9 | 348 [236, 515] | 10.3 | 0 [0, 30] | 0.284 | 16 | 0.028 |

Without Canyon Walls_074900 and Valleys_029246 (pooled): Straight line 0.293 / 0.607 / 0.730 / 0.725 / 0.922; Full-map search 0.358 / 0.662 / 0.752 / 0.751 / 0.940; Corridor (ours) 0.356 / 0.661 / 0.751 / 0.751 / 0.939; Oracle (true map) 0.737 / 0.838 / 0.899 / 0.914 / 0.996 (strict / ≤ 10 px / ≤ 30 px / ≤ 10 % / ≤ 50 %).

## 3. Route safety, VAL (E051, E056)

Share of routes with at most this much true hazard on them (pooled over pairs; the strict column is the main score).

| Route | 0 (strict) | ≤ 10 px | ≤ 20 px | ≤ 30 px | ≤ 10 % | ≤ 20 % | ≤ 50 % |
|---|---|---|---|---|---|---|---|
| Straight line | 0.326 | 0.584 | 0.662 | 0.705 | 0.698 | 0.776 | 0.921 |
| Full-map search | 0.398 | 0.637 | 0.694 | 0.728 | 0.727 | 0.794 | 0.936 |
| **Corridor (ours)** | 0.397 | 0.636 | 0.693 | 0.727 | 0.727 | 0.794 | 0.935 |
| Oracle (true map) | 0.715 | 0.847 | 0.889 | 0.910 | 0.922 | 0.945 | 0.974 |

Same, site mean:

| Route | 0 (strict) | ≤ 10 px | ≤ 20 px | ≤ 30 px | ≤ 10 % | ≤ 20 % | ≤ 50 % |
|---|---|---|---|---|---|---|---|
| Straight line | 0.393 | 0.653 | 0.725 | 0.763 | 0.758 | 0.821 | 0.938 |
| Full-map search | 0.473 | 0.707 | 0.756 | 0.783 | 0.783 | 0.836 | 0.949 |
| **Corridor (ours)** | 0.471 | 0.706 | 0.755 | 0.782 | 0.782 | 0.836 | 0.949 |
| Oracle (true map) | 0.771 | 0.879 | 0.913 | 0.930 | 0.939 | 0.957 | 0.979 |

Differences (pooled, with interval):

| Limit | Corridor − straight line | Oracle − corridor | Corridor − full-map search |
|---|---|---|---|
| 0 (strict) | 0.070 [0.032, 0.120] | 0.319 [0.199, 0.441] | -0.001 |
| ≤ 10 px | 0.052 [0.019, 0.082] | 0.211 [0.067, 0.367] | -0.001 |
| ≤ 20 px | 0.031 [0.009, 0.051] | 0.196 [0.037, 0.398] | -0.001 |
| ≤ 30 px | 0.021 [0.004, 0.038] | 0.184 [0.026, 0.403] | -0.001 |
| ≤ 10 % | 0.029 [0.010, 0.047] | 0.195 [0.026, 0.430] | 0.000 |
| ≤ 20 % | 0.018 [0.007, 0.029] | 0.151 [0.014, 0.347] | 0.000 |
| ≤ 50 % | 0.015 [0.002, 0.026] | 0.039 [0.008, 0.067] | 0.000 |

In metres (D049; total hazard length on the route, pooled):

| Route | 0 m | ≤ 5 m | ≤ 10 m |
|---|---|---|---|
| Straight line | 0.326 | 0.470 | 0.547 |
| Full-map search | 0.398 | 0.546 | 0.612 |
| **Corridor (ours)** | 0.397 | 0.545 | 0.611 |
| Oracle (true map) | 0.715 | 0.789 | 0.831 |

Pixels per route:

| Route | Route pixels, mean | median [p10, p90] | Hazard pixels, mean | median [p10, p90] | Routes touching any hazard | Hazard pixels if any (median) | Hazard pixels ÷ route pixels |
|---|---|---|---|---|---|---|---|
| Straight line | 300.9 | 292 [202, 418] | 39.4 | 5 [0, 132] | 0.674 | 21 | 0.131 |
| Full-map search | 313.6 | 303 [208, 436] | 36.7 | 2 [0, 128] | 0.602 | 22 | 0.117 |
| **Corridor (ours)** | 318.7 | 306 [208, 447] | 37.3 | 2 [0, 130] | 0.603 | 22 | 0.117 |
| Oracle (true map) | 365.5 | 348 [234, 515] | 13.2 | 0 [0, 25] | 0.285 | 12 | 0.036 |

Without Canyon Walls_059382 (pooled): Straight line 0.394 / 0.696 / 0.821 / 0.817 / 0.930; Full-map search 0.481 / 0.760 / 0.849 / 0.850 / 0.942; Corridor (ours) 0.479 / 0.758 / 0.848 / 0.850 / 0.941; Oracle (true map) 0.818 / 0.889 / 0.916 / 0.922 / 0.969 (strict / ≤ 10 px / ≤ 30 px / ≤ 10 % / ≤ 50 %).

### Per test site, corridor (`sp_k1`)

| Site | Straight, strict | Corridor, strict | Corridor ≤ 10 px | Corridor ≤ 30 px | Corridor ≤ 10 % | Oracle, strict |
|---|---|---|---|---|---|---|
| Canyon Walls_074396 | 0.000 | 0.000 | 0.011 | 0.079 | 0.066 | 0.107 |
| Canyon Walls_074900 | 0.185 | 0.196 | 0.451 | 0.578 | 0.573 | 0.568 |
| Craters_010245 | 0.699 | 0.705 | 0.785 | 0.849 | 0.849 | 0.805 |
| Craters_089104 | 0.041 | 0.094 | 0.548 | 0.854 | 0.869 | 0.778 |
| Dunes_020135 | 0.544 | 0.648 | 0.915 | 0.966 | 0.971 | 0.941 |
| Dunes_023106 | 0.135 | 0.250 | 0.851 | 0.958 | 0.965 | 0.967 |
| Gullies_005943 | 0.022 | 0.026 | 0.079 | 0.193 | 0.180 | 0.264 |
| Gullies_025322 | 0.525 | 0.548 | 0.752 | 0.836 | 0.836 | 0.768 |
| Polar_023009 | 0.049 | 0.073 | 0.450 | 0.921 | 0.955 | 0.911 |
| Polar_049106 | 0.247 | 0.315 | 0.961 | 0.996 | 0.997 | 1.000 |
| Valleys_002814 | 0.472 | 0.574 | 0.795 | 0.868 | 0.871 | 0.804 |
| Valleys_029246 | 0.130 | 0.137 | 0.414 | 0.598 | 0.600 | 0.606 |
| Volcanic_060706 | 0.098 | 0.192 | 0.860 | 0.995 | 0.997 | 0.991 |
| Volcanic_064700 | 0.271 | 0.392 | 0.968 | 1.000 | 1.000 | 0.970 |

## 4. Caution zones (E052 test; E051 val)

A zone marks route pixels where CNN A's hazard likelihood is ≥ t, widened by 5 pixels. "Random" = the same flags shifted to random places on the same route (200 shifts).

| Split | t | Route flagged | Crossings caught | Random | Crossings ≥ 5 m caught | Random | Zone has a real hazard | Random | Zones per route |
|---|---|---|---|---|---|---|---|---|---|
| test | 0.20 | 0.677 | 0.799 | 0.767 | 0.851 | 0.800 | 0.480 | 0.451 | 1.79 |
| test | 0.25 | 0.525 | 0.686 | 0.638 | 0.755 | 0.689 | 0.478 | 0.434 | 1.86 |
| val | 0.20 | 0.614 | 0.849 | 0.777 | 0.886 | 0.825 | 0.397 | 0.376 | 1.51 |
| val | 0.25 | 0.483 | 0.704 | 0.619 | 0.769 | 0.687 | 0.386 | 0.351 | 1.49 |

Test, t = 0.20: zones minus random = 0.032 [0.017, 0.049] of crossings, site mean, 14/14 sites above zero (paired difference computed for this report).  
Test, t = 0.25: zones minus random = 0.048 [0.025, 0.073] of crossings, site mean, 14/14 sites above zero (paired difference computed for this report).  
Site means. Hazard likelihood of route pixels against true hazard, test: AUROC 0.693 (site mean). Example maps: `results/figures/caution_zones_val/`.

## 5. Search cost and timing (from the registry, not recomputed here)

| | Value | Source |
|---|---|---|
| Corridor area, median share of the tile | 24.6 % | E033 |
| Corridor vs full-map search, strict success (test) | 0.329 vs 0.331 | E033 = section 2 |
| Route search, shipped MCP engine: corridor vs full map (test, medians) | 12.0 ms vs 39.4 ms (E033: 11.6 vs 38.6) | E055 |
| Compiled A*: full map vs corridor (test, medians) | 9.99 ms vs 6.1 ms; cells expanded 1.58× [1.50, 1.68] fewer in the corridor | E055 |
| Once per tile (partition + coarse graph) | 110.2 ms | E055 |
| Routes per tile before the corridor (with compiled A* inside) beats compiled full-map A* | 29 | E055 |
| CNN A per tile (test) | 13.7 ms GPU, 723 ms on one CPU thread | E033 |

Note: compiled full-map A* (9.99 ms) is faster per route than the shipped MCP corridor (12.0 ms); with compiled A* in both, the corridor pays off only after about 29 routes on one tile, because of the 110 ms one-time cost per tile (E055).

## 6. How to read these numbers, and what must be disclosed

- **Strict success (0 hazard pixels) is the main score.** The pixel and metre limits are extra, descriptive readouts. The pixel limits (D052) were chosen after the metre results were known.
- **A pixel is 1 m at most sites and 2 m at 2 m-DTM sites** (test: Craters_010245, Craters_089104, Polar_023009), so a pixel limit is not one ground distance.
- **No limit is called safe.** The labels mark slope ≥ 20° or roughness ≥ 2.0 m; how far a rover can cross such ground needs a cited source.
- **Test was used before:** E005 (early development), E033 (frozen final test), E052 and E057 (this report), E053 (cnn native epoch 8) and E055 (A*). Strict success and per-site AUROC were already known from E033 when D049 and D052 were written.
- One CNN seed. Settings were chosen on val, and val was reused for many choices. 7 val and 14 test sites; the Wilcoxon floor with 7 sites is 0.0156.
- Misregistered sites: val Canyon Walls_059382 (K016); test Canyon Walls_074900 and Valleys_029246 (K034, D042). Each section gives the result without them.

Sources: `results/tables/final_map_{val,test}_*`, `fp_caution_{val,test}_*`, `fp_pixtol_{val,test}_*`; registry rows E051, E052, E054–E057; decision log D049, D050, D052.
