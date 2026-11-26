# Paper figures and tables (test headline, tag ad_s0p5)

Made by `scripts/paper_figures.py`. Command: `scripts/paper_figures.py`

Each figure: `figures/<name>.pdf` (vector, for LaTeX), `.png` (preview), `.csv` (plotted numbers).
Each table: `tables/<name>.csv` and `.tex` (booktabs; needs `\usepackage{booktabs,graphicx}`).

| kind | name | what it shows | numbers from |
|---|---|---|---|
| figure | fig01_pipeline_diagram | Block diagram of the final pipeline with measured median stage times, graph size and corridor area. | timing json (base), readout cost.csv, per-pair csv (base) |
| figure | fig02_main_success | Headline: hazard-free success of ours vs straight line, uniform-grid corridor, full-map pixel search and the oracle; with and without the D042 sites. | readout summary (base) + pairs file (straight line) |
| figure | fig03_gap_decomposition | Gap to the oracle split into CNN-map error (oracle vs full-map search on the CNN map) and planning-abstraction loss (full-map search vs our corridor). | readout summary (base, all sites) |
| figure | fig04_settings_tradeoff | The four fixed cost settings (dist/base/safe/unc): success, paired change vs base, and median length ratio, for ours and full-map search. | readout summary (all settings) |
| figure | fig05_per_site | Per-site hazard-free success for every method. | readout per_location (base) + pairs file |
| figure | fig06_site_matrix | Heatmap version of the per-site table (site × method). | readout per_location (base) + pairs file |
| figure | fig07_paired_outcomes | 2×2 matrices of per-pair success: ours vs full-map search and ours vs straight line. | per-pair csv (base) + pairs file |
| figure | fig08_success_by_difficulty | Success split by pair difficulty (easy/hard: straight line hits a hazard or not) and by distance. | per-pair csv (base) + pairs file |
| figure | fig09_search_effort | Distribution of corridor area and of pixel expansions relative to full-map search. | per-pair csv (base) |
| figure | fig10_failures_and_length | CDF of hazard length crossed on failed routes, and CDF of route-length ratio to the oracle. | per-pair csv (base) |
| figure | fig11_timing_breakdown | Stacked median stage times per route: ours vs full-map search, GPU and 1-thread CPU CNN. | timing json (base) |
| figure | fig12_replanning | Time per route when N routes are planned on one tile (CNN and graph built once). | timing json (base) |
| figure | fig13_map_confusion | Row-normalised confusion matrix of the CNN map at the fixed 0.5 threshold, all valid pixels. | map metrics summary (pooled) |
| figure | fig14_map_per_site | Per-site AUROC, hazard recall/precision and true hazard share. | map metrics per_location |
| table | tab01_main_results | Every setting × method × scope with CIs, regret and length. | readout summary + pairs file |
| table | tab02_main_compact | Compact headline table for the paper body (base, all sites). | tab01 |
| table | tab03_settings_vs_base | Change in success of each setting vs base, paired CI and Wilcoxon p. | readout summary |
| table | tab04_per_site | Per-site success for every method (base). | readout per_location |
| table | tab05_timing | Median stage times per setting and speed-up of the search. | timing json per setting |
| table | tab06_graph_and_search | Graph size statistics and search area. | readout cost.csv + per-pair csv (base) |
| table | tab07_map_quality | CNN map metrics per site at p ≥ 0.5, plus pooled and mean rows. | map metrics per_location + summary |
| table | tab08_settings_definition | What each cost setting is (from run metadata). | shard0 meta.json per setting |
| table | tab09_dataset | Tiles, pairs, hazard share and pixel size per split and site. | tile manifests + pairs files |
| figure | val_fig1_size_curve | Graph size (nodes per tile) vs hazard-free success, adaptive vs uniform SLIC (val). | fp_readout_val_* / fp_val_* / fp_timing_val_* (val split) |
| figure | val_fig2_size_time | Graph size vs pipeline time per route (val). | fp_readout_val_* / fp_val_* / fp_timing_val_* (val split) |
| figure | val_fig3_search_area | Graph size vs corridor area searched (val). | fp_readout_val_* / fp_val_* / fp_timing_val_* (val split) |
| figure | val_fig4_matched_delta | Adaptive minus uniform success at matched node count, paired CI (val, E045). | fp_readout_val_* / fp_val_* / fp_timing_val_* (val split) |
| table | tab99_provenance | Every input file read, with size and sha256. | this script |

## Not made by this script
- Picture panels of real tiles (photo, true hazards, CNN map, superpixels + corridor, routes) need one CNN pass per tile (GPU, a few minutes). Run after the test runner has finished, on val tiles with the shipped graph:
  `python scripts/fp_path_panels.py --graph_dir data/processed/graphs_A_ad_s0p5 --run_prefix results/tables/fp_val_ad_s0p5_base --out_dir results/figures/paper_panels_val`

## Disclosures that must go with these numbers (START_HERE §4)
- Settings and graph budget were chosen on val; val was reused for every choice; one CNN seed.
- D042: two misregistered test sites; every headline also has the `without_dropped` row.
- The test split was viewed during earlier development (E005).
- The unc setting's shard 4 stopped once on an out-of-memory error and was resumed with the same frozen command (D040 rule 2); record this with E033.
- Adaptive vs uniform (val_fig4) is a val result; the test run covers the adaptive graph only.
- No timing on rover-class hardware; GPU/CPU are a desktop RTX 3060 Ti / Ryzen 5 5600X.
