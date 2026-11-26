# Learned corridors: novelty check (2026-10-29)

**Verdict: "a network predicts where the path will go, and A* searches only there" is established prior work, including on terrain and with a GNN.** A GNN corridor predictor in this pipeline would be a new *combination* (superpixel region graph, HiRISE orbital images, supervision from a DEM-based pixel oracle), not a new method. That supports an application paper or a thesis chapter. It does not support a method-novelty claim. On top of that, our own measured headroom for a learned corridor is small: a corridor placed around the true optimal path beats the fixed 1-ring corridor by +0.018 [0.013, 0.024] hazard-free success (E026, D027).

Scope: about 12 web searches and 8 page fetches in one session. This is a targeted check, not a systematic review. It extends `GNN_directions_prior_work.md`, which covered edge-cost GNNs and already noted that corridor plus fine A* is not new.

## Closest prior work

| Work | What is learned | Domain | How the region is used | Overlap with a GNN corridor here |
|---|---|---|---|---|
| Pascu, "AI-Guided A-Star Path Planning with Predictive Search Corridors and Adaptive Expansion", engrXiv preprint v1, 2026 ([record](https://engrxiv.org/preprint/view/7882)) | GraphSAGE and Random Forest predict a corridor of likely-useful nodes | Generated geometric graphs (small and medium) | A* inside the corridor; staged widening when it fails; certified against global A* | **Highest.** A GNN-predicted corridor with A* inside is exactly this idea. Not peer-reviewed. Full text not opened (the site timed out); details come from the abstract and search summaries. |
| NNPP, Ji et al., arXiv 2308.04792 (2023, v3 2024) ([arXiv](https://arxiv.org/abs/2308.04792)) | CNN predicts the per-pixel probability of lying on the optimal path | Uneven terrain; costs from DEM slope, roughness and elevation difference | A* restricted to the predicted region | **High.** Same idea on terrain, but a CNN on a pixel grid, not a GNN on superpixels. Venue not listed. Results not read. |
| Zhou et al., arXiv 1909.07592 (2019) ([arXiv](https://arxiv.org/abs/1909.07592)) | FCN predicts a path region | Autonomous driving | Soft constraint that speeds up A* | Early example of a learned path region in front of A*. |
| TransPath, Kirilenko et al., AAAI 2023 ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26465)) | Transformer predicts a path probability map (the probability that each cell is on a shortest path) and a heuristic correction | Grid maps | PPM used in Focal Search with bounded suboptimality | The learned target is the same as ours (cell or region on the optimal path); used as guidance rather than a hard corridor. |
| Neural A*, Yonetani et al., ICML 2021 ([PMLR](https://proceedings.mlr.press/v139/yonetani21a.html)); iA*, Chen, Yang, Wang, RA-L 2025 ([arXiv](https://arxiv.org/abs/2403.15870)) | Guidance or node-cost maps trained through a differentiable A* | Grid maps | Shrinks the search area; iA* reports −65.7 % search area and −54.4 % runtime on average | The usual benchmarks for any "learned search-space reduction" claim. |
| SuReNav, Koh, Jung, Lee, Park, arXiv 2602.06807 (2026) ([arXiv](https://arxiv.org/html/2602.06807)) | GNN (GraphGPS) predicts per-node relaxation costs on a SLIC superpixel graph | Urban semantic maps, OpenStreetMap | The region path is found by graph A*; the fine grid A* runs over the region path **plus all free space**, so it is not a narrow corridor | Same representation (superpixels + GNN + graph A* + fine A*), different task. Reports no search-efficiency numbers. The previous report listed it as ICRA 2026; the arXiv page does not name a venue, so the venue is unverified. |
| HOPHY, Meshram et al., arXiv 2609.20694 (2026, under submission) ([arXiv](https://arxiv.org/abs/2609.20694)) | No learned component mentioned in the abstract | Kilometre-scale off-road maps | Hierarchical terrain regions; median cost < 0.01 % from pixel A*, 79× less computation | A non-learned hierarchical baseline that is very strong on accuracy and speed. Body not read. |
| Learned critical regions: Molina, Kumar, Srivastava ([ar5iv](https://ar5iv.labs.arxiv.org/html/1903.03258)); Ichter et al., Learned Critical PRMs, ICRA 2020 ([Google Research](https://research.google/pubs/learned-critical-probabilistic-roadmaps-for-robotic-motion-planning/)) | Networks predict planning-critical regions | Motion planning | Biases sampling-based planners | Same family (learn where paths need to go), different planner type. |
| MLNav, Daftry et al., RA-L 2022 ([arXiv](https://arxiv.org/abs/2203.04563)) | Learned heuristic ranks candidate paths before the safety check | Mars rover, onboard (ENav) | About 10× fewer collision checks | The Mars precedent for "learning makes classical search cheaper while keeping it safe". |
| MarsPlanBench / MoonPlanBench, Chancán, Banerjee, Nikolakopoulos, arXiv 2512.21438 (2025) ([arXiv](https://arxiv.org/abs/2512.21438)) | Benchmark of classical and learned planners | Mars and Moon terrain maps | — | Reports that learned planners struggle to generalise to planetary terrain while classical ones reach up to 100 %. A likely reviewer reference. Body not read. |

Also seen, not opened: the TEMPEST rover planner (CMU, 2004; orbital imagery and region decomposition), the DB-CNN learned global planner from orbital images (Neurocomputing 2019), Neural Radiance Maps for extraterrestrial planning (arXiv 2603.17236), and URA* (arXiv 2309.08814; aerial-to-ground traversability for off-road A*).

## What is and is not new for this project

**Not new:**
- Predicting a corridor or path region, then running A* inside it (Zhou 2019, NNPP, Pascu).
- Using a GNN to predict the corridor (Pascu).
- Doing this on terrain (NNPP).
- Superpixel graph + GNN + graph A* + fine A* (SuReNav).
- Hierarchical region corridors for off-road and rover planning (HOPHY, TEMPEST).

**Not found in this search (absence of evidence, not proof):**
- A learned corridor on a superpixel region graph built from orbital planetary images (HiRISE).
- Supervision from a pixel-level oracle on DEM-derived hazard truth.
- A measured abstraction regret: centroid planning at 0.320 vs 0.715 for the oracle on the true map (E015/E024), with corridor refinement recovering 96–98 %.

The third point is the strongest candidate contribution, and it needs no GNN.

## Implications for the GNN-corridor plan

1. **Claim it as an application, not a method.** Possible wording: "We apply learned corridor prediction (cf. NNPP, Pascu) on a superpixel graph built from HiRISE images and measure its value against fixed k-ring corridors and full pixel search." Cite these works.
2. **The ceiling is small.** The truth-placed corridor gains only +0.018 over the 1-ring (D027 Q3a, below the 0.03 bar). Most of the remaining gap on the CNN map is map error, which no corridor can fix.
3. **The usual argument for a learned search region is efficiency.** Iterative A* and NNPP argue speed, and reviewers will compare on search area and runtime. Our efficiency claim is unconfirmed against pixel A*: the expansion estimate was about 59k for the full tile vs 37k for the 1-ring corridor, roughly 1.6× (D027 Q4). A learned, narrower corridor would have to show a clear gain over the fixed 0-ring and 1-ring corridors and over pixel A*.
4. **Baselines reviewers will expect:** full pixel A*, fixed k-ring corridors, a truth-placed corridor (ceiling), a per-pixel path-probability CNN (NNPP or TransPath style) on the same image, and ideally a hierarchical non-learned planner (HOPHY style).
5. **If you reopen R1 (learned corridor), log it as a new decision** with a pre-set rule. Under D027 it was not pursued.

## Holes to close before submission
- Pascu full text not read (site timeouts); its date, venue and method details come from the abstract.
- The NNPP, HOPHY and MarsPlanBench bodies were not read.
- SuReNav's venue is unconfirmed (the arXiv page lists none).
- No citation-graph crawl. Next: papers citing Neural A*, TransPath, NNPP and SuReNav, using Semantic Scholar or Google Scholar.
- LPSC abstracts and theses not searched.
- Every entry needs metadata verification before it is cited (CLAUDE.md).
