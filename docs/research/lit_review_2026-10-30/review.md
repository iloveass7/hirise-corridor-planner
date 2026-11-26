# Scoping literature review: novelty and framing (2026-10-30)

**Type.** Scoping review by one reviewer (Claude) for the owner. It is **not** a PRISMA systematic review:
there is no second screener, no Scopus / IEEE Xplore / Google Scholar access, and relevance-ranked
results were capped at 25 per query. It is wider than the two earlier targeted checks
(`docs/published_comparison.md`, `docs/research/learned_corridor_prior_work.md`) and replaces neither.
"Not found" below means not found in this search. It is not proof that no such work exists.

**Question.** Which PA-GNN claims can be stated as new, and does the framing "the pipeline produces a
safe *and efficient* path" hold against prior work and our own measurements?

## 1. Protocol

| Item | Value |
|---|---|
| Blocks | B1 planner-level evaluation of orbital hazard maps; B2 learned hazard maps from single orbital images with DEM labels; B3 superpixel / region-graph / coarse-to-fine planning and search reduction; B4 multiple candidate routes for operators; B5 rover energy (compute vs driving) and where orbital-map route planning runs |
| Databases | OpenAlex `/works?search=` (title, abstract, fulltext index), arXiv API (`all:` AND of terms); 21 queries × 2 = 42 requests, raw responses in `sources/` (`search_log.json` has every URL, reported total and saved count) |
| Supplementary | 13 web searches (standard; one extended) and direct opening of the closest papers, listed in §4 |
| Inclusion | peer-reviewed or preprint; planetary or field-robot path planning, orbital hazard / traversability mapping, hierarchical or learned search reduction, route alternatives, rover energy |
| Screening | titles of all saved records (≈ 520), then abstract / landing page for the closest ≈ 15 |
| Run | 2026-10-30, about 15:30–16:30 BST |

**Search limits found.** The arXiv AND-of-all-terms queries were too strict and returned 0–2 hits for
most blocks (raw XML kept). The web searches covered arXiv instead. OpenAlex queries B3_2 and B3_3 returned
no `meta.count` (a query-syntax failure with the `*` character). Neither is a complete retrieval.

## 2. Findings by block

**B1: planner-level evaluation of orbital hazard maps against DEM truth.**
- Muñoz, Bellutta, R-Moreno, *Sci. Rep.* 2023 (opened, PMC10721909) proposes operational metrics for
  Mars route planning on HiRISE cost maps: drive sols, number of drive vectors, heading changes.
  Path safety is **not** checked against ground truth.
- MarsPlanBench (Chancán et al., arXiv 2512.21438; opened earlier) benchmarks planners on 1,193
  **true** HiRISE DTMs. It does not evaluate learned hazard maps by the paths planned on them.
- Philion, Kar, Fidler, CVPR 2020 (metadata from the CVF / DBLP records, not re-read) proposes
  planner-centric evaluation of perception for driving (PKL).
- Xie et al., arXiv 2509.11082 (2025, opened) predicts costmaps from rover camera and LiDAR, with IMU
  labels. Chiu et al., arXiv 2609.24952 (2026, opened) predicts traversability from Perseverance
  navcam data and reports AUROC 0.874. Neither uses orbital images, and neither scores planned paths
  against an oracle.
- **Not found:** a study that plans on a *learned* orbital hazard map and scores the paths
  (hazard-free success, gap to a pixel-level optimal path) on DEM truth, with the gap split into map
  error and abstraction loss.

**B2: hazard maps from one orbital image with DEM labels.** NOAH-H classifies HiRISE terrain into
human-labelled classes (*Icarus* 2021; *J. Maps* 2022), with no DEM labels. Driver et al. 2023
(already in `published_comparison.md`) uses DTM slope and roughness labels and a site hold-out, but on
the asteroid Bennu. Lunar landing-hazard nets use labels thresholded from LRO DEMs (search snippets
only, not opened). MADNet 2.0 and ELunarDTMNet predict the DTM itself. Position unchanged: "applied
to Mars HiRISE", not "first".

**B3: coarse-to-fine and region-graph planning.**
- Established: HPA* (Botea, Müller, Schaeffer, *J. Game Dev.* 2004; secondary sources cite paths
  "within 1 %" of optimal; not verified in the full text).
- NNPP (*Robot. Auton. Syst.* 2025, DOI 10.1016/j.robot.2025.105084; arXiv version opened earlier)
  masks A* with a CNN-predicted region and reports 4.7–5.3× speed-ups.
- SuReNav (ICRA 2026, DOI 10.1109/icra57385.2026.11697269) plans on a superpixel graph with a GNN.
- "Graph-Based UAV Path Planning Using Risk Heatmaps and Superpixel Segmentation" (LAGIRS 2025,
  DOI 10.1109/lagirs68367.2025.11414764; title only, not opened) is a superpixel risk graph for UAVs.
- **Coarse-to-fine region-graph planning is not new.** Superpixels on HiRISE for rover planning were not
  found, but that is a combination, not a method.

**B4: multiple candidate routes.**
- Alternative routing is established on road networks: k-shortest paths with limited overlap
  (Chondrogiannis et al., *VLDB J.* 29(5) 2020, DOI 10.1007/s00778-020-00604-x; repository record,
  not opened).
- In Mars operations, ground planners generate candidate paths on cost maps (Field D*, 3Dana), check
  them in a simulator and uplink them (Muñoz et al. 2023).
- ENav onboard ranks a fixed tree of candidate arcs and checks them with ACE (arXiv 2011.06022, search
  snippet).
- **Not found:** a measure of how often a *set* of routes from a learned orbital map contains a
  hazard-free route on DEM truth. This would be a small, framing-level contribution, not a method.

**B5: where orbital route planning runs, and energy.**
- Muñoz et al. 2023 describe orbital-map route planning as **ground-based**: operators and planners on
  Earth produce drive vectors that are uplinked.
- The Perseverance AI-planned drives of 8 and 10 Dec 2025 (210 m and 246 m) were also planned on the
  ground from HiRISE imagery and DEM slope, then checked in a digital twin before uplink (NASA
  Photojournal page opened; other details from secondary outlets).
- Onboard, ENav plans from navcam stereo heightmaps, not from orbital maps.
- **No published per-sol figure for computation energy versus locomotion energy was found.** An ETH
  2020 entry, "Beyond Traditional Energy Planning: the Weight of Computations in Planetary Exploration"
  (DOI 10.3929/ethz-b-000450120), could not be opened (HTTP 500). Do not cite it until it has been read.

## 3. What this means for the "safe and efficient" framing

Each claim below is set against the measurement we have.

| Claim the owner wants | Our evidence | Holds? |
|---|---|---|
| Safety close to the best CNN-map planner | 1-ring corridor 0.356 vs full-tile pixel search 0.358, Δ −0.0013 [−0.0019, −0.0007], 33 locations (E026) | **Yes**, as "matches full-tile search on the same map". Not as "safe" in absolute terms: about 64 % of routes cross a DEM hazard, and the oracle reaches 0.712 |
| Fewer pixels **travelled** (shorter drive, less rover energy) | the corridor path costs more than the full-tile optimum on 28 % of pairs and never less (E030 checks); 19 % is the share of the tile **searched**, not the length driven | **No.** Search area is not driving distance. Path length was not reported separately |
| Less **time** | per query: 3.7× vs Dijkstra (E026), but only 1.76× in time and 1.66× in expansions vs A* (E030, below its own 2.0 bar); adding the 243 ms superpixel build, it pays off vs A* only after about 41 queries per tile (model, E030) | **Partly.** Faster per query once the graph exists. Not faster end-to-end for a single route |
| Saves rover power | orbital-map planning runs on the ground (B5), so planning compute does not draw on the rover's battery; no compute-vs-driving energy figure was found | **Not supported.** Rover energy depends on the route driven, and the corridor does not shorten it |
| 11 routes as options for the operator | at least one of the 11 is hazard-free on 0.496 of val pairs vs 0.387 for the single base route (E032); the judge picks 0.395; 762 ms vs 59 ms per pair | **Yes, as decision support**, with limits: route diversity was not measured, no operator study was run, and the operator cannot see the DEM truth that defines "the safe one" |

**Framing that holds today:** a ground-side decision-support pipeline. From one HiRISE image it produces
a hazard map and a small set of candidate routes. A single corridor route matches full-tile search
safety while searching 19 % of the tile. The 11-route set raises the chance that at least one route is
hazard-free from 0.39 to 0.50. The evaluation shows that most remaining failures come from map error.
On the ground, a 762 ms set of options costs nothing that matters. So the "options" argument and the
"efficiency / power" argument pull in opposite directions. The first is defensible; the second is not
with current evidence.

**Wording.**
- Safe to write: "to our knowledge, no prior work evaluates learned orbital hazard maps by the
  hazard-free success of planned routes against DEM truth".
- Safe to write: "the corridor reduces search effort at no measurable loss against full-tile search on
  the same map".
- Not safe: "novel", "safe paths", "energy-efficient", "reduces distance travelled".

## 4. Sources opened or checked in this review

- Muñoz, Bellutta, R-Moreno, Proposing new path-planning metrics for operating rovers on Mars, Sci. Rep. 2023. https://pmc.ncbi.nlm.nih.gov/articles/PMC10721909/ (opened)
- Xie et al., Mars Traversability Prediction: A Multi-modal Self-supervised Approach for Costmap Generation, arXiv 2509.11082. https://arxiv.org/abs/2509.11082 (abstract page opened)
- Chiu, Wilson, Tumbar, Sukhatme, Myint, Learning to Drive on Mars, arXiv 2609.24952. https://arxiv.org/abs/2609.24952 (abstract page opened)
- NASA Photojournal, Mapping Perseverance's Route with AI. https://science.nasa.gov/photojournal/mapping-perseverances-route-with-ai/ (opened; does not describe normal route planning)
- Philion, Kar, Fidler, CVPR 2020. https://openaccess.thecvf.com/content_CVPR_2020/papers/Philion_Learning_to_Evaluate_Perception_Models_Using_Planner-Centric_Metrics_CVPR_2020_paper.pdf (metadata only; read before citing)
- Chondrogiannis et al., Finding k-shortest paths with limited overlap, VLDB J. 2020. https://kops.uni-konstanz.de/entities/publication/0d21e9f3-7a03-42c8-974d-da798050a3a1 (record only)
- Botea, Müller, Schaeffer, Near Optimal Hierarchical Path-Finding, 2004. https://webdocs.cs.ualberta.ca/%7emmueller/ps/hpastar.pdf (not opened; page range differs between sources)
- ENav heuristics, arXiv 2011.06022. https://arxiv.org/pdf/2011.06022 (search snippet only)
- Sources already verified in `docs/published_comparison.md` §4 (MarsPlanBench, NNPP, SuReNav, Driver et al.) are not repeated here.

Before any of these goes into the thesis, check the full text and the final metadata with the
citation-management workflow.
