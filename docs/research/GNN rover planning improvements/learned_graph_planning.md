# Learned graph planning and hierarchical (coarse graph -> fine grid) planners: what job can the GNN do in PA-GNN?

Scope note. These notes build on `docs/research/GNN_directions_prior_work.md`, which already covers Correct & Smooth, Graph-MLP, the heterophily results, Graph-FCN, GloRe, Yu & Gao (NeurIPS 2021), GraphMP (NeurIPS 2023), Endo et al. (Sci. Rep. 2026), Lamarre & Kelly, the JPL waypoint poster, Tsiotras & Bakolas, and a short SuReNav summary. I do not repeat those here. Search date: 2026-10-14. About 17 searches and fetches were made, with no citation-graph crawl. **Verification levels**: "[opened]" means I opened the arXiv or abstract page or full text and read the numbers there. "[snippet]" means I took the details from search-result summaries of the primary page and did not read the paper. Treat [snippet] numbers as needing a check before citation. "(older)" marks work from before 2023.

Project numbers used for judging fit (supplied by the caller, not re-measured here). Hazard-free success on the TRUE map: pixel oracle 0.715, superpixel planner 0.32, touching superpixels with perfect edge costs 0.41, superpixel path + 1-ring corridor -> pixel A* 0.70. Node GNN AUROC is about 0.92, which equals the superpixel mean of the CNN map, and an MLP ties the GNN.

---

## Q1. Learned corridor / subgoal / region selection in hierarchical planners: who learns which coarse regions to refine, and how is it supervised?

### Takeaway
Learning *which coarse regions to refine* has been studied, but in scattered places. The closest lines of work are: learned multi-resolution traversability hierarchies (Etemadi Idgahi & Huber), learned "critical regions" used as abstractions for motion planning (Shah & Srivastava), and CNN "promising-region" maps for sampling-based planners. All of them supervise from oracle optimal paths or oracle-derived regions, not with RL. I found no paper that trains a GNN on a superpixel or region graph to predict a corridor for a downstream pixel A*. SuReNav does a graph plan followed by fine grid A*, but its GNN predicts node costs, not corridor membership.

### Cited Findings
- **HPA\* (older, 2004)**: Botea, Müller and Schaeffer abstract a grid into clusters with cached intra-cluster crossing costs. They report up to 10x speedup over optimised A* while staying within 1% of optimal. This is the standard non-learned hierarchical baseline [snippet] — [Near Optimal Hierarchical Path-Finding, papersdb UAlberta](https://papersdb.cs.ualberta.ca/~papersdb/view_publication.php?pub_id=585)
- **Learned multi-resolution traversability hierarchy (older, about 2021-22)**: Etemadi Idgahi & Huber train a CNN with stackable convolution kernels. It produces a hierarchy of *directional* traversability maps at decreasing resolution. The planner solves on the coarsest level and refines level by level (Dijkstra or A*). Reported planning-time gains differ between versions: 30% indoor / 66% outdoor (thesis abstract) versus 40% / 65% (paper version) [snippet]. Venue not verified — [paper PDF, NSF PAR](https://par.nsf.gov/servlets/purl/10388106); [UTA thesis record](https://uta-ir.tdl.org/uta-ir/handle/10106/29786)
- **Learned abstractions from predicted critical regions (older)**: Shah & Srivastava use a deep network to predict "critical regions" and build abstract states and actions from them. They report nearly 10x lower planning time than baselines on unseen environments. The setting is configuration-space motion planning, not grids [snippet]. Exact title, venue and year UNVERIFIED (the result surfaced via [par.nsf.gov 10342041](https://par.nsf.gov/servlets/purl/10342041) / [arXiv 2202.00907](https://arxiv.org/pdf/2202.00907v1); I did not confirm which link is which paper)
- **Promising-region prediction (older to 2023)**: CNNs predict a map of where the optimal path lies, and RRT* samples there. RPNN-RRT* reports 89.13% region-prediction accuracy [snippet] — [arXiv 2308.07974](https://ar5iv.labs.arxiv.org/html/2308.07974). Ma et al. note that predicted regions are often *disconnected* and then fail to join start and goal. They fix this by predicting edge-connectivity probabilities along x/y and up-weighting promising edges in the loss [snippet] — [arXiv 2112.08106](https://ar5iv.labs.arxiv.org/html/2112.08106)
- **Non-learned corridor refinement on region hierarchies (2026)**: HOPHY builds a three-layer hierarchy: semantic regions, connectivity-preserving coarse regions, and typed hyperedges for terrain, agent and weather. It is tested on real km-scale off-road maps. It reports 100% success, median cost deviation <0.01% from pixel A* (the oracle), and 79x less computation than pixel A* in a multi-robot allocation task. It was run on a Jackal over a 1.5 km mission. The page mentions **no learning or GNN**. arXiv 2609.20694, under submission to an IEEE journal [opened abstract] — [HOPHY](https://arxiv.org/abs/2609.20694)
- **SuReNav refinement stage**: the graph plan is refined with fine-grid A* over the relaxed regions plus free space. "Portal-based" refinement is optional. The paper does not describe it as a corridor of k-ring neighbours [opened] — [SuReNav arXiv 2602.06807](https://arxiv.org/html/2602.06807)
- **Learned corridor for A\* (non-peer-reviewed)**: an engrXiv preprint predicts a reduced search corridor before A* and adds a fallback for nodes missing from it. It appears to be coursework-level [snippet] — [engrXiv 7882](https://engrxiv.org/preprint/download/7882/12788/11075)
- Student theses on learned refinement in HPA*-style search: a KTU MSc on "Convolutional Hierarchical Path A* (CHPA*)" abstraction-layer errors, and a Universidad de Chile thesis that uses deep nets as heuristics for intra-submap A* refinement and reports fewer expansions. Neither was opened, so both are UNVERIFIED — [KTU](https://epubl.ktu.edu/object/elaba:168611987/168611987.pdf); [U. Chile](https://repositorioslatinoamericanos.uchile.cl/handle/2250/4032360)

### Inferences
- Supervision is consistently **oracle-path-derived** (cells or regions on the optimal path, or critical regions). RL is used mainly in hierarchical-RL subgoal work, which does not fit a static orbital-map planner. For PA-GNN, the natural label is "superpixel i intersects (or lies within d px of) the pixel-oracle path", computed per start/goal pair.
- The "disconnected predicted region" failure (Ma et al.) maps directly onto a learned corridor. A thresholded per-node corridor prediction can break connectivity, so the corridor should be built as (graph path) ∪ (learned additions), or with an edge-connectivity term, rather than from node scores alone.
- HOPHY reaches near-oracle cost with *no learning*. Together with PA-GNN's own 0.70 vs 0.715, this shows that a well-built non-learned hierarchy is a strong baseline. A learned corridor must win on corridor size, latency or CNN-map robustness, not on true-map success.

### Gaps
- No paper found trains a GNN on a superpixel graph to output a refinement corridor. This is absence of evidence from about 17 queries, not a citation crawl.
- Shah & Srivastava venue and year, and the Idgahi & Huber venue, are not verified.
- HOPHY's named abstraction baselines and its success definition were not visible on the abstract page.

---

## Q2. Learned heuristics and search guidance (TransPath, Neural A*, PHIL, focal maps): what speedups vs optimality are reported?

### Takeaway
The learned guidance methods for grid A* report about 2-4x fewer expansions at a cost overhead of under 1% (TransPath), or a 37-56% expansion cut with only 63-88% of paths exactly optimal (Neural A*). They target **speed, not success**. On a 512x512 tile, with pixel A* already confined to a corridor, little latency remains to win. This role is weak for PA-GNN unless onboard rover compute is the stated bottleneck, which is the MLNav argument.

### Cited Findings
- **TransPath** (Kirilenko, Andreychuk, Panov, Yakovlev; AAAI 2023): transformers predict (a) a *correction factor*, the ratio of instance-independent heuristic to perfect cost-to-go, and (b) a per-cell *path probability* used as a secondary heuristic in **Focal Search**, which keeps bounded-suboptimality guarantees. It reports up to 4x less A* effort and solution cost on average <0.3% above optimal, and says it beats weighted A* and learnable planners. Supervised from offline-computed perfect cost-to-go and paths [opened abstract] — [arXiv 2212.11730](https://arxiv.org/abs/2212.11730)
- **Neural A\*** (Yonetani, Taniai, Barekatain, Nishimura, Kanezaki; ICML 2021, older): a U-Net outputs a guidance map, and a differentiable A* is trained with loss L = ||C − P̄||₁/|V| between the closed list and the ground-truth path map. This penalises both missed path cells and excess expansions. Supervision is Dijkstra paths (synthetic) or human trajectories (raw images). Reported as Opt % / Exp % (expansion reduction vs A*) / Hmean: MP 87.7 / 40.1 / 52.0; Tiled MP 63.0 / 55.8 / 54.2; CSM 73.5 / 37.6 / 43.6. Against SAIL: 34.6 / 48.6 / 26.3 (MP), and against blackbox-differentiated A* (BB-A*): 62.7 / 42.0 / 42.1 (MP). Stated limits: unit-cost grids, memory growth with search steps (OOM on 16 GB with full gradients), about 35 h training on Tiled MP/CSM, and failure when several routes are equally good [opened] — [ar5iv 2009.07476](https://ar5iv.labs.arxiv.org/html/2009.07476)
- **PHIL** (Pándy, Qiu, Corso, Veličković, Ying, Leskovec, Liò; LoG 2022, PMLR 198, older): a GNN heuristic trained by imitation over search trajectories plus ground-truth shortest-path distances, backpropagating through search steps. It reports 58.5% fewer explored nodes on average vs state-of-the-art (the NeurIPS-workshop version reports 40.8%) and performance within 4.9% of an oracle in indoor drone planning [snippet] — [PMLR v198 pandy22a](https://proceedings.mlr.press/v198/pandy22a.html); [arXiv 2212.03978](https://arxiv.org/pdf/2212.03978)
- **SLOPE** (2024): learns a node's *distance from a possible optimal path*, not its cost-to-go, and prunes the open list with it. It builds on SAIL's map dataset [snippet] — [arXiv 2406.04935](https://arxiv.org/html/2406.04935v1)
- **Neural Weighted A\*** learns graph costs *and* heuristic weights with a differentiable anytime A*, which trades Dijkstra-like optimality against greedy speed [snippet] — [arXiv 2105.01480](https://arxiv.org/pdf/2105.01480)
- **Q\* search** (DeepCubeAQ line): returns cost-to-go for all successors in one call. It reports up to 129x faster and 1288x fewer generated nodes than A* on its domains [snippet] — [arXiv 2102.04518](https://arxiv.org/html/2102.04518)
- **MLNav** (Daftry, Abcouwer, Ono, Yue et al.; 2022, older): a learned heuristic ranks candidate paths so that the model-based ACE safety checker runs only on top-ranked ones. It reports about 10x fewer collision checks than ENav (the Perseverance onboard planner) on real Martian terrain, despite training only on synthetic terrains, and it solved terrains where ENav timed out. The Caltech record says it was accepted Feb 2022; journal name UNVERIFIED [snippet] — [arXiv 2203.04563](https://arxiv.org/pdf/2203.04563); [Caltech record](https://resolver.caltech.edu/CaltechAUTHORS:20220317-376217000)
- **Learned admissible heuristics** (2025): generalisation bounds for ReLU-network heuristics that depend on width and depth rather than graph size [snippet] — [arXiv 2509.22626](https://arxiv.org/html/2509.22626v2)

### Inferences
- The superpixel graph has about 200 nodes, so search cost at the coarse level is negligible. A learned coarse heuristic (PHIL-style) has nothing to accelerate.
- At the fine level, TransPath-style Focal Search with a learned path-probability map is the principled option that keeps a suboptimality bound. But PA-GNN's corridor already prunes the search, so the gain over "corridor + plain A*" is probably small. This hypothesis needs a measured expansions/latency number on the rover-class CPU before it is worth pursuing.
- Neural A*'s closed-list loss is useful as a *loss design* for corridor learning (Q4/R1): penalise both missed oracle-path regions and excess corridor area.

### Gaps
- No reported numbers were found for learned guidance *inside* a corridor of a hierarchical planner, which is the exact PA-GNN setting.
- The TransPath expansion numbers beyond "up to 4x" and its head-to-head with Neural A* were not visible on the abstract page.

---

## Q3. Differentiable / end-to-end planners on graphs; does training *through* the planner make GNNs beat local features? SuReNav details.

### Takeaway
Training through a combinatorial solver (blackbox differentiation, perturbed optimizers, differentiable A* or Floyd-Warshall) is mature. The headline Warcraft result compares it with *direct path prediction* (94% vs about 0% optimal paths at 30x30), **not** with per-node cost regression from true costs. So there is no evidence that path-level loss beats node-level supervision when good node labels exist. Path loss should help where the node label and the planning objective disagree, which is exactly the superpixel-mean vs border-crossing mismatch in PA-GNN. SuReNav trains its GNN this way, but on human demonstrations, and reports no node count or runtime.

### Cited Findings
- **Blackbox differentiation** (Vlastelica, Paulus, Musil, Martius, Rolínek; ICLR 2020 spotlight, older): the backward pass perturbs the solver input to w′ = ŵ + λ·∂L/∂y, runs the solver once more, and returns −(1/λ)(ŷ − y_λ), at one extra solver call per step, with λ ≈ 10-20. On the Warcraft shortest path task, the first five ResNet18 layers predict k×k vertex costs, Dijkstra plans on them, and the loss is the Hamming distance to the true path. With 10,000 training maps per size, the share of test paths with optimal cost is: blackbox 96.0 / 94.4 / 94.4 / 94.0% for k = 12/18/24/30. The ResNet18 baseline predicts the path *directly*: 23.0 / 0.7 / 0.0 / 0.0% test, against about 100% train, which is memorisation [opened] — [ar5iv 1912.02175](https://ar5iv.labs.arxiv.org/html/1912.02175); [arXiv abs](https://arxiv.org/abs/1912.02175)
- **Perturbed optimizers** (Berthet et al., NeurIPS 2020, older): stochastic perturbation makes any solver differentiable and never locally constant. Their shortest-path benchmark reuses Warcraft 12x12 [snippet] — [arXiv 2002.08676](https://arxiv.org/pdf/2002.08676)
- **DataSP** (Lahoud, Schaffernicht, Stork; UAI 2024, PMLR 244): a differentiable all-to-all shortest-path solver (smooth max/argmax over Floyd-Warshall) that learns neural, context-dependent edge costs from many *suboptimal* observed trajectories at once, with a max-entropy path distribution [snippet] — [PMLR v244 lahoud24a](https://proceedings.mlr.press/v244/lahoud24a.html); [arXiv 2405.04923](https://arxiv.org/abs/2405.04923v2)
- **SuReNav details** (Koh, Jung, Lee, Park; KAIST; arXiv 2602.06807v2). The venue is not stated on the arXiv page; the prior review gives ICRA 2026, which I could not reconfirm here [opened]:
  - Graph: SLIC regions over traversable space. Node features are the centroid plus a one-hot semantic label and start/goal indicators. Edges join adjacent regions whose boundary affinity exceeds τ.
  - GNN: GraphGPS-style layers (GatedGCN message passing + Transformer global attention). A shared MLP with softplus outputs a per-**node** relaxation cost, with free-space nodes masked to zero.
  - Training: end-to-end through a differentiable graph A* derived from GraphMP, using g_ext = g + Ψ_G. The loss is a weighted false-positive/false-negative relaxation loss against human-demonstrated relaxed regions, with per-sample weights by loss magnitude. The text says w_fn > w_fp is intended but uses 0.5/0.5, which is inconsistent.
  - Data: 34 OSM tiles of 1 km² (26/5/3 split), 1,240 training environments (620 static + 620 semi-static mouse-drawn demonstrations), and 300 simulated test environments.
  - Refinement: fine-grid A* over relaxed regions plus free space, with optional portal refinement.
  - **Not reported**: superpixels per map, runtime.
  - Results: human-likeness Fréchet 0.334 / relaxation IoU 0.416, vs D* Lite 0.429/0.223, COA* 0.701/0.271, and rule-based RCR 0.626/0.259. All methods except ViPlanner (51%) reach 100% success, so success is saturated. The real Spot tests are qualitative only.
  - [SuReNav](https://arxiv.org/html/2602.06807)
- **Neural A\* vs BB-A\***: on the same grids, the differentiable-A* encoder beats blackbox-differentiated A* on Opt (87.7 vs 62.7% on MP), so the choice of differentiation method matters [opened] — [ar5iv 2009.07476](https://ar5iv.labs.arxiv.org/html/2009.07476)

### Inferences
- **Hypothesis (not established):** the PA-GNN node GNN ties the MLP because the per-node label (superpixel hazard) is locally determined, and the CNN already computes it. A path-level loss changes the target to "costs that make the graph planner reproduce the pixel-oracle's route." That target depends on borders, neighbours and detours, so message passing has a reason to matter. The Warcraft evidence does *not* test this hypothesis, because its baseline is direct path regression, not node-cost regression. The decisive PA-GNN ablation is: same GNN, (a) node BCE on hazard labels vs (b) blackbox/perturbed loss on the oracle path, vs (c) MLP with (b). If (c) ties (b), the graph is still not earning its place.
- With about 200 nodes, Dijkstra/A* runs in well under a millisecond, so blackbox-backprop (2 solver calls per sample) is cheap. Implementation is small: the `blackbox-backprop` code is public (GitHub martius-lab, linked from the arXiv page).
- SuReNav saturates success and measures human-likeness. PA-GNN measures hazard-free success against a pixel oracle on a true map. The evaluation contrast is a legitimate point of difference, but it is not a methodological novelty.
- Training through the graph planner can only lift the *graph-only* planner (ceiling 0.41 with perfect edge costs on the true map). If the final system uses corridor refinement (0.70), path-loss gains at the graph level only matter insofar as they improve the corridor.

### Gaps
- I did not find a paper that directly compares path-level (through-solver) training against per-node supervised cost regression with *correct* node labels on the same graph. The predict-then-optimise literature (e.g., SPO+) may contain one, but it was not searched.
- SuReNav's node count, inference time and venue remain unverified here.
- GraphMP numbers were covered in the prior review and were not re-opened.

---

## Q4. Imitation of oracle paths as supervision for a graph model (which nodes/edges the optimal path crosses)

### Takeaway
"Supervise from the oracle path" is the dominant recipe: Neural A* closed-list vs path map, Vlastelica Hamming loss, SAIL/PHIL search-trajectory imitation, and the oracle-shortest-path explorer for collision checking. A known pitfall is distribution shift: supervision on the single optimal path gives no signal once the search has left it. DAgger-style or tree-aware oracles fix this. No paper found labels superpixel nodes or edges by whether a *pixel*-level oracle path crosses them.

### Cited Findings
- Neural A* supervises with path maps P̄ from Dijkstra or human trajectories, through a loss on the closed list [opened] — [ar5iv 2009.07476](https://ar5iv.labs.arxiv.org/html/2009.07476)
- Vlastelica et al. supervise with the k×k indicator of the true shortest path through a Hamming loss [opened] — [ar5iv 1912.02175](https://ar5iv.labs.arxiv.org/html/1912.02175)
- Reducing collision checking with GNNs (arXiv 2210.08864): naive supervision maximises scores on edges of the Dijkstra-optimal path, but "does not provide useful guidance when the search tree deviates from the ideal optimal path at inference time." Their fix explores randomly first and then has the oracle return the best path within the *built* tree [snippet]. Authors and venue UNVERIFIED — [arXiv 2210.08864](https://arxiv.org/pdf/2210.08864)
- PHIL imitates search trajectories plus ground-truth shortest-path distances [snippet] — [PMLR v198](https://proceedings.mlr.press/v198/pandy22a.html)
- STRoll (Bhardwaj et al., older): imitates MDP-solving oracles to choose the edge-evaluation order in lazy motion planning [snippet] — [UW PRL PDF](https://personalrobotics.cs.washington.edu/publications//bhardwaj2019stroll.pdf)
- SGNN/LSearch (arXiv 2508.02270, 2025): a GNN predicts pairwise distances and hop lengths and uses them for model-driven pruning in guided search [snippet] — [arXiv 2508.02270](https://arxiv.org/abs/2508.02270v1)
- SuReNav imitates *human* demonstrations, not an oracle [opened] — [SuReNav](https://arxiv.org/html/2602.06807)

### Inferences
- PA-GNN has an advantage most of these works lack: a **pixel oracle on the TRUE map**, so labels come for free for any start/goal pair. Two label types follow naturally. (i) Node-level corridor labels: superpixel ∩ dilated oracle path ≠ ∅. (ii) Edge-level crossing labels: the oracle path passes from region i to region j. Both are start/goal-conditioned, which is what makes them *non-local* and gives message passing a job. A plain MLP on per-node features without start/goal context cannot predict them. A start/goal-aware MLP (features plus distance-to-start/goal) is the fair ablation.
- Distribution-shift risk: if the corridor is built from the GNN's own graph path, train on corridors around *planned* paths too (DAgger-like), not only around the oracle path.
- Leakage check: the oracle is computed on the TRUE map. If any input feature is derived from DEM labels (e.g., the slope of the true DEM), the model learns the oracle trivially. Only CNN-derived and image-derived features are allowed at test time. Splits must be location-held-out, because oracle paths in overlapping tiles share structure.

### Gaps
- No paper found uses a pixel-level oracle to label a superpixel/region graph for learning. This is novel as a combination, but the novelty is modest as a method.
- No evidence was found on how much DAgger-style correction matters at about 200-node scale.

---

## Q5. Risk/uncertainty-aware graph planning where a learned model predicts edge traversal probabilities with uncertainty: is it publishable novelty?

### Takeaway
Planning on graphs with *probabilistic* edges is well established (RAGS in IJRR 2019, Canadian-Traveller formulations, probabilistic roadmaps at ICRA 2024, and Lamarre & Kelly for Mars in the prior review). Learned GNN edge probabilities appear in multi-robot topological RL (MARVEL). The specific combination is unclaimed in what I found: calibrated, MC-dropout-uncertain edge-crossing probabilities predicted by a GNN on an orbital-image superpixel graph and used in a chance-constrained or CVaR planner. But it is an integration contribution, and the edge-probability step must still beat a max-rule baseline.

### Cited Findings
- **RAGS** (Risk-Aware Graph Search; IJRR 38(2-3), 2019, older): plans over graphs with known edge-cost distributions, where adjacent edge costs are revealed before traversal. Field trials with low-flying UAVs used satellite imagery [snippet] — [IJRR DOI 10.1177/0278364918781009](https://journals.sagepub.com/doi/reader/10.1177/0278364918781009)
- **EPFL "On the Impact of Uncertainty for Path Planning"**: edges carry a traversability probability (e.g., from a learned classifier) revealed at the endpoint, a Canadian Traveller Problem. The study shows how strategy and uncertainty level affect performance [snippet]. Authors and venue UNVERIFIED — [EPFL infoscience 271870](https://infoscience.epfl.ch/record/271870/)
- **Sparse probabilistic roadmaps** (Veys, Stadler Kurtz, Roy; ICRA 2024): a heuristic for which probabilistic edges to keep so that low-expected-cost planning stays tractable [snippet] — [MIT CSAIL PDF](https://groups.csail.mit.edu/rrg/papers/veys_icra_24.pdf)
- **MARVEL** (arXiv 2411.16134, 2024): DRL + Graph Attention Networks for multi-robot navigation where edge traversability is unknown until reached. It argues that prior-probability methods need edge priors "rarely achievable" in practice [snippet] — [arXiv 2411.16134](https://arxiv.org/html/2411.16134v1)
- **Neural CVaR traversability costmaps** (2021, older): learns the distribution of traversability cost and plans on its CVaR, on legged robots in caves and subways. Grid-based, no GNN [snippet] — [arXiv 2107.11722](https://web3.arxiv.org/pdf/2107.11722)

### Inferences
- For PA-GNN, this role is most defensible as an *output layer* of the edge head: Way 2 in the prior review, plus MC dropout, temperature scaling and chance-constrained A*. It should not be a separate thesis pillar. The publishable piece is the empirical finding that *calibrated edge uncertainty reduces hazard-crossing rate at a given path-length overhead*. It needs reliability diagrams on held-out locations.
- MC Dropout must keep BatchNorm in eval mode, and temperature must be fit on val only. These are both on the project checklist.
- Risk-aware planning helps when uncertainty is informative about error. With about 10% label noise and one inverted-ranking location (Polar AUROC 0.325), calibration may be location-dependent, so report per location.

### Gaps
- I found no GNN-on-region-graph planner with calibrated edge probabilities for planetary terrain, but the search was not exhaustive and no citation crawl of Lamarre & Kelly was done.
- The RAGS authors and the EPFL paper details were not opened.

---

## Q6. Candidate roles for the GNN in THIS pipeline: baseline to beat, evidence, effort (own assessment)

### Takeaway
The role with the best mix of "the graph has a real job", "beatable baseline" and "low effort" is **R1, a learned corridor (start/goal-conditioned region selection) supervised from pixel-oracle paths**. Its best version is trained with a Neural-A*-style area-vs-miss loss or through the planner (R2). Its honest headroom on the TRUE map is small: 0.70 → 0.715. Its value must therefore be shown as (a) **smaller corridors and lower latency at equal success**, and (b) **higher success on the CNN map**, where pixel A* on the CNN map is the real baseline and has not yet been measured. Speed-only roles (R3) and coarse heuristics (R6) are weak. Risk-aware edge probabilities (R4) are a good add-on, not a core.

### Cited Findings
(Evidence pointers for each role. Everything outside these bullets in Q6 is my own assessment.)
- On-path probability maps cut expansions with <0.3% cost overhead under Focal Search, which supports learned "where the path goes" predictions — [TransPath](https://arxiv.org/abs/2212.11730)
- A closed-list-vs-path L1 loss jointly penalises misses and excess search — [Neural A*](https://ar5iv.labs.arxiv.org/html/2009.07476)
- Training costs through a solver generalises where direct path prediction memorises — [Vlastelica et al.](https://ar5iv.labs.arxiv.org/html/1912.02175)
- Predicted regions are prone to disconnection, and edge-connectivity prediction fixes it — [Ma et al.](https://ar5iv.labs.arxiv.org/html/2112.08106)
- Non-learned region hierarchies already reach <0.01% cost deviation from pixel A* — [HOPHY](https://arxiv.org/abs/2609.20694)
- A learned ranker that only reorders candidates for a safety checker gave 10x fewer checks on Mars data — [MLNav](https://arxiv.org/pdf/2203.04563)
- The closest system competitor uses node costs trained through differentiable graph A* on human demonstrations — [SuReNav](https://arxiv.org/html/2602.06807)

### Inferences (role-by-role; all are my hypotheses, not results)

**R1. Learned corridor / region selection (recommended core).**
- *Job*: given the tile graph, start and goal, predict per superpixel P(region within d px of the pixel-oracle path). Build the corridor as graph-A* path ∪ {nodes with p > θ}, made connected. Then run pixel A* inside it.
- *Why a GNN can beat an MLP here*: the label depends on start/goal and on global detours, so it is non-local. That is the property hazard labels lack.
- *Baselines*: (i) graph path + k-ring for k = 0, 1, 2; (ii) a CNN-risk-thresholded corridor; (iii) pixel A* on the CNN map (full tile); (iv) a start/goal-aware MLP with the same labels; (v) a non-learned "widen where the max-rule edge cost is high" corridor.
- *Metric*: Pareto curve of hazard-free success vs corridor area or expansions or latency, on CNN-map inputs, scored against the TRUE map. Use location-held-out evaluation with seeds and CIs.
- *Evidence it can work*: TransPath path-probability, promising-region nets, Neural A* loss.
- *Risk*: the 1-ring corridor is already at 0.70 of 0.715 on the true map, so a reviewer will say there is "no headroom". The paper then lives or dies on the CNN-map and efficiency numbers.
- *Effort*: low to moderate. Labels come from the existing oracle. The model is a GATv2 node head plus start/goal features. About 1-2 weeks.

**R2. Train node/edge costs through the graph planner (path-level loss).**
- *Job*: the same GNN outputs costs, and blackbox/perturbed gradients through graph Dijkstra/A* target the oracle path's region sequence.
- *Baselines*: node-BCE GNN; max-rule edge costs; MLP + the same path loss.
- *Evidence*: Warcraft (but against direct path regression only); SuReNav and GraphMP use differentiable graph A*.
- *Ceiling*: the graph-only planner tops out near 0.41 on the true map, so this matters mainly as the *training signal for R1's corridor*, not as a standalone planner.
- *Effort*: low (public code, about 200-node solver).
- *Novelty*: a combination, not a method.

**R3. Learned guidance for pixel A* inside the corridor (TransPath/Neural A*-style).**
- *Baseline*: corridor + plain A*, and weighted A*.
- *Expected gain*: latency only. The corridor already removes most of the search.
- *Novelty*: low.
- *Effort*: moderate to high (training a U-Net/transformer guidance model).
- *Verdict*: not recommended unless onboard-CPU latency is a stated contribution.

**R4. Edge-crossing probability with uncertainty → risk-aware graph search + corridor.**
- *Baselines*: the max-rule on the CNN map with the same chance constraint; mean-only edge cost.
- *Evidence*: RAGS, probabilistic roadmaps, Lamarre & Kelly (prior review).
- *Novelty*: moderate as integration on Mars orbital data.
- *Effort*: moderate (MC dropout, calibration, chance-constrained A*).
- *Verdict*: good as the uncertainty chapter on top of R1/edge head, not as the core.

**R5. Learned adaptive abstraction (predict where the superpixel graph will lose path quality, and re-split those regions).**
- *Baseline*: the current risk-allocated SLIC budget.
- *Evidence*: Shah & Srivastava critical regions; Idgahi & Huber learned hierarchies.
- *Novelty*: moderately high (learned abstraction-regret prediction).
- *Effort*: high. It needs re-segmentation in the loop. There is also a risk of over-engineering against the author's constraint.

**R6. Learned coarse heuristic (PHIL-style).**
- About 200 nodes means nothing to accelerate. Not recommended.

**Cross-cutting.**
- Every role must also report pixel A* on the CNN map. It is the natural non-hierarchical upper baseline for any map-limited planner, and it is missing from the current numbers.
- If a GNN-based corridor cannot beat a start/goal-aware MLP *and* the k-ring corridor on the success-vs-area curve, the honest conclusion is that the graph's value is as a planning *abstraction*, not as a learned model.

### Gaps
- Pixel A* on the CNN map and corridor + pixel A* on the CNN map have not been measured. Without them, R1's headroom cannot be estimated.
- No literature number exists for learned corridor selection inside a superpixel hierarchical planner, so all effort and success estimates above are judgement.
- Papers citing SuReNav, GraphMP, TransPath and HOPHY were not crawled. That is the most likely place for a 2026 scoop on "learned corridor on region graphs", and it should be checked on Semantic Scholar before submission.
