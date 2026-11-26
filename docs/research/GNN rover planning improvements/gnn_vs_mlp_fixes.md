# Why the superpixel GNN ties an MLP on a CNN hazard map, and which minimal fixes are evidenced

Scope note. This extends `docs/research/GNN_directions_prior_work.md`. That file already covers: Correct & Smooth (C&S) as a strong MLP+propagation baseline, Graph-MLP, Zhu et al. NeurIPS 2020 on heterophily, dense-CRF / Graph-FCN / GloRe gains on strong CNNs (+1.3 to +1.8 mIoU), deep-feature pooling per superpixel (Graph-FCN, GR-GCN, MarsMapNet), and the edge-cost "Way 2" direction (SuReNav, GraphMP, Endo et al.). Those are not repeated here except where a new point depends on them. Everything below was opened in this session unless marked otherwise. "Project hypothesis" = my inference about PA-GNN, not a published finding.

Search budget: about 22 search/fetch calls. No citation-graph crawl.

## Q1. When does message passing add information over node features? (homophily, feature informativeness, graph-less baselines, oversmoothing, over-squashing)

### Takeaway
The literature agrees that a GNN only beats a node-wise model when the neighbourhood carries class information that the node's own features do not already carry, and when that neighbourhood signal differs between classes. Homophily itself is neither necessary nor sufficient. MLPs that see the graph only during training (GLNN) usually match GNNs, so a tie with an MLP is the expected result when own-features are already very informative.

### Cited Findings
- **Homophily is not the condition; distinguishable neighbour distributions are.** Ma, Liu, Shah, Tang show a GCN does well on heterophilous graphs when nodes of the same class share a roughly fixed neighbour distribution and different classes have distinguishable ones. In their 2-class CSBM theorem, GCN-aggregated features are more separable than raw features only when degree exceeds ((p+q)/(p-q))². When p = q, "the GCN operation cannot help any nodes at all". Randomly added cross-label edges act as noise and "constantly decrease the performance". On real data, GCN loses to MLP where "intra-class and inter-class similarities are almost equivalent" (Actor; also Cornell/Wisconsin/Texas) — [Is Homophily a Necessity for Graph Neural Networks?, arXiv:2106.06134](https://arxiv.org/abs/2106.06134); details from [ar5iv full text](https://ar5iv.labs.arxiv.org/html/2106.06134). Venue: the arXiv page lists none; I believe it is ICLR 2022, but this is UNVERIFIED from what I opened.
- **Label informativeness (LI) predicts GNN gains better than homophily.** Platonov, Kuznedelev, Babenko, Prokhorenkova propose *adjusted homophily* and *label informativeness* (how much a neighbour's label tells you about a node's label). They report that LI agrees with GNN performance better than homophily measures do — [Characterizing Graph Datasets for Node Classification: Homophily-Heterophily Dichotomy and Beyond, arXiv:2209.06177](https://arxiv.org/abs/2209.06177). Venue: arXiv page lists none. I believe NeurIPS 2023, UNVERIFIED.
- **Benchmarks that "showed" GNNs failing were partly leaky.** Squirrel and Chameleon contain many duplicate nodes, which cause train-test leakage. On cleaner heterophilous graphs, standard GNNs "almost always" outperform specialised heterophily models — [Platonov et al., A critical look at the evaluation of GNNs under heterophily, arXiv:2302.11640](https://arxiv.org/abs/2302.11640). Venue on arXiv page: none (I believe ICLR 2023, UNVERIFIED). Relevance: duplicated or near-duplicated nodes across splits inflate apparent results. Overlapping or neighbouring tiles are the image analogue.
- **Graph-less MLPs match GNNs once given the graph's signal at training time.** GLNN (distilling a GNN into an MLP) improves stand-alone MLP accuracy by 12.36% on average over 7 datasets and matches GNN accuracy on 6 of 7, while inferring 146x–273x faster — [Zhang, Liu, Sun, Shah, Graph-less Neural Networks, arXiv:2110.08727](https://arxiv.org/abs/2110.08727). Venue: the arXiv page lists none (I believe ICLR 2022, UNVERIFIED).
- **A simple MLP-style model is state of the art on large non-homophilous graphs.** LINKX is described as "a strong simple method" and reported to achieve state-of-the-art results against GNNs on new non-homophilous datasets. It is a NeurIPS 2021 paper — [Lim et al., Large Scale Learning on Non-Homophilous Graphs, arXiv:2110.14446](https://arxiv.org/abs/2110.14446). (The abstract does not describe the architecture. From memory, LINKX is separate MLPs on features and adjacency rows, then a concatenation MLP. UNVERIFIED from the opened page.)
- **Oversmoothing: fixing it is necessary but not sufficient.** Rusch, Bronstein and Mishra define oversmoothing as the exponential convergence of node-similarity measures. They conclude that mitigating it is "necessary but not sufficient" for deep GNNs that perform well — [A Survey on Oversmoothing in GNNs, arXiv:2303.10993](https://arxiv.org/abs/2303.10993).
- **Over-squashing comes from bottlenecks: negatively curved edges.** Topping et al. prove negatively curved edges are responsible for over-squashing and propose curvature-based rewiring. The paper is ICLR 2022 (Outstanding Paper honourable mention) — [Understanding over-squashing and bottlenecks on graphs via curvature, arXiv:2111.14522](https://arxiv.org/abs/2111.14522).

### Inferences
- *Project hypothesis.* The node feature "mean CNN hazard probability" is close to an unbiased estimate of the target itself: the target is the fraction of hazardous pixels ≥ 0.5. So the own-feature information is already near the ceiling (AUROC 0.9208). The quantity that decides whether message passing can help is the *conditional* informativeness of the neighbourhood, I(y_i ; N(i) | x_i), not homophily or LI on its own. Strong spatial autocorrelation of hazard can coexist with near-zero conditional information. If x_i already reflects the CNN's receptive field (hundreds of pixels, larger than a superpixel), the neighbours' means are largely redundant with x_i.
- *Project hypothesis.* KNN edges in **feature space** pick neighbours that look like the node. That pushes the neighbour feature distribution towards "the same as mine", so it adds little beyond x_i. In Ma et al.'s terms, it makes the neighbour distributions of the two classes less distinguishable, conditional on x_i. Region-adjacency edges carry *spatial* context, which is the only kind the CNN might have missed. This predicts that RAG-only edges ≥ KNN edges for any MP gain. It has to be measured.
- *Project hypothesis.* A layer-2 embedding cosine similarity of ~0.997 means oversmoothing is real. But Rusch et al. predict that removing it only brings the GNN back to the MLP level, which is exactly what was observed ("anti-oversmoothing helped to level"). It cannot create information the graph does not contain.
- Over-squashing is unlikely to matter on ~200-node graphs with 2-layer models. The receptive field is 2 hops, and the targets are local. I would not spend effort on rewiring.

### Gaps
- I found no paper that measures *conditional* label informativeness (given node features) as a predictor of GNN-minus-MLP gain. This is a measurable gap. The proposed diagnostic in Q8 uses it, but I cannot cite precedent for that exact metric.
- I did not verify ICLR/NeurIPS venues of Ma et al., GLNN, or the Platonov papers on OpenReview.

## Q2. Stacking leakage: in-sample first-stage predictions as second-stage features

### Takeaway
It has been established since Breiman (1996) and Wolpert (1992) that a second-stage learner must be trained on held-out ("level-one", out-of-fold) predictions of the first stage. Double/debiased ML formalises the same idea as cross-fitting. The project's train/val gap in CNN quality (per-location AUROC 0.85 vs 0.72) is a textbook instance. I found no GNN-on-CNN segmentation-refinement paper that explicitly discusses OOF features.

### Cited Findings
- **Breiman, "Stacked Regressions"** (Machine Learning 24:49–64, 1996, doi:10.1007/BF00117832). Level-one data are each base model's predictions for observation n, made with n left out. Combination weights come from these cross-validated predictions via non-negative least squares. 10-fold CV level-one data were *more effective* than leave-one-out, despite being cheaper — [Breiman tech report PDF](https://stat.berkeley.edu/sites/default/files/tech-reports/367.pdf); [mlanthology record](https://mlanthology.org/mlj/1996/breiman1996mlj-stacked). (Content taken from the search summary of these pages; I did not read the PDF in full.)
- **Ting & Witten, "Issues in Stacked Generalization"** (JAIR 1999). The non-negativity constraint is what keeps stacking from doing worse than the single best predictor — [arXiv:1105.5466](https://arxiv.org/pdf/1105.5466) (via search summary; not opened in full).
- **Wolpert (1992), "Stacked generalization", Neural Networks 5(2):241–259** is the origin, as cited by Breiman per the search summary. NOT OPENED; metadata from memory, so treat page and issue numbers as UNVERIFIED.
- **Cross-fitting (Chernozhukov et al., DML).** They use "K-fold sample splitting, which we call cross-fitting" to avoid overfitting bias when ML nuisance predictions feed a second-stage estimator — [Double/Debiased Machine Learning for Treatment and Causal Parameters, arXiv:1608.00060](https://arxiv.org/abs/1608.00060). The page lists no journal; it is published in *The Econometrics Journal* (2018), UNVERIFIED from the page.
- Practitioner descriptions of the failure mode say a meta-learner fed in-sample base predictions "learns to trust models exactly where they memorized the data". These are secondary, non-peer-reviewed sources found in search (e.g. [metricgate stacking docs](https://metricgate.com/docs/model-stacking/), [nirs4all MetaModel docs](https://nirs4all.readthedocs.io/en/stable/_modules/nirs4all/operators/models/meta.html)), so use them as illustration only.
- **A related GNN refinement design sidesteps the issue by training on the test volume's own confident CNN predictions.** Soberanis-Mukul, Navab and Albarqouni (MIDL 2020) train the GCN per test volume. They use pseudo-labels from low-uncertainty CNN voxels and use no ground truth — [Uncertainty-based GCNs for Organ Segmentation Refinement, PMLR v121](https://proceedings.mlr.press/v121/soberanis-mukul20a.html); details from [ar5iv 1906.02191](https://ar5iv.labs.arxiv.org/html/1906.02191).

### Inferences
- *Project hypothesis (strongly supported by the stacking literature, not yet measured).* On TRAIN tiles, the in-sample CNN mean probability is close to the label. A GNN or MLP trained there learns "copy x_i, ignore neighbours". The optimiser reaches that solution fast, which is consistent with 8/18 models picking a best epoch ≤ 8. At validation, x_i is noisier (0.72 vs 0.85 per-location AUROC). That is exactly where neighbour context would help, but the model never learned to use it. The tie with the MLP is therefore partly caused by this leakage and is not a fair test of message passing.
- OOF design details that matter. (a) Fold by **location or spatial block**, not by random tile, so that overlapping or neighbouring tiles don't leak, as with the Platonov duplicate issue. (b) At test time, Breiman refits base models on all data. A distribution mismatch then remains, because a full-train CNN on test tiles behaves like an OOF CNN only if the fold models are similar. Report both "full-train CNN at test" and "average of K fold-CNNs at test". (c) Temperature and calibration for the CNN must also be cross-fitted, or fit on val only.
- Expected effect of OOF: it lowers the apparent train fit of the second stage and makes the train-time x_i as noisy as at test. That is the precondition for the GNN to learn to weight neighbours. It does **not** guarantee that the GNN beats the MLP. If conditional neighbour information is low (Q1), OOF will make both drop or rise together.

### Gaps
- I found no published GNN-on-CNN segmentation or superpixel refinement paper that compares in-sample vs OOF CNN features. This is plausibly a genuine methodological contribution for the thesis, but the absence comes from ~2 searches and is not exhaustive.
- No quantitative "how much in-sample stacking hurts" number from a peer-reviewed source was opened. Breiman's 10-fold vs LOO comparison is the closest.

## Q3. GNN/graph refinement of CNN segmentation: when it helps, by how much, and with what inputs

### Takeaway
Graph or CRF refinement on top of a strong CNN gives small gains, typically +0.5 to +2 Dice or mIoU. Gains are larger in low-data regimes, and the graph models that win use more than just the CNN probability: intensity, uncertainty, or deep features. CRF-as-RNN shows that end-to-end training is one way to make refinement matter.

### Cited Findings
- **Uncertainty-based GCN refinement (MIDL 2020).** Node features = intensity, MC-dropout mean probability (T=20), entropy. Edges = 6-neighbourhood + 16 random nodes, weighted by probability, intensity and spatial Gaussian terms. Dice: pancreas U-Net 76.9 → CRF 77.2 → GCN 77.8; spleen 93.2 → 93.4 → 95.1. In low-data settings: pancreas-10 52.10 → 54.50; spleen-9 78.80 → 81.15 — [ar5iv 1906.02191](https://ar5iv.labs.arxiv.org/html/1906.02191); [PMLR v121](https://proceedings.mlr.press/v121/soberanis-mukul20a.html). Gains are about +0.9 to +2.4 Dice over the CNN.
- **CRF-as-RNN** casts dense-CRF mean-field inference as an RNN and trains it jointly with the CNN, which removes offline post-processing. The abstract claims "top results" on PASCAL VOC 2012, with no numbers on the abstract page. ICCV 2015 — [Zheng et al., arXiv:1502.03240](https://arxiv.org/abs/1502.03240).
- Already in the prior review: dense CRF +1.34 mIoU on DeepLab v2, Graph-FCN +1.34 mIoU, GloRe +1.8 mIoU, and GloRe's gain shrinking as the backbone gets stronger (see `docs/research/GNN_directions_prior_work.md`).

### Inferences
- The consistent pattern is: strong CNN → small graph gain. Gains concentrate where the CNN is uncertain (Soberanis-Mukul build the whole method around uncertainty) or data are scarce. For PA-GNN, this suggests reporting gains **on uncertain or val-hard nodes**, such as nodes with mean probability in [0.3, 0.7], high MC entropy, or the worst locations. Reporting only global AUROC dilutes any gain over the ~90% of nodes the CNN already gets right.
- *Project hypothesis.* Feeding CNN deep features is not obviously the key. The MIDL paper wins with just 3 scalar features, but uses **uncertainty** as a feature and **test-time self-training**. Adding MC-dropout entropy / variance of the CNN per superpixel as a node feature is cheap and directly evidenced. The prior review predicted deep-feature pooling helps the MLP as much as the GNN.
- Test-time per-tile training on confident pseudo-labels is a neat inductive analogue to C&S's "Correct" step. C&S needs labelled nodes in the same graph, and PA-GNN's test tiles have none. Only C&S's "Smooth" step, or the pseudo-label variant, applies inductively.

### Gaps
- No remote-sensing superpixel-GNN refinement paper was opened in this session, beyond those in the prior review. No quantitative evidence was found that isolates "deep features vs probabilities" as GNN inputs while holding everything else fixed.
- CRF-as-RNN's PASCAL numbers were not read.

## Q4. Targets that require context: where GNNs (and long-range models) win

### Takeaway
MP models clearly win when the target is defined by relations, such as long-range interactions, contacts, or connectivity. The node-level "≥ 50% of my own pixels hazardous" target is, by construction, local and self-contained. That is the worst case for message passing.

### Cited Findings
- LRGB was built because MPNNs with positional features already beat Transformers on most older benchmarks. It introduces 5 datasets "requiring LRI reasoning", including the superpixel datasets PascalVOC-SP and COCO-SP. There, long-range-capable models "perform significantly better" — [Dwivedi et al., Long Range Graph Benchmark, NeurIPS 2022 D&B, arXiv:2206.08164](https://arxiv.org/abs/2206.08164).
- That gap was later shown to be largely a tuning artefact: on several LRGB datasets the Transformer-vs-MPNN gap "completely vanishes after basic hyperparameter optimization". The re-assessment also flags missing feature normalisation on LRGB's *vision* (superpixel) datasets — [Tönshoff et al., Where Did the Gap Go?, arXiv:2309.00367](https://arxiv.org/abs/2309.00367) (venue not listed on the page).
- Ma et al.'s theorem (Q1) implies a GNN wins exactly when the neighbourhood distribution separates classes beyond own features — [arXiv:2106.06134](https://arxiv.org/abs/2106.06134).

### Inferences
- *Project hypothesis.* Relational targets that are natural for rover planning, and where x_i alone is provably insufficient, include: (a) **edge/crossing hazard**, meaning hazard along the shared border of two superpixels (this is "Way 2" in the prior review); (b) **boundary nodes**, i.e. whether a node touches a hazardous region; (c) **slope between neighbour centroids** from coarse elevation; (d) **reachability or traversability-to-goal**. These give MP a job by construction. The thesis can then show "MP helps when the target is relational, and ties when it is local". That is a clean, honest finding.
- Positional encodings (Laplacian/random-walk PE) matter for global or structural targets. For local hazard targets on 200 nodes they are unlikely to help, and they have no direct evidence here.

### Gaps
- I found no paper that evaluates GNNs on *rover* crossing/boundary targets defined from superpixels (consistent with the prior review's novelty finding).

## Q5. Graph transformers / GraphGPS on ~200-node graphs: worth it?

### Takeaway
Probably not. GraphGPS is feasible at this size, but two careful re-assessments show tuned classic GNNs match or beat graph transformers. With a node-local target and an MLP tie, a GT adds cost and reviewer suspicion, not information.

### Cited Findings
- GraphGPS = positional/structural encoding + local MPNN + global attention. Its linear complexity is achieved by decoupling local and global parts. Earlier GTs were "limited to graphs of a few hundred nodes", so ~200 nodes is fine even for full attention. It is a NeurIPS 2022 paper — [Rampášek et al., arXiv:2205.12454](https://arxiv.org/abs/2205.12454).
- With slight tuning, classic GCN/GAT/GraphSAGE match or exceed recent GTs on 17 of 18 node-classification datasets. The paper ablates normalisation, dropout, residuals and depth (the abstract does not say which matters most). NeurIPS 2024 — [Luo, Shi, Wu, Classic GNNs are Strong Baselines, arXiv:2406.08993](https://arxiv.org/abs/2406.08993).
- The LRGB GT advantage largely vanishes with tuning — [Tönshoff et al., arXiv:2309.00367](https://arxiv.org/abs/2309.00367).
- SuReNav already uses GraphGPS on SLIC graphs (see the prior review), so using a GT gives no novelty.

### Inferences
- Global attention on 200 nodes is cheap: 200² = 40k scores per head. Rover-side latency is unlikely to be the blocker. The blocker is that it does not address the actual cause (no conditional information, leaky features).

### Gaps
- No small-graph (≤ 500 nodes), image-superpixel, node-local benchmark comparing GT vs MPNN vs MLP was found.

## Q6. GNN calibration and uncertainty (relevant to planner costs)

### Takeaway
GNNs tend to be *under*-confident, the opposite of CNNs. Topology-aware post-hoc calibrators (CaGCN, GATS) beat global temperature scaling on graph benchmarks. For PA-GNN, calibration must be fit on validation or OOF data only, and must be reported per location.

### Cited Findings
- "GNNs are under-confident." CaGCN is a topology-aware, order-preserving post-hoc calibration GNN, motivated by confidence being homophilous over the graph. NeurIPS 2021 — [Wang, Liu, Shi, Yang, Be Confident!, arXiv:2109.14285](https://arxiv.org/abs/2109.14285). The abstract gives no ECE numbers.
- GATS identifies five factors in GNN miscalibration: general under-confidence, diversity of nodewise predictive distributions, distance to training nodes, relative confidence level, and neighbourhood similarity. It learns a per-node temperature with attention, accuracy-preserving, and reports state-of-the-art calibration across backbones. NeurIPS 2022 — [Hsu, Shen, Tomani, Cremers, What Makes Graph Neural Networks Miscalibrated?](https://papers.neurips.cc/paper_files/paper/2022/file/5975754c7650dfee0682e06e1fec0522-Paper-Conference.pdf); code: [hans66hsu/GATS](https://github.com/hans66hsu/GATS). (Details from the search summary of the NeurIPS page; I did not read the PDF.)

### Inferences
- *Project hypothesis.* Stacking an over-confident in-sample CNN feature under a GNN will make the GNN look confident on train and miscalibrated on val. This is another reason for OOF features. GATS's "distance to training nodes" factor is transductive. In PA-GNN's inductive per-tile setting, the analogue is "distance to training locations" (domain shift), so calibrate and report per location.
- For planning, the cost should use calibrated probabilities. A global temperature fitted on val is the minimal baseline. CaGCN/GATS are optional upgrades, worth adding only if the reliability diagrams show neighbourhood-dependent miscalibration.

### Gaps
- No evidence found for MC-dropout + temperature scaling interactions specifically in GNNs (BatchNorm-in-eval issues are an engineering checklist item, not literature-backed here).

## Q7. Ranked minimal fixes (evidence and expected effect)

### Takeaway
Fix the experiment before the model. OOF features and a context-requiring target are the two changes with both evidence and a mechanism that applies here. Architecture changes (GT, rewiring, deeper anti-oversmoothing) have the weakest case.

### Cited Findings
(Evidence per item; ranking and expected effects are my judgment.)
1. **Cross-fitted (OOF) CNN features for the GNN train set, folded by location or spatial block.** Evidence: [Breiman 1996](https://stat.berkeley.edu/sites/default/files/tech-reports/367.pdf), [Chernozhukov et al.](https://arxiv.org/abs/1608.00060). Already in progress.
2. **Spatial (RAG / touching) edges instead of, or ablated against, feature-KNN edges.** Evidence that uninformative or random edges are noise: [Ma et al.](https://ar5iv.labs.arxiv.org/html/2106.06134). Evidence that LI tracks GNN gain: [Platonov et al. 2209.06177](https://arxiv.org/abs/2209.06177).
3. **Add CNN uncertainty (MC-dropout entropy/variance) and tail statistics per superpixel as node features.** Evidence: the uncertainty-feature GCN gives +0.9 to +2.4 Dice ([Soberanis-Mukul et al.](https://ar5iv.labs.arxiv.org/html/1906.02191)).
4. **Strong graph-light baselines in every table: MLP, MLP + C&S-Smooth / label propagation, GLNN-style distilled MLP.** Evidence: [GLNN](https://arxiv.org/abs/2110.08727), C&S (prior review).
5. **A relational target (edge/crossing or boundary hazard) alongside the node target.** Evidence: the LRI motivation of [LRGB](https://arxiv.org/abs/2206.08164); [Ma et al.](https://arxiv.org/abs/2106.06134) theory.
6. **Standard tuning of shallow GNNs (dropout, normalisation, residuals, 1–2 layers) instead of new architectures.** Evidence: [Luo et al.](https://arxiv.org/abs/2406.08993), [Tönshoff et al.](https://arxiv.org/abs/2309.00367).
7. **Post-hoc calibration on val (global T; CaGCN/GATS only if needed).** Evidence: [CaGCN](https://arxiv.org/abs/2109.14285), [GATS](https://papers.neurips.cc/paper_files/paper/2022/file/5975754c7650dfee0682e06e1fec0522-Paper-Conference.pdf).
8. Lowest priority: GraphGPS / positional encodings / curvature rewiring. Evidence that the gains vanish with tuning, and that over-squashing is a long-range phenomenon: [Tönshoff](https://arxiv.org/abs/2309.00367), [Topping](https://arxiv.org/abs/2111.14522).

### Inferences
- Expected effects (judgment, not measurements):
  - Item 1 changes whether the GNN *can* learn to use neighbours. It may lower in-sample-trained scores while raising val/test. Most likely outcome: both MLP and GNN improve slightly on val, with the gap between them still small at node level.
  - Item 2 is the cheapest test of whether spatial context exists. Expect ±0.005 AUROC at node level.
  - Item 3 is likely +0.002 to +0.01 node AUROC, helping MLP and GNN alike.
  - Item 5 is the only item where a clear GNN > MLP margin is predicted by theory.
  - Item 6 is a hygiene item, expected to give ≤ 0.005.
  - Item 7 doesn't change AUROC but matters for planning costs.
- A safe, novel framing for RA-L: "message passing over a CNN hazard map is redundant for local node targets (shown with an OOF-controlled, conditional-informativeness diagnostic) but necessary for crossing hazards". This is honest, and it turns the negative result into evidence.

### Gaps
- No source gives quantitative expected gains for OOF stacking in a GNN-on-CNN setting. The effect sizes above are guesses and must not appear in the thesis as results.

## Q8. Diagnostic experiment design: can message passing help here at all?

### Takeaway
Run a small factorial with a positive control and an information-ceiling test before any more architecture work. Factors: feature regime (in-sample vs OOF) × model (MLP / GNN on RAG / GNN on KNN / GNN on degree-preserving shuffled edges) × target (node-local vs relational). Then measure the conditional information the neighbourhood actually holds.

### Cited Findings
- The rationale for the shuffled-edge control is that random cross-label edges act as noise, and that GCN gains depend on neighbour-distribution separability — [Ma et al.](https://ar5iv.labs.arxiv.org/html/2106.06134).
- The rationale for an LI / adjusted-homophily measurement on each edge set — [Platonov et al. 2209.06177](https://arxiv.org/abs/2209.06177).
- The rationale for spatial-block splits and duplicate checking is that leakage from duplicate nodes changed conclusions on heterophily benchmarks — [Platonov et al. 2302.11640](https://arxiv.org/abs/2302.11640).
- The rationale for tuning parity across models — [Luo et al.](https://arxiv.org/abs/2406.08993), [Tönshoff et al.](https://arxiv.org/abs/2309.00367).

### Inferences
Proposed protocol. This is my design, not taken from a paper.
1. **Information ceiling (cheapest, run first, no GNN).** On val nodes, fit a logistic regression with location-grouped CV for each of these:
   - (a) x_i only;
   - (b) x_i + mean/max of neighbours' x over the RAG neighbours (SIGN-style precomputed aggregation);
   - (c) the same over KNN neighbours;
   - (d) x_i + **true neighbour labels** (an oracle upper bound on what neighbourhood labels could add);
   - (e) x_i + neighbour labels on shuffled edges.
   Report Δ AUROC vs (a) with location-cluster bootstrap 95% CIs. If (d) − (a) is ≈ 0, no node-level GNN can beat the MLP, so stop node-level GNN work. If (b) > (a), MP has usable signal. Also compute LI and adjusted homophily for RAG vs KNN.
2. **Feature-degradation curve.** Corrupt x_i by adding noise to the CNN-mean feature, or masking it on a random p ∈ {0, 0.25, 0.5, 0.75} of nodes, at train and test. Plot GNN − MLP AUROC vs p. If neighbours carry information, the gap must grow with p. A flat curve means the graph is uninformative. This also mimics the val-time CNN degradation.
3. **Leakage factorial.** In-sample vs OOF features × {MLP, GNN-RAG, GNN-KNN, GNN-shuffled}. Use ≥ 5 seeds (3 is thin), location-held-out test, a paired comparison per tile, and a cluster bootstrap over locations. Report the best-epoch distribution too. An early best epoch under in-sample features that shifts later under OOF supports the leakage explanation.
4. **Positive control.** Use a relational target where x_i is insufficient by construction, e.g. "crossing hazard on the shared border" or "node touches a hazardous node". If the GNN does not beat the MLP there, the GNN implementation or training is at fault (bug, oversmoothing, normalisation), not the data. This separates "MP can't help" from "our MP is broken".
5. **Stratified reporting.** Report Δ on uncertain nodes (CNN-mean probability in [0.3, 0.7] or top-20% MC entropy) and on the worst locations (incl. Polar). Use AUPRC and recall at a fixed false-safe rate as well as AUROC. Pre-register thresholds, and do not change them after seeing results.
6. **Confounders to state.** ~10% label noise and the 15 px misalignment cap the attainable AUROC. Seven locations limit CI width. Spatially adjacent tiles across folds can leak, so use block folds with buffer zones. The CNN's receptive field overlaps neighbouring superpixels, so "neighbour information" is partly already in x_i.

### Gaps
- No published precedent was found for the oracle-neighbour-label ceiling test as a GNN-vs-MLP diagnostic. It is standard reasoning, but I can't cite it.
- Required seed count and power for detecting ΔAUROC ≈ 0.005 with 7 location clusters was not computed. Use the `statistical-power` / `experimental-design` tooling before committing compute.
