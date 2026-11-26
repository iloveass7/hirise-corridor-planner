"""
judge_eval.py - val evaluation, statistics and verdict of the GNN corridor judge (D038 -> E032 / D039;
corridor-judge plan Task 7). Val only; the test split is never read.

Arms (38,200 val pairs; every arm uses the base|1|px fallback of D038 when its candidate set has no found path):
  single variants   the 11 candidate keys (base|1|k1 is the comparator of the pass rule)
  base|1|k1_raw     base|1|k1 with not found = failure and no fallback (S_base of D031-D033, reported)
  base|1|px         raw E027 column (not found = failure)
  oracle            raw E027 column
  fixed_train_best  the variant with the highest pair-pooled TRAIN success (raw k1, not found = 0, ties lower)
  rival_cnncost     the found candidate with the lowest cnn_cost (path cost on the base|1 grid), ties lower
  ceiling11         truth pick over the 11 candidates (bound)
  judge_<model>_<tag>  each seed and the per-pair average over seeds 42/123/7 (the object of the test)

Statistics (D038): per-pair success is the unit; all-location values are PAIR-POOLED; 2,000 location
resamples with boot_weights(n_loc, 2000, default_rng(0)), locations in sorted alias order, ONE weights matrix
for every arm; per resample value = (W @ per-location sums) / (W @ per-location counts); differences are
paired on the same resample; point difference = difference of the pooled means. judge_verdict is applied to
the primary arm (--primary, recorded in the verdict json) with unrounded values.

Outputs (refuse to overwrite; written to a temp name then renamed):
  <prefix>_val_per_pair.csv  <prefix>_summary.csv  <prefix>_per_location.csv  <prefix>_verdict.json
  <prefix>_timing.json (--mode timing: 350 E026 timing pairs, GPU alone on the machine, K030)

Run from project root:
    python scripts/judge_eval.py --mode aggregate --primary gnn
    python scripts/judge_eval.py --mode timing
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.planning.judge_candidates import JUDGE_VARIANTS, variant_key  # noqa: E402

KEYS = [variant_key(f, k) for f, k in JUDGE_VARIANTS]
CAND_PREFIX = "results/tables/judge_cands"
SCORE_PREFIX = "results/tables/judge"
E027_GLOB = "results/tables/riskaverse_p1_val_shard*of5_per_pair.csv"
OUT_PREFIX = "results/tables/judge_eval"
SEEDS = (42, 123, 7)
JUDGE_ARMS = (("gnn", "main"), ("mlp", "main"), ("gnn", "nounc"), ("gnn", "k3"))
MISREGISTERED = "Canyon Walls_059382"    # K016
POLAR = "Polar_057851"
CEILING21_E029 = 0.5265                  # E029, quoted as context only
D_MIN = 0.02                             # D038 pass rule
CKPT_DIR = "checkpoints/judge"
TIMING_PER_LOCATION = 50                 # E026 timing tiles (corridor_p0 --timing_per_location default)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# --------------------------------------------------------------------------------------------- pure rules
def choose_with_fallback(ranked: list[int], outcomes_row: dict, keys: list[str], px_row: dict) -> tuple[dict, str]:
    """Outcome of the first FOUND candidate in `ranked` ("first" if it is ranked[0], else "next"); if none of
    `ranked` is found (or `ranked` is empty) the base|1|px outcome ("full_tile"). A not-found pick is never a
    success: the fallback's own not-found counts as failure."""
    for pos, j in enumerate(ranked):
        k = keys[j]
        if _f(outcomes_row[f"{k}|found"]) == 1.0:
            out = {"success": _f(outcomes_row[f"{k}|success"]),
                   "hazard_len_m": _f(outcomes_row[f"{k}|hazard_len_m"]),
                   "cost_true": _f(outcomes_row[f"{k}|cost_true"]), "found": 1.0, "pick": k}
            return out, ("first" if pos == 0 else "next")
    found = _f(px_row["base|1|px|found"]) == 1.0
    out = {"success": _f(px_row["base|1|px|success"]) if found else 0.0,
           "hazard_len_m": _f(px_row["base|1|px|hazard_len_m"]) if found else float("nan"),
           "cost_true": _f(px_row["base|1|px|cost_true"]) if found else float("nan"),
           "found": 1.0 if found else 0.0, "pick": "base|1|px"}
    return out, "full_tile"


def rival_pick(cnn_costs: np.ndarray, found: np.ndarray) -> list[int]:
    """Found candidates by ascending cnn_cost, ties to the lower index; non-finite costs rank last."""
    c = np.asarray(cnn_costs, np.float64).ravel()
    f = np.asarray(found, bool).ravel()
    idx = np.flatnonzero(f)
    if idx.size == 0:
        return []
    cc = np.where(np.isfinite(c[idx]), c[idx], np.inf)
    return [int(i) for i in idx[np.lexsort((idx, cc))]]


def fixed_best(train_success: np.ndarray) -> int:
    """Column with the highest pair-pooled train success (not found already 0), ties to the lower index."""
    m = np.nanmean(np.asarray(train_success, np.float64), axis=0)
    return int(np.flatnonzero(m == m.max())[0])


def truth_rank(success: np.ndarray, found: np.ndarray) -> list[int]:
    """ceiling11: found successful candidates first, then the other found ones, each in index order."""
    s = np.asarray(success, np.float64).ravel()
    f = np.asarray(found, bool).ravel()
    return [int(i) for i in np.flatnonzero(f & (s == 1.0))] + [int(i) for i in np.flatnonzero(f & (s != 1.0))]


def judge_verdict(d_base: float, lo_base: float, d_rival: float, lo_rival: float) -> str:
    """D038: pass iff d_base >= 0.02 (non-strict), lo_base > 0, d_rival > 0 and lo_rival > 0 (strict)."""
    ok = d_base >= D_MIN and lo_base > 0 and d_rival > 0 and lo_rival > 0
    return "judge_pass" if ok else "judge_fail"


def seed_average(per_seed: np.ndarray) -> np.ndarray:
    """(S, P) per-seed per-pair values -> (P,) per-pair mean over seeds (NaN-aware)."""
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.asarray(per_seed, np.float64), axis=0)


class Pooled:
    """Pair-pooled mean and location bootstrap of one per-pair metric (D038 estimator)."""

    def __init__(self, values: np.ndarray, loc_idx: np.ndarray, n_loc: int, W: np.ndarray):
        v = np.asarray(values, np.float64)
        ok = np.isfinite(v)
        self.s = np.bincount(loc_idx[ok], v[ok], n_loc)
        self.c = np.bincount(loc_idx[ok], minlength=n_loc).astype(np.float64)
        self.W = W

    @property
    def mean(self) -> float:
        return float(self.s.sum() / max(self.c.sum(), 1.0))

    @property
    def boot(self) -> np.ndarray:
        return (self.W @ self.s) / np.maximum(self.W @ self.c, 1.0)

    @property
    def per_loc(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.c > 0, self.s / np.maximum(self.c, 1.0), np.nan)


# --------------------------------------------------------------------------------------------- loading
def _complete_shards(pattern: str, what: str) -> list[str]:
    files = sorted(glob.glob(str(_abs(pattern))))
    if not files:
        sys.exit(f"no {what} files match {pattern}")
    ns = {int(m.group(2)) for f in files if (m := re.search(r"shard(\d+)of(\d+)", f))}
    idx = sorted(int(re.search(r"shard(\d+)of", f).group(1)) for f in files)
    if len(ns) != 1 or idx != list(range(next(iter(ns)))):
        sys.exit(f"{what}: incomplete or mixed shard set {[Path(f).name for f in files]}")
    return files


def _read_rows(files: list[str]) -> dict[str, dict]:
    rows = {}
    for f in files:
        for r in csv.DictReader(open(f, newline="")):
            if r["pair_id"] in rows:
                sys.exit(f"duplicate pair_id {r['pair_id']} in {f}")
            rows[r["pair_id"]] = r
    return rows


def load_scores(prefix: str, model: str, tag: str) -> dict[int, dict[str, dict]]:
    """{seed: {pair_id: {key: logit}}} for the seeds whose val scores CSV exists."""
    out = {}
    for s in SEEDS:
        p = _abs(f"{prefix}_scores_{model}_{tag}_s{s}_val.csv")
        if not p.exists():
            continue
        d = {}
        for r in csv.DictReader(open(p, newline="")):
            d[r["pair_id"]] = {k: _f(v) for k, v in r.items() if k != "pair_id"}
        out[s] = d
    return out


# --------------------------------------------------------------------------------------------- aggregate
def run_aggregate(args) -> None:
    from scripts.evaluate_dem_v2 import boot_weights, ci, wilcoxon_p
    from src.models.corridor_judge import rank_found

    smoke = "smoke" in Path(args.out_prefix).name
    outs = [Path(f"{_abs(args.out_prefix)}_{s}") for s in
            ("val_per_pair.csv", "summary.csv", "per_location.csv", "verdict.json")]
    if any(p.exists() for p in outs):
        sys.exit(f"Refusing to overwrite {args.out_prefix}_*")

    cand = _read_rows(_complete_shards(f"{args.cand_prefix}_val_shard*of*_outcomes.csv", "val outcomes"))
    e027 = _read_rows(_complete_shards(E027_GLOB, "E027 per-pair"))
    train = _read_rows(_complete_shards(f"{args.cand_prefix}_train_shard*of*_outcomes.csv", "train outcomes"))
    if not smoke and len(cand) != 38200:
        sys.exit(f"val outcomes have {len(cand)} pairs, expected 38,200 (D038)")
    missing = [p for p in cand if p not in e027]
    if missing:
        sys.exit(f"{len(missing)} val pairs have no E027 row (e.g. {missing[0]})")
    pids = sorted(cand, key=lambda p: (cand[p]["alias"], int(p) if p.isdigit() else p))
    alias = np.array([cand[p]["alias"] for p in pids])
    locs = sorted(set(alias))
    lid = np.array([locs.index(a) for a in alias])
    W = boot_weights(len(locs), 2000, np.random.default_rng(0))
    P, K = len(pids), len(KEYS)

    found = np.array([[_f(cand[p][f"{k}|found"]) == 1.0 for k in KEYS] for p in pids])
    succ = np.array([[_f(cand[p][f"{k}|success"]) for k in KEYS] for p in pids])
    cnn_cost = np.array([[_f(cand[p][f"{k}|cnn_cost"]) for k in KEYS] for p in pids])
    oracle_cost = np.array([_f(e027[p]["oracle|cost_true"]) for p in pids])

    tr_succ = np.array([[_f(r[f"{k}|success"]) if _f(r[f"{k}|found"]) == 1.0 else 0.0 for k in KEYS]
                        for r in train.values()])
    j_best = fixed_best(tr_succ)

    arms: dict[str, dict[str, np.ndarray]] = {}

    def add_arm(name, picks):
        """picks: list over pairs of (outcome dict, route)."""
        s = np.array([o["success"] for o, _ in picks])
        hz = np.array([o["hazard_len_m"] for o, _ in picks])
        ct = np.array([o["cost_true"] for o, _ in picks])
        with np.errstate(invalid="ignore", divide="ignore"):
            rr = np.where(np.isfinite(ct) & (oracle_cost > 0), (ct - oracle_cost) / oracle_cost, np.nan)
        route = np.array([r for _, r in picks])
        arms[name] = {"success": s, "hazard_len_m": hz, "rel_regret": rr, "route": route,
                      "pick": np.array([o["pick"] for o, _ in picks])}

    def ranked_arm(name, rank_fn):
        add_arm(name, [choose_with_fallback(rank_fn(i), cand[p], KEYS, e027[p]) for i, p in enumerate(pids)])

    for j, k in enumerate(KEYS):
        ranked_arm(k, lambda i, j=j: [j])
    ranked_arm("fixed_train_best", lambda i: [j_best])
    ranked_arm("rival_cnncost", lambda i: rival_pick(cnn_cost[i], found[i]))
    ranked_arm("ceiling11", lambda i: truth_rank(succ[i], found[i]))

    # raw reference columns (not found = failure, no fallback)
    for name, col in (("base|1|k1_raw", "base|1|k1"), ("base|1|px", "base|1|px"), ("oracle", "oracle")):
        src = cand if name == "base|1|k1_raw" else e027
        fnd = np.array([_f(src[p].get(f"{col}|found", 1)) == 1.0 for p in pids])
        s = np.array([_f(src[p][f"{col}|success"]) for p in pids])
        s = np.where(fnd & np.isfinite(s), s, 0.0)
        hz = np.array([_f(src[p].get(f"{col}|hazard_len_m", "nan")) for p in pids])
        ct = np.array([_f(src[p][f"{col}|cost_true"]) for p in pids])
        with np.errstate(invalid="ignore", divide="ignore"):
            rr = np.where(fnd & np.isfinite(ct) & (oracle_cost > 0), (ct - oracle_cost) / oracle_cost, np.nan)
        arms[name] = {"success": s, "hazard_len_m": np.where(fnd, hz, np.nan), "rel_regret": rr,
                      "route": np.where(fnd, "raw", "not_found"), "pick": np.full(P, col)}

    # judge arms: per seed, then the per-pair seed average
    seeds_scored = {}
    for model, tag in JUDGE_ARMS:
        scores = load_scores(args.score_prefix, model, tag)
        seeds_scored[f"judge_{model}_{tag}"] = sorted(scores)
        per_seed = []
        for s, sc in sorted(scores.items()):
            miss = [p for p in pids if p not in sc]
            if miss:
                sys.exit(f"judge_{model}_{tag} s{s}: {len(miss)} val pairs without a score")
            cols = [k for k in KEYS if k in next(iter(sc.values()))]
            cidx = [KEYS.index(k) for k in cols]
            for p in pids:
                if not all(np.isfinite(sc[p][k]) for k in cols):
                    sys.exit(f"judge_{model}_{tag} s{s}: non-finite score for pair {p}")

            def rank_fn(i, sc=sc, cols=cols, cidx=cidx):
                r = rank_found(np.array([sc[pids[i]][k] for k in cols]), found[i, cidx])
                return [cidx[j] for j in r]

            name = f"judge_{model}_{tag}_s{s}"
            ranked_arm(name, rank_fn)
            per_seed.append(name)
        if per_seed:
            avg = {m: seed_average(np.stack([arms[n][m] for n in per_seed]))
                   for m in ("success", "hazard_len_m", "rel_regret")}
            routes = np.stack([arms[n]["route"] for n in per_seed])
            arms[f"judge_{model}_{tag}"] = {**avg, "route": np.where((routes == "full_tile").any(0), "full_tile*",
                                                                     routes[0]),
                                            "pick": np.full(P, "seed_avg")}

    # statistics
    def stats_for(names, mask=None):
        m = np.ones(P, bool) if mask is None else mask
        ls = sorted(set(alias[m]))
        li = np.array([ls.index(a) for a in alias[m]])
        Wm = boot_weights(len(ls), 2000, np.random.default_rng(0))
        return ls, {n: Pooled(arms[n]["success"][m], li, len(ls), Wm) for n in names if n in arms}

    names = list(arms)
    _, S = stats_for(names)
    _, S6 = stats_for(names, alias != MISREGISTERED)

    def diff(Sd, a, b):
        d = Sd[a].mean - Sd[b].mean
        lo, hi = ci(Sd[a].boot - Sd[b].boot)
        return {"delta": d, "ci_lo": lo, "ci_hi": hi}

    want = {"gnn": "judge_gnn_main", "mlp": "judge_mlp_main"}[args.primary]
    verdict = {"rule": "D038", "primary_requested": args.primary, "primary_arm": want,
               "seeds_scored": seeds_scored, "fixed_train_best": KEYS[j_best], "smoke": smoke,
               "ceiling21_e029_quoted": CEILING21_E029}
    if len(seeds_scored.get(want, [])) != len(SEEDS):
        verdict.update({"label": "judge_fail", "reason": f"{want} has {len(seeds_scored.get(want, []))}/3 "
                        "seeds scored (D038: a primary arm is never built from fewer than 3 seeds)"})
    else:
        vb, vr = diff(S, want, "base|1|k1"), diff(S, want, "rival_cnncost")
        verdict.update({"vs_base": vb, "vs_rival": vr,
                        "label": judge_verdict(vb["delta"], vb["ci_lo"], vr["delta"], vr["ci_lo"]),
                        "wilcoxon_p_vs_base": wilcoxon_p(S[want].per_loc - S["base|1|k1"].per_loc),
                        "per_location_delta_vs_base": dict(zip(locs, (S[want].per_loc
                                                                       - S["base|1|k1"].per_loc).tolist())),
                        "without_" + MISREGISTERED: {"vs_base": diff(S6, want, "base|1|k1"),
                                                     "vs_rival": diff(S6, want, "rival_cnncost")}})
    secondary = {}
    for n in ("judge_gnn_main", "judge_mlp_main", "judge_gnn_nounc", "judge_gnn_k3", "fixed_train_best",
              "ceiling11"):
        if n in arms and n != want:
            secondary[n] = {"vs_base": diff(S, n, "base|1|k1"), "vs_rival": diff(S, n, "rival_cnncost")}
    verdict["reported_not_deciding"] = secondary
    k3 = _abs(f"{args.score_prefix}_k3_subset.json")
    if k3.exists():
        verdict["k3_subset"] = json.loads(k3.read_text())

    # tables
    summary = []
    for n in names:
        a, st = arms[n], S[n]
        lo, hi = ci(st.boot)
        seed_vals = [S[x].mean for x in names if x.startswith(n + "_s")]
        rr = a["rel_regret"][np.isfinite(a["rel_regret"])]
        summary.append({"arm": n, "success": st.mean, "ci_lo": lo, "ci_hi": hi,
                        "seed_mean": float(np.mean(seed_vals)) if seed_vals else "",
                        "seed_std": float(np.std(seed_vals, ddof=1)) if len(seed_vals) > 1 else "",
                        "success_without_" + MISREGISTERED: S6[n].mean,
                        "success_" + POLAR: float(st.per_loc[locs.index(POLAR)]) if POLAR in locs else "",
                        "hazard_len_m_mean": (float(np.nanmean(a["hazard_len_m"]))
                                              if np.isfinite(a["hazard_len_m"]).any() else ""),
                        "rel_regret_median": float(np.median(rr)) if rr.size else "",
                        "rel_regret_p90": float(np.percentile(rr, 90)) if rr.size else "",
                        "fallback_rate": float(np.mean(np.char.startswith(a["route"].astype(str), "full_tile"))),
                        "next_rate": float(np.mean(a["route"] == "next"))})
    per_loc = [{"arm": n, "alias": locs[i], "n_pairs": int(S[n].c[i]), "success": float(S[n].per_loc[i])}
               for n in names for i in range(len(locs))]
    per_pair = []
    for i, p in enumerate(pids):
        row = {"pair_id": p, "alias": alias[i]}
        for n in names:
            row.update({f"{n}|success": arms[n]["success"][i], f"{n}|hazard_len_m": arms[n]["hazard_len_m"][i],
                        f"{n}|rel_regret": arms[n]["rel_regret"][i], f"{n}|route": arms[n]["route"][i]})
        per_pair.append(row)

    outs[0].parent.mkdir(parents=True, exist_ok=True)
    for path, rows in zip(outs[:3], (per_pair, summary, per_loc)):
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    tmp = outs[3].with_name(outs[3].name + ".tmp")
    tmp.write_text(json.dumps(verdict, indent=1, default=float))
    os.replace(tmp, outs[3])
    print(json.dumps({k: verdict[k] for k in ("primary_arm", "label") if k in verdict}))
    for r in summary:
        print(f"{r['arm']:<26} {r['success']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  fallback {r['fallback_rate']:.3f}")


# --------------------------------------------------------------------------------------------- timing
def timing_stems(stems_by_alias: dict[str, list[str]], per_location: int = TIMING_PER_LOCATION) -> list[str]:
    """E026's timing tiles (corridor_p0.run_timing): default_rng(0), locations in sorted order, each location's
    stems sorted, ``per_location`` drawn without replacement."""
    rng = np.random.default_rng(0)
    out = []
    for a in sorted(stems_by_alias):
        st = sorted(stems_by_alias[a])
        out += [st[i] for i in rng.choice(len(st), size=min(per_location, len(st)), replace=False)]
    return out


def _median_time(fn, reps: int):
    """(median seconds over reps calls, output of the last call)."""
    import time
    ts, out = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def _load_judge(model: str, device):
    import torch
    from src.data.judge_dataset import Standardiser
    from src.models.corridor_judge import GnnJudge, PooledMLPJudge
    path = _abs(f"{CKPT_DIR}/judge_{model}_main_s{SEEDS[0]}.pt")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["model_kind"], ck["tag"], int(ck["seed"])) != (model, "main", SEEDS[0]):
        sys.exit(f"{path}: holds {ck['model_kind']}/{ck['tag']}/s{ck['seed']}")
    net = PooledMLPJudge(**ck["model_kwargs"]) if model == "mlp" else GnnJudge(**ck["model_kwargs"])
    net.load_state_dict(ck["model_state"])
    return net.eval().to(device), Standardiser().load_state_dict(ck["standardiser"]), str(path)


def run_timing(args) -> None:
    """Per-pair wall time of the full judge pipeline vs base|1|k1 and base|1|px (plan Task 7 Step 5).

    350 val pairs = E026's timing tiles (50 per location, default_rng(0)), the first pair (k = 0) of each;
    median of ``--repeats`` calls per stage. CNN maps on the GPU; judge inference on the GPU and on the CPU
    with 1 thread. The superpixel graph is loaded, not built: its build (E026 graph_build_noCNN) is common to
    the judge and base|1|k1 and absent from base|1|px, and is reported, not timed, here. Judge inputs are taken
    from the stored val npz (the same arrays the live features give; candidate generation checked them against
    E027) after the checkpoint's own standardisation; assembly of the pair graph / pooled corridor features and
    the forward pass are timed. No efficiency claim is made (D038).
    """
    import platform
    import torch
    from torch_geometric.data import Batch
    from scripts.judge_candidates import load_judge_tile, read_pairs
    from src.data.judge_dataset import JudgeData
    from src.evaluation.cnn_maps import CnnMapper
    from src.planning.astar import load_planning_config
    from src.planning.corridor import build_coarse_graph, mcp_search
    from src.planning.judge_candidates import judge_maps, plan_candidate, variant_plans
    from src.planning.judge_features import candidate_features, node_features
    from src.planning.risk_costs import cautious_cost, risk_map, scale_mult

    out_json = _abs(f"{args.out_prefix}_timing.json")
    if out_json.exists():
        sys.exit(f"Refusing to overwrite {out_json}")
    if not torch.cuda.is_available():
        sys.exit("timing needs the GPU (CNN maps on cuda, as the candidate run)")
    reps = int(args.repeats)
    params = load_planning_config()
    cfg, man, pairs = read_pairs("val", 1)
    by_alias: dict[str, list[str]] = {}
    for s in pairs:
        by_alias.setdefault(man[s]["alias"], []).append(s)
    stems = timing_stems(by_alias)
    if args.max_tiles is not None:
        stems = stems[:args.max_tiles]

    gpu, cpu = torch.device("cuda"), torch.device("cpu")
    mapper = CnnMapper("cuda")
    judges = {(m, d.type): _load_judge(m, d) for m in ("mlp", "gnn") for d in (gpu, cpu)}
    va = JudgeData("val")
    st = judges[("gnn", "cuda")][1]
    if judges[("mlp", "cuda")][1].state_dict() != st.state_dict():
        sys.exit("MLP and GNN checkpoints carry different standardisers")
    st.apply(va)
    row_of = {p: i for i, p in enumerate(va.pair_id)}

    def judge_infer(model, dev, i):
        net = judges[(model, dev.type)][0]
        with torch.no_grad():
            if model == "mlp":
                out = net(torch.from_numpy(va.cand_x[i:i + 1]).to(dev),
                          torch.from_numpy(va.pooled(i)[None]).to(dev))
            else:
                out = net(Batch.from_data_list([va.pair_graph(i)]).to(dev))
            return out.float().cpu().numpy()

    cpu_threads = torch.get_num_threads()
    stages = ("maps_judge", "maps_ref", "plans_11", "plan_ref", "node_feats", "cands_11", "cand_feats",
              "ref_k1", "ref_px", "judge_mlp_gpu", "judge_gnn_gpu", "judge_mlp_cpu1", "judge_gnn_cpu1")
    rec = {k: [] for k in stages}
    pair_ids = []
    first = True
    for stem in stems:
        p = pairs[stem][0]
        s, g = (int(p["start_r"]), int(p["start_c"])), (int(p["goal_r"]), int(p["goal_c"]))
        T, maps, x_stored, _, _ = load_judge_tile(cfg, man[stem], stem, mapper, params)
        pm = T["pm"]
        image = np.load(man[stem]["image_npy"]).astype(np.float32)
        ck = _ckpt_val(man[stem]["alias"])
        i = row_of[p["pair_id"]]
        if first:                                              # warm-up: model loads, CUDA init, cudnn autotune
            for m in ("mlp", "gnn"):
                for d in (gpu, cpu):
                    judge_infer(m, d, i)
            first = False
        t, maps = _median_time(lambda: judge_maps(image, man[stem]["alias"], "val", mapper), reps)
        rec["maps_judge"].append(t)
        t, p_ref = _median_time(lambda: mapper.prob(image, ck), reps)
        rec["maps_ref"].append(t)
        t, plans = _median_time(lambda: variant_plans(pm, maps, params), reps)
        rec["plans_11"].append(t)

        def ref_plan():
            c = cautious_cost(risk_map("base", {"p_full": p_ref}, 1.0), params, scale_mult("base", 1.0))
            return c, build_coarse_graph(pm, c)
        t, (c_ref, cg_ref) = _median_time(ref_plan, reps)
        rec["plan_ref"].append(t)
        t, _ = _median_time(lambda: node_features(x_stored, pm, maps), reps)
        rec["node_feats"].append(t)
        t, cands = _median_time(lambda: [plan_candidate(pm, plans[k][0], plans[k][1], s, g, k) for k in KEYS], reps)
        rec["cands_11"].append(t)
        base_cost = plans[KEYS[0]][0]
        t, _ = _median_time(lambda: candidate_features(cands, base_cost, maps, T["n"], float(p["dist_px"])), reps)
        rec["cand_feats"].append(t)
        t, _ = _median_time(lambda: plan_candidate(pm, c_ref, cg_ref, s, g, KEYS[0]), reps)
        rec["ref_k1"].append(t)
        t, _ = _median_time(lambda: mcp_search(c_ref, s, g), reps)
        rec["ref_px"].append(t)
        for m in ("mlp", "gnn"):
            t, _ = _median_time(lambda: judge_infer(m, gpu, i), reps)
            rec[f"judge_{m}_gpu"].append(t)
            torch.set_num_threads(1)
            t, _ = _median_time(lambda: judge_infer(m, cpu, i), reps)
            torch.set_num_threads(cpu_threads)
            rec[f"judge_{m}_cpu1"].append(t)
        pair_ids.append(p["pair_id"])
        if len(pair_ids) % 50 == 0:
            print(f"timing {len(pair_ids)}/{len(stems)}", flush=True)

    a = {k: np.asarray(v) for k, v in rec.items()}
    tile_judge = a["maps_judge"] + a["plans_11"] + a["node_feats"]
    pair_judge_feat = a["cands_11"] + a["cand_feats"]
    totals = {"base|1|px": a["maps_ref"] + a["ref_px"],
              "base|1|k1": a["maps_ref"] + a["plan_ref"] + a["ref_k1"]}
    for m in ("mlp", "gnn"):
        for dev in ("gpu", "cpu1"):
            totals[f"judge_{m}_{dev}"] = tile_judge + pair_judge_feat + a[f"judge_{m}_{dev}"]
    med = lambda x: float(np.median(x)) * 1000                  # noqa: E731  (ms)
    res = {
        "n_pairs": len(pair_ids), "repeats": reps, "unit": "ms, median over pairs of the per-stage median of repeats",
        "stage_ms": {k: med(v) for k, v in a.items()},
        "per_pair_total_ms": {k: med(v) for k, v in totals.items()},
        "ratio_of_medians": {f"{j}/{r}": med(totals[j]) / med(totals[r]) for j in totals if j.startswith("judge")
                             for r in ("base|1|k1", "base|1|px")},
        "median_per_pair_ratio": {f"{j}/{r}": float(np.median(totals[j] / totals[r])) for j in totals
                                  if j.startswith("judge") for r in ("base|1|k1", "base|1|px")},
        "amortised_10_pairs_per_tile_ms": {
            "judge_gnn_gpu": med(tile_judge) / 10 + med(pair_judge_feat + a["judge_gnn_gpu"]),
            "base|1|k1": (med(a["maps_ref"]) + med(a["plan_ref"])) / 10 + med(a["ref_k1"]),
            "base|1|px": med(a["maps_ref"]) / 10 + med(a["ref_px"])},
        "not_timed": "superpixel graph build (common to the judge and base|1|k1; E026 graph_build_noCNN), "
                     "graph/npz/image loading, feature standardisation (one vector op)",
        "judges": {f"{m}_{d}": judges[(m, d)][2] for m, d in judges},
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "cuda_device": torch.cuda.get_device_name(0), "cpu_threads_default": cpu_threads},
        "pair_ids_sha_note": "pairs = first pair of each E026 timing tile", "pair_ids": pair_ids,
        "claim": "none (D038: no efficiency claim)",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_name(out_json.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out_json)
    print(json.dumps({k: res[k] for k in ("n_pairs", "per_pair_total_ms", "ratio_of_medians",
                                          "amortised_10_pairs_per_tile_ms")}, indent=1))


def _ckpt_val(alias: str) -> str:
    from src.evaluation.cnn_maps import ckpt_for_location
    return ckpt_for_location(alias, "val")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["aggregate", "timing"], required=True)
    ap.add_argument("--primary", choices=["gnn", "mlp"],
                    help="aggregate (required): primary judge per the D038 day-4 GNN gate (recorded in the verdict json)")
    ap.add_argument("--cand_prefix", default=CAND_PREFIX)
    ap.add_argument("--score_prefix", default=SCORE_PREFIX)
    ap.add_argument("--out_prefix", default=OUT_PREFIX)
    ap.add_argument("--repeats", type=int, default=3, help="timing: calls per stage (median)")
    ap.add_argument("--max_tiles", type=int, default=None, help="timing: smoke only")
    args = ap.parse_args()
    if args.mode == "aggregate":
        if args.primary is None:
            ap.error("--primary is required for --mode aggregate")
        run_aggregate(args)
    else:
        run_timing(args)


if __name__ == "__main__":
    main()
