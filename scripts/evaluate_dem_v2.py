"""
evaluate_dem_v2.py
------------------
One-shot DEM evaluation of trained GNN seeds against a CNN-only baseline,
on precomputed leak-free graphs (use_target_for_slic=False).

Per tile (graph + DEM risk/valid tiles from the manifest):
  node level : GNN p_i vs y, and baseline = node-mean H_learned (feature 5) vs y
  path level : PhysicsAwareAStar from pipeline start/goal, three planner inputs:
                 gnn_s{seed}_unc   — GNN preds + MC Dropout variance (full system)
                 gnn_s{seed}_nounc — GNN preds, no uncertainty
                 baseline          — feature 5, no uncertainty (seed-independent)
               HCR is scored against the DEM risk target (invalid pixels excluded).

Statistics:
  pooled node AUC / MAE (headline), location-level bootstrap 95% CIs
  (resample test locations = manifest aliases), paired GNN-vs-baseline
  deltas with the same resamples, Wilcoxon signed-rank on per-location values,
  mean ± std across training seeds.

Outputs (refuses to overwrite unless --overwrite):
  {out_prefix}_per_tile.csv, _node.csv, _path.csv, _paired.csv, _summary.csv, _meta.json

Run from project root:
    python scripts/evaluate_dem_v2.py \
        --graph_dir data/processed/graphs_noleak_e7 \
        --cnn_ckpt checkpoints/cnn_epoch_0007.pt \
        --gnn_ckpts checkpoints/gnn_noleak_s42.pt checkpoints/gnn_noleak_s123.pt checkpoints/gnn_noleak_s7.pt \
        --seeds 42 123 7
    (add --max_tiles 50 for a timing / sanity run)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import (
    hazard_crossing_rate_dem,
    path_length_ratio,
    tier_stratified_hcr_dem,
)
from src.data.hazard_rule import load_hazard_rule
from src.models.gnn_model import PhysicsAwareGNN
from src.planning.astar import PhysicsAwareAStar
from src.uncertainty.mc_dropout import MCDropoutEstimator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("evaluate_dem_v2")
logging.getLogger("src.planning.astar").setLevel(logging.ERROR)   # "A* failed" per tile

MANIFEST_CSV = PROJECT_ROOT / "data" / "processed" / "tile_manifest.csv"
BASELINE = "baseline"
PATH_METRICS = ["path_found", "hcr", "plr", "hcr_model", "tier_hcr_dem_flat",
                "tier_hcr_dem_complex", "tier_hcr_dem_hazard"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _abs(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else PROJECT_ROOT / q


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                       text=True).strip()
    except Exception:
        return "unknown"


def load_gnn(ckpt_path: Path, device: torch.device) -> PhysicsAwareGNN:
    """Build the GNN exactly as train_gnn.py did (config stored in the checkpoint)."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    from src.models.gnn_variants import build_gnn_model
    model = build_gnn_model(ckpt["config"]["model"])   # original PhysicsAwareGNN for E002–E004 configs
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    log.info("GNN %s: epoch=%s val_AUC=%s graph_dir=%s", ckpt_path.name, ckpt.get("epoch"),
             ckpt.get("val_AUC"), ckpt.get("graph_dir", "n/a"))
    return model.eval().to(device)


def nearest_node(pos: np.ndarray, r: int, c: int) -> int:
    """pos[:, 0] = x (col), pos[:, 1] = y (row) — same as pipeline.run_stage8."""
    return int(np.argmin((pos[:, 0] - c) ** 2 + (pos[:, 1] - r) ** 2))


def path_metrics(traj, risk: np.ndarray, valid: np.ndarray, thr: float) -> dict:
    out = {k: float("nan") for k in PATH_METRICS}
    out.update(path_found=0.0, hcr_n_invalid=float("nan"), n_waypoints=0.0)
    if traj is None or not traj.success:
        return out
    # row = wp.y, col = wp.x (pipeline.run_stage8 convention)
    coords = [(int(w.y), int(w.x)) for w in traj.waypoints]
    out.update(hazard_crossing_rate_dem(coords, risk, valid, thr))
    out.pop("hcr_n_valid", None)
    nodes = [{"tier": w.tier, "risk": w.risk, "coords": rc}
             for w, rc in zip(traj.waypoints, coords)]
    for k, v in tier_stratified_hcr_dem(nodes, risk, valid, thr).items():
        if k != "overall":
            out[f"tier_hcr_dem_{k}"] = v
    out["plr"] = path_length_ratio(coords)
    out["hcr_model"] = float(traj.hazard_crossing_rate)   # what the planner's risk input believed
    out["path_found"] = 1.0
    out["n_waypoints"] = float(len(coords))
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def auc_exact(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def auc_from_hist(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """AUC from score histograms (..., n_bins); ties within a bin count 0.5."""
    P = pos.sum(-1)
    N = neg.sum(-1)
    neg_below = np.cumsum(neg, -1) - neg
    num = (pos * (neg_below + 0.5 * neg)).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / (P * N)


def boot_weights(n_loc: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_loc) multiplicity of each location in each resample."""
    idx = rng.integers(0, n_loc, size=(n_boot, n_loc))
    return np.stack([np.bincount(r, minlength=n_loc) for r in idx]).astype(np.float64)


def ci(a: np.ndarray) -> tuple[float, float]:
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def wilcoxon_p(d: np.ndarray) -> float:
    from scipy.stats import wilcoxon
    d = d[np.isfinite(d)]
    if d.size < 2 or np.all(d == 0):
        return float("nan")
    return float(wilcoxon(d).pvalue)


class NodeStats:
    """Per-location sufficient statistics for one scorer on one node subset."""

    def __init__(self, scores, y, loc, n_loc, thr, n_bins):
        lab = y > thr
        b = np.clip((np.clip(scores, 0, 1) * n_bins).astype(np.int64), 0, n_bins - 1)
        self.pos = np.zeros((n_loc, n_bins))
        self.neg = np.zeros((n_loc, n_bins))
        np.add.at(self.pos, (loc[lab], b[lab]), 1)
        np.add.at(self.neg, (loc[~lab], b[~lab]), 1)
        self.abs_err = np.bincount(loc, weights=np.abs(scores - y), minlength=n_loc)
        self.count = np.bincount(loc, minlength=n_loc).astype(np.float64)
        self.auc_exact = auc_exact(scores, lab.astype(int))
        self.mae = float(np.abs(scores - y).mean()) if scores.size else float("nan")
        self.n_pos = int(lab.sum())
        self.n = int(lab.size)

    def auc_binned(self, W=None):
        if W is None:
            return float(auc_from_hist(self.pos.sum(0), self.neg.sum(0)))
        return auc_from_hist(W @ self.pos, W @ self.neg)

    def mae_boot(self, W):
        return (W @ self.abs_err) / np.maximum(W @ self.count, 1)

    def per_location(self):
        auc = auc_from_hist(self.pos, self.neg)
        mae = self.abs_err / np.maximum(self.count, 1)
        mae[self.count == 0] = np.nan
        return auc, mae


def loc_ratio(values: np.ndarray, loc: np.ndarray, n_loc: int):
    """Per-location sums/counts over finite values."""
    m = np.isfinite(values)
    s = np.bincount(loc[m], weights=values[m], minlength=n_loc)
    c = np.bincount(loc[m], minlength=n_loc).astype(np.float64)
    return s, c


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="One-shot DEM evaluation v2 (GNN seeds vs CNN-only baseline)")
    ap.add_argument("--graph_dir", required=True, help="Leak-free graph root (has {split}/*.pt)")
    ap.add_argument("--cnn_ckpt", required=True,
                    help="CNN checkpoint the graphs were built with (recorded in meta only)")
    ap.add_argument("--gnn_ckpts", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True,
                    help="Training seed of each GNN checkpoint (also seeds MC Dropout)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_tiles", type=int, default=None,
                    help="Evenly strided subset for timing/sanity runs")
    ap.add_argument("--mc_passes", type=int, default=5)
    ap.add_argument("--start", nargs=2, type=int, default=[50, 50], help="row col")
    ap.add_argument("--goal", nargs=2, type=int, default=[460, 460], help="row col")
    ap.add_argument("--hazard_threshold", type=float,
                    default=load_hazard_rule("legacy_v2").target_threshold,
                    help="Truth threshold on continuous y / risk (legacy_v2 graphs only; 0.7)")
    ap.add_argument("--min_valid_frac", type=float, default=0.5,
                    help="Sensitivity subset: nodes with at least this fraction of valid pixels")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_bins", type=int, default=4096)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--out_prefix", default="results/tables/eval_dem_v2")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if len(args.gnn_ckpts) != len(args.seeds):
        ap.error("--gnn_ckpts and --seeds must have the same length")

    out_prefix = _abs(args.out_prefix)
    outputs = {k: Path(f"{out_prefix}_{k}.csv") for k in
               ("per_tile", "node", "path", "paired", "summary")}
    outputs["meta"] = Path(f"{out_prefix}_meta.json")
    existing = [p for p in outputs.values() if p.exists()]
    if existing and not args.overwrite:
        sys.exit(f"Refusing to overwrite {[str(p) for p in existing]} (use --overwrite)")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    thr = args.hazard_threshold
    t_start = time.time()

    # --- Tiles ---
    with open(MANIFEST_CSV) as f:
        manifest = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)}
    split_dir = _abs(args.graph_dir) / args.split
    files = sorted(split_dir.glob("*.pt"))
    if not files:
        sys.exit(f"No graphs in {split_dir}")
    n_expected = sum(1 for r in manifest.values() if r["split"] == args.split)
    if args.max_tiles:
        files = files[:: max(1, len(files) // args.max_tiles)][: args.max_tiles]
    elif len(files) != n_expected:
        log.warning("Graph count %d != manifest count %d for split %s",
                    len(files), n_expected, args.split)
    log.info("Evaluating %d %s graphs from %s", len(files), args.split, split_dir)

    # --- Models ---
    models = {s: load_gnn(_abs(p), device) for s, p in zip(args.seeds, args.gnn_ckpts)}
    estimators = {s: MCDropoutEstimator(m, n_passes=args.mc_passes, device=device,
                                        max_time_ms=float("inf"))   # no wall-clock early stop
                  for s, m in models.items()}
    planner = PhysicsAwareAStar(use_physics_heuristic=True)
    variants = [BASELINE] + [f"gnn_s{s}_{u}" for s in args.seeds for u in ("unc", "nounc")]

    # --- Per-tile loop ---
    aliases: list[str] = []
    node_store = defaultdict(list)   # key -> list of per-tile arrays
    tile_rows: list[dict] = []
    n_leaky = 0

    for t_idx, f in enumerate(files):
        data = torch.load(str(f), weights_only=False)
        stats = getattr(data, "graph_stats", {}) or {}
        if stats.get("use_target_for_slic", False) is not False:
            n_leaky += 1
        stem = f.stem
        rec = manifest[stem]
        risk = np.load(rec["risk_npy"]).astype(np.float32)
        valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)

        N = data.x.shape[0]
        pm = data.pixel_membership.numpy().astype(np.int64).ravel()
        cnt = np.bincount(pm, minlength=N)
        vfrac = np.bincount(pm, weights=valid.ravel(), minlength=N) / np.maximum(cnt, 1)
        y = data.y.numpy().astype(np.float64)
        h = data.x[:, 5].numpy().astype(np.float64)

        pos = data.pos.numpy()
        s_node = nearest_node(pos, *args.start)
        g_node = nearest_node(pos, *args.goal)
        trivial = s_node == g_node   # pipeline returns no path in this case

        def plan(risks, unc):
            if trivial:
                return None
            return planner.plan_from_data(data, s_node, g_node, node_risks=risks,
                                          node_uncertainties=unc, hazard_threshold=thr,
                                          uncertainty_mode="threshold_legacy")   # E005 behaviour

        row = {"stem": stem, "alias": rec["alias"], "n_nodes": N, "trivial_start_goal": int(trivial)}
        traj = plan(h.astype(np.float32), None)
        for k, v in path_metrics(traj, risk, valid, thr).items():
            row[f"{BASELINE}__{k}"] = v

        node_store["y"].append(y)
        node_store["vfrac"].append(vfrac)
        node_store[BASELINE].append(h)
        aliases.append(rec["alias"])

        for s in args.seeds:
            model = models[s]
            with torch.no_grad():
                p = model(data.x.to(device), data.edge_index.to(device)).cpu().numpy().astype(np.float64)
            torch.manual_seed(s * 1_000_003 + t_idx)
            var = estimators[s].estimate_node_uncertainty(data)["risk_var"].numpy()
            node_store[f"gnn_s{s}"].append(p)

            traj_u = plan(p.astype(np.float32), var)
            traj_n = plan(p.astype(np.float32), None)
            for name, tr in (("unc", traj_u), ("nounc", traj_n)):
                for k, v in path_metrics(tr, risk, valid, thr).items():
                    row[f"gnn_s{s}_{name}__{k}"] = v
            same = (traj_u is not None and traj_n is not None
                    and [w.node_id for w in traj_u.waypoints] == [w.node_id for w in traj_n.waypoints])
            row[f"gnn_s{s}__unc_same_path"] = float(same) if (traj_u and traj_n) else float("nan")
            row[f"gnn_s{s}__max_var"] = float(var.max()) if var.size else float("nan")
            row[f"gnn_s{s}__n_unc_penalised"] = float((var > 0.3).sum())   # astar.py threshold

        tile_rows.append(row)
        if (t_idx + 1) % 200 == 0 or t_idx + 1 == len(files):
            el = time.time() - t_start
            log.info("%d/%d tiles | %.2f s/tile | ETA %.1f min", t_idx + 1, len(files),
                     el / (t_idx + 1), el / (t_idx + 1) * (len(files) - t_idx - 1) / 60)

    if n_leaky:
        log.warning("%d graphs lack graph_stats['use_target_for_slic'] == False — "
                    "check that --graph_dir is the leak-free set", n_leaky)

    # --- Assemble node arrays ---
    loc_names = sorted(set(aliases))
    loc_id = {a: i for i, a in enumerate(loc_names)}
    n_loc = len(loc_names)
    tile_loc = np.array([loc_id[a] for a in aliases])
    node_loc = np.concatenate([np.full(len(a), tile_loc[i]) for i, a in enumerate(node_store["y"])])
    y_all = np.concatenate(node_store["y"])
    vfrac_all = np.concatenate(node_store["vfrac"])
    scorers = [BASELINE] + [f"gnn_s{s}" for s in args.seeds]
    score_all = {k: np.concatenate(node_store[k]) for k in scorers}
    subsets = {"all": np.ones_like(y_all, dtype=bool),
               f"valid_ge_{args.min_valid_frac:g}": vfrac_all >= args.min_valid_frac}

    rng = np.random.default_rng(args.boot_seed)
    W = boot_weights(n_loc, args.n_boot, rng)          # shared by every metric -> paired CIs
    W_tiles = W                                         # same resamples at tile level

    # Per-tile AUC (secondary)
    def per_tile_auc(k):
        aucs = []
        for sc, yy in zip(node_store[k], node_store["y"]):
            lab = (yy > thr).astype(int)
            aucs.append(auc_exact(sc, lab) if 0 < lab.sum() < lab.size else np.nan)
        return np.array(aucs)

    tile_auc = {k: per_tile_auc(k) for k in scorers}
    for i, row in enumerate(tile_rows):
        for k in scorers:
            row[f"{k}__tile_auc"] = tile_auc[k][i]

    # --- Node metrics ---
    node_rows, paired_rows = [], []
    nstats: dict[tuple[str, str], NodeStats] = {}
    for sub, m in subsets.items():
        for k in scorers:
            st = NodeStats(score_all[k][m], y_all[m], node_loc[m], n_loc, thr, args.n_bins)
            nstats[(sub, k)] = st
            auc_b = st.auc_binned(W)
            mae_b = st.mae_boot(W)
            ta = tile_auc[k]
            node_rows.append({
                "scorer": k, "subset": sub, "n_nodes": st.n, "n_pos": st.n_pos,
                "auc_pooled": st.auc_exact, "auc_binned": st.auc_binned(),
                "auc_ci_lo": ci(auc_b)[0], "auc_ci_hi": ci(auc_b)[1],
                "mae_pooled": st.mae, "mae_ci_lo": ci(mae_b)[0], "mae_ci_hi": ci(mae_b)[1],
                "tile_auc_mean_secondary": float(np.nanmean(ta)) if np.isfinite(ta).any() else float("nan"),
                "n_tiles_both_classes": int(np.isfinite(ta).sum()), "n_tiles": len(ta),
            })
        base = nstats[(sub, BASELINE)]
        b_auc_loc, b_mae_loc = base.per_location()
        for s in args.seeds:
            g = nstats[(sub, f"gnn_s{s}")]
            g_auc_loc, g_mae_loc = g.per_location()
            d_auc = g.auc_binned(W) - base.auc_binned(W)
            d_mae = g.mae_boot(W) - base.mae_boot(W)
            for metric, delta, dboot, dloc in (
                ("node_auc", g.auc_exact - base.auc_exact, d_auc, g_auc_loc - b_auc_loc),
                ("node_mae", g.mae - base.mae, d_mae, g_mae_loc - b_mae_loc),
            ):
                paired_rows.append({
                    "comparison": f"gnn_s{s} - {BASELINE}", "seed": s, "subset": sub,
                    "metric": metric, "delta": delta, "ci_lo": ci(dboot)[0], "ci_hi": ci(dboot)[1],
                    "wilcoxon_p_locations": wilcoxon_p(dloc),
                    "n_locations": int(np.isfinite(dloc).sum()),
                })

    # --- Path metrics ---
    def col(v, k):
        return np.array([r[f"{v}__{k}"] for r in tile_rows], dtype=np.float64)

    path_rows = []
    for v in variants:
        seed = "" if v == BASELINE else int(v.split("_")[1][1:])
        out = {"variant": v, "seed": seed, "n_tiles": len(tile_rows)}
        for k in PATH_METRICS:
            vals = col(v, k)
            s_, c_ = loc_ratio(vals, tile_loc, n_loc)
            out[k] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
            out[f"{k}_ci_lo"], out[f"{k}_ci_hi"] = ci((W_tiles @ s_) / np.maximum(W_tiles @ c_, 1))
            out[f"{k}_n"] = int(np.isfinite(vals).sum())
        out["hcr_invalid_waypoints_total"] = float(np.nansum(col(v, "hcr_n_invalid")))
        path_rows.append(out)

    comparisons = []
    for s in args.seeds:
        comparisons.append((f"gnn_s{s}_nounc", BASELINE, s))
        comparisons.append((f"gnn_s{s}_unc", BASELINE, s))
        comparisons.append((f"gnn_s{s}_unc", f"gnn_s{s}_nounc", s))
    for a, b, s in comparisons:
        for k in ("path_found", "hcr", "plr"):
            va, vb = col(a, k), col(b, k)
            both = np.isfinite(va) & np.isfinite(vb)
            d = np.where(both, va - vb, np.nan)
            s_, c_ = loc_ratio(d, tile_loc, n_loc)
            with np.errstate(invalid="ignore", divide="ignore"):
                dloc = s_ / c_
            paired_rows.append({
                "comparison": f"{a} - {b}", "seed": s, "subset": "tiles_both_defined",
                "metric": k, "delta": float(np.nanmean(d)) if both.any() else float("nan"),
                "ci_lo": ci((W_tiles @ s_) / np.maximum(W_tiles @ c_, 1))[0],
                "ci_hi": ci((W_tiles @ s_) / np.maximum(W_tiles @ c_, 1))[1],
                "wilcoxon_p_locations": wilcoxon_p(dloc),
                "n_locations": int(np.isfinite(dloc).sum()), "n_tiles": int(both.sum()),
            })

    # --- Mean ± std across training seeds ---
    summary_rows = []
    def add_summary(kind, name, vals):
        vals = np.asarray(vals, dtype=np.float64)
        summary_rows.append({"kind": kind, "name": name, "n_seeds": len(vals),
                             "mean": float(np.mean(vals)),
                             "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0})

    for sub in subsets:
        for metric in ("auc_pooled", "mae_pooled"):
            rows = {r["scorer"]: r for r in node_rows if r["subset"] == sub}
            add_summary(f"node/{sub}", f"gnn/{metric}", [rows[f"gnn_s{s}"][metric] for s in args.seeds])
            add_summary(f"node/{sub}", f"{BASELINE}/{metric}", [rows[BASELINE][metric]])
    prow = {r["variant"]: r for r in path_rows}
    for k in PATH_METRICS:
        for u in ("unc", "nounc"):
            add_summary("path", f"gnn_{u}/{k}", [prow[f"gnn_s{s}_{u}"][k] for s in args.seeds])
        add_summary("path", f"{BASELINE}/{k}", [prow[BASELINE][k]])
    for metric in ("node_auc", "node_mae", "path_found", "hcr", "plr"):
        for tmpl in (f"gnn_s{{s}} - {BASELINE}", f"gnn_s{{s}}_nounc - {BASELINE}",
                     f"gnn_s{{s}}_unc - gnn_s{{s}}_nounc"):
            ds = [r["delta"] for s in args.seeds for r in paired_rows
                  if r["comparison"] == tmpl.format(s=s) and r["metric"] == metric
                  and r["subset"] in ("all", "tiles_both_defined")]
            if ds:
                add_summary("paired_delta", f"{tmpl.replace('{s}', '*')}/{metric}", ds)
    for s in args.seeds:
        same = col(f"gnn_s{s}", "unc_same_path")
        add_summary("diagnostic", f"gnn_s{s}/unc_same_path_rate", [np.nanmean(same)])
        add_summary("diagnostic", f"gnn_s{s}/max_node_var", [np.nanmax(col(f'gnn_s{s}', 'max_var'))])
        add_summary("diagnostic", f"gnn_s{s}/nodes_unc_penalised_total",
                    [np.nansum(col(f"gnn_s{s}", "n_unc_penalised"))])

    # --- Write ---
    def write(path: Path, rows: list[dict]):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        log.info("Saved %s (%d rows)", path, len(rows))

    write(outputs["per_tile"], tile_rows)
    write(outputs["node"], node_rows)
    write(outputs["path"], path_rows)
    write(outputs["paired"], paired_rows)
    write(outputs["summary"], summary_rows)

    import sklearn, scipy, torch_geometric
    meta = {
        "args": vars(args),
        "split": args.split, "n_tiles": len(tile_rows), "n_locations": n_loc,
        "locations": loc_names, "n_graphs_without_noleak_flag": n_leaky,
        "cnn_ckpt": args.cnn_ckpt, "cnn_ckpt_sha256": _sha256(_abs(args.cnn_ckpt)),
        "gnn_ckpts": {str(s): {"path": p, "sha256": _sha256(_abs(p))}
                      for s, p in zip(args.seeds, args.gnn_ckpts)},
        "git_commit": _git_commit() + " (+ uncommitted working-tree changes)",
        "runtime_s": round(time.time() - t_start, 1),
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "cuda": torch.version.cuda, "pyg": torch_geometric.__version__,
                "sklearn": sklearn.__version__, "scipy": scipy.__version__,
                "numpy": np.__version__, "device": str(device),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "notes": [
            "Baseline = node-mean H_learned (x[:,5]); seed-independent, std reported as 0.",
            "Bootstrap resamples locations (aliases); the same resamples are used for all "
            "metrics so paired deltas are paired at the location level.",
            "Bootstrap AUC uses n_bins-bin histograms; compare auc_binned with auc_pooled.",
            "HCR samples superpixel-centroid waypoints only, not path segments.",
            "MC Dropout wall-clock early stop disabled (max_time_ms=inf).",
            "astar.py applies the uncertainty penalty only for variance > 0.3.",
            "Node labels y average DEM risk including NoData pixels filled with 0.05.",
        ],
    }
    with open(outputs["meta"], "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    log.info("Saved %s | total %.1f min", outputs["meta"], (time.time() - t_start) / 60)


if __name__ == "__main__":
    main()
