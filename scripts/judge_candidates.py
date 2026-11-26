"""
judge_candidates.py - candidate generation for the GNN corridor judge (D038; corridor-judge plan Task 4).

For every start-goal pair of one set (val: first 10 pairs per tile of results/pairs/pairs_val.csv,
graphs_v3cnn, CNN cnn_v3clean_s42_best; train: results/pairs/pairs_train_oof_p0.csv, graphs_v3cnn_oof,
the OOF fold CNN ckpt_for_location(alias, "train")) the 11 single-CNN 1-ring corridor candidates of
src/planning/judge_candidates.py are planned exactly as E027, and

  * their TRUE-map outcomes go to   <prefix>_<set>_shard<i>of<n>_outcomes.csv   (the ONLY file with
    true-map numbers: found, success, cost_true, hazard_len_m, length_px, cnn_cost per variant;
    a not-found candidate has found 0, success 0 and NaN elsewhere, D038)
  * their label-free features to    <npz_dir>/cands_<set>_shard<i>of<n>.npz   (node_x, touching edges,
    centroids, start/goal, CSR corridor node ids, cand_x; built ONLY from pred_view(T), the CNN maps,
    the stored graph x and the candidates; see plan_tile)
  * per tile                        <prefix>_<set>_shard<i>of<n>_per_tile.csv
  * run metadata                    <prefix>_<set>_shard<i>of<n>_meta.json

Node and edge ids in the npz are LOCAL to their tile (offsets node_off / edge_off); cand_nodes holds local
node ids of each candidate corridor in CSR form (cand_off, P * 11 + 1 entries, pair-major).

Modes
  plan    one shard of one set (CNN on --device, default cuda: CPU floats fail the node-mean check),
          planned in resumable chunks (below)
  state   print the shard's state for the runner: fresh | resume | done | done_parts_left | partial
  check   all shards of one set: E027 (val) / E026 (train) reproduction, NaN, schema and structure
          checks -> <prefix>_<set>_check.json ONLY if every check passes; otherwise
          <prefix>_<set>_check_FAILED_<stamp>.json and a non-zero exit (a failed check is never "done").
          A full (non-smoke) run must use the D038 pair sets: val 10 per tile, train 5 (or 3, Step 5 rule)
  timing  projection of the full-run wall time from the per_tile seconds of a (smoke) prefix and the
          plan's 6 h subsample rule (Task 4 Step 5) -> <prefix>_timing.json

Tile-level resume (mode plan)
  The shard's tile list is cut into chunks of --chunk_tiles tiles (default 50). Each finished chunk is
  written to <prefix>_<set>_shard<i>of<n>_parts/ as c<j>_cands.npz (chunk-LOCAL offsets), c<j>_per_tile.csv
  and c<j>_outcomes.csv, each temp-then-rename, then c<j>_done.json (the completion marker).
  parts/identity.json holds the run identity: set, pairs_per_tile, num_shards, shard_index, chunk_tiles,
  smoke selectors, device, hashes of the tile list and of the pair list, CNN checkpoint per alias, sha256 of
  the code files (CODE_FILES), of the manifest, pairs file and checkpoints, the planning params and the
  torch / numpy versions. A rerun of the same command resumes only if the identity matches EXACTLY
  (otherwise exit 4 and nothing is touched); it deletes leftover *.tmp files and the files of a chunk
  without done marker, skips done chunks and plans the rest. parts/runs.json logs every invocation.
  When all chunks are done they are merged (CSV bytes concatenated under one header; npz arrays
  concatenated key by key with CSR offsets and tile_idx rebased), written to temp names, verified
  (keys, offsets, row counts, pair_id order and uniqueness, stems, finiteness), renamed (outcomes last),
  verified again, and only then is the parts dir removed. The merged files equal those of an
  uninterrupted run (same CSV bytes, same npz arrays). Graph and tile .npy files are not hashed.
  --stop_after_chunks N (smoke only) exits 3 after N chunks, to test a resume.

Final outputs are never overwritten (the run refuses if any of them exists). Partial runs (--max_tiles,
--one_per_location, --stop_after_chunks) need 'smoke' in the --out_prefix NAME. The test split is
rejected (argparse choices and an explicit guard).

Run from project root:
    python scripts/judge_candidates.py --mode plan --set val --num_shards 5 --shard_index 0 \
        --out_prefix results/tables/judge_cands
    python scripts/judge_candidates.py --mode check --set val --out_prefix results/tables/judge_cands
Full run detached: powershell -File scripts/start_judge_candidates_window.ps1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.planning.judge_candidates import (JUDGE_VARIANTS, cnn_cost, plan_candidate, variant_key,
                                           variant_plans)
from src.planning.judge_features import (CAND_FEATURES, NODE_FEATURES, candidate_features, node_features,
                                         pred_view)

SETS_ALLOWED = ("train", "val")
VKEYS: tuple[str, ...] = tuple(variant_key(f, k) for f, k in JUDGE_VARIANTS)
BASE_KEY = VKEYS[0]                                   # base|1|k1: cnn_cost yardstick (D038 rival)
OUT_METRICS = ("found", "success", "cost_true", "hazard_len_m", "length_px", "cnn_cost")
DEFAULT_PAIRS = {"val": 10, "train": 5}
NPZ_DIR = "results/judge"
NODE_MEAN_TOL = 1e-3                                  # = scripts/corridor_p0.py load_tile
E027_PREFIX = "results/tables/riskaverse_p1_val"      # E027 per_pair shards
E026_TRAIN_PREFIX = "results/tables/corridor_p0_train"
E027_EXACT = VKEYS[:6]                                # base|1 and the 5 scale keys: exact
UCB_MIN_AGREE = 0.999                                 # ucb_mc keys: MC on GPU may not be bit-exact
N_FULL = {"val": {"tiles": 3820, "pairs_per_tile_avail": 20},
          "train": {"tiles": 16345, "pairs_per_tile_avail": 5}}
SUBSAMPLE_HOURS, SUBSAMPLE_PAIRS = 6.0, 3             # Task 4 Step 5 rule (train only)
E027_MS_PER_UNIT = 8.4                                # brief Step 5 basis (5 shards, contention incl.)
DIST_TOL = 5e-3                                      # pairs-file dist_px vs hypot(s - g) (3 decimals)


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


FULL_PAIRS_ALLOWED = {"val": (10,), "train": (5, SUBSAMPLE_PAIRS)}   # D038 + Step 5 rule (review M2)


def _smoke(args) -> bool:
    """'smoke' in the prefix NAME only (a parent directory never makes a run a smoke; review L1)."""
    return "smoke" in Path(str(args.out_prefix)).name


def full_pairs_ok(set_name: str, pairs_per_tile) -> bool:
    """A non-smoke run must use the D038 pair sets: val 10 per tile; train 5 (or 3 under the Step 5 rule)."""
    try:
        return int(pairs_per_tile) in FULL_PAIRS_ALLOWED[set_name]
    except (TypeError, ValueError, KeyError):
        return False


def check_json_path(prefix, set_name: str, passed: bool) -> Path:
    """<prefix>_<set>_check.json exists ONLY for a passed check (review M1); a failed check goes to a
    timestamped _check_FAILED_<stamp>.json that the runner never treats as done."""
    base = f"{_abs(prefix)}_{set_name}_check"
    if passed:
        return Path(f"{base}.json")
    return Path(f"{base}_FAILED_{time.strftime('%Y%m%d_%H%M%S')}.json")


# --------------------------------------------------------------------------- atomic outputs
def _tmp(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".tmp")


def write_csv_tmp(path, rows) -> Path:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = _tmp(path)
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return tmp


def write_text_tmp(path, text) -> Path:
    tmp = _tmp(path)
    Path(tmp).write_text(text)
    return tmp


def write_npz_tmp(path, **arrays) -> Path:
    tmp = _tmp(path)
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    return tmp


def refuse_existing(paths):
    hit = [str(p) for p in paths if Path(p).exists()]
    if hit:
        sys.exit("Refusing to overwrite: " + ", ".join(hit))


def npz_dir(args) -> Path:
    """--npz_dir, else results/judge for a full run and <prefix>_npz/ beside a smoke prefix."""
    if getattr(args, "npz_dir", None):
        return _abs(args.npz_dir)
    if _smoke(args):
        p = _abs(args.out_prefix)
        return p.parent / f"{p.name}_npz"
    return _abs(NPZ_DIR)


def shard_paths(args, shard_index=None, num_shards=None) -> dict[str, Path]:
    i = args.shard_index if shard_index is None else shard_index
    n = args.num_shards if num_shards is None else num_shards
    base = f"{_abs(args.out_prefix)}_{args.set}_shard{i}of{n}"
    return {"meta": Path(f"{base}_meta.json"), "per_tile": Path(f"{base}_per_tile.csv"),
            "npz": npz_dir(args) / f"cands_{args.set}_shard{i}of{n}.npz",
            "outcomes": Path(f"{base}_outcomes.csv")}


# --------------------------------------------------------------------------- pure per-tile core
def edge_list(nbr) -> np.ndarray:
    """Touching pairs (a < b) of build_coarse_graph's nbr, sorted, (E, 2) int32."""
    e = sorted((a, b) for a, s in enumerate(nbr) for b in s if a < b)
    return np.array(e, np.int32).reshape(-1, 2)


def outcome_row(p, dist_px, cands, base_cost, T) -> dict:
    """True-map outcomes of the 11 candidates of one pair (the ONLY place truth is read)."""
    from src.evaluation.path_scoring import score_path
    row = {"pair_id": p["pair_id"], "stem": p.get("stem", ""), "alias": p["alias"], "dist_px": dist_px}
    for c in cands:
        if c.path is None:
            row.update({f"{c.key}|found": 0.0, f"{c.key}|success": 0.0, f"{c.key}|cost_true": math.nan,
                        f"{c.key}|hazard_len_m": math.nan, f"{c.key}|length_px": math.nan,
                        f"{c.key}|cnn_cost": math.nan})
            continue
        s = score_path(c.path, T["cost_true"], T["hazard"], T["valid"], T["px_m"])
        row.update({f"{c.key}|found": 1.0, f"{c.key}|success": s["success"], f"{c.key}|cost_true": s["cost"],
                    f"{c.key}|hazard_len_m": s["hazard_len_m"], f"{c.key}|length_px": s["length_px"],
                    f"{c.key}|cnn_cost": cnn_cost(c.path, base_cost)})
    return row


def plan_tile(T: dict, maps: dict, x_stored: np.ndarray, prs: list[dict], params: dict) -> dict:
    """All candidates, label-free arrays and true-map outcome rows of one tile.

    Label-free side: ONLY pv = pred_view(T) (pm), the CNN maps, x_stored and the candidates.
    Truth side: outcome_row(..., T) for the outcomes CSV only.
    """
    pv = pred_view(T)
    pm = pv["pm"]
    t0 = time.perf_counter()
    plans = variant_plans(pm, maps, params)
    if tuple(plans) != VKEYS:
        raise RuntimeError(f"variant order {tuple(plans)} != {VKEYS}")
    base_cost, cg0 = plans[BASE_KEY]
    nx_ = node_features(x_stored, pm, maps)
    n = nx_.shape[0]
    edges = edge_list(cg0.nbr)
    t1 = time.perf_counter()
    out = {"node_x": nx_, "edges": edges, "centroids": np.asarray(cg0.centroids, np.int32),
           "pair_id": [], "start_goal": [], "start_node": [], "goal_node": [], "cand_nodes": [],
           "cand_x": [], "rows": []}
    for p in prs:
        s = (int(p["start_r"]), int(p["start_c"]))
        g = (int(p["goal_r"]), int(p["goal_c"]))
        dist = float(p["dist_px"])
        if abs(dist - math.hypot(g[0] - s[0], g[1] - s[1])) > DIST_TOL:
            raise RuntimeError(f"{p['pair_id']}: dist_px {dist} != |g - s|")
        cands = [plan_candidate(pm, plans[k][0], plans[k][1], s, g, k) for k in VKEYS]
        out["cand_x"].append(candidate_features(cands, base_cost, maps, n, dist))
        out["cand_nodes"] += [np.asarray(c.nodes, np.int32) for c in cands]
        out["pair_id"].append(p["pair_id"])
        out["start_goal"].append((s[0], s[1], g[0], g[1]))
        out["start_node"].append(int(pm[s]))
        out["goal_node"].append(int(pm[g]))
        out["rows"].append(outcome_row(p, dist, cands, base_cost, T))
    out["cand_x"] = (np.stack(out["cand_x"]) if out["cand_x"]
                     else np.zeros((0, len(VKEYS), len(CAND_FEATURES)), np.float32))
    out["start_goal"] = np.array(out["start_goal"], np.int32).reshape(-1, 4)
    out["start_node"] = np.array(out["start_node"], np.int32)
    out["goal_node"] = np.array(out["goal_node"], np.int32)
    out["plans_s"], out["pairs_s"] = t1 - t0, time.perf_counter() - t1
    return out


class NpzBuilder:
    """Accumulates per-tile outputs of plan_tile into the label-free npz arrays (CSR, local ids)."""

    def __init__(self):
        self.node_x, self.edges, self.cen, self.stems, self.aliases = [], [], [], [], []
        self.n_nodes, self.n_edges = [], []
        self.pair_id, self.tile_idx, self.sg, self.sn, self.gn, self.cx, self.cn = [], [], [], [], [], [], []

    def add(self, stem: str, alias: str, out: dict):
        t = len(self.stems)
        self.stems.append(stem)
        self.aliases.append(alias)
        self.node_x.append(out["node_x"])
        self.edges.append(out["edges"])
        self.cen.append(out["centroids"])
        self.n_nodes.append(out["node_x"].shape[0])
        self.n_edges.append(out["edges"].shape[0])
        self.pair_id += list(out["pair_id"])
        self.tile_idx += [t] * len(out["pair_id"])
        self.sg.append(out["start_goal"])
        self.sn.append(out["start_node"])
        self.gn.append(out["goal_node"])
        self.cx.append(out["cand_x"])
        self.cn += list(out["cand_nodes"])

    def arrays(self) -> dict:
        K, Fc, Fn = len(VKEYS), len(CAND_FEATURES), len(NODE_FEATURES)
        off = lambda c: np.concatenate([[0], np.cumsum(c)]).astype(np.int64)  # noqa: E731
        cat = lambda xs, shape, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(shape, dt)  # noqa: E731
        return {
            "pair_id": np.array(self.pair_id, dtype=str), "tile_idx": np.array(self.tile_idx, np.int32),
            "tile_stem": np.array(self.stems, dtype=str), "tile_alias": np.array(self.aliases, dtype=str),
            "node_off": off(self.n_nodes), "node_x": cat(self.node_x, (0, Fn), np.float32),
            "edge_off": off(self.n_edges), "edge_pairs": cat(self.edges, (0, 2), np.int32),
            "centroids": cat(self.cen, (0, 2), np.int32),
            "start_goal": cat(self.sg, (0, 4), np.int32), "start_node": cat(self.sn, (0,), np.int32),
            "goal_node": cat(self.gn, (0,), np.int32),
            "cand_off": off([len(c) for c in self.cn]), "cand_nodes": cat(self.cn, (0,), np.int32),
            "cand_x": cat(self.cx, (0, K, Fc), np.float32),
            "variant_keys": np.array(VKEYS, dtype=str), "node_names": np.array(NODE_FEATURES, dtype=str),
            "cand_names": np.array(CAND_FEATURES, dtype=str)}


# --------------------------------------------------------------------------- plan
def read_pairs(set_name: str, pairs_per_tile: int):
    from scripts.corridor_p0 import SETS
    cfg = SETS[set_name]
    with open(_abs(cfg["manifest"])) as f:
        man = {f"{r['alias']}_r{r['row']}_c{r['col']}": r for r in csv.DictReader(f)}
    pairs = defaultdict(list)
    with open(_abs(cfg["pairs"])) as f:
        for r in csv.DictReader(f):
            if int(r["k"]) < pairs_per_tile:
                pairs[r["stem"]].append(r)
    return cfg, man, pairs


def select_stems(stems, man, num_shards, shard_index, max_tiles=None, one_per_location=False):
    stems = sorted(stems)
    if one_per_location:
        first = {}
        for s in stems:
            first.setdefault(man[s]["alias"], s)
        stems = sorted(first.values())
    stems = stems[shard_index::num_shards]
    if max_tiles is not None:
        stems = stems[:max_tiles]
    return stems


def load_judge_tile(cfg, rec, stem, mapper, params):
    """Graph (D017 check), truth arrays, judge maps and load_tile's x5 node-mean check (on p_full)."""
    import torch
    from src.evaluation.path_scoring import pixel_cost_grid
    from src.planning.judge_candidates import judge_maps
    d = torch.load(str(_abs(cfg["graph_dir"]) / cfg["split"] / f"{stem}.pt"), weights_only=False)
    if (d.graph_stats or {}).get("use_target_for_slic") is not False:
        sys.exit(f"{stem}: graph not built leak-free (D017)")
    x_stored = d.x.numpy().astype(np.float32)
    if x_stored.shape[1] != 11:
        sys.exit(f"{stem}: stored x has {x_stored.shape[1]} columns, expected 11")
    risk = np.load(rec["risk_npy"]).astype(np.float32)
    valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk)
    hazard = np.load(rec["hazard_npy"])
    image = np.load(rec["image_npy"]).astype(np.float32)
    t0 = time.perf_counter()
    maps = judge_maps(image, rec["alias"], cfg["split"], mapper)
    cnn_s = time.perf_counter() - t0
    pm = d.pixel_membership.numpy().astype(np.int64)
    n = int(pm.max()) + 1
    if n != x_stored.shape[0]:
        sys.exit(f"{stem}: pm has {n} regions, stored x {x_stored.shape[0]} rows")
    prob = maps["p_full"]
    mean = np.bincount(pm.ravel(), prob.astype(np.float64).ravel(), n) / np.bincount(pm.ravel(), minlength=n)
    diff = float(np.abs(mean - x_stored[:, 5].astype(np.float64)).max())
    if diff > NODE_MEAN_TOL:
        sys.exit(f"{stem}: CNN map does not reproduce stored node means (max |d| {diff:.2e})")
    T = dict(pm=pm, n=n, hazard=hazard, valid=valid, risk=risk, cost_true=pixel_cost_grid(risk, valid, params),
             px_m=float(rec.get("pixel_size_m") or 1.0))
    return T, maps, x_stored, diff, cnn_s


# --------------------------------------------------------------------------- resumable shard (chunks)
RESUME_SCHEMA = 1
EXIT_STOPPED, EXIT_IDENTITY = 3, 4                    # --stop_after_chunks / parts identity or state problem
DEFAULT_CHUNK_TILES = 50
CODE_FILES = ("scripts/judge_candidates.py", "src/planning/judge_candidates.py", "src/planning/judge_features.py",
              "src/planning/corridor.py", "src/planning/risk_costs.py", "src/evaluation/path_scoring.py",
              "src/evaluation/cnn_maps.py", "src/models/risk_model.py", "configs/gnn.yaml")
NPZ_KEYS: tuple[str, ...] = tuple(NpzBuilder().arrays())      # key order of every npz (chunk and final)
NPZ_OFFSETS = {"node_off": "node_x", "edge_off": "edge_pairs", "cand_off": "cand_nodes"}  # CSR offset -> data
NPZ_CONST = ("variant_keys", "node_names", "cand_names")
NPZ_CONCAT = tuple(k for k in NPZ_KEYS if k not in NPZ_OFFSETS and k not in NPZ_CONST and k != "tile_idx")
CHUNK_RE = re.compile(r"c(\d{5})_(outcomes\.csv|per_tile\.csv|cands\.npz|done\.json)")
PARTS_META = ("identity.json", "runs.json")


@dataclass
class ShardJob:
    """One shard's work: the ordered tile list and the per-tile function (injectable: tests use synthetic
    tiles, production uses make_real_job). tile_fn(stem) -> (plan_tile output, per_tile row)."""
    stems: list[str]
    alias_of: dict[str, str]
    pair_keys: dict[str, list[str]]       # stem -> ["pair_id|s_r|s_c|g_r|g_c|dist_px", ...] (run identity)
    ckpt_of_alias: dict[str, str]
    tile_fn: Callable[[str], tuple[dict, dict]]
    identity_extra: dict = field(default_factory=dict)
    meta_fn: Callable[[], dict] = dict    # extra meta at the end of an invocation (device, memory peaks)


def parts_dir(outs: dict[str, Path]) -> Path:
    """<prefix>_<set>_shard<i>of<n>_parts/ beside the shard's CSV outputs."""
    o = outs["outcomes"]
    return o.with_name(o.name[: -len("_outcomes.csv")] + "_parts")


def chunk_files(parts: Path, j: int) -> dict[str, Path]:
    b = f"c{j:05d}"
    return {"outcomes": parts / f"{b}_outcomes.csv", "per_tile": parts / f"{b}_per_tile.csv",
            "npz": parts / f"{b}_cands.npz", "done": parts / f"{b}_done.json"}


def shard_state(args) -> str:
    """fresh | resume (parts, no final file) | done | done_parts_left | partial (some final files only)."""
    outs = shard_paths(args)
    have = [p.exists() for p in outs.values()]
    parts = parts_dir(outs).exists()
    if all(have):
        return "done_parts_left" if parts else "done"
    if any(have):
        return "partial"
    return "resume" if parts else "fresh"


def _sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(_abs(p), "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha256_lines(lines) -> str:
    h = hashlib.sha256()
    for s in lines:
        h.update(str(s).encode("utf-8") + b"\n")
    return h.hexdigest()


def _jsonable(x):
    return json.loads(json.dumps(x, default=str))


def run_identity(args, job: ShardJob) -> dict:
    """Everything that determines a shard's outputs; a resume is allowed only if this matches exactly."""
    return _jsonable({
        "schema": RESUME_SCHEMA, "set": args.set, "pairs_per_tile": int(args.pairs_per_tile),
        "num_shards": args.num_shards, "shard_index": args.shard_index, "chunk_tiles": args.chunk_tiles,
        "max_tiles": args.max_tiles, "one_per_location": bool(args.one_per_location), "device": args.device,
        "n_tiles": len(job.stems), "stems_sha256": _sha256_lines(job.stems),
        "pairs_sha256": _sha256_lines(k for s in job.stems for k in job.pair_keys[s]),
        "ckpt_of_alias": dict(sorted(job.ckpt_of_alias.items())), "variant_keys": list(VKEYS),
        "node_names": list(NODE_FEATURES), "cand_names": list(CAND_FEATURES), "npz_keys": list(NPZ_KEYS),
        **job.identity_extra})


def _stop(msg: str, code: int):
    print(msg, file=sys.stderr, flush=True)
    sys.exit(code)


def open_parts(parts: Path, identity: dict, chunks: list[list[str]]) -> set[int]:
    """Create or reopen the parts dir; return the indices of completed chunks.

    Reopen: the stored identity must equal `identity` exactly (else exit EXIT_IDENTITY, nothing touched);
    leftover *.tmp files and the files of chunks without a done marker (the chunk in progress) are deleted.
    """
    ident = parts / "identity.json"
    if not parts.exists():
        parts.mkdir(parents=True)
    else:
        names = [f.name for f in parts.iterdir()]
        stray = [n for n in names if not (n.endswith(".tmp") or n in PARTS_META or CHUNK_RE.fullmatch(n))]
        if stray:
            _stop(f"{parts}: unexpected files {stray[:5]} - not resuming", EXIT_IDENTITY)
        if ident.exists():
            have = json.loads(ident.read_text())
            if have != identity:
                keys = sorted(k for k in set(have) | set(identity) if have.get(k) != identity.get(k))
                _stop(f"{parts}: run identity differs from the stored one in {keys} - refusing to mix runs "
                      "(remove the parts dir to start over, or rerun with the original settings and code)",
                      EXIT_IDENTITY)
        elif any(CHUNK_RE.fullmatch(n) for n in names):
            _stop(f"{parts}: chunk files without identity.json - cannot verify the run, not resuming", EXIT_IDENTITY)
        for f in parts.glob("*.tmp"):
            f.unlink()
            print(f"removed leftover temp file {f.name}", flush=True)
    if not ident.exists():
        os.replace(write_text_tmp(ident, json.dumps(identity, indent=2)), ident)
    done = set()
    for f in parts.iterdir():
        m = CHUNK_RE.fullmatch(f.name)
        if m and int(m.group(1)) >= len(chunks):
            _stop(f"{parts}: chunk file {f.name} beyond the {len(chunks)} chunks of this run", EXIT_IDENTITY)
    for j, cs in enumerate(chunks):
        cf = chunk_files(parts, j)
        if cf["done"].exists():
            d = json.loads(cf["done"].read_text())
            if d.get("stems") != cs or not all(cf[k].exists() for k in ("outcomes", "per_tile", "npz")):
                _stop(f"{parts}: chunk {j} is marked done but inconsistent with this run", EXIT_IDENTITY)
            done.add(j)
        else:
            for k in ("outcomes", "per_tile", "npz"):
                if cf[k].exists():
                    cf[k].unlink()
                    print(f"removed file of unfinished chunk {j}: {cf[k].name}", flush=True)
    return done


def write_chunk(parts: Path, j: int, stems: list[str], nb: NpzBuilder, rows: list[dict], tiles: list[dict]):
    """Chunk j's npz (chunk-local offsets), per_tile and outcomes, each temp-then-rename; done marker last."""
    if not rows or len(tiles) != len(stems):
        sys.exit(f"chunk {j}: {len(rows)} pairs / {len(tiles)} tiles for {len(stems)} stems")
    arrays = nb.arrays()
    if not (np.isfinite(arrays["cand_x"]).all() and np.isfinite(arrays["node_x"]).all()):
        sys.exit(f"chunk {j}: non-finite values in cand_x / node_x")
    cf = chunk_files(parts, j)
    for tmp, final in ((write_npz_tmp(cf["npz"], **arrays), cf["npz"]),
                       (write_csv_tmp(cf["per_tile"], tiles), cf["per_tile"]),
                       (write_csv_tmp(cf["outcomes"], rows), cf["outcomes"])):
        os.replace(tmp, final)
    done = {"stems": stems, "n_tiles": len(stems), "n_pairs": len(rows), "n_nodes": int(len(arrays["node_x"])),
            "n_edges": int(len(arrays["edge_pairs"])), "n_cand_nodes": int(len(arrays["cand_nodes"])),
            "pairs_per_stem": np.bincount(arrays["tile_idx"], minlength=len(stems)).tolist(),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.replace(write_text_tmp(cf["done"], json.dumps(done)), cf["done"])


# ---- merge
def merged_key(key: str, chunks) -> np.ndarray:
    """One array of the merged shard from per-chunk npz arrays (dicts or NpzFiles) with chunk-local
    offsets: CSR offsets and tile_idx are rebased, constants must agree, everything else concatenates."""
    if key in NPZ_CONST:
        first = chunks[0][key]
        if any(not np.array_equal(c[key], first) for c in chunks[1:]):
            raise ValueError(f"{key} differs between chunks")
        return first
    if key in NPZ_OFFSETS:
        out, base = [np.zeros(1, np.int64)], 0
        for c in chunks:
            a = np.asarray(c[key], np.int64)
            if a[0] != 0 or a[-1] != len(c[NPZ_OFFSETS[key]]):
                raise ValueError(f"{key}: chunk offsets do not start at 0 / end at the data length")
            out.append(a[1:] + base)
            base += int(a[-1])
        return np.concatenate(out)
    if key == "tile_idx":
        out, base = [], 0
        for c in chunks:
            out.append(np.asarray(c[key], np.int64) + base)
            base += len(c["tile_stem"])
        return np.concatenate(out).astype(np.int32)
    return np.concatenate([c[key] for c in chunks])


def merge_npz(chunks) -> dict[str, np.ndarray]:
    return {k: merged_key(k, chunks) for k in NPZ_KEYS}


def write_npz_streaming_tmp(path, chunks) -> Path:
    """np.savez-equivalent (ZIP_STORED, zip64, format.write_array) written one merged key at a time, so the
    merge never holds the whole shard twice in memory."""
    tmp = _tmp(path)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for key in NPZ_KEYS:
            arr = np.asanyarray(merged_key(key, chunks))
            with zf.open(key + ".npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, arr, allow_pickle=False)
            del arr
    return tmp


def merge_csv_tmp(path, files) -> Path:
    """Byte concatenation of chunk CSVs written by write_csv_tmp: one header (identical in every chunk)
    plus every body; equals the single-pass DictWriter output for the same rows."""
    tmp = _tmp(path)
    header = None
    with open(tmp, "wb") as out:
        for f in files:
            with open(f, "rb") as fh:
                h = fh.readline()
                if header is None:
                    header = h
                    out.write(h)
                elif h != header:
                    raise ValueError(f"{f}: CSV header differs from the first chunk")
                body = fh.read()
                if body and not body.endswith(b"\n"):
                    raise ValueError(f"{f}: truncated CSV")
                out.write(body)
    return tmp


def verify_merged(npz_path, per_tile_path, outcomes_path, stems: list[str], dones: list[dict]) -> dict:
    """Structural check of a merged shard (temp or final files); raises ValueError on any problem."""
    n_pairs = sum(d["n_pairs"] for d in dones)
    T, K = len(stems), len(VKEYS)
    with np.load(npz_path) as z:
        if list(z.files) != list(NPZ_KEYS):
            raise ValueError(f"npz keys {z.files} != {list(NPZ_KEYS)}")
        a = {k: z[k] for k in NPZ_KEYS}
    err = []
    if list(a["tile_stem"]) != stems:
        err.append("tile_stem != stems")
    for off, data, n in (("node_off", "node_x", T + 1), ("edge_off", "edge_pairs", T + 1),
                         ("cand_off", "cand_nodes", n_pairs * K + 1)):
        o = a[off]
        if len(o) != n or o[0] != 0 or np.any(np.diff(o) < 0) or o[-1] != len(a[data]):
            err.append(f"{off} inconsistent")
    for key, col in (("node_x", "n_nodes"), ("edge_pairs", "n_edges"), ("cand_nodes", "n_cand_nodes")):
        if len(a[key]) != sum(d[col] for d in dones):
            err.append(f"{key} length != sum of chunk {col}")
    if len(a["centroids"]) != len(a["node_x"]):
        err.append("centroids length != node_x length")
    ti = a["tile_idx"]
    if len(ti) != n_pairs or (n_pairs and (ti[0] < 0 or ti[-1] >= T or np.any(np.diff(ti) < 0))):
        err.append("tile_idx out of order / range")
    elif n_pairs and np.bincount(ti, minlength=T).tolist() != [n for d in dones for n in d["pairs_per_stem"]]:
        err.append("pairs per tile differ from the chunks")
    for key in ("start_goal", "start_node", "goal_node", "pair_id", "cand_x"):
        if len(a[key]) != n_pairs:
            err.append(f"{key} has {len(a[key])} rows, expected {n_pairs}")
    if len(set(a["pair_id"].tolist())) != len(a["pair_id"]):
        err.append("duplicate pair_id")
    if not (np.isfinite(a["node_x"]).all() and np.isfinite(a["cand_x"]).all()):
        err.append("non-finite node_x / cand_x")
    with open(outcomes_path, newline="") as fh:
        rd = csv.reader(fh)
        ip = next(rd).index("pair_id")
        ids = [r[ip] for r in rd]
    if ids != a["pair_id"].tolist():
        err.append(f"outcomes pair_ids ({len(ids)}) != npz pair_id ({len(a['pair_id'])})")
    with open(per_tile_path, newline="") as fh:
        rd = csv.reader(fh)
        isn = next(rd).index("stem")
        pts = [r[isn] for r in rd]
    if pts != stems:
        err.append("per_tile stems != stems")
    if err:
        raise ValueError("; ".join(err))
    return {"n_tiles": T, "n_pairs": n_pairs, "n_nodes": int(len(a["node_x"])),
            "n_edges": int(len(a["edge_pairs"])), "n_cand_nodes": int(len(a["cand_nodes"]))}


def finalize_shard(args, job: ShardJob, outs, parts: Path, chunks, runs: list[dict]) -> dict:
    """Merge the chunks into the four final files (temp, verify, rename, verify again), then remove parts."""
    files = [chunk_files(parts, j) for j in range(len(chunks))]
    dones = [json.loads(cf["done"].read_text()) for cf in files]
    if [s for d in dones for s in d["stems"]] != job.stems:
        _stop(f"{parts}: chunk stems do not concatenate to the shard's tile list", EXIT_IDENTITY)
    zs = [np.load(cf["npz"]) for cf in files]
    try:
        tmp_npz = write_npz_streaming_tmp(outs["npz"], zs)
    finally:
        for z in zs:
            z.close()
    tmp_pt = merge_csv_tmp(outs["per_tile"], [cf["per_tile"] for cf in files])
    tmp_oc = merge_csv_tmp(outs["outcomes"], [cf["outcomes"] for cf in files])
    try:
        summary = verify_merged(tmp_npz, tmp_pt, tmp_oc, job.stems, dones)
    except ValueError as e:
        sys.exit(f"merge verification failed ({e}); parts kept in {parts}")
    with open(tmp_pt, newline="") as fh:
        tile_s = sum(float(r["seconds"]) for r in csv.DictReader(fh) if r.get("seconds") not in (None, ""))
    meta = {"set": args.set, "n_tiles": summary["n_tiles"], "n_pairs": summary["n_pairs"],
            "pairs_per_tile": int(args.pairs_per_tile), "variant_keys": list(VKEYS), "smoke": _smoke(args),
            "args": vars(args), "npz": str(outs["npz"]), "chunk_tiles": args.chunk_tiles, "n_chunks": len(chunks),
            "wall_s": float(sum(r.get("wall_s", 0.0) for r in runs)), "tile_seconds_sum": tile_s,
            "invocations": runs, "identity": json.loads((parts / "identity.json").read_text()), **job.meta_fn()}
    tmp_meta = write_text_tmp(outs["meta"], json.dumps(meta, indent=2, default=str))
    for tmp, final in ((tmp_meta, outs["meta"]), (tmp_npz, outs["npz"]), (tmp_pt, outs["per_tile"]),
                       (tmp_oc, outs["outcomes"])):                      # outcomes last marks the shard done
        os.replace(tmp, final)
    try:
        verify_merged(outs["npz"], outs["per_tile"], outs["outcomes"], job.stems, dones)
    except ValueError as e:
        sys.exit(f"final files failed verification ({e}); parts kept in {parts}")
    shutil.rmtree(parts)
    return meta


def run_shard(args, job: ShardJob, outs: dict[str, Path]) -> dict:
    """Plan a shard in chunks of --chunk_tiles tiles with resume from <shard>_parts/, then merge."""
    if not job.stems:
        sys.exit("no tiles selected")
    C = args.chunk_tiles
    chunks = [job.stems[i:i + C] for i in range(0, len(job.stems), C)]
    for p in outs.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    parts = parts_dir(outs)
    done = open_parts(parts, run_identity(args, job), chunks)
    runs_path = parts / "runs.json"
    runs = json.loads(runs_path.read_text()) if runs_path.exists() else []
    run = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), "chunks_done_at_start": len(done)}
    runs.append(run)

    def save_runs():
        os.replace(write_text_tmp(runs_path, json.dumps(runs, indent=2)), runs_path)

    save_runs()
    todo = [j for j in range(len(chunks)) if j not in done]
    print(f"{args.set} shard {args.shard_index}/{args.num_shards}: {len(job.stems)} tiles in {len(chunks)} chunks "
          f"of {C} | {len(done)} done, {len(todo)} to plan | {args.pairs_per_tile} pairs/tile", flush=True)
    t_start = time.time()
    n_tiles_new = 0
    for n_new, j in enumerate(todo, 1):
        nb, rows, tiles = NpzBuilder(), [], []
        for stem in chunks[j]:
            out, trow = job.tile_fn(stem)
            nb.add(stem, job.alias_of[stem], out)
            rows += out["rows"]
            tiles.append(trow)
        write_chunk(parts, j, chunks[j], nb, rows, tiles)
        done.add(j)
        n_tiles_new += len(chunks[j])
        el = time.time() - t_start
        left = sum(len(chunks[k]) for k in range(len(chunks)) if k not in done)
        print(f"chunk {j + 1}/{len(chunks)} written | {len(job.stems) - left}/{len(job.stems)} tiles | "
              f"{el / 60:.1f} min this run | ETA {el / n_tiles_new * left / 60:.1f} min", flush=True)
        if args.stop_after_chunks is not None and n_new >= args.stop_after_chunks and left:
            run.update({"ended": time.strftime("%Y-%m-%d %H:%M:%S"), "chunks_planned": n_new,
                        "wall_s": time.time() - t_start, "outcome": "stopped (--stop_after_chunks)"})
            save_runs()
            _stop(f"stopped after {n_new} chunk(s) (--stop_after_chunks); rerun the same command to resume",
                  EXIT_STOPPED)
    run.update({"ended": time.strftime("%Y-%m-%d %H:%M:%S"), "chunks_planned": len(todo),
                "wall_s": time.time() - t_start, "outcome": "merged"})
    save_runs()
    meta = finalize_shard(args, job, outs, parts, chunks, runs)
    print(json.dumps({k: meta.get(k) for k in ("set", "n_tiles", "n_pairs", "wall_s", "device")}), flush=True)
    return meta


# --------------------------------------------------------------------------- plan (production job)
def make_real_job(args) -> ShardJob:
    """Production tile function: graph + truth + judge maps (CNN on args.device, created lazily so a
    merge-only resume never touches the GPU) -> plan_tile."""
    import torch
    from src.evaluation.cnn_maps import FULL_CKPT, CnnMapper, ckpt_for_location
    from src.planning.astar import load_planning_config
    if args.threads:
        torch.set_num_threads(args.threads)
    params = load_planning_config()
    cfg, man, pairs = read_pairs(args.set, args.pairs_per_tile)
    if cfg["split"] != args.set:
        sys.exit(f"SETS[{args.set!r}] has split {cfg['split']!r}")
    stems = select_stems(pairs, man, args.num_shards, args.shard_index, args.max_tiles, args.one_per_location)
    alias_of = {s: man[s]["alias"] for s in stems}
    for s in stems:
        if any(p["stem"] != s or p["alias"] != alias_of[s] for p in pairs[s]):
            sys.exit(f"{s}: pairs-file stem/alias mismatch")
    ckpt_of_alias = {a: ckpt_for_location(a, args.set) for a in sorted(set(alias_of.values()))}
    for a, ck in ckpt_of_alias.items():
        if (args.set == "val") != (ck == FULL_CKPT):
            sys.exit(f"{a}: unexpected CNN {ck} for set {args.set}")
    pair_keys = {s: [f"{p['pair_id']}|{p['start_r']}|{p['start_c']}|{p['goal_r']}|{p['goal_c']}|{p['dist_px']}"
                     for p in pairs[s]] for s in stems}
    missing = [f for f in CODE_FILES if not _abs(f).exists()]
    if missing:
        sys.exit(f"code files for the run identity not found: {missing}")
    identity_extra = {"code_sha256": {f: _sha256_file(f) for f in CODE_FILES},
                      "data_sha256": {cfg["manifest"]: _sha256_file(cfg["manifest"]),
                                      cfg["pairs"]: _sha256_file(cfg["pairs"])},
                      "ckpt_sha256": {ck: _sha256_file(ck) for ck in sorted(set(ckpt_of_alias.values()))},
                      "graph_dir": cfg["graph_dir"], "planning_params": params,
                      "torch": torch.__version__, "numpy": np.__version__}
    state = {"mapper": None}

    def tile_fn(stem):
        if state["mapper"] is None:
            state["mapper"] = CnnMapper(args.device)
            print(f"CNN device {state['mapper'].device} | torch threads {torch.get_num_threads()}", flush=True)
        t0 = time.perf_counter()
        T, maps, x_stored, diff, cnn_s = load_judge_tile(cfg, man[stem], stem, state["mapper"], params)
        out = plan_tile(T, maps, x_stored, pairs[stem], params)
        row = {"stem": stem, "alias": alias_of[stem], "n_nodes": T["n"], "node_mean_diff": diff,
               "seconds": time.perf_counter() - t0, "n_pairs": len(pairs[stem]),
               "n_edges": int(out["edges"].shape[0]), "cnn_s": cnn_s, "plans_s": out["plans_s"],
               "pairs_s": out["pairs_s"], "ckpt": ckpt_of_alias[alias_of[stem]]}
        return out, row

    def meta_fn():
        m = state["mapper"]
        meta = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                "device": str(m.device) if m is not None else args.device,
                "torch_threads": torch.get_num_threads(), "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "env_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                               "CUDA_VISIBLE_DEVICES")}}
        try:
            import psutil
            mi = psutil.Process().memory_info()
            meta["peak_wset_gb"] = getattr(mi, "peak_wset", float("nan")) / 2 ** 30
            meta["peak_commit_gb"] = getattr(mi, "peak_pagefile", float("nan")) / 2 ** 30
        except ImportError:
            pass
        if m is not None and m.device.type == "cuda":               # review L4: GPU headroom per process
            meta["cuda_device"] = torch.cuda.get_device_name(0)
            meta["cuda_max_mem_allocated_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            meta["cuda_max_mem_reserved_gb"] = torch.cuda.max_memory_reserved() / 2 ** 30
        meta["note_memory"] = "peaks of the last invocation (the one that merged)"
        return meta

    return ShardJob(stems, alias_of, pair_keys, ckpt_of_alias, tile_fn, identity_extra, meta_fn)


def run_plan(args, job: ShardJob | None = None):
    """Mode plan. Guards run before anything is loaded; `job` is injectable (tests), else make_real_job."""
    smoke = _smoke(args)
    if args.set not in SETS_ALLOWED:
        sys.exit(f"--set {args.set!r} not allowed (train/val only; the test split is never touched)")
    if (args.max_tiles is not None or args.one_per_location) and not smoke:
        sys.exit("--max_tiles / --one_per_location need 'smoke' in --out_prefix")
    if getattr(args, "stop_after_chunks", None) is not None and not smoke:
        sys.exit("--stop_after_chunks needs 'smoke' in --out_prefix")
    if args.chunk_tiles < 1:
        sys.exit("--chunk_tiles must be >= 1")
    outs = shard_paths(args)
    st = shard_state(args)
    if st in ("done", "done_parts_left", "partial"):
        refuse_existing(outs.values())          # exits with the list of existing final files
    if args.pairs_per_tile is None:
        args.pairs_per_tile = DEFAULT_PAIRS[args.set]
    if not smoke and not full_pairs_ok(args.set, args.pairs_per_tile):
        sys.exit(f"--pairs_per_tile {args.pairs_per_tile} not allowed on a full {args.set} run "
                 f"(allowed {FULL_PAIRS_ALLOWED[args.set]}; D038)")
    if job is None:
        job = make_real_job(args)
    return run_shard(args, job, outs)


# --------------------------------------------------------------------------- check
def find_shards(args) -> list[dict[str, Path]]:
    """All shards of one --num_shards for <prefix>_<set>: every one of the four files present."""
    pre = _abs(args.out_prefix)
    rx = re.compile(re.escape(f"{pre.name}_{args.set}_shard") + r"(\d+)of(\d+)_outcomes\.csv$")
    found = set()
    for f in pre.parent.glob(f"{pre.name}_{args.set}_shard*of*_outcomes.csv"):
        m = rx.fullmatch(f.name)
        if m:
            found.add((int(m.group(1)), int(m.group(2))))
    ns = {n for _, n in found}
    if len(ns) != 1:
        sys.exit(f"expected shards of exactly one --num_shards for {pre}_{args.set}, got {sorted(ns)}")
    n = ns.pop()
    missing = [i for i in range(n) if (i, n) not in found]
    if missing:
        sys.exit(f"missing shards {missing} of {n}")
    out = []
    for i in range(n):
        p = shard_paths(args, i, n)
        for k, v in p.items():
            if not v.exists():
                sys.exit(f"incomplete shard {i}of{n}: no {v}")
        out.append(p)
    return out


def _fv(v) -> float:
    if v is None or v in ("", "nan"):
        return math.nan
    return float(v)


def read_ref(prefix: str, cols: list[str], want: set[str]) -> dict[str, dict[str, str]]:
    """{pair_id: {col: value}} from <prefix>_shard*of5_per_pair.csv, only `cols`, only pairs in `want`."""
    pre = _abs(prefix)
    out = {}
    for f in sorted(pre.parent.glob(f"{pre.name}_shard*of5_per_pair.csv")):
        with open(f, newline="") as fh:
            rd = csv.reader(fh)
            head = next(rd)
            ix = {c: head.index(c) for c in cols}
            ip = head.index("pair_id")
            for r in rd:
                if r[ip] in want:
                    out[r[ip]] = {c: r[j] for c, j in ix.items()}
    return out


def compare_ref(rows, ref, ours: str, theirs: str, compare_found: bool) -> dict:
    """found / success of `ours` vs `theirs`; reference success NaN (not found) counts as 0."""
    s_mis, f_mis, n, agree = [], 0, 0, 0
    for r in rows:
        e = ref.get(r["pair_id"])
        if e is None:
            continue
        n += 1
        se = _fv(e[f"{theirs}|success"])
        se = 0.0 if not np.isfinite(se) else se
        ok_s = _fv(r[f"{ours}|success"]) == se
        ok_f = (not compare_found) or _fv(r[f"{ours}|found"]) == _fv(e[f"{theirs}|found"])
        if not ok_s:
            s_mis.append(r["pair_id"])
        if not ok_f:
            f_mis += 1
        agree += int(ok_s and ok_f)
    return {"n_compared": n, "success_mismatch": len(s_mis), "found_mismatch": f_mis,
            "agree_frac": agree / n if n else math.nan, "mismatched_pairs": s_mis[:20]}


def run_check(args):
    if args.set not in SETS_ALLOWED:
        sys.exit(f"--set {args.set!r} not allowed")
    from src.evaluation.cnn_maps import FULL_CKPT, ckpt_for_location
    smoke = _smoke(args)
    refuse_existing([check_json_path(args.out_prefix, args.set, True)])
    shards = find_shards(args)
    res = {"set": args.set, "n_shards": len(shards), "smoke": smoke, "checks": {}}
    chk = res["checks"]
    rows, all_ids, metas, ppt = [], [], [], set()
    struct_err, ck_cache = [], {}
    for p in shards:
        with open(p["outcomes"], newline="") as fh:
            rs = list(csv.DictReader(fh))
        meta = json.loads(p["meta"].read_text())
        metas.append({k: meta.get(k) for k in ("device", "n_tiles", "n_pairs", "pairs_per_tile", "wall_s")})
        ppt.add(meta.get("pairs_per_tile"))
        z = np.load(p["npz"])
        name = p["npz"].name
        if list(z["variant_keys"]) != list(VKEYS) or list(z["node_names"]) != list(NODE_FEATURES) \
                or list(z["cand_names"]) != list(CAND_FEATURES):
            struct_err.append(f"{name}: variant_keys / node_names / cand_names differ")
        if not np.isfinite(z["cand_x"]).all() or not np.isfinite(z["node_x"]).all():
            struct_err.append(f"{name}: non-finite cand_x / node_x")
        P, K = len(z["pair_id"]), len(VKEYS)
        if list(z["pair_id"]) != [r["pair_id"] for r in rs]:
            struct_err.append(f"{name}: pair_id order differs from outcomes")
        T = len(z["tile_stem"])
        if (len(z["node_off"]) != T + 1 or len(z["edge_off"]) != T + 1 or z["node_off"][-1] != len(z["node_x"])
                or z["edge_off"][-1] != len(z["edge_pairs"]) or len(z["centroids"]) != len(z["node_x"])
                or len(z["cand_off"]) != P * K + 1 or z["cand_off"][-1] != len(z["cand_nodes"])
                or z["cand_x"].shape != (P, K, len(CAND_FEATURES)) or z["start_goal"].shape != (P, 4)
                or len(z["tile_idx"]) != P or np.any(np.diff(z["cand_off"]) < 0)):
            struct_err.append(f"{name}: CSR / shape inconsistency")
        else:
            # review L3: tile index vs outcomes stem/alias, per_tile order and the CNN of every tile
            ti = z["tile_idx"]
            if (list(z["tile_stem"][ti]) != [r["stem"] for r in rs]
                    or list(z["tile_alias"][ti]) != [r["alias"] for r in rs]):
                struct_err.append(f"{name}: tile_stem/tile_alias[tile_idx] != outcomes stem/alias")
            with open(p["per_tile"], newline="") as fh:
                pt = list(csv.DictReader(fh))
            if [t["stem"] for t in pt] != list(z["tile_stem"]):
                struct_err.append(f"{name}: per_tile stems != npz tile_stem")
            for t in pt:
                if t["alias"] not in ck_cache:
                    ck_cache[t["alias"]] = ckpt_for_location(t["alias"], args.set)
                want_ck = ck_cache[t["alias"]]
                if t["ckpt"] != want_ck or (args.set == "val") != (t["ckpt"] == FULL_CKPT):
                    struct_err.append(f"{name}: tile {t['stem']} ckpt {t['ckpt']} (expected {want_ck})")
                    break
            nn = np.diff(z["node_off"])[z["tile_idx"]]
            if np.any(z["start_node"] >= nn) or np.any(z["goal_node"] >= nn) or np.any(z["start_node"] < 0):
                struct_err.append(f"{name}: start/goal node out of range")
            for t in range(T):
                e = z["edge_pairs"][z["edge_off"][t]:z["edge_off"][t + 1]]
                if len(e) and (e.max() >= np.diff(z["node_off"])[t] or e.min() < 0):
                    struct_err.append(f"{name}: edge ids out of range in tile {t}")
                    break
            fcol = CAND_FEATURES.index("found")
            f_npz = z["cand_x"][:, :, fcol]
            f_csv = np.array([[_fv(r[f"{k}|found"]) for k in VKEYS] for r in rs]).reshape(P, K)
            if not np.array_equal(f_npz, f_csv):
                struct_err.append(f"{name}: cand_x found != outcomes found")
            nc = np.diff(z["cand_off"]).reshape(P, K)
            if np.any((f_csv > 0) & (nc == 0)):
                struct_err.append(f"{name}: found candidate without corridor nodes")
        rows += rs
        all_ids += [r["pair_id"] for r in rs]
    chk["structure"] = {"pass": not struct_err, "errors": struct_err[:20]}
    chk["unique_pair_ids"] = {"pass": len(set(all_ids)) == len(all_ids), "n_pairs": len(all_ids)}
    chk["same_pairs_per_tile"] = {"pass": len(ppt) == 1, "values": sorted(map(str, ppt))}
    if not smoke:
        k = next(iter(ppt)) if len(ppt) == 1 else None
        ok_k = k is not None and full_pairs_ok(args.set, k)              # review M2: D038 pair sets only
        exp = N_FULL[args.set]["tiles"] * min(int(k), N_FULL[args.set]["pairs_per_tile_avail"]) if ok_k else -1
        chk["full_count"] = {"pass": ok_k and len(all_ids) == exp, "n_pairs": len(all_ids), "expected": exp,
                             "pairs_per_tile": k, "allowed": list(FULL_PAIRS_ALLOWED[args.set])}
    want = set(all_ids)
    if args.set == "val":
        cols = ["pair_id"] + [f"{k}|{m}" for k in VKEYS for m in ("found", "success")]
        ref = read_ref(E027_PREFIX, cols[1:], want)
        chk["e027_coverage"] = {"pass": len(ref) == len(want), "n_matched": len(ref), "n_pairs": len(want)}
        for k in VKEYS:
            c = compare_ref(rows, ref, k, k, compare_found=True)
            if k in E027_EXACT:
                c["rule"] = "exact"
                c["pass"] = c["success_mismatch"] == 0 and c["found_mismatch"] == 0 and c["n_compared"] > 0
            else:
                c["rule"] = f"agree_frac >= {UCB_MIN_AGREE}"
                c["pass"] = bool(c["agree_frac"] >= UCB_MIN_AGREE)
            chk[f"e027|{k}"] = c
            print(f"E027 {k:>14s}: compared {c['n_compared']}, success mismatch {c['success_mismatch']}, "
                  f"found mismatch {c['found_mismatch']} ({c['rule']})", flush=True)
    else:
        ref = read_ref(E026_TRAIN_PREFIX, ["sp_k1|found", "sp_k1|success"], want)
        chk["e026_coverage"] = {"pass": len(ref) == len(want), "n_matched": len(ref), "n_pairs": len(want)}
        c = compare_ref(rows, ref, BASE_KEY, "sp_k1", compare_found=False)
        c["found_mismatch_info"] = compare_ref(rows, ref, BASE_KEY, "sp_k1", compare_found=True)["found_mismatch"]
        c["pass"] = c["success_mismatch"] == 0 and c["n_compared"] > 0
        chk["e026_train|base|1|k1_vs_sp_k1"] = c
        print(f"E026 train sp_k1: compared {c['n_compared']}, success mismatch {c['success_mismatch']}", flush=True)
    res["shard_meta"] = metas
    res["pass"] = bool(all(v["pass"] for v in chk.values()))
    res["success_rate"] = {k: float(np.mean([_fv(r[f"{k}|success"]) for r in rows])) for k in VKEYS}
    res["found_rate"] = {k: float(np.mean([_fv(r[f"{k}|found"]) for r in rows])) for k in VKEYS}
    out_json = check_json_path(args.out_prefix, args.set, res["pass"])
    refuse_existing([out_json])
    os.replace(write_text_tmp(out_json, json.dumps(res, indent=2, default=float)), out_json)
    print(json.dumps({"pass": res["pass"], **{k: v["pass"] for k, v in chk.items()}}, indent=2), flush=True)
    print(f"wrote {out_json}", flush=True)
    if not res["pass"]:
        sys.exit(1)


# --------------------------------------------------------------------------- timing projection
def run_timing(args):
    """Project full-run wall time per set from the per_tile seconds found under --out_prefix (Step 5)."""
    pre = _abs(args.out_prefix)
    out_json = Path(f"{pre}_timing.json")
    refuse_existing([out_json])
    res = {"basis": "per_tile seconds of the given prefix (single process); projection assumes linear "
                    "scaling over parallel shards (no contention)", "sets": {}}
    for s in SETS_ALLOWED:
        tiles = []
        for f in sorted(pre.parent.glob(f"{pre.name}_{s}_shard*_per_tile.csv")):
            with open(f, newline="") as fh:
                tiles += list(csv.DictReader(fh))
        if not tiles:
            continue
        sec = np.array([float(t["seconds"]) for t in tiles])
        npair = np.array([float(t["n_pairs"]) for t in tiles])
        over = np.array([float(t["seconds"]) - float(t["pairs_s"]) for t in tiles])
        per_pair = float(np.sum([float(t["pairs_s"]) for t in tiles]) / npair.sum())
        ent = {"n_tiles": len(tiles), "sec_per_tile_mean": float(sec.mean()), "sec_per_tile_max": float(sec.max()),
               "pairs_per_tile_smoke": float(npair.mean()), "overhead_s_per_tile": float(over.mean()),
               "sec_per_pair": per_pair, "projection_h": {}}
        nt = N_FULL[s]["tiles"]
        ent["e027_basis_h"] = {}
        for ppt in ((DEFAULT_PAIRS[s], SUBSAMPLE_PAIRS) if s == "train" else (DEFAULT_PAIRS[s],)):
            tile_s = float(over.mean()) + ppt * per_pair
            for shards in sorted({5, 2, int(args.num_shards)}):
                ent["projection_h"][f"pairs{ppt}_shards{shards}"] = nt * tile_s / shards / 3600
                # brief basis (review L2): 8.4 ms wall per search unit at 5 shards, contention included
                ent["e027_basis_h"][f"pairs{ppt}_shards{shards}"] = (nt * ppt * len(VKEYS) * E027_MS_PER_UNIT
                                                                     / 1000 * 5 / shards / 3600)
        res["sets"][s] = ent
    if "train" in res["sets"]:
        key = f"pairs{DEFAULT_PAIRS['train']}_shards{args.num_shards}"
        h = res["sets"]["train"]["projection_h"][key]
        h_e = res["sets"]["train"]["e027_basis_h"][key]
        res["rule"] = {"threshold_h": SUBSAMPLE_HOURS, "shards": args.num_shards, "projected_train_h": h,
                       "train_pairs_per_tile": SUBSAMPLE_PAIRS if h > SUBSAMPLE_HOURS else DEFAULT_PAIRS["train"],
                       "e027_basis_train_h_reported": h_e,
                       "note": "decision from the smoke projection (brief Step 5); the E027 basis is reported "
                               "because the projection assumes no contention between parallel shards"}
    os.replace(write_text_tmp(out_json, json.dumps(res, indent=2)), out_json)
    print(json.dumps(res, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["plan", "check", "timing", "state"])
    ap.add_argument("--set", choices=list(SETS_ALLOWED), default="val")
    ap.add_argument("--num_shards", type=int, default=5)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--pairs_per_tile", type=int, default=None, help="default 10 on val, 5 on train")
    ap.add_argument("--max_tiles", type=int, default=None, help="smoke: first N tiles of the shard")
    ap.add_argument("--one_per_location", action="store_true", help="smoke: first tile of each location")
    ap.add_argument("--device", default="cuda", help="CNN device: cuda (default) | cpu | auto")
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = leave default)")
    ap.add_argument("--npz_dir", default=None, help="default results/judge (smoke: <prefix>_npz/)")
    ap.add_argument("--chunk_tiles", type=int, default=DEFAULT_CHUNK_TILES,
                    help="tiles per resumable chunk (part of the run identity)")
    ap.add_argument("--stop_after_chunks", type=int, default=None,
                    help="smoke/testing only: exit 3 after planning N chunks in this invocation (resume later)")
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()
    args.out_prefix = str(_abs(args.out_prefix))
    {"plan": run_plan, "check": run_check, "timing": run_timing, "state": run_state}[args.mode](args)


def run_state(args):
    """Print the shard state (fresh | resume | done | done_parts_left | partial) as the last line (runner)."""
    print(shard_state(args), flush=True)


if __name__ == "__main__":
    main()
