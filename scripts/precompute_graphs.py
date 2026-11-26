"""
precompute_graphs.py
--------------------
Phase 3a — Graph Precomputation: Build and cache PyG Data .pt files for all tiles.

Blueprint §17 Phase 3a:
  Input:  All tiles (train/val/test/OOD). Frozen Stage 3 CNN checkpoint.
  Process: Run CNN inference + Stage 5 graph construction on every tile.
  Duration: ~2 hours for 15,000 tiles.
  Verify:  Node count in expected range (120–700+), all 11 features within value
           bounds, no disconnected graphs.

This script:
  1. Loads the trained CNN model (Stage 3 checkpoint)
  2. For each tile .npy, runs CNN inference → graph construction (Stage 5)
  3. Saves the resulting PyG Data as a .pt file
  4. Validates each graph and reports statistics

Output:
  data/processed/graphs/{split}/{alias}_r{row}_c{col}.pt

CRITICAL (blueprint §12):
  If the CNN model is retrained, ALL precomputed graphs must be regenerated
  because H_learned values are baked into node features.

Run from project root:
    python scripts/precompute_graphs.py --cnn_ckpt checkpoints/cnn_best.pt
    python scripts/precompute_graphs.py --split train --overwrite
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import yaml

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.graph_builder import attach_node_labels, build_graph, validate_graph
from src.data.hazard_rule import load_hazard_rule
from src.models.risk_model import build_risk_model
from src.models.load_segmenter import DEFAULT_ARCH, NATIVE_ARCH, load_segmenter
from src.data.native_tiles import image_lookup, load_image_npy
from src.utils.atomic_save import atomic_torch_save


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("precompute_graphs")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

MANIFEST_CSV = PROJECT_ROOT / "data" / "processed" / "tile_manifest.csv"
TILES_DIR    = PROJECT_ROOT / "data" / "processed" / "tiles"
GRAPHS_DIR   = PROJECT_ROOT / "data" / "processed" / "graphs"
STATS_CSV    = PROJECT_ROOT / "data" / "processed" / "graph_stats.csv"


def load_manifest(manifest_csv: Path) -> list[dict]:
    """Load tile manifest CSV."""
    if not manifest_csv.exists():
        raise FileNotFoundError(
            f"Tile manifest not found: {manifest_csv}\n"
            f"Run `python scripts/tile_dataset.py` first."
        )
    with open(manifest_csv) as f:
        return list(csv.DictReader(f))


def _refuse(msg: str) -> None:
    print(msg, file=sys.stderr)
    sys.exit(2)


def _guard_final_test(split_filter: str, manifest: str | None, final_test: bool) -> None:
    """Exit 2 unless --final_test when the selection can include test tiles ("test", or "all"
    over a manifest that has test rows)."""
    if final_test:
        return
    if split_filter == "test":
        _refuse(_FINAL_TEST_MSG)
    if split_filter == "all":
        mp = Path(manifest) if manifest else MANIFEST_CSV
        if not mp.is_absolute():
            mp = PROJECT_ROOT / mp
        if mp.exists() and any(r.get("split") == "test" for r in load_manifest(mp)):
            _refuse(_FINAL_TEST_MSG + f" (--split all would include test rows of {mp})")


_FINAL_TEST_MSG = "refused: the test split is touched only with --final_test"


def check_cnn_arch(run_meta: dict | None, cnn_image_manifest) -> None:
    """Exit unless the checkpoint's architecture can be fed the way this build feeds it.

    A checkpoint whose run_meta.arch is not the default (e.g. cnn native, 1024 px in / 512 px out) needs
    --cnn_image_manifest: without it the plain RiskEstimator + strict load path would load it silently and
    output maps of the wrong size. Missing run_meta = legacy default arch.
    """
    arch = (run_meta or {}).get("arch", DEFAULT_ARCH)
    if arch != DEFAULT_ARCH and not cnn_image_manifest:
        sys.exit(f"refused: checkpoint arch {arch!r} needs --cnn_image_manifest "
                 f"(this path builds a plain {DEFAULT_ARCH} model)")

def check_native_arch(run_meta: dict | None) -> None:
    """--cnn_image_manifest feeds 1024 px images: exit unless the checkpoint is the native architecture."""
    arch = (run_meta or {}).get("arch", DEFAULT_ARCH)
    if arch != NATIVE_ARCH:
        sys.exit(f"refused: --cnn_image_manifest needs a checkpoint with run_meta.arch == {NATIVE_ARCH!r}, "
                 f"got {arch!r}")


# Stats-csv column order: every pre-existing column where it was; the sweep columns go last;
# then the columns only some builds have (uniform_matched), appended only if a row has them.
SWEEP_COLS = [
    "allocation", "budget_scale", "n_nodes_adaptive_matched", "n_nodes",
    "uniform_attempts", "cnn_seconds", "slic_seconds", "graph_seconds",
    "n_edges",
]
TAIL_COLS = ["uniform_slic_seconds"]


def stats_fieldnames(flat_rows: list[dict]) -> list[str]:
    fieldnames = []
    for r in flat_rows:
        for k in r:
            if k not in fieldnames and k not in SWEEP_COLS and k not in TAIL_COLS:
                fieldnames.append(k)
    fieldnames += SWEEP_COLS
    fieldnames += [c for c in TAIL_COLS if any(c in r for r in flat_rows)]
    return fieldnames


def precompute_graphs(
    cnn_ckpt: str | None = None,
    split_filter: str = "all",
    overwrite: bool = False,
    K: int = 5,
    flat_threshold: float = 0.25,
    hazard_threshold: float = 0.60,
    device_str: str = "auto",
    limit: int | None = None,
    out_dir: str | None = None,
    manifest: str | None = None,
    label_mode: str = "valid_only",
    exclude_locations: list[str] | None = None,
    include_locations: list[str] | None = None,
    stats_csv_path: str | None = None,
    num_shards: int = 1,
    shard_index: int = 0,
    budget_scale: float = 1.0,
    allocation: str = "adaptive",
    final_test: bool = False,
    cnn_image_manifest: str | None = None,
) -> None:
    """Precompute PyG graphs for all tiles.

    Parameters
    ----------
    cnn_ckpt : str or None
        Path to Stage 3 CNN checkpoint. Default: checkpoints/cnn_best.pt.
    split_filter : str
        Which split to process: "all", "train", "val", "test".
    overwrite : bool
        Re-compute even if output .pt files already exist.
    K : int
        KNN neighbour count (default: 5).
    flat_threshold, hazard_threshold : float
        Tier thresholds (default: blueprint values).
    device_str : str
        "auto", "cuda", or "cpu".
    out_dir : str or None
        Output graph root (relative to project root or absolute).
        Default: data/processed/graphs. graph_stats.csv is written inside it
        unless it is the default dir.
    manifest : str or None
        Tile manifest CSV (default: data/processed/tile_manifest.csv). Its
        optional ``hazard_rule`` column names the rule the tile labels were made
        with (absent = legacy_v2).
    label_mode : "valid_only" | "legacy_fill"
        valid_only (default, fix plan 0.5): node labels y / y_haz_frac use only
        valid DEM pixels (attach_node_labels). legacy_fill: y averages the 0.05
        NoData fill exactly as graphs_noleak_e7 (E001) did.
    exclude_locations : list of str or None
        Manifest ``alias`` values to skip (exact match), e.g. the D010/D011
        broken-DTM train locations. Default: none (old behaviour).
    include_locations : list of str or None
        If given, keep ONLY these manifest ``alias`` values (exact match; applied
        before exclude_locations), e.g. one OOF fold's held-out locations built
        with that fold's CNN (D020). Default: all (old behaviour).
    stats_csv_path : str or None
        Where to write the per-graph stats CSV. Default: graph_stats.csv in the
        output dir (old behaviour). Use one file per split when splits are built
        in separate runs into the same out_dir, so the second run does not
        overwrite the first run's stats.
    num_shards, shard_index : int
        Process only records[shard_index::num_shards] (after split/location
        filtering, before --limit), so several processes can build one split in
        parallel. Default 1 / 0 = all records (old behaviour).
    budget_scale : float
        Node-budget multiplier (> 0, default 1.0 = old behaviour). Written to
        graph_stats and the stats csv.
    allocation : "adaptive" | "uniform_matched"
        "uniform_matched" builds a plain-SLIC partition sized to the adaptive
        count at the same budget_scale (default "adaptive" = old behaviour).
    """
    if not budget_scale > 0:
        raise ValueError(f"budget_scale must be > 0, got {budget_scale}")
    if cnn_image_manifest and final_test:
        if split_filter != "test":
            sys.exit("refused: native_final --final_test requires --split test")
        if Path(cnn_image_manifest).name != "tile_manifest_physical_v3_test_native_final.csv":
            sys.exit("refused: native_final test requires the isolated test_native_final image manifest")
        if Path(cnn_ckpt).name != "cnn_native_s42_epoch_0008.pt":
            sys.exit("refused: native_final test is frozen to cnn_native_s42_epoch_0008.pt")
    _guard_final_test(split_filter, manifest, final_test)       # before any CNN/manifest load
    graphs_dir = GRAPHS_DIR
    stats_csv  = STATS_CSV
    if out_dir is not None:
        graphs_dir = Path(out_dir)
        if not graphs_dir.is_absolute():
            graphs_dir = PROJECT_ROOT / graphs_dir
        if graphs_dir.resolve() != GRAPHS_DIR.resolve():
            stats_csv = graphs_dir / "graph_stats.csv"
    if stats_csv_path is not None:
        stats_csv = Path(stats_csv_path)
        if not stats_csv.is_absolute():
            stats_csv = PROJECT_ROOT / stats_csv

    log.info("=" * 70)
    log.info("Phase 3a — Graph Precomputation (Stage 5)")
    log.info("=" * 70)

    # --- Load GNN config (graph construction parameters) ---
    gnn_config_path = PROJECT_ROOT / "configs" / "gnn.yaml"
    if gnn_config_path.exists():
        with open(gnn_config_path) as f:
            gnn_config = yaml.safe_load(f) or {}
        log.info("GNN config loaded from %s", gnn_config_path)
    else:
        gnn_config = {}
        log.warning("GNN config not found at %s, using defaults", gnn_config_path)

    graph_cfg = gnn_config.get("graph", {})
    compactness = graph_cfg.get("compactness", 10.0)

    # --- Device ---
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    log.info("Device: %s", device)

    # --- Resolve checkpoint path ---
    # No default: cnn_best.pt was selected on TEST (registry E001). Use the
    # val-selected checkpoints/cnn_epoch_0007.pt explicitly.
    if cnn_ckpt is None:
        raise ValueError("--cnn_ckpt is required (e.g. checkpoints/cnn_epoch_0007.pt; "
                         "cnn_best.pt was selected on test, E001)")

    # --- Build CNN model (Stage 3 only — no fusion, no physics) ---
    log.info("Loading CNN model...")
    cnn_ckpt_path = Path(cnn_ckpt)
    native_lookup = None
    if cnn_image_manifest:
        # cnn native path: arch-dispatching loader (strict, eval); the CNN input comes from this manifest,
        # build_graph keeps the 512 px v3 image. A missing checkpoint or tile fails loudly (no untrained fallback).
        mpath = Path(cnn_image_manifest)
        if not mpath.is_absolute():
            mpath = PROJECT_ROOT / mpath
        if not cnn_ckpt_path.exists():
            sys.exit(f"refused: CNN checkpoint not found: {cnn_ckpt_path}")
        check_native_arch(torch.load(str(cnn_ckpt_path), map_location="cpu", weights_only=False).get("run_meta"))
        native_lookup = image_lookup(mpath)
        cnn_model = load_segmenter(cnn_ckpt_path, device)
        log.info("CNN loaded via load_segmenter; CNN input images from %s (%d tiles)", mpath, len(native_lookup))
    else:
        cnn_model = build_risk_model()

    if native_lookup is not None:
        pass
    elif cnn_ckpt_path.exists():
        ckpt = torch.load(str(cnn_ckpt_path), map_location="cpu", weights_only=False)
        check_cnn_arch(ckpt.get("run_meta"), cnn_image_manifest)    # before the strict load
        cnn_model.load_state_dict(ckpt["model"])
        log.info(
            "CNN checkpoint loaded: epoch=%s, recall=%.4f",
            ckpt.get("epoch", "?"),
            ckpt.get("val_hazard_recall", -1),
        )
    elif final_test:
        sys.exit(f"refused: CNN checkpoint {cnn_ckpt_path} not found; --final_test never builds graphs from "
                 "untrained weights")
    else:
        log.warning(
            "CNN checkpoint not found at %s. Using untrained CNN weights. "
            "This is acceptable for testing but not for final precomputation.",
            cnn_ckpt_path,
        )

    cnn_model = cnn_model.eval().to(device)

    # --- Load manifest ---
    manifest_csv = Path(manifest) if manifest else MANIFEST_CSV
    if not manifest_csv.is_absolute():
        manifest_csv = PROJECT_ROOT / manifest_csv
    records = load_manifest(manifest_csv)
    if cnn_image_manifest and final_test and any(r.get("alias") == "Gullies_005943" for r in records):
        sys.exit("refused: native_final test manifest must exclude Gullies_005943")
    log.info("Manifest: %s | label_mode: %s", manifest_csv, label_mode)
    if split_filter != "all":
        records = [r for r in records if r.get("split") == split_filter]
    if include_locations:
        keep = set(include_locations)
        missing = keep - {r.get("alias") for r in records}
        if missing:
            raise ValueError(f"--include_locations not in manifest: {sorted(missing)}")
        records = [r for r in records if r.get("alias") in keep]
        log.info("Included %d locations: %d tiles", len(keep), len(records))
    if exclude_locations:
        drop = set(exclude_locations)
        known = {r.get("alias") for r in records}
        missing = drop - known
        if missing:
            raise ValueError(f"--exclude_locations not in manifest: {sorted(missing)}")
        n_before = len(records)
        for loc in sorted(drop):
            log.info("Excluding location %s: %d tiles", loc,
                     sum(r.get("alias") == loc for r in records))
        records = [r for r in records if r.get("alias") not in drop]
        log.info("Excluded %d of %d tiles", n_before - len(records), n_before)
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"shard_index {shard_index} not in [0, {num_shards})")
    if num_shards > 1:
        records = records[shard_index::num_shards]
        log.info("Shard %d of %d: %d tiles", shard_index, num_shards, len(records))
    if limit is not None:
        records = records[:limit]
    log.info("Processing %d tiles (split=%s)", len(records), split_filter)

    if not records:
        log.error("No tiles found for split '%s'.", split_filter)
        return

    graphs_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output dir: %s", graphs_dir)

    # --- Process tiles ---
    written = 0
    skipped = 0
    failed  = 0
    bridged_count = 0
    all_stats = []

    t_start = time.time()

    for rec in tqdm(records, desc="Building graphs"):
        image_npy = Path(rec["image_npy"])
        if not image_npy.exists():
            log.debug("Missing image: %s", image_npy)
            failed += 1
            continue

        split = rec.get("split", "unknown")
        alias = rec.get("alias", "unknown")
        row   = rec.get("row", "0")
        col   = rec.get("col", "0")
        stem  = f"{alias}_r{row}_c{col}"

        # Output path
        split_dir = graphs_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        out_path = split_dir / f"{stem}.pt"

        if out_path.exists() and not overwrite:
            skipped += 1
            continue

        cnn_input_npy = None
        if native_lookup is not None:                  # outside the per-tile try: a miss must stop the build
            nkey = (alias, int(row), int(col))
            if nkey not in native_lookup:
                sys.exit(f"{stem}: no native image for {nkey} in --cnn_image_manifest")
            cnn_input_npy = native_lookup[nkey]

        try:
            # Load image tile
            image = np.load(str(image_npy)).astype(np.float32)

            # Load DEM risk target if available
            risk_npy = Path(rec.get("risk_npy", ""))
            risk_target = None
            if risk_npy.exists():
                risk_target = np.load(str(risk_npy)).astype(np.float32)

            # Run CNN to get H_learned
            # Timing columns (time.perf_counter wall seconds): cnn_seconds = CNN map
            # (synchronised on cuda), graph_seconds = whole build_graph call,
            # slic_seconds = the segmentation part inside it (from slic_stats).
            cnn_image = image if cnn_input_npy is None else load_image_npy(cnn_input_npy)   # disk I/O stays untimed
            t_cnn0 = time.perf_counter()
            x = torch.from_numpy(cnn_image).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, H, W)

            with torch.no_grad():
                h_learned_t = cnn_model(x)

            h_learned = h_learned_t[0, 0].cpu().numpy()
            if h_learned.shape != image.shape:
                raise RuntimeError(f"{stem}: CNN map {h_learned.shape} != 512 px graph image {image.shape}")
            if device.type == "cuda":
                torch.cuda.synchronize()
            cnn_seconds = time.perf_counter() - t_cnn0

            # Build graph (S/R/D computed inline from image in node_features).
            # use_target_for_slic=False: SLIC budget/tiers come from H_learned,
            # never from the DEM label; risk_target only supplies node labels y.
            t_graph0 = time.perf_counter()
            data = build_graph(
                image=image,
                h_learned=h_learned,
                risk_target=risk_target,
                K=K,
                flat_threshold=flat_threshold,
                hazard_threshold=hazard_threshold,
                allocation_mode=graph_cfg.get("allocation_mode", "continuous"),
                gamma=graph_cfg.get("gamma", 1.5),
                n_min=graph_cfg.get("n_min", 1),
                n_max=graph_cfg.get("n_max", 4),
                compactness=compactness,
                use_target_for_slic=False,
                budget_scale=budget_scale,
                allocation=allocation,
            )
            graph_seconds = time.perf_counter() - t_graph0
            data.graph_stats["use_target_for_slic"] = False
            data.graph_stats["cnn_seconds"] = cnn_seconds
            data.graph_stats["graph_seconds"] = graph_seconds
            data.graph_stats["n_edges"] = data.graph_stats["num_edges"]
            if label_mode == "valid_only" and risk_target is not None:
                rule = load_hazard_rule(rec.get("hazard_rule") or "legacy_v2")
                hazard = np.load(rec["hazard_npy"])
                valid = np.load(rec["valid_npy"]).astype(bool) & np.isfinite(risk_target)
                attach_node_labels(data, risk_target, hazard, valid, rule)
            else:
                data.graph_stats["label_mode"] = "legacy_fill"

            # Validate
            checks = validate_graph(data)
            failed_checks = [k for k, v in checks.items() if not v]
            if failed_checks:
                log.warning(
                    "Graph %s failed validation: %s", stem, failed_checks
                )

            # Save
            atomic_torch_save(data, str(out_path))
            written += 1

            # Track stats
            stats = data.graph_stats if hasattr(data, "graph_stats") else {}
            stats["stem"] = stem
            stats["split"] = split
            all_stats.append(stats)

            if stats.get("bridged", False):
                bridged_count += 1

        except Exception as e:
            log.error("Failed for %s: %s", stem, e, exc_info=True)
            failed += 1

    elapsed = time.time() - t_start

    # --- Save stats CSV ---
    if all_stats:
        # Flatten nested dicts (e.g. tier_counts → tier_counts_flat, etc.)
        def _flatten_stats(row):
            flat = {}
            for k, v in row.items():
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        flat[f"{k}_{k2}"] = v2
                else:
                    flat[k] = v
            return flat

        flat_rows = [_flatten_stats(row) for row in all_stats]
        fieldnames = stats_fieldnames(flat_rows)
        # A resumed build only has stats for the graphs it wrote; keep the earlier table
        # and write this run's rows next to it (K031).
        if stats_csv.exists() and not overwrite:
            n = 1
            while stats_csv.with_name(f"{stats_csv.stem}_resume{n}{stats_csv.suffix}").exists():
                n += 1
            stats_csv = stats_csv.with_name(f"{stats_csv.stem}_resume{n}{stats_csv.suffix}")
        with open(stats_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(flat_rows)
        log.info("Graph stats saved: %s", stats_csv)

    # --- Summary ---
    total = written + skipped + failed
    log.info("")
    log.info("=" * 70)
    log.info("Graph precomputation complete:")
    log.info("  Written  : %d / %d", written, total)
    log.info("  Skipped  : %d (use --overwrite to redo)", skipped)
    log.info("  Failed   : %d", failed)
    log.info("  Bridged  : %d / %d tiles required RAG bridging",
             bridged_count, written)
    log.info("  Time     : %.1f minutes", elapsed / 60)
    log.info("  Output   : %s", graphs_dir)

    if all_stats:
        node_counts = [s.get("num_nodes", s.get("total_nodes", 0)) for s in all_stats]
        if node_counts:
            import statistics
            log.info("  Node count: mean=%.0f, std=%.0f, min=%d, max=%d",
                     statistics.mean(node_counts),
                     statistics.stdev(node_counts) if len(node_counts) > 1 else 0,
                     min(node_counts), max(node_counts))

    # Blueprint §12 bridging warning
    if written > 0 and bridged_count / max(written, 1) > 0.20:
        log.warning(
            "⚠️  Bridging occurred in %.0f%% of tiles (>20%%). "
            "Consider increasing K from %d to %d.",
            100 * bridged_count / written, K, K + 2,
        )

    log.info("=" * 70)
    if written + skipped > 0:
        log.info("✓ Graphs ready for Stage 6 GNN training.")
        log.info("  Next: python scripts/train_gnn.py")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 3a — Precompute adaptive graphs for all tiles"
    )
    parser.add_argument(
        "--cnn_ckpt", required=True,
        help="Stage 3 CNN checkpoint, e.g. checkpoints/cnn_epoch_0007.pt (val-selected; "
             "cnn_best.pt was selected on test, E001)",
    )
    parser.add_argument(
        "--split", default="all",
        choices=["all", "train", "val", "test"],
        help="Which split to process (default: all)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-compute even if output .pt files exist",
    )
    parser.add_argument(
        "--K", type=int, default=5,
        help="KNN neighbour count (default: 5)",
    )
    parser.add_argument(
        "--flat_threshold", type=float, default=0.25,
        help="Flat tier threshold (default: 0.25)",
    )
    parser.add_argument(
        "--hazard_threshold", type=float, default=0.60,
        help="Hazard tier threshold (default: 0.60)",
    )
    parser.add_argument(
        "--device", default="auto",
        help="'auto', 'cuda', or 'cpu'",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max tiles to process (for quick demo runs)",
    )
    parser.add_argument(
        "--out_dir", default=None,
        help="Output graph root (default: data/processed/graphs)",
    )
    parser.add_argument(
        "--manifest", default=None,
        help="Tile manifest CSV (default: data/processed/tile_manifest.csv)",
    )
    parser.add_argument(
        "--label_mode", default="valid_only", choices=["valid_only", "legacy_fill"],
        help="valid_only: node labels exclude NoData pixels (default); "
             "legacy_fill: average the 0.05 fill as in E001",
    )
    parser.add_argument(
        "--exclude_locations", nargs="*", default=None,
        help="Manifest aliases to skip, e.g. the D010/D011 broken-DTM train locations",
    )
    parser.add_argument(
        "--include_locations", nargs="*", default=None,
        help="Keep only these manifest aliases (e.g. one OOF fold's held-out locations)",
    )
    parser.add_argument(
        "--stats_csv", default=None,
        help="Per-graph stats CSV (default: <out_dir>/graph_stats.csv)",
    )
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Split the tile list into N interleaved shards (default 1)")
    parser.add_argument("--shard_index", type=int, default=0,
                        help="Which shard this process builds (0-based)")
    parser.add_argument("--final_test", action="store_true",
                        help="allow test tiles (--split test, or --split all over a manifest with "
                             "test rows); default refuses with exit code 2")
    parser.add_argument("--budget_scale", type=_positive_float, default=1.0,
                        help="Node-budget multiplier, > 0 (default 1.0 = unchanged)")
    parser.add_argument("--allocation", default="adaptive",
                        choices=["adaptive", "uniform_matched"],
                        help="adaptive (default) or uniform_matched: plain SLIC sized "
                             "to the adaptive node count at the same --budget_scale")
    parser.add_argument("--cnn_image_manifest", default=None,
                        help="native CNN image manifest (1024 px); loaded with load_segmenter. Test use requires "
                             "--final_test and the isolated native_final manifest/checkpoint.")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _positive_float(text: str) -> float:
    val = float(text)
    if not val > 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
    return val


if __name__ == "__main__":
    args = parse_args()

    precompute_graphs(
        cnn_ckpt=args.cnn_ckpt,
        split_filter=args.split,
        overwrite=args.overwrite,
        K=args.K,
        flat_threshold=args.flat_threshold,
        hazard_threshold=args.hazard_threshold,
        device_str=args.device,
        limit=args.limit,
        out_dir=args.out_dir,
        manifest=args.manifest,
        label_mode=args.label_mode,
        exclude_locations=args.exclude_locations,
        include_locations=args.include_locations,
        stats_csv_path=args.stats_csv,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        budget_scale=args.budget_scale,
        allocation=args.allocation,
        final_test=args.final_test,
        cnn_image_manifest=args.cnn_image_manifest,
    )
