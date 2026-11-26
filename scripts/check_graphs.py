"""
check_graphs.py
---------------
Report precomputed graph files that fail to load (e.g. truncated by a crash),
and assert the leak guard (D017, K029): every graph must store
graph_stats["use_target_for_slic"] is False (a missing key also fails).
Exit code 1 if any file is bad or leaky.

Run from project root:
    python scripts/check_graphs.py data/processed/graphs_noleak_e7
"""

import sys
from pathlib import Path

import torch

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/graphs_noleak_e7")
bad = []
leaky = []
counts = {}
for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    files = sorted(split_dir.glob("*.pt"))
    counts[split_dir.name] = len(files)
    for f in files:
        try:
            d = torch.load(f, weights_only=False)
        except Exception as exc:
            bad.append(f)
            print(f"BAD  {f}  ({f.stat().st_size} bytes): {type(exc).__name__}")
            continue
        flag = (getattr(d, "graph_stats", None) or {}).get("use_target_for_slic", "missing")
        if flag is not False:
            leaky.append(f)
            print(f"LEAK {f}  use_target_for_slic={flag}")

print("counts:", counts, "(expected train 19075, val 3820, test 9741)")
print("bad:", len(bad))
print("use_target_for_slic not False:", len(leaky))
sys.exit(1 if bad or leaky else 0)
