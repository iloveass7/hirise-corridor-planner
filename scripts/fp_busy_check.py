"""
fp_busy_check.py
----------------
Pre-flight of the final-pipeline val runner (scripts/run_final_pipeline_val.sh): the same busy check
corridor_p0 --mode timing uses (corridor_p0.busy_check: another python GPU process, or a python job with
precompute_graphs / corridor_p0 / train_ in its command line, excluding this process and its ancestors).
Prints the check; exit 3 if busy, else 0. Read-only.

Run from project root:
    python scripts/fp_busy_check.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.corridor_p0 import busy_check  # noqa: E402


def main():
    chk = busy_check()
    print(json.dumps({k: chk[k] for k in ("busy", "reasons", "cpu_percent_1s", "nvidia_smi_error", "time")}))
    sys.exit(3 if chk["busy"] else 0)


if __name__ == "__main__":
    main()
