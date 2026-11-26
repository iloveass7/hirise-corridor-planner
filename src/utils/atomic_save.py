"""
Power-cut-safe torch.save (K031).

The object is written to ``<path>.tmp`` in the same directory, flushed to disk, then moved
over ``path`` with ``os.replace`` (atomic on NTFS and POSIX). A crash or power cut leaves
either the old file or the new one, never a truncated file that a later ``--resume`` or a
skip-if-exists check would trust.
"""

import os
from pathlib import Path

import torch


def atomic_torch_save(obj, path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
