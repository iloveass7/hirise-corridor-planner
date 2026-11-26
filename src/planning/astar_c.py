"""
astar_c.py — ctypes wrapper of the compiled pixel A* / Dijkstra (src/planning/astar_c.c, D050).

``csearch`` mirrors src.planning.corridor.mcp_search: with a mask it searches the mask's bounding box and
cells outside the mask are impassable. ``seconds`` is the C call only; crop building is returned apart.
The DLL is built on demand with gcc (``build``) into build/astar_c/, named by the source hash.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SRC = Path(__file__).with_name("astar_c.c")
BUILD = Path(__file__).resolve().parents[2] / "build" / "astar_c"
GCC_FLAGS = ["-O2", "-shared", "-static-libgcc"]
GCC_FALLBACK = r"C:\msys64\ucrt64\bin\gcc.exe"


@dataclass
class CSearch:
    cost: float
    expansions: int
    seconds: float            # C call
    crop_s: float             # np.where crop (0 without mask)


def build() -> Path:
    h = hashlib.sha256(SRC.read_bytes() + " ".join(GCC_FLAGS).encode()).hexdigest()[:12]
    dll = BUILD / f"astar_c_{h}.dll"
    if not dll.exists():
        gcc = shutil.which("gcc") or GCC_FALLBACK
        BUILD.mkdir(parents=True, exist_ok=True)
        tmp = BUILD / f"tmp_{h}.dll"
        subprocess.run([gcc, *GCC_FLAGS, "-o", str(tmp), str(SRC), "-lm"], check=True)
        tmp.replace(dll)
    return dll


@lru_cache(maxsize=1)
def _lib():
    f = ctypes.CDLL(str(build())).grid_search
    f.restype = ctypes.c_double
    f.argtypes = [ctypes.c_void_p] + [ctypes.c_int32] * 7 + [ctypes.POINTER(ctypes.c_int64)]
    return f


def csearch(cost: np.ndarray, start, goal, mask: np.ndarray | None = None, use_h: bool = True) -> CSearch:
    s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    t0 = time.perf_counter()
    r0 = c0 = 0
    if mask is None:
        sub = np.ascontiguousarray(cost, dtype=np.float64)
    else:
        if not (mask[s] and mask[g]):
            return CSearch(math.inf, 0, 0.0, 0.0)
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        sub = np.where(mask[r0:r1, c0:c1], np.asarray(cost[r0:r1, c0:c1], dtype=np.float64), np.inf)
    n = ctypes.c_int64(0)
    t1 = time.perf_counter()
    total = _lib()(sub.ctypes.data, sub.shape[0], sub.shape[1], s[0] - int(r0), s[1] - int(c0),
                   g[0] - int(r0), g[1] - int(c0), int(use_h), ctypes.byref(n))
    t2 = time.perf_counter()
    if total == -1.0:
        raise MemoryError("grid_search could not allocate")
    return CSearch(float(total), int(n.value), t2 - t1, t1 - t0)
