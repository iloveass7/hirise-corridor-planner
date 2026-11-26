"""
Leave-one-location-out knob choice (scripts/riskaverse_p1.lolo_choose; risk-averse plan Task 5, D028).

Run from project root:
    python -m unittest tests.test_riskaverse_lolo -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.riskaverse_p1 import lolo_choose

LOCS = [f"L{i}" for i in range(7)]


def entry(succ, n=100, lr=1.0):
    return (succ * n, n, np.full(n, lr))


class TestLolo(unittest.TestCase):
    def test_lolo_never_uses_held_out(self):
        tab = {a: {1.0: entry(0.6), 4.0: entry(0.4)} for a in LOCS}
        tab["L0"] = {1.0: entry(0.0, n=10_000), 4.0: entry(1.0, n=10_000)}   # held-out alone favours 4
        self.assertEqual(lolo_choose(tab, "L0", 1.3), 1.0)
        self.assertEqual(lolo_choose(tab, "L1", 1.3), 4.0)                   # L0 counts when not held out

    def test_lolo_respects_length_cap(self):
        tab = {a: {1.0: entry(0.4, lr=1.0), 2.0: entry(0.5, lr=1.2), 8.0: entry(0.9, lr=1.5)} for a in LOCS}
        self.assertEqual(lolo_choose(tab, "L3", 1.3), 2.0)

    def test_lolo_fallback_when_none_meet_cap(self):
        tab = {a: {1.0: entry(0.4, lr=1.6), 2.0: entry(0.9, lr=1.4), 4.0: entry(0.95, lr=2.0)} for a in LOCS}
        self.assertEqual(lolo_choose(tab, "L3", 1.3), 2.0)

    def test_lolo_tie_goes_to_smaller_knob(self):
        tab = {a: {1.0: entry(0.5), 2.0: entry(0.5)} for a in LOCS}
        self.assertEqual(lolo_choose(tab, "L2", 1.3), 1.0)


if __name__ == "__main__":
    unittest.main()
