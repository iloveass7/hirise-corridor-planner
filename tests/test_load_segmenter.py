"""
One loader for every segmentation checkpoint (src/models/load_segmenter.py; CNN fix plan Task 2).

Run from project root:
    python -m unittest tests.test_load_segmenter -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from src.models.load_segmenter import ARCH_BUILDERS, load_segmenter
from src.models.risk_model import RiskEstimator, build_risk_model

E019 = ROOT / "checkpoints" / "cnn_v3clean_s42_best.pt"


class TestLoadSegmenter(unittest.TestCase):
    def test_unknown_arch_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "bad.pt"
            torch.save({"model": {}, "run_meta": {"arch": "nope"}}, tmp)
            with self.assertRaises(ValueError):
                load_segmenter(tmp)

    def test_default_arch_is_deeplab(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "old.pt"
            torch.save({"model": build_risk_model().state_dict()}, tmp)      # no run_meta (old ckpt)
            m = load_segmenter(tmp)
            self.assertIsInstance(m, RiskEstimator)
            self.assertFalse(m.training)

    def test_explicit_deeplab_arch_and_registry(self):
        self.assertIn("deeplab_mbv3", ARCH_BUILDERS)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / "meta.pt"
            torch.save({"model": build_risk_model().state_dict(),
                        "run_meta": {"arch": "deeplab_mbv3"}}, tmp)
            self.assertIsInstance(load_segmenter(tmp), RiskEstimator)

    @unittest.skipUnless(E019.exists(), "E019 checkpoint not present")
    def test_e019_matches_old_load_path(self):
        torch.manual_seed(0)
        x = torch.rand(1, 1, 64, 64)
        old = build_risk_model()
        old.load_state_dict(torch.load(E019, map_location="cpu", weights_only=False)["model"])
        old.eval()
        new = load_segmenter(E019)
        with torch.no_grad():
            torch.testing.assert_close(new(x), old(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
