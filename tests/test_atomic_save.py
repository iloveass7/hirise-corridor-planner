"""
Atomic checkpoint / graph writes (src/utils/atomic_save.py; power-cut insurance, K031).

Run from project root:
    python -m unittest tests.test_atomic_save -v
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.atomic_save import atomic_torch_save


class TestAtomicSave(unittest.TestCase):
    def test_roundtrip_and_no_tmp_left(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.pt"
            atomic_torch_save({"a": torch.arange(5)}, p)
            self.assertTrue(torch.equal(torch.load(p)["a"], torch.arange(5)))
            self.assertEqual([f.name for f in Path(d).iterdir()], ["x.pt"])

    def test_accepts_str_path_and_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "x.pt")
            atomic_torch_save({"v": 1}, p)
            atomic_torch_save({"v": 2}, p)
            self.assertEqual(torch.load(p)["v"], 2)

    def test_failed_write_keeps_old_file_and_removes_tmp(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.pt"
            atomic_torch_save({"v": 1}, p)
            with mock.patch("src.utils.atomic_save.torch.save", side_effect=OSError("cut")):
                with self.assertRaises(OSError):
                    atomic_torch_save({"v": 2}, p)
            self.assertEqual(torch.load(p)["v"], 1)
            self.assertEqual([f.name for f in Path(d).iterdir()], ["x.pt"])


if __name__ == "__main__":
    unittest.main()
