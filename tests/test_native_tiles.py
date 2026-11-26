"""
cnn native, Task 1 tests (wrapper).

The cases live in tests/native_tiles_cases.py. rasterio cannot load its DLLs once torch has been imported in the
same process (E023), and `unittest discover` imports torch-using test modules first. So: if torch is already
loaded, run the cases in a fresh subprocess; otherwise import them directly.

Run from project root:
    conda run -n research python -m unittest tests.test_native_tiles -v
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if "torch" not in sys.modules:
    from tests.native_tiles_cases import *  # noqa: F401,F403,E402
else:

    class TestNativeTilesSubprocess(unittest.TestCase):
        def test_native_tiles_cases_in_fresh_process(self):
            r = subprocess.run(
                [sys.executable, "-m", "unittest", "tests.native_tiles_cases"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, msg=r.stdout + "\n" + r.stderr)
            self.assertIn("OK", r.stderr)


if __name__ == "__main__":
    unittest.main()
