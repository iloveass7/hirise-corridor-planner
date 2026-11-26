"""
cnn native, Task 4: evaluation flags (image_lookup, --new_image_manifest, --reference_csv/--reference_model).

Run from project root:
    conda run -n research python -m unittest tests.test_native_pipeline -v
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.native_tiles import image_lookup  # noqa: E402


class TestImageLookup(unittest.TestCase):
    def test_image_lookup_keys_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.csv"
            with open(p, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["split", "alias", "row", "col", "image_npy"])
                w.writeheader()
                w.writerow(dict(split="val", alias="A_1", row=0, col=0, image_npy="/x/a.npy"))
                w.writerow(dict(split="val", alias="A_1", row=512, col=0, image_npy="/x/b.npy"))
                w.writerow(dict(split="val", alias="B_2", row=0, col=1024, image_npy="/x/c.npy"))
            lk = image_lookup(p)
            self.assertEqual(len(lk), 3)
            self.assertEqual(lk[("A_1", 512, 0)], "/x/b.npy")
            self.assertEqual(lk[("B_2", 0, 1024)], "/x/c.npy")
            with self.assertRaises(KeyError):
                lk[("B_2", 0, 0)]


class TestEvalFlags(unittest.TestCase):
    def test_eval_parser_new_image_manifest_default_none(self):
        from scripts.eval_cnn_compare import parse_args
        self.assertIsNone(parse_args(["--out_prefix", "x"]).new_image_manifest)

    def test_bennu_reference_defaults_unchanged(self):
        from scripts.bennu_threshold_metrics import D014_VAL, parse_args
        a = parse_args(["--out_prefix", "x"])
        self.assertEqual(a.reference_csv, D014_VAL)
        self.assertEqual(D014_VAL, "results/tables/cnn_retrain_val_per_location.csv")
        self.assertEqual(a.reference_model, "new")


class TestCnnInputImage(unittest.TestCase):
    def _rec(self, d, arr, alias="A_1", row=0, col=0):
        import numpy as np
        p = Path(d) / "img.npy"
        np.save(p, arr)
        return {"alias": alias, "row": str(row), "col": str(col), "image_npy": str(p)}

    def test_cnn_input_image_default_bit_identical(self):
        import numpy as np
        from src.evaluation.cnn_maps import cnn_input_image
        with tempfile.TemporaryDirectory() as d:
            rec = self._rec(d, np.random.default_rng(0).random((64, 64)).astype(np.float32))
            for s in ("val", "train"):
                got = cnn_input_image(rec, s, "recipe2")
                want = np.load(rec["image_npy"]).astype(np.float32)
                self.assertEqual(got.dtype, np.float32)
                self.assertEqual(got.tobytes(), want.tobytes())

    def test_native_set_refuses_test(self):
        from src.evaluation.cnn_maps import cnn_input_image
        with self.assertRaises(ValueError):
            cnn_input_image({"alias": "A_1", "row": "0", "col": "0", "image_npy": "x.npy"}, "test", "native")

    def test_native_input_from_manifest(self):
        import numpy as np
        import src.evaluation.cnn_maps as cm
        with tempfile.TemporaryDirectory() as d:
            nat = Path(d) / "n.npy"
            np.save(nat, np.full((1024, 1024), 255, np.uint8))
            mp = Path(d) / "m.csv"
            with open(mp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["split", "alias", "row", "col", "image_npy"])
                w.writeheader()
                w.writerow(dict(split="val", alias="A_1", row=0, col=0, image_npy=str(nat)))
            rec = self._rec(d, np.zeros((512, 512), np.float32))
            orig = cm.native_manifest_path
            cm.native_manifest_path = lambda split: mp
            try:
                got = cm.cnn_input_image(rec, "val", "native")
                self.assertEqual(got.shape, (1024, 1024))
                self.assertEqual(got.dtype, np.float32)
                self.assertTrue((got == 1.0).all())
                with self.assertRaises(KeyError):          # lookup miss fails loudly, no 512 fallback
                    cm.cnn_input_image(dict(rec, row="512"), "val", "native")
            finally:
                cm.native_manifest_path = orig


class TestPipelineGuards(unittest.TestCase):
    def test_precompute_refuses_native_without_image_manifest(self):
        from scripts.precompute_graphs import check_cnn_arch
        with self.assertRaises(SystemExit):
            check_cnn_arch({"arch": "deeplab_mbv3_native2"}, None)
        check_cnn_arch({"arch": "deeplab_mbv3_native2"}, "data/processed/m.csv")
        check_cnn_arch({}, None)
        check_cnn_arch(None, None)
        check_cnn_arch({"arch": "deeplab_mbv3"}, None)

    def test_precompute_image_manifest_requires_native_arch(self):
        from scripts.precompute_graphs import check_native_arch
        check_native_arch({"arch": "deeplab_mbv3_native2"})
        for bad in ({"arch": "deeplab_mbv3"}, {}, None, {"arch": "momo_vitb16"}):
            with self.assertRaises(SystemExit):
                check_native_arch(bad)

    def test_precompute_refuses_final_test_with_image_manifest(self):
        from scripts.precompute_graphs import parse_args, precompute_graphs
        self.assertIsNone(parse_args(["--cnn_ckpt", "x.pt"]).cnn_image_manifest)
        with self.assertRaises(SystemExit):
            precompute_graphs(cnn_ckpt="x.pt", split_filter="test", final_test=True, cnn_image_manifest="m.csv")

    def test_corridor_cnn_set_choice(self):
        from scripts.corridor_p0 import build_parser
        args = build_parser().parse_args(["--mode", "plan", "--out_prefix", "x", "--cnn_set", "native"])
        self.assertEqual(args.cnn_set, "native")
        self.assertEqual(build_parser().parse_args(["--mode", "plan", "--out_prefix", "x"]).cnn_set, "e019")


REPO = Path(__file__).resolve().parent.parent
BASH = "bash"


class TestValRunnerGate(unittest.TestCase):
    """scripts/run_native_val.sh, DRY_RUN=1 only (never a real run, never SMOKE)."""

    def _run(self, decision, dry="1", out_root=None):
        import os
        import subprocess
        env = dict(os.environ, DRY_RUN=dry, FN_DECISION=str(decision))
        env.pop("FN_OUT_ROOT", None)
        if out_root is not None:
            env["FN_OUT_ROOT"] = Path(out_root).as_posix()
        env.pop("SMOKE", None)
        return subprocess.run([BASH, "scripts/run_native_val.sh"], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=300)

    def _write(self, d, meta=True, **kw):
        import json
        kw.setdefault("new_ckpt", "checkpoints/cnn_native_s42_best.pt")
        kw.setdefault("tie_margin", 0.0)
        p = Path(d) / "x_decision.json"
        p.write_text(json.dumps(kw, indent=2), encoding="utf-8")
        if meta:
            (Path(d) / "x_meta.json").write_text("{}", encoding="utf-8")
        return p

    def test_gate_refuses_without_decision(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(Path(d) / "missing.json")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)

    def test_gate_refuses_keep_old(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(self._write(d, verdict="keep_old_cnn", smoke=False))
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("keep_old_cnn", r.stdout)

    def test_gate_refuses_smoke_decision(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(self._write(d, verdict="accept_new_cnn", smoke=True))
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)

    def test_gate_refuses_without_meta(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(self._write(d, meta=False, verdict="accept_new_cnn", smoke=False))
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("meta", r.stdout)

    def test_gate_refuses_wrong_ckpt(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(self._write(d, verdict="accept_new_cnn", smoke=False,
                                      new_ckpt="checkpoints/cnn_native_s43_best.pt"))
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("new_ckpt", r.stdout)

    def test_gate_accepts_absolute_and_backslash_ckpt(self):
        for ck in (r"D:\proj\checkpoints\cnn_native_s42_best.pt", "/abs/proj/checkpoints/cnn_native_s42_best.pt"):
            with tempfile.TemporaryDirectory() as d:
                r = self._run(self._write(d, verdict="accept_new_cnn", smoke=False, new_ckpt=ck))
            self.assertEqual(r.returncode, 0, ck + r.stdout + r.stderr)
        with tempfile.TemporaryDirectory() as d:     # a longer file name must not match by suffix
            r = self._run(self._write(d, verdict="accept_new_cnn", smoke=False,
                                      new_ckpt="checkpoints/xcnn_native_s42_best.pt"))
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)

    def test_gate_refuses_nonzero_tie_margin(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(self._write(d, verdict="accept_new_cnn", smoke=False, tie_margin=0.01))
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("tie_margin", r.stdout)

    def test_smoke_skips_readout(self):
        import os
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, DRY_RUN="1", SMOKE="1", FN_DECISION=str(self._write(d, verdict="accept_new_cnn", smoke=False)))
            r = subprocess.run([BASH, "scripts/run_native_val.sh"], cwd=REPO, env=env,
                               capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SMOKE: readout skipped", r.stdout)
        self.assertNotIn("pipeline_readout.py", r.stdout)

    def test_out_root_refused_on_real_run(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run("results/tables/cnn_native_val_decision.json", dry="0", out_root=d)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("FN_OUT_ROOT is for DRY_RUN tests only", r.stdout)

    def test_dry_run_lists_all_stages(self):
        with tempfile.TemporaryDirectory() as d:   # empty output root: no stage is already done
            r = self._run(self._write(d, verdict="accept_new_cnn", smoke=False), out_root=Path(d) / "out")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout
        marks = ["precompute_graphs.py", "check_graphs.py", "corridor_p0.py --mode plan",
                 "corridor_p0.py --mode timing", "bennu_threshold_metrics.py --ckpt checkpoints/cnn_recipe2",
                 "bennu_threshold_metrics.py --ckpt checkpoints/cnn_native_s42_best.pt", "pipeline_readout.py"]
        pos = [out.find(m) for m in marks]
        self.assertTrue(all(p >= 0 for p in pos), list(zip(marks, pos)))
        self.assertEqual(pos, sorted(pos))
        self.assertIn("fp_build_val.done", out)
        for line in out.splitlines():
            if "--mode plan" in line or "--mode timing" in line:
                self.assertIn("--cnn_set native", line)
        self.assertNotIn("--final_test", out)
        self.assertIn("--num_shards 5", out)


if __name__ == "__main__":
    unittest.main()
