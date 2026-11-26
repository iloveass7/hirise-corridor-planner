"""
Tests for the E041 launcher pre-check (scripts/check_momo_launch.py, scripts/run_momo.sh).

The argument list is read out of scripts/run_momo.sh (the only copy of it), so these tests
fail if the launcher drifts from the D045 values.

Run from project root (momo env):
    python -m unittest tests.test_momo_launch -v
"""

import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

import check_momo_launch as chk

SCRIPT = ROOT / "scripts" / "run_momo.sh"
GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")


def _bash() -> str | None:
    return str(GIT_BASH) if GIT_BASH.exists() else shutil.which("bash")


def launcher_args(run: str = "momo_vitb16_s42") -> list[str]:
    """The train_args array of scripts/run_momo.sh, expanded by bash."""
    text = SCRIPT.read_text(encoding="utf-8")
    base = next(l for l in text.splitlines() if l.startswith("BASE_EXCLUDE="))
    start = text.index("train_args=(")
    end = text.index('"$RUN")', start) + len('"$RUN")')
    snippet = f'RUN="{run}"\n{base}\n{text[start:end]}\nprintf "%s\\0" "${{train_args[@]}}"\n'
    out = subprocess.run([_bash(), "-c", snippet], capture_output=True, check=True).stdout
    return [a.decode("utf-8") for a in out.split(b"\0")[:-1]]


def run_main(argv) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = chk.main(argv)
    return rc, buf.getvalue()


def with_value(argv: list[str], flag: str, value: str) -> list[str]:
    out = list(argv)
    out[out.index(flag) + 1] = value
    return out


@unittest.skipIf(_bash() is None, "no bash available to expand the launcher's argument list")
class LauncherArgs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.argv = launcher_args()

    def test_real_arg_list_passes(self):
        rc, out = run_main(self.argv)
        self.assertEqual(rc, 0, out)
        self.assertIn("launch check OK", out)

    def test_smoke_run_name_still_passes(self):
        rc, out = run_main(launcher_args("momo_smoke_x"))
        self.assertEqual(rc, 0, out)

    def test_each_altered_value_fails(self):
        for flag, bad in [("--encoder_lr", "1e-5"), ("--layer_decay", "1.0"), ("--decoder_lr", "1e-4"),
                          ("--batch_size", "8"), ("--grad_accum", "1"), ("--periodic_every", "1"),
                          ("--seed", "43"), ("--select_on", "pooled_pr_auc"), ("--target", "legacy"),
                          ("--arch", "deeplab_mbv3"), ("--init", "random"),
                          ("--exclude_locations", "Volcanic_006712,Canyon Walls_067718"),
                          ("--momo_weights", "checkpoints/external/other.pt")]:
            with self.subTest(flag=flag):
                rc, out = run_main(with_value(self.argv, flag, bad))
                self.assertEqual(rc, 1, f"{flag} {bad}: {out}")
                self.assertIn(flag, out)

    def test_aux_head_on_fails(self):
        rc, out = run_main(self.argv + ["--aux_risk_weight", "0.5"])
        self.assertEqual(rc, 1)
        self.assertIn("--aux_risk_weight", out)

    def test_missing_loss_on_logits_fails(self):
        rc, out = run_main([a for a in self.argv if a != "--loss_on_logits"])
        self.assertEqual(rc, 1)
        self.assertIn("--loss_on_logits", out)

    def test_smoke_limit_flags_fail(self):
        rc, out = run_main(self.argv + ["--max_epochs", "1"])
        self.assertEqual(rc, 1)
        self.assertIn("--max_epochs", out)

    def test_resume_in_checked_list_fails(self):
        rc, out = run_main(self.argv + ["--resume"])
        self.assertEqual(rc, 1)
        self.assertIn("--resume", out)

    def test_unparsable_args_exit_nonzero(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            run_main(self.argv + ["--no_such_flag"])
        self.assertNotEqual(cm.exception.code, 0)


class WeightsCheck(unittest.TestCase):
    def test_real_weights_ok(self):
        self.assertEqual(chk.check_weights("checkpoints/external/momo_vitb16_tensors.pt"), [])

    def test_missing_file(self):
        self.assertTrue(chk.check_weights("checkpoints/external/does_not_exist.pt"))

    def test_no_model_key_and_non_tensor_pickle(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.pt"
            torch.save({"state": {}}, p)
            self.assertIn("no 'model' key", chk.check_weights(str(p))[0])
            q = Path(d) / "b.pt"
            torch.save({"model": {}, "obj": object()}, q)
            self.assertIn("weights_only=True", chk.check_weights(str(q))[0])


if __name__ == "__main__":
    unittest.main()
