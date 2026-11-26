"""
Tests for the one-time final-test runner (scripts/run_final_test.sh, D040 / E033, plan Task 7).

Bash-level only: the runner is driven with its table / log roots moved into a temp dir
(FP_TEST_TABLES / FP_TEST_LOGS) and a fake `conda` first on PATH that records every call and exits 97,
so no python job of the runner can start. The real runs here (DRY_RUN=0) all refuse before the
lock, the marker or any python call. Nothing reads test data; no GPU.

Run from project root:
    python -m unittest tests.test_run_final_test -v
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = "scripts/run_final_test.sh"
GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")
SHA = "f1c732b240cb338e1dce28bf534d22e5eb16d35cd9c3a0d6c2347a29c3228b42"
FAKE_CONDA = '#!/usr/bin/env bash\necho "conda $*" >> "$(dirname "$0")/calls.txt"\nexit 97\n'


def _bash():
    return str(GIT_BASH) if GIT_BASH.exists() else shutil.which("bash")


def _p(path: Path) -> str:
    return str(path).replace("\\", "/")


@unittest.skipIf(_bash() is None, "no bash")
class TestRunFinalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fp_test_runner_"))
        self.tables, self.logs, self.bin = self.tmp / "tables", self.tmp / "logs", self.tmp / "bin"
        for d in (self.tables, self.logs, self.bin):
            d.mkdir()
        conda = self.bin / "conda"
        conda.write_bytes(FAKE_CONDA.encode())
        conda.chmod(0o755)
        self.env = dict(os.environ, FP_TEST_TABLES=_p(self.tables), FP_TEST_LOGS=_p(self.logs),
                        PATH=str(self.bin) + os.pathsep + os.environ.get("PATH", ""), CUDA_VISIBLE_DEVICES="-1")
        self.env.pop("DRY_RUN", None)
        found = subprocess.run([_bash(), "-c", "type -p conda"], env=self.env, capture_output=True, text=True)
        got = found.stdout.strip().replace("\\", "/")
        self.assertTrue(got.endswith(f"{self.tmp.name}/bin/conda"), f"fake conda not first on PATH: {got!r}")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_runner(self, dry: str | None):
        env = dict(self.env)
        if dry is not None:
            env["DRY_RUN"] = dry
        r = subprocess.run([_bash(), SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
        return r.returncode, r.stdout + r.stderr

    def touch(self, *names, root=None):
        for n in names:
            (root or self.tables).joinpath(n).write_text("x")

    def marker(self, with_sha=True):
        (self.logs / "fp_test_runner.started").write_text(
            "started 2026-11-07 00:00:00\nprotocol D040\n"
            + (f"cnn_ckpt checkpoints/cnn_recipe2_s42_best.pt sha256 {SHA}\n" if with_sha else "cnn_ckpt ?\n"))

    def assert_nothing_ran(self, logs_before=()):
        self.assertFalse((self.bin / "calls.txt").exists(), "a python job (conda) was started")
        self.assertEqual(sorted(p.name for p in self.logs.iterdir()), sorted(logs_before),
                         "runner wrote into the log root")

    # ------------------------------------------------------------- DRY_RUN
    def test_dry_fresh_lists_every_stage_and_writes_nothing(self):
        rc, out = self.run_runner("1")
        self.assertEqual(rc, 0, out)
        self.assertIn("FRESH start", out)
        for s in ("dist", "base", "safe", "unc"):
            for i in range(5):
                self.assertIn(f"--set test --final_test --cnn_set recipe2 --graph_dir data/processed/graphs_A_ad_s0p5 "
                              f"--num_shards 5 --shard_index {i} --keys oracle,px,sp_k1,grid_k1", out)
            self.assertIn(f"--mode timing --set test --final_test --cnn_set recipe2 --graph_dir "
                          f"data/processed/graphs_A_ad_s0p5", out)
            self.assertIn(f"--out_prefix {_p(self.tables)}/fp_timing_test_ad_s0p5_{s} --timing_per_location 50 "
                          f"--repeats 3", out)
        self.assertIn("--mode timing --set val --cnn_set recipe2", out)
        self.assertIn("bennu_threshold_metrics.py --final_test --ckpt checkpoints/cnn_recipe2_s42_best.pt", out)
        self.assertIn("--split test --drop_locations 'Canyon Walls_074900,Valleys_029246'", out)
        self.assertIn("WRITE started marker", out)
        # fix round 1: post-run output checks and the partition note are listed for every timing / bennu / readout
        self.assertEqual(out.count("_timing.{csv,json}; report segment_only_check (partition equal n/N)"), 5, out)
        self.assertIn(f"then require {_p(self.tables)}/fp_test_bennu_{{per_location.csv,summary.csv,meta.json}}", out)
        self.assertIn(f"then require {_p(self.tables)}/fp_readout_test_settings_"
                      "{summary.csv,per_location.csv,cost.csv,readout.json}", out)
        self.assertIn("scripts/fp_merge_graph_stats.py --graph_dir data/processed/graphs_A_ad_s0p5 --split test", out)
        self.assertIn("DRY_RUN: nothing was run or written", out)
        self.assert_nothing_ran()
        self.assertEqual(list(self.tables.iterdir()), [])

    def test_dry_refuse_when_test_outputs_exist_without_marker(self):
        self.touch("fp_readout_test_settings_summary.csv")
        rc, out = self.run_runner("1")
        self.assertEqual(rc, 0, out)
        self.assertIn("the real run would REFUSE to start", out)
        self.assertIn("fp_readout_test_settings_summary.csv", out)
        self.assert_nothing_ran()

    def test_val_lean_timing_output_does_not_count(self):
        self.touch("fp_timing_val_ad_s0p5_base_lean_timing.json")
        rc, out = self.run_runner("1")
        self.assertEqual(rc, 0, out)
        self.assertIn("FRESH start", out)
        self.assertIn("SKIP " + _p(self.tables) + "/fp_timing_val_ad_s0p5_base_lean_timing.json exists", out)
        self.assert_nothing_ran()

    def test_dry_resume_skips_finished_and_stops_on_half_states(self):
        self.marker()
        p = "fp_test_ad_s0p5"
        for i in range(5):
            self.touch(f"{p}_base_test_shard{i}of5_per_pair.csv", f"{p}_base_test_shard{i}of5_meta.json")
        self.touch(f"{p}_dist_test_shard2of5_per_pair.csv")                       # per_pair without meta
        self.touch(f"{p}_safe_test_shard0of5_meta.json")                          # meta without per_pair
        self.touch(f"{p}_unc_test_shard0of5_per_pair.csv", f"{p}_unc_test_shard0of5_meta.json")
        self.touch("fp_timing_test_ad_s0p5_base_timing.json")
        self.touch("fp_test_bennu_summary.csv")                                   # 1 of 3
        for s in ("summary.csv", "per_location.csv", "cost.csv", "readout.json"):
            self.touch(f"fp_readout_test_settings_{s}")
        rc, out = self.run_runner("1")
        self.assertEqual(rc, 0, out)
        self.assertIn("RESUME", out)
        self.assertIn("corridor ad_s0p5_base | ", out)
        self.assertIn("DRY_RUN: 0 shard(s) would run, 5 skipped", out)
        self.assertIn("shard 2: " + _p(self.tables) + f"/{p}_dist_test_shard2of5_per_pair.csv exists without", out)
        self.assertIn("shard 0: " + _p(self.tables) + f"/{p}_safe_test_shard0of5_meta.json exists without", out)
        self.assertIn("SKIP ad_s0p5_unc shard 0", out)
        self.assertIn("DRY_RUN: 4 shard(s) would run, 1 skipped", out)
        self.assertIn("skipped (" + _p(self.tables) + "/fp_timing_test_ad_s0p5_base_timing.json exists)", out)
        self.assertIn("partial outputs " + _p(self.tables) + "/fp_test_bennu_* exist (1 of 3)", out)
        self.assertIn("readout settings | ", out)
        self.assertIn("SKIP " + _p(self.tables) + "/fp_readout_test_settings_* exist (4 of 4)", out)
        self.assertNotIn("WRITE started marker", out)
        self.assert_nothing_ran(["fp_test_runner.started"])

    def test_bad_dry_run_value_refused(self):
        rc, out = self.run_runner("yes")
        self.assertEqual(rc, 1, out)
        self.assertIn("DRY_RUN must be 0 or 1", out)
        self.assert_nothing_ran()

    # ------------------------------------------------------------- helpers read out of the runner (fix round 1)
    def helper(self, name: str) -> str:
        """Text of one top-level function of the runner (from 'name () {' to the next line that is '}')."""
        lines = (ROOT / SCRIPT).read_text(encoding="utf-8").splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith(f"{name} () {{"))
        end = next(i for i in range(start, len(lines)) if lines[i] == "}")
        return "\n".join(lines[start:end + 1]) + "\n"

    def bash_snippet(self, body: str):
        r = subprocess.run([_bash(), "-c", body], env=self.env, capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def test_partition_note_reads_crlf_indented_json_and_never_judges(self):
        ok, low, none = self.tmp / "ok.json", self.tmp / "low.json", self.tmp / "none.json"
        ok.write_bytes(b'{\r\n  "median_s": {\r\n    "cnn_gpu": 0.01\r\n  },\r\n  "segment_only_check": {\r\n'
                       b'    "tiles": 700,\r\n    "partition_equal_to_build_graph": 700\r\n  }\r\n}')
        low.write_text('{"segment_only_check": {"tiles": 700, "partition_equal_to_build_graph": 699}}')
        none.write_text('{"median_s": {}}')
        fn = self.helper("partition_note")
        for path, want in ((ok, "partition equal 700/700"), (low, "partition equal 699/700"),
                           (none, "segment_only_check not found"), (self.tmp / "missing.json", "not found")):
            rc, out = self.bash_snippet(fn + f'partition_note "{_p(path)}"')
            self.assertEqual(rc, 0, out)
            self.assertIn(want, out)

    def test_need_outputs_fails_naming_the_missing_file(self):
        have = self.tmp / "have.csv"
        have.write_text("x")
        stub = 'DRY_RUN=0\nfail () { echo "FAIL[$1][$2] $3"; exit 1; }\n' + self.helper("need_outputs")
        rc, out = self.bash_snippet(stub + f'need_outputs step L "{_p(have)}"; echo passed')
        self.assertEqual((rc, out.strip()), (0, "passed"))
        rc, out = self.bash_snippet(stub + f'need_outputs step L "{_p(have)}" "{_p(self.tmp)}/gone.json"; echo passed')
        self.assertEqual(rc, 1, out)
        self.assertIn(f"FAIL[step][L] exit 0 but expected output {_p(self.tmp)}/gone.json is missing", out)
        self.assertNotIn("passed", out)

    # ------------------------------------------------------------- real mode: must refuse before anything runs
    def test_real_refuses_when_test_outputs_exist_without_marker(self):
        self.touch("fp_test_ad_s0p5_base_test_shard0of5_per_pair.csv")
        rc, out = self.run_runner(None)
        self.assertEqual(rc, 1, out)
        self.assertIn("refusing to start (D040: run once)", out)
        self.assert_nothing_ran()

    def test_real_refuses_marker_without_frozen_sha(self):
        self.marker(with_sha=False)
        rc, out = self.run_runner("0")
        self.assertEqual(rc, 1, out)
        self.assertIn("marker does not record ckpt sha256", out)
        self.assert_nothing_ran(["fp_test_runner.started"])

    def test_real_refuses_overridden_roots(self):
        rc, out = self.run_runner("0")                                            # fresh, but roots are temp
        self.assertEqual(rc, 1, out)
        self.assertIn("FP_TEST_TABLES / FP_TEST_LOGS are for tests only", out)
        self.assert_nothing_ran()


if __name__ == "__main__":
    unittest.main()
