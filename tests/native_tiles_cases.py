"""
cnn native, Task 1: native-resolution tile I/O, builder helpers and the registration score.

Run from project root:
    conda run -n research python -m unittest tests.test_native_tiles -v   (cases live here, wrapper in test_native_tiles.py)
"""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rasterio.io import MemoryFile  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from rasterio.windows import Window  # noqa: E402

import src.data.native_tiles as nt  # noqa: E402
import scripts.make_native_tiles as mk  # noqa: E402
from src.data.tiling import _pad_to_multiple  # noqa: E402


class FakeDS:
    """Anything with .height, .width and .read(1, window=Window)."""

    def __init__(self, arr):
        self.arr = arr
        self.height, self.width = arr.shape
        self.max_read_px = 0

    def read(self, band, window=None):
        assert band == 1
        r0, c0 = int(window.row_off), int(window.col_off)
        h, w = int(window.height), int(window.width)
        assert r0 >= 0 and c0 >= 0 and r0 + h <= self.height and c0 + w <= self.width
        self.max_read_px = max(self.max_read_px, h * w)
        return self.arr[r0:r0 + h, c0:c0 + w].copy()


def _ref_window(arr, row, col, tile, extra):
    """np.pad of the whole raster (the _pad_to_multiple rule: reflect, bottom/right)."""
    big = np.pad(arr, ((0, extra), (0, extra)), mode="reflect")
    return big[row:row + tile, col:col + tile]


def _ref_window_dem_grid(arr, row, col, tile, factor, extra):
    """Native window whose padding mirrors at the DEM grid, like A's labels and images.

    arr is a native raster (factor*H, factor*W). It is viewed as (H, f, W, f) blocks; the DEM axes are
    reflect-padded by `extra` DEM px and the sub-pixel axes are kept. row/col and tile are in DEM px.
    """
    f = factor
    H, W = arr.shape[0] // f, arr.shape[1] // f
    blocks = arr.reshape(H, f, W, f)
    big = np.pad(blocks, ((0, extra), (0, 0), (0, extra), (0, 0)), mode="reflect")
    big = big.reshape((H + extra) * f, (W + extra) * f)
    return big[f * row:f * (row + tile), f * col:f * (col + tile)]


class TestNativeTiles(unittest.TestCase):
    def test_load_image_npy_uint8_and_float32(self):
        with tempfile.TemporaryDirectory() as d:
            u = np.arange(256, dtype=np.uint8).reshape(16, 16)
            pu = Path(d) / "u.npy"
            np.save(pu, u)
            out = nt.load_image_npy(pu)
            self.assertEqual(out.dtype, np.float32)
            self.assertEqual(float(out.min()), 0.0)
            self.assertEqual(float(out.max()), 1.0)
            np.testing.assert_array_equal(out, u.astype(np.float32) / np.float32(255))
            f = np.random.RandomState(0).rand(16, 16).astype(np.float32)
            pf = Path(d) / "f.npy"
            np.save(pf, f)
            o2 = nt.load_image_npy(pf)
            self.assertEqual(o2.dtype, np.float32)
            self.assertEqual(o2.tobytes(), np.load(pf).astype(np.float32).tobytes())

    def test_quantise_unit(self):
        q = nt.quantise_unit(np.array([-0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32))
        self.assertEqual(q.dtype, np.uint8)
        self.assertEqual(q.tolist(), [0, 0, 128, 255, 255])

    def test_edge_window_reflects_like_base(self):
        rs = np.random.RandomState(1)
        # factor 1 (spec case) and factor 2
        a1 = rs.rand(600, 700).astype(np.float32)
        got = nt.read_native_window(FakeDS(a1), 256, 384, factor=1, tile=512)
        self.assertEqual(got.shape, (512, 512))
        np.testing.assert_array_equal(got, np.pad(a1, ((0, 512), (0, 512)), mode="reflect")[256:768, 384:896])
        a2 = rs.rand(1200, 1400).astype(np.float32)
        got2 = nt.read_native_window(FakeDS(a2), 256, 384, factor=2, tile=512)
        self.assertEqual(got2.shape, (1024, 1024))
        np.testing.assert_array_equal(got2, _ref_window_dem_grid(a2, 256, 384, 512, 2, extra=512))
        # a window of a valid _pad_to_multiple tile (what v3 tiles are)
        a3 = rs.rand(600, 700).astype(np.float32)
        padded = _pad_to_multiple(a3, 512, 256)
        got3 = nt.read_native_window(FakeDS(a3), 256, 0, factor=1, tile=512)
        np.testing.assert_array_equal(got3, padded[256:768, 0:512])

    def test_short_clipped_window_reads_mirrored_rows(self):
        """Clipped length <= pad: the plan formula (reflect-pad the clipped read) cannot match np.pad here."""
        rs = np.random.RandomState(2)
        a = rs.rand(400, 356).astype(np.float32)  # clipped rows 144 <= pad 368, clipped cols 100 <= pad
        ds = FakeDS(a)
        got = nt.read_native_window(ds, 256, 256, factor=1, tile=512)
        np.testing.assert_array_equal(got, _ref_window(a, 256, 256, 512, extra=1200))
        self.assertLessEqual(ds.max_read_px, a.size)  # bounded: never more than the raster
        # tiny raster: pad exceeds n - 1 (several reflections)
        b = rs.rand(300, 300).astype(np.float32)
        gotb = nt.read_native_window(FakeDS(b), 256, 256, factor=1, tile=512)
        np.testing.assert_array_equal(gotb, _ref_window(b, 256, 256, 512, extra=1200))
        # factor 2, short clip
        c = rs.rand(900, 800).astype(np.float32)
        gotc = nt.read_native_window(FakeDS(c), 256, 256, factor=2, tile=512)
        np.testing.assert_array_equal(gotc, _ref_window_dem_grid(c, 256, 256, 512, 2, extra=1250))

    def test_edge_pad_mirrors_at_dem_grid(self):
        """Review Focus 1: past the edge, block_mean(native window) equals A's DEM-grid reflect pad exactly."""
        rs = np.random.RandomState(4)
        for shape in [(1200, 1400), (900, 800), (600, 600)]:  # long clip, short clip, multi-reflection
            nat = rs.rand(*shape).astype(np.float64)
            dem = nt.block_mean(nat, 2)
            dem_padded = np.pad(dem, ((0, 1300), (0, 1300)), mode="reflect")  # the _pad_to_multiple rule
            for row, col in [(256, 384), (256, 256), (0, 256)]:
                got = nt.read_native_window(FakeDS(nat), row, col, factor=2, tile=512)
                np.testing.assert_allclose(nt.block_mean(got, 2), dem_padded[row:row + 512, col:col + 512],
                                           rtol=0, atol=1e-12)

    def test_interior_window_single_exact_read(self):
        a = np.random.RandomState(3).rand(3000, 3000).astype(np.float32)
        ds = FakeDS(a)
        got = nt.read_native_window(ds, 256, 256, factor=2, tile=512)
        np.testing.assert_array_equal(got, a[512:1536, 512:1536])
        self.assertEqual(ds.max_read_px, 1024 * 1024)

    def test_registration_peak_at_zero(self):
        from scipy.ndimage import gaussian_filter
        rs = np.random.RandomState(4)
        img = gaussian_filter(rs.rand(1024, 1024), 6).astype(np.float32)
        base = nt.block_mean(img, 2)
        self.assertEqual(base.shape, (512, 512))
        s = nt.registration_score(img, base, factor=2, max_shift=2)
        self.assertEqual(tuple(s["best_shift"]), (0, 0))
        self.assertGreater(s["r0"], 0.99)
        shifted = np.roll(img, 2, axis=1)
        s2 = nt.registration_score(shifted, base, factor=2, max_shift=2)
        self.assertNotEqual(tuple(s2["best_shift"]), (0, 0))

    def test_native_vrt_identity_grid(self):
        crs = "EPSG:32610"
        rs = np.random.RandomState(5)
        browse = rs.randint(0, 60000, (400, 400)).astype(np.uint16)
        dem = np.zeros((200, 200), dtype=np.float32)
        with MemoryFile() as mdem, MemoryFile() as mbr:
            with mdem.open(driver="GTiff", height=200, width=200, count=1, dtype="float32", crs=crs,
                           transform=from_origin(500000.0, 4000000.0, 2.0, 2.0)) as d:
                d.write(dem, 1)
            with mbr.open(driver="GTiff", height=400, width=400, count=1, dtype="uint16", crs=crs,
                          transform=from_origin(500000.0, 4000000.0, 1.0, 1.0)) as b:
                b.write(browse, 1)
            with nt.native_vrt(mdem.name, mbr.name, factor=2) as vrt:
                self.assertEqual((vrt.height, vrt.width), (400, 400))
                got = vrt.read(1, window=Window(0, 0, 400, 400)).astype(np.float32)
        np.testing.assert_allclose(got[4:-4, 4:-4], browse[4:-4, 4:-4].astype(np.float32), atol=1e-3)

    def test_builder_refuses_test_split(self):
        with self.assertRaises(ValueError):
            nt.native_manifest_path("test")
        with self.assertRaises(ValueError):
            nt.native_tile_dir("test")
        self.assertTrue(str(nt.native_manifest_path("test", "native_final")).endswith("_test_native_final.csv"))
        with self.assertRaises(ValueError):
            nt.native_manifest_path("bogus", "native_final")
        idle = lambda: {"busy": False, "reasons": []}
        p = mk.build_parser()
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(mk.main(["--split", "test"], busy_checker=idle), 2)
            self.assertEqual(mk.main(["--split", "test", "--tag", "native_final"], busy_checker=idle), 2)
        self.assertIn("only be built with --tag native_final", err.getvalue())
        self.assertIn("must exclude Gullies_005943", err.getvalue())
        self.assertEqual(p.parse_args(["--split", "val"]).workers, 3)
        self.assertTrue(str(nt.native_manifest_path("val")).endswith("tile_manifest_physical_v3_val_native2.csv"))

    def test_manifest_written_only_when_complete(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            good = d / "a_image.npy"
            np.save(good, np.zeros((1024, 1024), np.uint8))
            row = {"split": "val", "alias": "A", "row": 0, "col": 0, "image_npy": str(good),
                   "risk_npy": "r", "hazard_npy": "h", "valid_npy": "v", "nodata_frac": 0, "sat_frac": 0,
                   "hazardous_frac": 0, "hazard_rule": "physical_v3", "pixel_size_m": 1.0, "image_factor": 2}
            bad = dict(row, image_npy=str(d / "missing_image.npy"), col=256)
            out = d / "m.csv"
            with self.assertRaises(FileNotFoundError):
                mk.write_manifest([row, bad], out)
            self.assertFalse(out.exists())
            mk.write_manifest([row], out)
            self.assertTrue(out.exists())
            with self.assertRaises(FileExistsError):
                mk.write_manifest([row], out)

    def test_resume_skips_finished_tiles(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertFalse(mk.tile_done(d / "none.npy"))
            ok = d / "ok.npy"
            np.save(ok, np.zeros((1024, 1024), np.uint8))
            self.assertTrue(mk.tile_done(ok))
            for name, arr in (("f32.npy", np.zeros((1024, 1024), np.float32)),
                              ("small.npy", np.zeros((512, 512), np.uint8))):
                np.save(d / name, arr)
                self.assertFalse(mk.tile_done(d / name))
            (d / "junk.npy").write_bytes(b"not an npy")
            self.assertFalse(mk.tile_done(d / "junk.npy"))


if __name__ == "__main__":
    unittest.main()


class TestBuilderOrderAndBusy(unittest.TestCase):
    def test_order_like_v3(self):
        v3 = [dict(alias=a, row=r, col=c) for a, r, c in
              [("B", "0", "0"), ("A", "0", "0"), ("B", "512", "0"), ("A", "0", "512")]]
        shuffled = [dict(v3[1]), dict(v3[3]), dict(v3[0]), dict(v3[2])]      # site-sorted, as the build loop emits
        got = mk.order_like_v3(shuffled, v3)
        self.assertEqual([(r["alias"], r["row"], r["col"]) for r in got],
                         [(r["alias"], r["row"], r["col"]) for r in v3])
        sub = mk.order_like_v3([dict(v3[3]), dict(v3[0])], v3)               # smoke subset keeps v3 order
        self.assertEqual([(r["alias"], r["col"]) for r in sub], [("B", "0"), ("A", "512")])
        with self.assertRaises(ValueError):
            mk.order_like_v3([dict(alias="Z", row="0", col="0")], v3)

    def test_busy_refuses(self):
        self.assertIsNone(mk.busy_refusal(lambda: {"busy": False, "reasons": []}))
        self.assertIn("busy", mk.busy_refusal(lambda: {"busy": True, "reasons": ["python job pid 1"]}))
        err = io.StringIO()
        with redirect_stderr(err):
            rc = mk.main(["--split", "val"], busy_checker=lambda: {"busy": True, "reasons": ["python job pid 1"]})
        self.assertEqual(rc, 3)
        self.assertIn("pid 1", err.getvalue())
