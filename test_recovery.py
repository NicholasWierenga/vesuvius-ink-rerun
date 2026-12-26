"""Black-box CLI checks using only disposable synthetic runs."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from testdata import add_stale, make_case, make_input


TOOL = Path(__file__).resolve().with_name("ink_rerun.py")
STEM = "w001-004_flat"


def files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ink = self.root / "ink"
        self.metric = self.root / "metric"
        self.pred = self.metric / "predictions"
        self.out = self.root / "new"

    def fixture(self, width=16385):
        make_input(self.ink, STEM, width)
        make_case(self.metric, STEM, width)
        self.clean = files(self.pred)

    def cli(self, *args, ok=True):
        self.assertTrue(TOOL.is_file())
        result = subprocess.run(
            [sys.executable, "-B", str(TOOL), *map(str, args)],
            cwd=self.root, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode == 0, ok, result.stderr[-1000:])
        if not ok:
            self.assertNotIn(b"Traceback (most recent call last)", result.stderr)
        return result.stdout

    def recover(self, *auth, stem=STEM, ok=True):
        original = files(self.metric), files(self.ink)
        self.cli("recover", self.metric, self.out, "--stem", stem, *auth, ok=ok)
        self.assertEqual(original, (files(self.metric), files(self.ink)))
        if ok:
            self.assertEqual(files(self.out / "predictions"), self.clean)
            self.assertEqual((self.out / "metrics.json").read_bytes(),
                             (self.metric / "metrics.json").read_bytes())
            self.assertIsInstance(json.loads((self.out / "receipt.json").read_bytes()), dict)
        else:
            self.assertFalse(self.out.exists())

    def seal(self):
        raw = self.cli("seal", self.metric, "--stem", STEM)
        seal = json.loads(raw)["seal"]
        self.assertRegex(seal, r"^[0-9a-fA-F]{64}$")
        return seal

    def test_clean_ink(self):
        self.fixture()
        self.recover("--ink", self.ink)

    def test_stale_single_previous_run(self):
        self.fixture(16385)
        add_stale(self.metric, STEM)
        self.recover("--ink", self.ink)

    def test_stale_tiles_previous_run(self):
        self.fixture(16384)
        add_stale(self.metric, STEM)
        self.recover("--ink", self.ink)

    def test_same_shape_donor_overlay(self):
        self.fixture()
        path = self.pred / f"{STEM}_overlay.000.jpg"
        Image.new("RGB", (16384, 8), (211, 211, 211)).save(path, quality=95)
        self.recover("--ink", self.ink, ok=False)

    def test_seal_without_ink(self):
        self.fixture()
        self.recover("--seal", self.seal())

    def test_wrong_valid_hex_seal(self):
        self.fixture()
        seal = self.seal()
        wrong = ("1" if seal[0] == "0" else "0") + seal[1:]
        self.recover("--seal", wrong, ok=False)

    def test_swapped_slice_counts_even_with_unchanged_total(self):
        self.fixture()
        path = self.pred / f"{STEM}_mask.000.png"
        with Image.open(path) as src:
            mask = src.copy()
        self.assertEqual(mask.getpixel((16, 4)), 255)
        mask.putpixel((16, 4), 0)
        mask.putpixel((8209, 4), 255)
        mask.save(path)
        self.recover("--ink", self.ink, ok=False)

    def test_missing_pieces(self):
        self.fixture()
        for path in (self.ink / f"{STEM}.001.jpg",
                     self.pred / f"{STEM}_overlay.000.jpg",
                     self.pred / f"{STEM}_mask.001.png"):
            with self.subTest(name=path.name):
                raw = path.read_bytes()
                path.unlink()
                self.recover("--ink", self.ink, ok=False)
                path.write_bytes(raw)

    def test_wrong_stem(self):
        self.fixture()
        self.recover("--ink", self.ink, stem="w002-005_flat", ok=False)

    def test_no_evidence(self):
        self.fixture()
        self.recover(ok=False)


if __name__ == "__main__":
    unittest.main()
