"""Fresh-process stage checks using invented grayscale JPEGs only."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "ink_rerun.py"
if not SCRIPT.is_file():
    SCRIPT = HERE / "release" / "ink_rerun.py"
STEM = "w001-004_flat"
OTHER = "w003-006_flat"


class TestStage(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), "expected the stage CLI beside the tests")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.ink = self.work / "private ü β" / "ink"
        self.ink.mkdir(parents=True)
        self.out = self.work / "new run"

    def image(self, suffix, width=4, height=8, *, stem=STEM, value=43):
        p = self.ink / f"{stem}{suffix}.jpg"
        Image.new("L", (width, height), value).save(p, quality=95)
        return p

    def tiles(self, stem=STEM):
        return [
            self.image(
                f".{i:03d}", w, stem=stem, value=20 * i + (10 if stem == STEM else 130)
            )
            for i, w in enumerate((4, 4, 1))
        ]

    def stage(
        self,
        *,
        width=9,
        height=8,
        stem=STEM,
        tile=4,
        source=None,
        dest=None,
        fail=False,
    ):
        src = source or self.ink
        output = dest or self.out
        existed = os.path.lexists(output)
        cmd = [
            sys.executable,
            "-B",
            str(SCRIPT),
            "stage",
            str(src),
            str(output),
            "--width",
            str(width),
            "--height",
            str(height),
            "--stem",
            stem,
        ]
        if tile is not None:
            cmd += ["--tile-width", str(tile)]
        env = os.environ.copy()
        env.update(
            {k: str(self.work) for k in ("TEMP", "TMP", "TMPDIR", "XDG_CACHE_HOME")}
        )
        env.update(
            PYTHONUTF8="1",
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        result = subprocess.run(
            cmd,
            cwd=self.work,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
            check=False,
        )
        if fail:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertNotIn("Traceback", result.stderr)
            self.assertTrue((result.stderr or result.stdout).strip())
            if not existed:
                self.assertFalse(os.path.lexists(output))
            return None
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((output / "ink_metric").exists())
        return json.loads((output / "receipt.json").read_bytes())

    def exact_copy(self, originals):
        actual = self.out / "ink"
        self.assertEqual(
            {p.name for p in actual.iterdir()}, {p.name for p in originals}
        )
        for p in originals:
            copy = actual / p.name
            self.assertEqual(copy.read_bytes(), p.read_bytes())
            self.assertFalse(copy.samefile(p))
            self.assertEqual(copy.stat().st_nlink, 1)

    def test_interleaved_stems_preserve_exact_bytes_and_exclude_surplus(self):
        chosen = self.tiles()
        rest = self.tiles(OTHER) + [self.image("", stem="w005-007")]
        before = {p.name: p.read_bytes() for p in self.ink.iterdir()}
        receipt = self.stage()
        self.exact_copy(chosen)
        for p in rest:
            self.assertIn(p.name, json.dumps(receipt))
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.ink.iterdir()})

    def test_both_representations_are_ambiguous(self):
        self.tiles()
        self.image("", 3)
        self.stage(fail=True)
        self.stage(width=3, fail=True)

    def test_standalone_single_image(self):
        # A width exactly at the tile limit still uses the single-file spelling.
        single = self.image("", 4)
        self.tiles(OTHER)
        self.stage(width=4)
        self.exact_copy([single])

    def test_default_width_and_short_last_tile(self):
        chosen = [self.image(".000", 16384), self.image(".001", 1)]
        self.stage(width=16385, tile=None)
        self.exact_copy(chosen)

    def test_missing_first_interior_and_final(self):
        for p in self.tiles():
            with self.subTest(name=p.name):
                raw = p.read_bytes()
                p.unlink()
                self.stage(fail=True)
                p.write_bytes(raw)

    def test_future_prediction_exceeds_limit_before_any_inputs_open(self):
        # These source tile sizes fit individually. The later 16384-wide prediction does not.
        r = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "stage", str(self.ink), str(self.out),
             "--stem", STEM, "--tile-width", "8192", "--width", "20000", "--height", "8400"],
            capture_output=True, timeout=20,
        )
        self.assertEqual(r.returncode, 2)
        self.assertIn(b"unsupported tile count or dimensions", r.stderr)
        self.assertFalse(self.out.exists())

    def test_trailing_extra_numbered_tile(self):
        self.tiles()
        self.image(".003", 1)
        self.stage(fail=True)

    def test_malformed_number_wrong_case_and_no_fallback(self):
        self.tiles(OTHER)
        self.image(".000")
        self.image(".002", 1)
        for stem, suffix in (
            (STEM, ".01"),
            (STEM, ".0001"),
            (STEM, ".００１"),
            (STEM.upper(), ".001"),
        ):
            with self.subTest(stem=stem, suffix=suffix):
                wrong = self.image(suffix, stem=stem)
                self.stage(fail=True)
                wrong.unlink()
        self.image(".001")
        self.stage(stem=STEM.upper(), fail=True)

    def test_invalid_or_wrong_size_tile(self):
        last = self.tiles()[-1]
        last.write_bytes(b"invalid image")
        self.stage(fail=True)
        self.image(".002", 2)
        self.stage(fail=True)
        self.image(".002", 1, 7)
        self.stage(fail=True)

    def test_existing_or_nested_destination(self):
        self.tiles()
        self.stage(dest=self.ink / "nested", fail=True)
        self.stage(dest=self.ink, fail=True)
        self.out.mkdir()
        self.stage(fail=True)
        stale = self.out / "ink_metric" / "_work" / "old"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"preserve")
        self.stage(fail=True)
        self.assertEqual(stale.read_bytes(), b"preserve")
        self.assertFalse((self.out / "receipt.json").exists())

    def test_hardlink_selected_tile(self):
        first = self.tiles()[0]
        link = self.work / "external.jpg"
        os.link(first, link)
        self.stage(fail=True)
        self.assertEqual(first.read_bytes(), link.read_bytes())

    def test_directory_alias(self):
        self.tiles()
        alias = self.work / "linked ink"
        if os.name == "nt":
            import _winapi

            if not hasattr(_winapi, "CreateJunction"):
                self.skipTest("No NTFS junction support")
            _winapi.CreateJunction(str(self.ink), str(alias))
            self.assertTrue(alias.is_junction())
        else:
            alias.symlink_to(self.ink, target_is_directory=True)
        try:
            self.stage(source=alias, fail=True)
        finally:
            if alias.is_junction():
                alias.rmdir()
            elif alias.is_symlink():
                alias.unlink()


if __name__ == "__main__":
    unittest.main()
