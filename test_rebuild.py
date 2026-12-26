"""Reconstruction must reproduce the sealed bytes without editing either input."""

import json
import unittest

from PIL import Image

import test_recovery as tools


class Rebuild(unittest.TestCase):
    # Share the CLI and immutability checks without inheriting unrelated tests.
    setUp = tools.Recovery.setUp
    fixture = tools.Recovery.fixture
    cli = tools.Recovery.cli
    recover = tools.Recovery.recover
    seal = tools.Recovery.seal

    def prepare(self):
        self.fixture()
        self.pin = self.seal()
        self.first = self.pred / f"{tools.STEM}_overlay.000.jpg"
        self.tail = self.pred / f"{tools.STEM}_overlay.001.jpg"
        self.mask = self.pred / f"{tools.STEM}_mask.000.png"
        self.gray = self.ink / f"{tools.STEM}.000.jpg"

    def rebuild(self, *, changed=(), ok=True):
        self.recover("--rebuild", "--ink", self.ink, "--seal", self.pin, ok=ok)
        if ok:
            receipt = json.loads((self.out / "receipt.json").read_bytes())
            self.assertCountEqual(receipt["regenerated"],
                                  [f"predictions/{p.name}" for p in changed])
            self.assertEqual(self.cli_seal(self.out), self.pin)

    def cli_seal(self, root):
        return json.loads(self.cli("seal", root, "--stem", tools.STEM))["seal"]

    def ordinary_refuses(self):
        self.recover("--ink", self.ink, ok=False)
        self.recover("--seal", self.pin, ok=False)

    def test_missing_tail_and_remnant_extra(self):
        self.prepare()
        self.tail.unlink()
        extra = self.pred / f"{tools.STEM}_overlay.002.jpg"
        extra.write_bytes(self.first.read_bytes())
        self.ordinary_refuses()
        self.rebuild(ok=False)
        extra.unlink()
        self.ordinary_refuses()
        self.rebuild(changed=[self.tail])
        self.assertFalse((self.out / "predictions" / extra.name).exists())

    def test_stale_same_size_jpeg(self):
        self.prepare()
        Image.new("RGB", (16384, 8), (212, 212, 212)).save(self.first, quality=95)
        self.ordinary_refuses()
        self.rebuild(changed=[self.first])

    def test_zero_length_and_missing_exact_regeneration(self):
        self.prepare()
        self.first.write_bytes(b"")
        self.tail.unlink()
        self.ordinary_refuses()
        self.rebuild(changed=[self.first, self.tail])

    def test_untouched_valid_pair(self):
        self.prepare()
        self.rebuild()

    def test_reencoded_mask_and_loose_file_are_refused(self):
        self.prepare()
        self.first.unlink()
        loose = self.pred / "unknown.txt"
        loose.write_bytes(b"unexpected")
        self.rebuild(ok=False)
        loose.unlink()
        raw = self.mask.read_bytes()
        with Image.open(self.mask) as bitmap:
            mask = bitmap.copy()
        mask.save(self.mask, compress_level=0)
        self.assertNotEqual(self.mask.read_bytes(), raw)
        self.rebuild(ok=False)

    def test_mask_changed_with_same_slice_count(self):
        self.prepare()
        self.first.unlink()
        with Image.open(self.mask) as image:
            mask = image.copy()
        self.assertEqual((mask.getpixel((16, 4)), mask.getpixel((17, 4))), (255, 0))
        mask.putpixel((16, 4), 0)
        mask.putpixel((17, 4), 255)
        mask.save(self.mask)
        self.rebuild(ok=False)

    def test_wrong_gray_same_shape(self):
        self.prepare()
        self.first.unlink()
        Image.new("L", (16384, 8), 222).save(self.gray, quality=95)
        self.rebuild(ok=False)

    def test_whitespace_changes_sealed_metrics(self):
        self.prepare()
        self.first.unlink()
        path = self.metric / "metrics.json"
        path.write_bytes(path.read_bytes() + b"\n")
        self.rebuild(ok=False)

    def test_wrong_seal(self):
        self.prepare()
        self.first.unlink()
        self.pin = ("0" if self.pin[0] != "0" else "1") + self.pin[1:]
        self.rebuild(ok=False)

    def test_requires_explicit_rebuild_and_both_proofs(self):
        self.prepare()
        for args in (("--rebuild",), ("--rebuild", "--ink", self.ink),
                     ("--rebuild", "--seal", self.pin),
                     ("--ink", self.ink, "--seal", self.pin)):
            with self.subTest(flags=args):
                self.recover(*args, ok=False)

    def test_missing_necessary_files(self):
        self.prepare()
        self.first.unlink()
        for path in (self.mask, self.gray, self.metric / "metrics.json"):
            with self.subTest(missing=path.name):
                raw = path.read_bytes()
                path.unlink()
                self.rebuild(ok=False)
                path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
