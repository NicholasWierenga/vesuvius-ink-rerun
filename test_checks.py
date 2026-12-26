"""Synthetic checks for a different source tile limit and a crossing column."""
import json
import unittest

import numpy as np
from PIL import Image

from testdata import make_case
import test_recovery as tools
STEM = tools.STEM


class Evidence(unittest.TestCase):
    cli = tools.Recovery.cli
    recover = tools.Recovery.recover
    seal = tools.Recovery.seal
    setUp = tools.Recovery.setUp
    fixture = tools.Recovery.fixture

    def test_current_mask_has_wrong_height(self):
        self.fixture()
        Image.new("L", (1, 7)).save(self.pred / (STEM + "_mask.001.png"))
        self.recover("--ink", self.ink, ok=False)

    def test_metrics_bytes_are_part_of_prior_seal(self):
        self.fixture()
        seal = self.seal()
        p = self.metric / "metrics.json"
        p.write_bytes(p.read_bytes()+b"\n")
        self.recover("--seal", seal, ok=False)

    def test_mixed_summary(self):
        self.fixture()
        p = self.metric / "metrics.json"
        d = json.loads(p.read_bytes())
        d["strips"][0]["source"] = d["strips"][0]["source"].replace("004", "003", 1)
        p.write_text(json.dumps(d), encoding="utf8")
        self.recover("--ink", self.ink, ok=False)

    def test_extra_numbered_tail(self):
        self.fixture()
        path = self.pred / (STEM + "_overlay.001.jpg")
        (self.pred / (STEM + "_overlay.002.jpg")).write_bytes(path.read_bytes())
        self.recover("--ink", self.ink, ok=False)

    def test_nonbinary(self):
        self.fixture()
        Image.new("L", (1, 8), 1).save(self.pred / (STEM + "_mask.001.png"))
        self.recover("--ink", self.ink, ok=False)

    def test_bad_seal_literal(self):
        self.fixture()
        self.recover("--seal", "SAVED_SEAL", ok=False)

    def test_sole_slice_agreement_for_all_layout_fields(self):
        self.fixture(8192)
        path = self.metric / "metrics.json"
        d = json.loads(path.read_bytes())
        item = d["strips"][0]["slices"][0]
        for key in ("line_score", "col_score", "col_width_conformity", "col_gap_contrast",
                    "line_gap_count", "line_median_pitch_px", "col_count", "col_median_width_px"):
            with self.subTest(field=key):
                item[key] = 1
                path.write_text(json.dumps(d), encoding="utf8")
                self.recover("--ink", self.ink, ok=False)
                item[key] = 0
        path.write_text(json.dumps(d), encoding="utf8")
        self.recover("--ink", self.ink)

    def test_physical_area_is_optional_but_must_agree(self):
        self.fixture()
        path = self.metric / "metrics.json"
        d = json.loads(path.read_bytes())
        row, summary = d["strips"][0], d["summary"]
        summary["pixel_size_um"] = 9.362
        area = row["fg_pixels"] * (9.362 / 10000)**2
        row["fg_area_cm2"] = summary["total_fg_area_cm2"] = area
        for obj, field in ((row, "fg_area_cm2"), (summary, "total_fg_area_cm2"),
                           (summary, "pixel_size_um")):
            original = obj[field]
            obj[field] *= 2
            path.write_text(json.dumps(d), encoding="utf8")
            self.recover("--ink", self.ink, ok=False)
            obj[field] = original
        path.write_text(json.dumps(d), encoding="utf8")
        self.recover("--ink", self.ink)

    def test_columns_at_prediction_seam_with_other_render_width(self):
        w, h = 16432, 8
        make_case(self.metric, STEM, w, h)
        self.ink.mkdir()
        frames = []
        names = []
        for i, start in enumerate(range(0, w, 12000)):
            stripe = np.arange(start, min(start+12000, w), dtype=int).astype(np.uint8)
            path = self.ink / f"{STEM}.{i:03d}.jpg"
            Image.fromarray(np.tile(stripe, (h, 1))).save(path, quality=95)
            names.append(path.name)
            with Image.open(path) as frame:
                frames.append(np.asarray(frame))
        all_gray = np.column_stack(frames)
        meta = self.metric / "metrics.json"
        d = json.loads(meta.read_bytes())
        r = d["strips"][0]
        r["source"] = f"2 tiles: {names[0]} .. {names[-1]}"
        r["columns"]["runs"] = [dict(start=16383, end=16412, width=29, interior=True, width_score=.2)]
        r["columns"]["threshold"] = .15
        r["col_median_width_px"] = 29
        r["col_width_conformity"] = .2
        r["col_count"] = 1
        meta.write_text(json.dumps(d), encoding="utf8")
        for i, suffix in enumerate((".000", ".001")):
            start, stop = i*16384, min(w,(i+1)*16384)
            with Image.open(self.pred / (STEM+"_mask"+suffix+".png")) as bitmap:
                bits = np.asarray(bitmap) > 0
            color = np.repeat(all_gray[:, start:stop, None], 3, axis=2).astype(np.float64)
            color[bits] = .55 * color[bits] + np.array([114.75,18,18])
            # Only the first two pixels to the left of the boundary receive the first marker.
            band = slice(-2, None) if not i else slice(26,29)
            color[:,band] = .4 * color[:,band] + np.array([24,153,153])
            Image.fromarray(color.astype(np.uint8)).save(
                self.pred / (STEM+"_overlay"+suffix+".jpg"), quality=95)
        self.cli("recover", self.metric, self.out, "--stem", STEM, "--ink", self.ink,
                 "--tile-width", "12000")


if __name__ == "__main__":
    unittest.main()
