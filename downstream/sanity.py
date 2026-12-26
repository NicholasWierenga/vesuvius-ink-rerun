"""Run small, data-free checks with Python -B sanity.py PATH_TO_PINNED_SCRIPTS."""

import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from upstream_scores import PINS, from_folds, load, score


def _stripes(pitch=100, width=850):
    prob = np.zeros((1200, 2304), dtype=np.float32)
    active = abs(np.arange(len(prob)) % pitch - pitch // 2 + 0.5) < 10
    for x in (150, 1300):
        prob[active, x : x + width] = 1
    return prob


def _check(module, prob):
    """Compare all numeric and nested outputs to the pinned call sites."""
    before = prob.copy()
    out = score(module, prob)
    col, detail = module.score_columns(prob, 850.0, 0.15)
    line = module.score_lines(prob, (80.0, 120.0))
    mask = prob >= 0.5
    chunks = module.slice_metrics(prob, mask, 850.0, 0.15, (80.0, 120.0))
    assert out["slices"] == chunks and out["columns"] == detail
    assert out["total_pixels"] == prob.size
    assert out["fg_pixels"] == int(mask.sum())
    assert out["fg_fraction"] == int(mask.sum()) / prob.size
    assert out["fg_pixels"] == sum(c["fg_pixels"] for c in chunks)
    assert all(out[k] == v for k, v in (col | line).items())
    assert np.array_equal(before, prob)
    json.dumps(out, allow_nan=False)
    return out


def run(upstream):
    limit = Image.MAX_IMAGE_PIXELS
    m = load(upstream)
    assert Image.MAX_IMAGE_PIXELS == limit
    good = _check(m, _stripes())
    # Two 850px bands, 12 periods, 20 rows per period.
    assert good["fg_pixels"] == 2 * 850 * 12 * 20
    assert good["line_score"] == good["col_score"] == 1
    assert good["line_median_pitch_px"] == 100 and good["col_count"] == 2
    assert good["line_gap_count"] == 8 * 11

    small = _check(m, _stripes(width=250))
    assert small["col_score"] < 0.01 and small["line_score"] == 1
    tight = _check(m, _stripes(pitch=50))
    expected = math.exp(-0.5 * (math.log(80 / 50) / 0.22) ** 2)
    assert math.isclose(tight["line_score"], expected, abs_tol=1e-12)
    assert tight["fg_pixels"] == 2 * good["fg_pixels"]

    # Probability-based layout survives when a mask would be completely empty.
    weak = _check(m, _stripes() * np.float32(0.25))
    assert weak["fg_pixels"] == 0 and weak["col_score"] == weak["line_score"] == 1
    blank = _check(m, np.zeros((32, 31), np.float32))
    assert blank["fg_pixels"] == blank["col_score"] == blank["line_score"] == 0

    cross = np.zeros((128, 8704), np.float32)
    cross[:, 7700:8550] = 1
    cut = _check(m, cross)
    assert cut["col_score"] == 1
    assert [s["col_score"] for s in cut["slices"]] == [0, 0]
    assert [s["fg_pixels"] for s in cut["slices"]] == [128 * 492, 128 * 358]

    # Exact dyadic ensemble averages of 0.25, 0.5 and 0.75. Mix both npz layouts.
    with TemporaryDirectory() as tmp:
        files = []
        for index, offset in enumerate([-0.25, 0.0, 0.25]):
            plane = np.tile(np.array([0.25, 0.5, 0.75], np.float32) + offset, (16, 32))
            post = np.stack([1 - plane, plane])
            files.append(Path(tmp) / f"fold{index}.npz")
            np.savez(files[-1], probabilities=post if index else post[:, None])
        avg = np.tile(np.array([0.25, 0.5, 0.75], np.float32), (16, 32))
        voted = from_folds(m, files)
        assert voted == _check(m, avg)
        assert voted["fg_pixels"] == 16 * 32 * 2

    return dict(
        source_sha256=PINS,
        exact_direct_checks=7,
        counts=[good["fg_pixels"], tight["fg_pixels"], weak["fg_pixels"]],
        nominal_pitch_gaps=good["line_gap_count"],
        doubled_frequency_line=tight["line_score"],
        narrow_column_score=small["col_score"],
        weak_layout=[weak["line_score"], weak["col_score"]],
        boundary_col_scores=[cut["col_score"]] + [s["col_score"] for s in cut["slices"]],
        fold_foreground_pixels=voted["fg_pixels"],
    )


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1]), indent=2, allow_nan=False))
