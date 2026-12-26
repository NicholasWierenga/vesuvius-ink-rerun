"""Tiny artificial strip, prediction and stale-file fixtures. No inference required.

Use separate disposable directories for make_input and make_case. Default height
eight leaves two display pixels after the report downsamples an 8192-wide row.
All files are created exclusively. Inputs contain only uniform shades of gray.
"""
from __future__ import annotations

import csv
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

TILE = 16_384
SLICE = 8_192


def _layout(stem, width, height):
    if not stem or Path(stem).name != stem or stem in (".", "..") or ":" in stem:
        raise ValueError("Expected one file stem")
    if type(width) != int or type(height) != int or min(width, height) < 1:
        raise ValueError("Expected positive integer dimensions")
    for index, start in enumerate(range(0, width, TILE)):
        tag = "" if width <= TILE else ".%03d" % index
        yield start, tag, (min(width - start, TILE), height)


def _jpeg(size, value):
    stream = BytesIO()
    Image.new("L", size, value).save(stream, "JPEG", quality=95)
    return stream.getvalue()


def _source(size, start):
    return _jpeg(size, (64, 152, 96)[start // TILE % 3])


def make_input(root: Path, stem: str, width: int = 16385, height: int = 8) -> list[Path]:
    """Write the source JPEGs in the supplied ink directory, in tile order."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for start, tag, size in _layout(stem, width, height):
        target = root / (stem + tag + ".jpg")
        with target.open("xb") as out:
            out.write(_source(size, start))
        files.append(target)
    return files


def _predictions(root, stem, width, height, dots, stale=False):
    folder = root / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for start, tag, size in _layout(stem, width, height):
        payload = _jpeg(size, 224) if stale else _source(size, start)
        with Image.open(BytesIO(payload)) as encoded:
            image = encoded.convert("RGB")
        mask = Image.new("L", size)
        for point in dots:
            if start <= point < start + size[0]:
                pos = (point - start, height // 2)
                level = image.getpixel(pos)[0]
                mask.putpixel(pos, 255)
                image.putpixel(pos, tuple(int((55*level + 45*c)/100) for c in (255, 40, 40)))
        binary = folder / (stem + "_mask" + tag + ".png")
        overlay = folder / (stem + "_overlay" + tag + ".jpg")
        with binary.open("xb") as out:
            mask.save(out, "PNG")
        with overlay.open("xb") as out:
            image.save(out, "JPEG", quality=95)
        paths.extend((binary, overlay))
    return paths


def _stats(count, pixels):
    # Widely separated individual pixels have neither columns nor line gaps.
    return dict(fg_pixels=count, fg_fraction=count/pixels, line_score=0.0,
                line_median_pitch_px=0, line_gap_count=0, col_score=0.0,
                col_width_conformity=0.0, col_gap_contrast=0.0, col_count=0,
                col_median_width_px=0)


def make_case(root: Path, stem: str, width: int = 16385, height: int = 8) -> Path:
    """Create a report input root with one metrics row and complete current tiles."""
    root = Path(root)
    names = [stem + suffix + ".jpg" for _, suffix, _ in _layout(stem, width, height)]
    source = names[0] if len(names) == 1 else f"{len(names)} tiles: {names[0]} .. {names[-1]}"
    dots = {x + 16 for x in range(0, width, SLICE) if width - x >= 128}
    _predictions(root, stem, width, height, dots)
    row = dict(strip=stem, source=source, width=width, height=height,
               total_pixels=width * height, **_stats(len(dots), width*height))
    with (root / "metrics.csv").open("x", encoding="utf8", newline="") as stream:
        table = csv.DictWriter(stream, list(row))
        table.writeheader()
        table.writerow(row)
    row["columns"] = dict(threshold=0.0, runs=[], gaps=[], profile_ds_factor=4,
                          profile_ds=[round(1/height, 4) if x in dots else 0.0
                                      for x in range(0, width, 4)])
    row["slices"] = []
    for left in range(0, width, SLICE):
        right = min(width, left + SLICE)
        row["slices"].append(dict(x0=left, x1=right, width=right-left,
                                  **_stats(int(left+16 in dots), (right-left)*height)))
    summary = dict(ink_dir="synthetic/ink", model="fixture", model_dir="synthetic/model",
                   checkpoint="fixture", folds=[0], fg_threshold=0.5, col_width_px=850.0,
                   col_width_tol=0.15, line_pitch_px=[80.0, 120.0],
                   total_fg_pixels=len(dots), total_pixels=width*height,
                   overall_fg_fraction=row["fg_fraction"], overall_line_score=0.0,
                   overall_column_score=0.0)
    with (root / "metrics.json").open("x", encoding="utf8") as out:
        json.dump(dict(summary=summary, strips=[row]), out, indent=2, allow_nan=False)
    return root


def add_stale(root: Path, stem: str, width: int | None = None,
              height: int | None = None) -> list[Path]:
    """Plant only the opposite layout's old mask/overlay pairs. Leave metrics alone."""
    root = Path(root)
    current, = json.loads((root / "metrics.json").read_bytes())["strips"]
    if width is None:
        width = TILE if current["width"] > TILE else TILE + 1
    if (width > TILE) == (current["width"] > TILE):
        raise ValueError("Use the opposite layout to avoid touching current files")
    return _predictions(root, stem, width, current["height"] if height is None else height,
                        (), stale=True)
