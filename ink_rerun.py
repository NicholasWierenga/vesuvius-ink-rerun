"""Stage one explicit Villa render or recover a clean, reportable metric directory.

Trusted, stationary, private local files only. No scorer or reporter is executed.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile

import numpy as np
from PIL import Image

TILE = 16384
SLICE = 8192
PIXELS = 128 * 1024**2
MAX_BYTES = 256 * 1024**2
EXTENSIONS = {".jpg", ".png", ".tif", ".tiff", ".jpeg", ".bmp"}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def number(x, lo=0, hi=1):
    need(type(x) in (float, int) and math.isfinite(x) and lo <= x <= hi, "bad numeric field")
    return x


def integer(x, lo=0, hi=2**53):
    need(type(x) is int and lo <= x <= hi, "bad integer field")
    return x


def unique(pairs):
    d = dict(pairs)
    need(len(d) == len(pairs), "duplicate JSON field")
    return d


def token(name):
    match = re.fullmatch(r"w([0-9]{3,9})-([0-9]{3,9})_flat", name)
    need(match, "expected a literal wLLL-HHH_flat stem")
    lo, hi = map(int, match.groups())
    need(lo <= hi and name == f"w{lo:03d}-{hi:03d}_flat", "noncanonical winding range")
    return name


def local(p):
    need(not str(p).replace("\\", "/").startswith("//"), "local paths only")
    need(".." not in p.parts or p.parent.exists(), "invalid path")
    if os.name == "nt":
        need(all(":" not in s and not s.endswith((".", " ")) for s in p.parts
                 if s not in (p.anchor, ".", "..")), "unsafe Windows name")
    p = Path(os.path.abspath(p))
    for part in reversed((p, *p.parents)):
        st = part.lstat()
        need(stat.S_ISDIR(st.st_mode) and not getattr(st, "st_file_attributes", 0) & 1024,
             "linked or invalid directory")
    return p


def stamp(st):
    need(stat.S_ISREG(st.st_mode) and st.st_nlink == 1
         and not getattr(st, "st_file_attributes", 0) & 1024, "expected unlinked regular file")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def read(path, limit=MAX_BYTES, *, allow_empty=False):
    status = stamp(path.lstat())
    need((allow_empty or status[2] > 0) and status[2] <= limit,
         f"file size out of bounds: {path.name}")
    with path.open("rb") as f:
        # On Windows path and handle APIs can disagree about the meaning of ctime.
        handle = stamp(os.fstat(f.fileno()))
        need(handle[:4] == status[:4], "file changed before open")
        data = f.read(status[2] + 1)
        need(len(data) == status[2] and stamp(os.fstat(f.fileno())) == handle
             and stamp(path.lstat()) == status, "file changed during read")
    return data


def image(blob, size, codec, mode):
    need(size[0] * size[1] <= PIXELS, "tile exceeds pixel limit")
    if codec == "JPEG":
        need(blob.endswith(b"\xff\xd9"), "truncated JPEG or trailing data")
    elif codec == "PNG":
        # Pixel decoding can succeed on a partial copy that lacks its final chunk.
        need(blob.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"),
             "missing or damaged PNG end marker")
        try:
            with Image.open(io.BytesIO(blob), formats=["PNG"]) as check:
                check.verify()
        except (SyntaxError, OSError) as exc:
            raise ValueError("damaged PNG chunks") from exc
    with Image.open(io.BytesIO(blob), formats=[codec]) as im:
        need(im.size == size and im.mode == mode and getattr(im, "n_frames", 1) == 1,
             f"expected {mode} {codec} {size[0]}x{size[1]}")
        im.load()
        return np.asarray(im)


def inventory(folder):
    return {p.name for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS}


def layout(width, height, step):
    integer(width, 1, TILE * 1000)
    integer(height, 1, 65500)
    integer(step, 1, 65500)
    need(min(width, step) * height <= PIXELS and (width + step - 1) // step <= 1000,
         "unsupported tile count or dimensions")
    return [("" if width <= step else f".{i:03d}", min(step, width - i * step))
            for i in range((width + step - 1) // step)]


def source_plan(folder, stem, width, height, step):
    pieces = [(stem + tag + ".jpg", w) for tag, w in layout(width, height, step)]
    names = {name for name, _ in pieces}
    if folder:
        available = inventory(folder)
        missing = sorted(names - available)
        need(not missing, f"missing input pieces: {missing[:5]}")
        extra = sorted(available - names)
        need(not any(name.casefold().startswith(stem) for name in extra),
             "ambiguous selected render, including a second layout, alias or trailing piece")
    else:
        extra = []
    return pieces, extra


def hash_record(records, name, data):
    records[name] = hashlib.sha256(data).hexdigest()


def seal(records):
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(b"villa-report-set-v1\0" + encoded).hexdigest()


def write(path, data):
    if path is not None:
        with path.open("xb") as f:
            need(f.write(data) == len(data), "short write")


def render_blocks(folder, plan, height, records, dest=None):
    for name, w in plan:
        data = read(folder / name)
        try:
            arr = image(data, (w, height), "JPEG", "L")
        except (OSError, ValueError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        hash_record(records, name, data)
        if dest:
            write(dest / name, data)
        yield arr


def reblock(arrays, height, widths):
    """Repartition a stream of equal-height grayscale inputs without resizing."""
    chunk, offset = None, 0
    for width in widths:
        result = np.empty((height, width), np.uint8)
        filled = 0
        while filled < width:
            if chunk is None or offset == chunk.shape[1]:
                chunk, offset = next(arrays), 0
            n = min(width - filled, chunk.shape[1] - offset)
            result[:, filled:filled+n] = chunk[:, offset:offset+n]
            offset += n
            filled += n
        yield result


def stage(a, dest):
    layout(a.width, a.height, TILE)  # Later scoring uses its own fixed tile width.
    plan, skipped = source_plan(a.source, a.stem, a.width, a.height, a.tile_width)
    records = {}
    (dest / "ink").mkdir()
    for _ in render_blocks(a.source, plan, a.height, records, dest / "ink"):
        pass
    need(source_plan(a.source, a.stem, a.width, a.height, a.tile_width) == (plan, skipped),
         "input inventory changed")
    return dict(width=a.width, height=a.height, tile_width=a.tile_width,
                selected=records, excluded=skipped, ordered=[k for k, _ in plan])


SCORES = ("line_score", "col_score", "col_width_conformity", "col_gap_contrast")
COUNTS = ("line_gap_count", "line_median_pitch_px", "col_count", "col_median_width_px")


def check_scores(row):
    for k in SCORES:
        number(row[k])
    for k in COUNTS:
        integer(row[k])
    need(math.isclose(row["col_score"], row["col_width_conformity"] * row["col_gap_contrast"],
                      rel_tol=1e-12, abs_tol=1e-15), "inconsistent column score")


def check_count(row, pixels, fg):
    need(integer(row["fg_pixels"]) == fg and
         math.isclose(number(row["fg_fraction"]), fg / pixels, rel_tol=1e-12, abs_tol=1e-15),
         "foreground count or fraction mismatch")


def metadata(raw, stem):
    d = json.loads(raw, object_pairs_hook=unique,
                   parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    need(len(d["strips"]) == 1, "expected exactly one scored strip")
    s, r = d["summary"], d["strips"][0]
    need(r["strip"] == stem, "metrics strip does not match requested stem")
    w, h = integer(r["width"], 1), integer(r["height"], 1)
    layout(w, h, TILE)
    need(integer(s["total_pixels"]) == integer(r["total_pixels"]) == w*h and
         integer(s["total_fg_pixels"]) == integer(r["fg_pixels"]) <= w*h, "bad strip totals")
    check_count(r, w*h, r["fg_pixels"])
    check_scores(r)
    if "pixel_size_um" in s or "total_fg_area_cm2" in s or "fg_area_cm2" in r:
        pitch = number(s["pixel_size_um"], 0, 1e100)
        need(pitch > 0, "invalid physical pixel size")
        area = r["fg_pixels"] * (pitch * 1e-4)**2
        for reported in (r["fg_area_cm2"], s["total_fg_area_cm2"]):
            need(math.isclose(number(reported, 0, 1e220), area, rel_tol=1e-12),
                 "foreground area disagrees with pixel size or count")
    for k, v in (("overall_fg_fraction", "fg_fraction"), ("overall_column_score", "col_score"),
                 ("overall_line_score", "line_score")):
        need(number(s[k]) == r[v], "strip and summary disagree")
    for k in ("ink_dir", "model"):
        need(isinstance(s[k], str) and s[k] and not re.search(r"[<>\x00-\x1f]", s[k]),
             "unsafe report text")
    need(isinstance(s["folds"], list) and s["folds"] and
         all(type(f) is int and f >= 0 for f in s["folds"]), "unsupported fold list")
    number(s["fg_threshold"])
    number(s["col_width_tol"])
    number(s["col_width_px"], 1e-9, 1e8)
    left, right = s["line_pitch_px"]
    need(number(left, 0, 1e8) < number(right, 0, 1e8), "invalid pitch band")
    need(isinstance(r["slices"], list) and len(r["slices"]) == (w + SLICE - 1)//SLICE,
         "missing or extra score slices")
    for i, part in enumerate(r["slices"]):
        x = i * SLICE
        width = min(w - x, SLICE)
        need([integer(part[k]) for k in ("x0", "x1", "width")] == [x, x+width, width],
             "unexpected score slice bounds")
        check_scores(part)
        if w <= SLICE:
            need(all(part[k] == r[k] for k in SCORES + COUNTS),
                 "sole slice and full-strip scores disagree")
    info = r["columns"]
    need(integer(info["profile_ds_factor"]) == 4 and isinstance(info["profile_ds"], list)
         and len(info["profile_ds"]) == (w+3)//4, "unsupported column profile")
    for v in info["profile_ds"]:
        number(v)
    need(isinstance(info["runs"], list) and len(info["runs"]) == r["col_count"],
         "column count differs from recorded runs")
    threshold = number(info["threshold"])
    need(not info["runs"] or threshold > 0, "missing positive detection threshold")
    marks = []
    widths, quality = [], []
    for key in ("runs", "gaps"):
        previous = 0
        for obj in info[key]:
            x, end = integer(obj["start"]), integer(obj["end"])
            need(previous <= x < end <= w, "invalid column interval")
            previous = end
            if key == "gaps":
                number(obj["cleanliness"])
            else:
                need(integer(obj["width"]) == end-x and obj["interior"] is (0 < x and end < w),
                     "bad column run")
                if obj["interior"]:
                    quality.append(number(obj["width_score"]))
                    widths.append(end - x)
                else:
                    need(obj["width_score"] is None, "edge column has a width score")
                marks.extend((x, end-1))
    need(r["col_median_width_px"] == (int(np.median(widths)) if widths else 0),
         "inconsistent median column width")
    need(math.isclose(r["col_width_conformity"], math.fsum(quality) / len(quality) if quality else 0,
                      rel_tol=1e-12, abs_tol=1e-15), "inconsistent width conformity")
    return r, marks


def replay(gray, mask, positions):
    """Compute a 512-entry palette for the documented JPEG composition."""
    shades = np.arange(256, dtype=np.float32)[:, None]
    base = np.repeat(shades, 3, axis=1)
    tint = (shades * np.float32(.55) + np.array([114.75, 18., 18.])).astype(np.float32)
    palette = np.stack((base, tint))
    lookup = palette.astype(np.uint8)
    color = lookup[mask, gray]
    marks = Counter(x for p in positions for x in (p-1, p, p+1) if 0 <= x < gray.shape[1])
    for depth in range(1, max(marks.values(), default=0)+1):
        palette = (palette * np.float32(.4) + np.array([24., 153., 153.])).astype(np.float32)
        selected = [x for x, n in marks.items() if n == depth]
        for x in selected:
            color[:, x] = palette[mask[:, x], gray[:, x]].astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(color).save(stream, format="JPEG", quality=95)
    return stream.getvalue()


def recover(a, dest):
    raw = read(a.source / "metrics.json", 64 * 1024**2)
    row, markers = metadata(raw, a.stem)
    w, h = row["width"], row["height"]
    plan, other = source_plan(a.ink, a.stem, w, h, a.tile_width)
    expected = (plan[0][0] if len(plan) == 1 else
                f"{len(plan)} tiles: {plan[0][0]} .. {plan[-1][0]}")
    need(row["source"] == expected, "mixed or unexpected scored source; check --tile-width")
    source = local(a.source / "predictions")
    files = inventory(source)
    pieces = layout(w, h, TILE)
    required = {a.stem + role + suffix + ext for suffix, _ in pieces
                for role, ext in (("_mask", ".png"), ("_overlay", ".jpg"))}
    missing = required - files
    if a.rebuild:
        missing = {f for f in missing if f.endswith(".png")}
        need({p.name for p in source.iterdir()} == files, "unexpected loose prediction file")
        need({p.name for p in a.source.iterdir()} <= {
            "metrics.json", "metrics.csv", "report.html", "receipt.json", "_work", "predictions"
        }, "unexpected file in metric directory")
    need(not missing, f"missing prediction files: {sorted(missing)[:5]}")
    surplus = sorted(files-required)
    alt = re.escape(a.stem) + (r"(?:_mask\.png|_overlay\.jpg)" if len(pieces)>1 else
                              r"(?:_mask\.[0-9]{3}\.png|_overlay\.[0-9]{3}\.jpg)")
    need(not surplus or (dest and all(re.fullmatch(alt, f) for f in surplus)),
         "unexpected prediction family, tail or noncanonical name")
    hashes, ink_hashes = {}, {}
    regenerated = []
    hash_record(hashes, "metrics.json", raw)
    if dest:
        write(dest / "metrics.json", raw)
        (dest / "predictions").mkdir()
    if a.ink:
        stream = reblock(render_blocks(a.ink, plan, h, ink_hashes), h, [n for _, n in pieces])
    count = 0
    for i, (suffix, columns) in enumerate(pieces):
        x0 = i*TILE
        mask_name = a.stem + "_mask" + suffix + ".png"
        overlay_name = a.stem + "_overlay" + suffix + ".jpg"
        b = read(source / mask_name)
        j = (read(source / overlay_name, allow_empty=a.rebuild)
             if overlay_name in files else None)
        pixels = image(b, (columns, h), "PNG", "L")
        need(not np.any((pixels != 0) & (pixels != 255)), f"nonbinary {mask_name}")
        for x in range(0, columns, SLICE):
            segment = pixels[:, x:x+SLICE]
            n = int(np.count_nonzero(segment))
            count += n
            check_count(row["slices"][(x0+x)//SLICE], segment.size, n)
        if a.ink:
            hits = [v-x0 for v in markers if x0 <= v < x0+columns]
            expected_jpeg = replay(next(stream), pixels >> 7, hits)
            if j != expected_jpeg:
                need(a.rebuild, f"JPEG replay differs: {overlay_name}; check source, mask, software or run")
                j = expected_jpeg
                regenerated.append("predictions/" + overlay_name)
        image(j, (columns, h), "JPEG", "RGB")
        for name, data in ((mask_name,b), (overlay_name,j)):
            key = "predictions/" + name
            hash_record(hashes, key, data)
            if dest:
                write(dest / key, data)
    check_count(row, w*h, count)
    need(files == inventory(source), "prediction inventory changed")
    value = seal(hashes)
    if a.seal:
        need(a.seal.lower() == value, "wrong retained seal or changed scored files")
    if a.rebuild:
        need(source_plan(a.ink, a.stem, w, h, a.tile_width) == (plan, other),
             "render inventory changed")
        need({p.name for p in source.iterdir()} == files, "prediction files changed")
        # Confirm the staged files themselves, including unchanged PNG and JSON bytes.
        for key, pin in hashes.items():
            need(hashlib.sha256(read(dest / key)).hexdigest() == pin, "staged bytes changed")
        need({p.name for p in (dest / "predictions").iterdir()} == required,
             "staged prediction inventory changed")
    evidence = ("sealed-rebuild" if a.rebuild else "jpeg-replay" if a.ink
                else "retained-seal" if a.seal else "inventory-only")
    return dict(width=w, height=h, fg_pixels=count, files=hashes, seal=value,
                excluded=surplus, render=ink_hashes, excluded_inputs=other,
                evidence=evidence, regenerated=regenerated)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cmd = p.add_subparsers(dest="action", required=True)
    for mode in ("stage", "seal", "recover"):
        q = cmd.add_parser(mode, allow_abbrev=False)
        q.add_argument("source", type=Path)
        if mode != "seal":
            q.add_argument("output", type=Path)
        q.add_argument("--stem", required=True)
        q.add_argument("--tile-width", type=int, default=TILE, help="original renderer tile limit")
        if mode == "stage":
            for axis in ("width", "height"):
                q.add_argument("--" + axis, type=int, required=True)
        if mode == "recover":
            q.add_argument("--ink", type=Path, help="known original scoring input")
            q.add_argument("--seal", help="SHA-256 retained for the clean scored set")
            q.add_argument("--rebuild", action="store_true",
                           help="regenerate only overlay JPEGs, requires --ink and a prior --seal")
    p.set_defaults(ink=None, seal=None, rebuild=False)
    a = p.parse_args()
    try:
        token(a.stem)
        if a.rebuild:
            need(a.ink is not None and a.seal is not None, "--rebuild requires --ink and --seal")
        elif a.action == "recover":
            need((a.ink is None) != (a.seal is None), "supply exactly one of --ink or --seal")
        if a.seal is not None:
            need(re.fullmatch("[0-9a-fA-F]{64}", a.seal), "expected a saved 64-digit SHA-256")
        a.source = local(a.source)
        if a.ink:
            a.ink = local(a.ink)
        if a.action == "seal":
            report = recover(a, None)
        else:
            parent = local(a.output.parent)
            out = parent / a.output.name
            need(out.name not in ("", ".", "..") and not os.path.lexists(out), "choose a new destination")
            need(not any(c in str(out) for c in "*?[]<>") and ":" not in out.name
                 and not out.name.endswith((" ", ".")), "unsupported destination")
            for base in (a.source, a.ink):
                need(not base or (out != base and base not in out.parents), "destination inside input")
            with tempfile.TemporaryDirectory(dir=parent, prefix=".ink-") as tmp:
                tree = Path(tmp) / "clean"
                tree.mkdir()
                report = (stage if a.action == "stage" else recover)(a, tree)
                report.update(action=a.action, stem=a.stem)
                write(tree / "receipt.json", json.dumps(report, indent=2).encode("utf8"))
                need(not os.path.lexists(out), "destination appeared")
                tree.rename(out)
        print(json.dumps(report, sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError,
            RecursionError, Image.DecompressionBombError, RuntimeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
