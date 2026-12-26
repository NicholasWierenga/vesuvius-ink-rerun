"""Generated signal bench. Run with an existing checkout. No model or external fetch."""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
import base64
import hashlib
import io
import json
import re
import shutil
from pathlib import Path

import numpy as np
import upstream_scores as us
from PIL import Image

from manual import stage

A = "w001-003_flat"
B = "w001-004_flat"
H = 512
T = 16384


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def generate(folder, stem, width, old):
    folder.mkdir(exist_ok=True)
    files = []
    for start in range(0, width, T):
        name = stem + ("" if width <= T else f".{start // T:03d}") + ".jpg"
        yy, xx = np.ogrid[:H, start : min(width, start + T)]
        active = (xx % (800 if old else 1100) < (400 if old else 850)) & (
            yy % (57 if old else 96) < (12 if old else 20)
        )
        # Deterministic independent model-free probabilities, encoded by a separate
        # geometric recipe. Gray background differentiates successive acquisitions.
        gray = (
            28 + active * 115 + ((xx + yy) % 29) // 3
            if old
            else 152 + active * 82 + ((xx + yy) % 41) // 5
        ).astype(np.uint8)
        dest = folder / name
        with dest.open("xb") as f:
            Image.fromarray(gray).save(f, format="JPEG", quality=95)
        files.append(
            dict(name=name, start=start, width=int(gray.shape[1]), height=H, old=old, sha256=sha(dest))
        )
    return files


def read_input(m, folder, ledger):
    stem, paths = m.collect_tiles(str(folder))
    gray = m.load_concat_strip(paths)
    entries = {e["name"]: e for e in ledger}
    probability = np.empty(gray.shape, np.float32)
    order = []
    x = 0
    for path in map(Path, paths):
        e = entries[path.name]
        ensure(sha(path) == e["sha256"], "wrong render bytes")
        start, w, old = e["start"], e["width"], e["old"]
        u = np.arange(start, start + w)
        y = np.arange(H)[:, None]
        mask = ((u % (800 if old else 1100)) < (400 if old else 850)) & (
            (y % (57 if old else 96)) < (12 if old else 20)
        )
        probability[:, x : x + w] = np.where(mask, np.float32(0.90), np.float32(0.02))
        order.append([path.name, x, x + w])
        x += w
    ensure(x == gray.shape[1], "width")
    row = us.score(m, probability)
    row["strip"] = stem
    row["source"] = (
        order[0][0] if len(order) == 1 else f"{len(order)} tiles: {order[0][0]} .. {order[-1][0]}"
    )
    return row, gray, probability, order


def small(row):
    return {
        k: row[k]
        for k in (
            "strip",
            "source",
            "height",
            "width",
            "total_pixels",
            "fg_pixels",
            "fg_fraction",
            "col_count",
            "col_score",
            "line_score",
            "col_median_width_px",
            "line_median_pitch_px",
        )
    }


def predict(m, out, row, gray, prob):
    pred = out / "predictions"
    pred.mkdir(exist_ok=True, parents=True)
    m.save_predictions(
        str(pred),
        row["strip"],
        gray,
        prob >= 0.5,
        [(r["start"], r["end"]) for r in row["columns"]["runs"]],
    )


def document(out, row):
    summary = dict(
        ink_dir="generated/ink",
        model="synthetic geometric signal, no inference",
        model_dir="unused",
        checkpoint="unused",
        folds=[0],
        fg_threshold=0.5,
        col_width_px=850.0,
        col_width_tol=0.15,
        line_pitch_px=[80.0, 120.0],
        total_fg_pixels=row["fg_pixels"],
        total_pixels=row["total_pixels"],
        overall_fg_fraction=row["fg_fraction"],
        overall_line_score=row["line_score"],
        overall_column_score=row["col_score"],
    )
    save(out / "metrics.json", dict(summary=summary, strips=[row]))


def rendered(m, out):
    ensure(not (out / "report.html").exists(), "existing report")
    path = Path(m.build_report(str(out)))
    text = path.read_text(encoding="utf8")
    blobs = [base64.b64decode(b) for b in re.findall("data:image/jpeg;base64,([a-zA-Z0-9+/=]+)", text)]
    return blobs


def compare(reference, observed, row):
    ensure(len(reference) == len(observed) == len(row["slices"]), "missing report bands")
    records = []
    for record, a, b in zip(row["slices"], reference, observed):

        def rgb(x):
            with Image.open(io.BytesIO(x)) as im:
                return np.array(im.convert("RGB"))

        p, q = rgb(a), rgb(b)
        ensure(p.shape == q.shape, "figure shape")
        change = np.any(p != q, axis=2)
        yi, xi = np.where(change)
        records.append(
            dict(
                x0=record["x0"],
                x1=record["x1"],
                height=p.shape[0],
                width=p.shape[1],
                same_jpeg=a == b,
                changed_rgb_pixels=int(change.sum()),
                figure_box_xyxy_exclusive=[
                    int(xi.min()),
                    int(yi.min()),
                    int(xi.max() + 1),
                    int(yi.max() + 1),
                ]
                if len(xi)
                else None,
                clean_sha256=hashlib.sha256(a).hexdigest(),
                observed_sha256=hashlib.sha256(b).hexdigest(),
            )
        )
    return records


def orders(m, root):
    d = root / "input"
    d.mkdir()
    target = generate(d / "clean", B, 24576, False)
    legacy = Image.new("L", (48, H), 190)
    legacy.save(d / "clean" / "legacy.jpg")
    old = generate(d / "mixed", A, 20480, True)
    for e in target:
        shutil.copyfile(d / "clean" / e["name"], d / "mixed" / e["name"])
    full = generate(d / "whole", B, 36864, False)
    stage(d / "whole", d / "gap", [e["name"] for e in full[::2]])
    stage(d / "mixed", d / "manual", [e["name"] for e in target])
    cases = dict(clean=target, mixed=old + target, whole=full, gap=full, manual=target)
    output = {}
    for key, ledger in cases.items():
        row, gray, prob, order = read_input(m, d / key, ledger)
        output[key] = dict(
            scores=small(row),
            order=order,
            gray_sha256=hashlib.sha256(gray).hexdigest(),
            probability_sha256=hashlib.sha256(prob).hexdigest(),
        )
        print(key, row["width"], row["fg_pixels"], row["line_score"], row["col_score"], flush=True)
        del row, gray, prob
    ensure(output["manual"] == output["clean"], "manual drift")
    ensure(
        output["mixed"]["scores"]["width"] == 45056 and output["gap"]["scores"]["width"] == 20480,
        "width drift",
    )
    save(d / "ledger.json", cases)
    save(root / "orders.json", output)


def rerun(m, root, width):
    d = root / f"rerun-{width}"
    d.mkdir()
    old = generate(d / "old-ink", A, 16384, True)
    cur = generate(d / "ink", A, width, False)
    save(d / "ledger.json", dict(old=old, current=cur))
    stale = d / "reused"
    clean = d / "clean"
    oldrow, g, p, _ = read_input(m, d / "old-ink", old)
    predict(m, stale, oldrow, g, p)
    del g, p
    row, gray, prob, _ = read_input(m, d / "ink", cur)
    for out in (stale, clean):
        predict(m, out, row, gray, prob)
        document(out, row)
    files = ["metrics.json"] + [
        "predictions/" + f.name for f in sorted((clean / "predictions").iterdir())
    ]
    ensure(all(sha(clean / f) == sha(stale / f) for f in files), "current bytes differ")
    manual = d / "manual"
    stage(stale, manual, files)
    reference = rendered(m, clean)
    report = compare(reference, rendered(m, stale), row)
    ensure(reference == rendered(m, manual), "manual report differs")
    save(
        d / "products.json",
        dict(
            files={k: sha(clean / k) for k in files},
            scores=small(row),
            bands=report,
            old=small(oldrow),
            manual_identical=True,
            metrics_identical=sha(clean / "metrics.json") == sha(stale / "metrics.json"),
        ),
    )
    print("bands", width, [r["changed_rgb_pixels"] for r in report], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("upstream", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    root = args.dest.resolve()
    root.mkdir()
    os.environ["MPLCONFIGDIR"] = str(root / "matplotlib")
    m = us.load(args.upstream)
    orders(m, root)
    for width in (16385, 40960):
        rerun(m, root, width)


if __name__ == "__main__":
    main()
