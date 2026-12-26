"""Additional padding and same-multiset diagnostics. No new scoring interpretation."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import upstream_scores as us
from bench import (
    A,
    compare,
    document,
    ensure,
    generate,
    predict,
    read_input,
    rendered,
    save,
    sha,
)

from manual import stage


def run(upstream, base, out, candidate=None):
    out.mkdir()
    os.environ["MPLCONFIGDIR"] = str(out / "mpl")
    m = us.load(upstream)
    d = base / "rerun-40960"
    names = list(json.loads((d / "products.json").read_bytes())["files"])
    stage(d / "clean", out / "reused", [n for n in names if n.startswith("predictions/")])
    ledger = generate(out / "ink", A, 24577, False)
    row, gray, prob, _ = read_input(m, out / "ink", ledger)
    for folder in ("clean", "reused"):
        predict(m, out / folder, row, gray, prob)
        document(out / folder, row)
    clean = rendered(m, out / "clean")
    bands = compare(clean, rendered(m, out / "reused"), row)
    ensure(all(b["same_jpeg"] for b in bands[:3]) and not bands[3]["same_jpeg"], "padding control")
    print("padding", [r["changed_rgb_pixels"] for r in bands], flush=True)
    details = dict(padding_bands=bands)
    if candidate is not None:
        child = subprocess.run(
            [
                sys.executable,
                "-B",
                candidate,
                "recover",
                out / "reused",
                out / "destination",
                "--stem",
                A,
                "--ink",
                out / "ink",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        details["surplus_control"] = dict(
            code=child.returncode, candidate=sha(candidate), wrote=(out / "destination").exists()
        )
        print("control: surplus", child.returncode, child.stderr[-160:])
    # Keep identical tile content and sample counts. Only position changes.
    folder = base / "input" / "mixed"
    merged = json.loads((base / "input" / "ledger.json").read_bytes())["mixed"]
    row, gray, prob, order = read_input(m, folder, merged)
    regroup = [prob[:, x:y] for name, x, y in sorted(order)]
    separate = us.score(m, np.concatenate(regroup, axis=1))
    details["same_tile_multiset"] = {
        key: [row[key], separate[key]]
        for key in ("fg_pixels", "total_pixels", "fg_fraction", "line_score", "col_score")
    }
    print(details["same_tile_multiset"], flush=True)
    ensure(separate["fg_pixels"] == row["fg_pixels"], "count drift")
    save(out / "controls.json", details)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("upstream", "bench", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--candidate", type=Path)
    run(*[x.resolve() if x else None for x in vars(p.parse_args()).values()])
