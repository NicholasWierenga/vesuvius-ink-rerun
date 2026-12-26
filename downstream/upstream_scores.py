"""Run the pinned Villa probability-map scores without running inference.

Use Python -B. Call load() once, outside the timed part of a single-threaded
benchmark. The caller supplies an existing upstream source directory.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Exact source bytes from the benchmark checkout at 54e1f07.
PINS = {
    "get_ink_metrics": "01f79c86003f76ca2100e29728455bf8527f56af00be72069933867431ff8bf8",
    "make_ink_report": "8e1386776280c565e97cce6d3f814056733b4537fd51b2823a036c2925348c68",
}


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load(upstream):
    """Load both original modules from an existing trusted, pinned checkout."""
    root = Path(upstream).resolve()
    files = {name: root / f"{name}.py" for name in PINS}
    for name, target in files.items():
        if hashlib.sha256(target.read_bytes()).hexdigest() != PINS[name]:
            raise ValueError(f"unexpected source digest for {target.name}")
    # get_ink_metrics imports its report helper by absolute module name.
    # Isolate that binding and restore Pillow's pre-import pixel limit.
    helper = "make_ink_report"
    prior = sys.modules.get(helper)
    pixel_limit = Image.MAX_IMAGE_PIXELS
    try:
        sys.modules[helper] = _module(files[helper], helper)
        return _module(files["get_ink_metrics"], "get_ink_metrics")
    finally:
        Image.MAX_IMAGE_PIXELS = pixel_limit
        if prior is None:
            sys.modules.pop(helper, None)
        else:
            sys.modules[helper] = prior


def score(module, prob):
    """Numeric whole-strip row at upstream defaults, including columns and slices.

    Input is the class-1 probability plane of an averaged float32 prediction.
    Excludes identifiers, optional physical-area conversion, images and reports.
    Only use with finite probabilities on a nonempty H by W plane.
    """
    if prob.ndim != 2 or prob.dtype != np.float32 or prob.size == 0:
        raise ValueError("expected a nonempty H by W float32 probability plane")
    columns, detail = module.score_columns(prob)
    lines = module.score_lines(prob)
    detected = prob >= 0.5
    count = int(np.count_nonzero(detected))
    parts = module.slice_metrics(
        prob, detected, module.COL_WIDTH_PX, module.COL_WIDTH_TOL, module.LINE_PITCH_PX
    )
    return dict(
        height=prob.shape[0],
        width=prob.shape[1],
        total_pixels=prob.size,
        fg_pixels=count,
        fg_fraction=count / prob.size,
        columns=detail,
        slices=parts,
        **columns,
        **lines,
    )


def from_folds(module, ordered_paths):
    """Read saved synthetic softmax folds in the specified accumulation order."""
    files = iter(ordered_paths)
    first = next(files, None)
    if first is None:
        raise ValueError("at least one fold is required")
    acc = module.load_fold_prob(first)
    count = 1
    for file in files:
        fold = module.load_fold_prob(file)
        if fold.shape != acc.shape:
            raise ValueError("inconsistent fold shapes")
        np.add(acc, fold, out=acc)
        count += 1
    np.divide(acc, count, out=acc)
    return score(module, acc[1])
