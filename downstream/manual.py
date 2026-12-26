"""Conventional file-copy control for an already known, current artifact list.

The caller supplies the exact list for one immutable synthetic source tree and
exclusive use of a new destination. List discovery, judging freshness, rebuilding
artifacts and all human effort are outside the measurement. Compare this to a
copy-only stage on identical files. For an end-to-end comparison, independently
time discovery and any required rebuild through the same verified endpoint.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path, PureWindowsPath


def stage(source, destination, names: list[str]) -> dict:
    """Copy exactly the listed regular files to a fresh folder and report cost.

    Input validation, directory creation, copying and byte counts are timed.
    Files are independent copies. The result contains no extra manifest.
    The caller must wait for successful return before reading the destination.
    """
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    root = Path(source).resolve(strict=True)
    dest = Path(destination)
    dest = dest.parent.resolve(strict=True) / dest.name
    if not root.is_dir() or dest.is_relative_to(root):
        raise ValueError("use a source directory and a separate destination")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if not isinstance(names, list):
        raise TypeError("expected a list of known-current relative filenames")

    plan = {}
    for name in names:
        if not isinstance(name, str):
            raise TypeError("expected string filenames")
        rel = Path(name)
        win = PureWindowsPath(name)
        if not rel.parts or rel.anchor or win.anchor or ".." in win.parts or rel in plan:
            raise ValueError("expected distinct relative paths within the source")
        src = (root / rel).resolve(strict=True)
        if not src.is_relative_to(root) or not src.is_file():
            raise ValueError("expected a regular file inside the source")
        plan[rel] = src

    # mkdir is exclusive even if another process appeared after preflight.
    dest.mkdir()
    total = 0
    try:
        made = {dest}
        for rel, src in plan.items():
            output = dest / rel
            if output.parent not in made:
                output.parent.mkdir(parents=True, exist_ok=True)
                made.add(output.parent)
            shutil.copyfile(src, output)
            total += output.stat().st_size
    except BaseException:
        # This call owns only the new directory created by mkdir above.
        if dest.is_dir() and dest.resolve() == dest:
            shutil.rmtree(dest)
        raise
    cpu = time.process_time_ns() - cpu
    wall = time.perf_counter_ns() - wall
    return dict(files=len(plan), bytes=total, wall_ns=wall, cpu_ns=cpu)
