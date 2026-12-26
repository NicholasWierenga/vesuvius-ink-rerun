"""Time the careful known-file manual controls, report rendering and synthetic rebuild."""

import argparse
import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path

import upstream_scores as us
from bench import A, document, ensure, predict, read_input, save, sha

from manual import stage


def timed(fn, *args):
    c = time.process_time_ns()
    t = time.perf_counter_ns()
    result = fn(*args)
    return result, dict(wall_ns=time.perf_counter_ns() - t, cpu_ns=time.process_time_ns() - c)


def run(upstream, base, out):
    out.mkdir()
    os.environ["MPLCONFIGDIR"] = str(out / "mpl")
    m = us.load(upstream)
    d = base / "rerun-40960"
    info = json.loads((d / "products.json").read_bytes())
    files = info["files"]
    plan = json.loads((d / "ledger.json").read_bytes())["current"]
    row, gray, prob, _ = read_input(m, d / "ink", plan)
    expected = [b["clean_sha256"] for b in info["bands"]]
    variants = ["manual_html", "manual_complete", "rebuild"]
    records = []
    for i in range(4):
        for method in variants[i % 3 :] + variants[: i % 3]:
            dest = out / f"r{i}-{method}"
            names = [f for f in files if method != "manual_html" or "_mask" not in f]

            def work():
                if method == "rebuild":
                    record = us.score(m, prob)
                    record.update(strip=A, source=row["source"])
                    predict(m, dest, record, gray, prob)
                    document(dest, record)
                else:
                    stage(d / "reused", dest, names)

            _, prep = timed(work)
            ensure(all(sha(dest / f) == files[f] for f in names), "files differ")
            _, html = timed(m.build_report, str(dest))
            encoded = re.findall(
                "data:image/jpeg;base64,([a-zA-Z0-9+/=]+)",
                (dest / "report.html").read_text(encoding="utf8"),
            )
            ensure(
                [hashlib.sha256(base64.b64decode(b)).hexdigest() for b in encoded] == expected,
                "changed figures",
            )
            record = dict(
                trial=i,
                method=method,
                files=len(names),
                bytes=sum((dest / f).stat().st_size for f in names),
                setup=prep,
                html=html,
                figures=len(encoded),
            )
            print(
                i,
                method,
                record["bytes"],
                round(prep["wall_ns"] / 1e6, 3),
                round(html["wall_ns"] / 1e6, 3),
                flush=True,
            )
            records.append(record)
    save(out / "observations.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("upstream", "bench", "dest"):
        p.add_argument(a, type=Path)
    run(*[path.resolve() for path in vars(p.parse_args()).values()])
