"""Independent checks of an existing local candidate CLI. No new inference."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import upstream_scores as us
from bench import A, B, H, ensure, read_input, rendered, save, sha, small

from manual import stage


def test(upstream, script, base, out):
    out.mkdir()
    os.environ["MPLCONFIGDIR"] = str(out / "mpl")
    m = us.load(upstream)
    candidate = sha(script)
    results = {}

    def call(key, *args, ok=True):
        ensure(sha(script) == candidate, "candidate changed during run")
        start = time.perf_counter_ns()
        cp = subprocess.run(
            [sys.executable, "-B", script, *args], capture_output=True, text=True, timeout=75
        )
        elapsed = time.perf_counter_ns() - start
        print(key, cp.returncode, cp.stderr[-240:].strip(), flush=True)
        ensure((cp.returncode == 0) == ok, key + " unexpected CLI status")
        results[key] = dict(success=ok, wall_ns=elapsed)
        return json.loads(cp.stdout) if ok else None

    targets = json.loads((base / "input/ledger.json").read_bytes())
    reference = json.loads((base / "orders.json").read_bytes())
    for key in ("mixed", "clean", "gap"):
        dest = out / key
        call(
            "stage_" + key,
            "stage",
            base / "input" / key,
            dest,
            "--stem",
            B,
            "--width",
            "36864" if key == "gap" else "24576",
            "--height",
            str(H),
            ok=key != "gap",
        )
        if key == "gap":
            ensure(not dest.exists(), "gapped published")
            continue
        row, gray, prob, order = read_input(m, dest / "ink", targets[key])
        values = dict(
            scores=small(row),
            order=order,
            gray_sha256=hashlib.sha256(gray).hexdigest(),
            probability_sha256=hashlib.sha256(prob).hexdigest(),
        )
        ensure(values == reference["clean"], "candidate tile mismatch")
        del gray, prob
        results["stage_" + key]["matches_reference"] = True
    for w in (16385, 40960):
        d = base / f"rerun-{w}"
        name = str(w)
        summary = json.loads((d / "products.json").read_bytes())
        seal = call("make_seal_" + name, "seal", d / "clean", "--stem", A)["seal"]
        for route, pin in (("ink", d / "ink"), ("seal", seal)):
            key = route + "_" + name
            dest = out / key
            info = call(key, "recover", d / "reused", dest, "--stem", A, "--" + route, pin)
            ensure(all(sha(dest / f) == h for f, h in summary["files"].items()), "changed files")
            ensure(sha(dest / "metrics.json") == sha(d / "reused/metrics.json"), "metrics changed")
            blobs = rendered(m, dest)
            ensure(
                [hashlib.sha256(b).hexdigest() for b in blobs]
                == [b["clean_sha256"] for b in summary["bands"]],
                "HTML mismatch",
            )
            results[key].update(
                bands=len(blobs), matches_reference=True, exclusions=len(info["excluded"])
            )
    d = base / "rerun-40960"
    call("unbound", "recover", d / "reused", out / "unbound", "--stem", A, ok=False)
    files = list(summary["files"])
    for key in ("missing", "swapped"):
        bad = out / (key + "-input")
        victim = f"predictions/{A}_overlay.000.jpg"
        stage(d / "clean", bad, [f for f in files if f != victim])
        if key == "swapped":
            shutil.copyfile(d / "reused" / "predictions" / (A + "_overlay.jpg"), bad / victim)
        for route, pin in (("ink", d / "ink"), ("seal", seal)):
            name = key + "_" + route
            call(name, "recover", bad, out / name, "--stem", A, "--" + route, pin, ok=False)
            ensure(not (out / name).exists(), "unexpected publication")
    save(out / "results.json", dict(candidate_sha256=candidate, checks=results))
    print("candidate checked", candidate)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("upstream", "candidate", "run", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    test(*[p.resolve() for p in vars(args).values()])
