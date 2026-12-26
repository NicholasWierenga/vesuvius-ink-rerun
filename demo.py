"""Exercise three ordinary operator workflows on generated files only."""
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from testdata import add_stale, make_case, make_input


def invoke(*args):
    result = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("ink_rerun.py")),
                             *map(str, args)], stdout=subprocess.PIPE, check=True)
    return json.loads(result.stdout)


def compare(source, target, records):
    for name in records:
        if (source / name).read_bytes() != (target / name).read_bytes():
            raise ValueError(f"Output differs from the clean reference at {name}")


def main():
    with TemporaryDirectory(prefix="ink-demo-") as directory:
        base = Path(directory)
        stem = "w001-004_flat"
        width, height = 16385, 96
        ink, clean = base / "ink", base / "clean"
        make_input(ink, stem, width, height)
        make_case(clean, stem, width, height)
        # Retain an independent reference before creating either demonstration case.
        saved = invoke("seal", clean, "--stem", stem)
        seal = saved["seal"]

        def copy_case(folder, omit_jpegs=False):
            (folder / "predictions").mkdir(parents=True)
            for name in saved["files"]:
                if not omit_jpegs or not name.endswith(".jpg"):
                    copyfile(clean / name, folder / name)

        mixed = base / "reused"
        copy_case(mixed)
        add_stale(mixed, stem)
        for label, option, value in [("render", "--ink", ink), ("seal", "--seal", seal)]:
            target = base / label
            result = invoke("recover", mixed, target, "--stem", stem, option, value)
            compare(clean, target, saved["files"])
            if result["seal"] != seal or len(result["excluded"]) != 2:
                raise ValueError("Unexpected recovered file set")
            print(f"{label}: skipped the old single mask and overlay, recovered 5 exact files")

        missing, restored = base / "missing", base / "rebuilt"
        copy_case(missing, omit_jpegs=True)
        result = invoke("recover", missing, restored, "--stem", stem,
                        "--ink", ink, "--seal", seal, "--rebuild")
        compare(clean, restored, saved["files"])
        if result["seal"] != seal or len(result["regenerated"]) != 2:
            raise ValueError("Both JPEGs should have been rebuilt")
        print("rebuild: restored both missing overlays, verified all 5 files against the prior seal")


if __name__ == "__main__":
    main()
