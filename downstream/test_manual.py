"""Synthetic controls for the explicit-list copy baseline."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import manual


class Manual(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(scratch.cleanup)
        d = Path(scratch.name)
        self.source, self.dest = d / "input", d / "copies"
        self.source.mkdir()
        for name, payload in (
            ("a/current.bin", b"abc\0d"),
            ("b/current.bin", b"xy"),
            ("a/earlier.bin", b"omit"),
            ("old.bin", b"omit"),
            ("empty.txt", b""),
        ):
            path = self.source / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(payload)

    def test_known_list_only(self):
        keep = ["a/current.bin", "b/current.bin", "empty.txt"]
        stats = manual.stage(self.source, self.dest, keep)
        self.assertEqual(set(stats), {"files", "bytes", "wall_ns", "cpu_ns"})
        self.assertEqual((stats["files"], stats["bytes"]), (3, 7))
        self.assertGreaterEqual(stats["wall_ns"], 0)
        self.assertGreaterEqual(stats["cpu_ns"], 0)
        json.dumps(stats, allow_nan=False)
        self.assertEqual(
            {p.relative_to(self.dest).as_posix() for p in self.dest.rglob("*") if p.is_file()},
            set(keep),
        )
        for rel in keep:
            a, b = self.source / rel, self.dest / rel
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertFalse(a.samefile(b))
        self.assertEqual((self.source / "old.bin").read_bytes(), b"omit")

    def test_existing_destination_refused_even_empty(self):
        self.dest.mkdir()
        with self.assertRaises(FileExistsError):
            manual.stage(self.source, self.dest, ["a/current.bin"])
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_reject_incomplete_or_ambiguous_lists(self):
        for names in (
            ["empty.txt", "missing.bin"],
            ["empty.txt", "empty.txt"],
            ["../outside.bin"],
            ["a"],
            [str(self.source / "empty.txt")],
        ):
            with self.assertRaises((ValueError, FileNotFoundError)):
                manual.stage(self.source, self.dest, names)
            self.assertFalse(self.dest.exists())
        with self.assertRaises(ValueError):
            manual.stage(self.source, self.source / "inside", ["empty.txt"])
        self.assertFalse((self.source / "inside").exists())

    def test_failure_removes_own_partial_copy(self):
        copy = manual.shutil.copyfile

        def simulated(src, dest):
            if dest.name == "empty.txt":
                raise OSError("copy interrupted")
            return copy(src, dest)

        with patch.object(manual.shutil, "copyfile", simulated):
            with self.assertRaisesRegex(OSError, "copy interrupted"):
                manual.stage(self.source, self.dest, ["a/current.bin", "empty.txt"])
        self.assertFalse(self.dest.exists())
        self.assertEqual((self.source / "a/current.bin").read_bytes(), b"abc\0d")

    def test_empty_list(self):
        stats = manual.stage(self.source, self.dest, [])
        self.assertEqual((stats["files"], stats["bytes"]), (0, 0))
        self.assertEqual(list(self.dest.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
