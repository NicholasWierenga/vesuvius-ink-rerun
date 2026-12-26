"""Completeness checks for generated masks and scalar report fields."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import ink_rerun as cli
from testdata import make_case
from test_recovery import STEM


class ReportConsistency(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'metric'
        make_case(path, STEM, width=16385)
        self.png = (path / 'predictions' / (STEM + '_mask.001.png')).read_bytes()
        self.doc = json.loads((path / 'metrics.json').read_bytes())
        self.row = self.doc['strips'][0]
        self.cols = self.row['columns']

    def parse(self):
        return cli.metadata(json.dumps(self.doc).encode(), STEM)

    def add_run(self):
        self.row.update(col_count=1, col_median_width_px=120, col_width_conformity=.6)
        self.cols.update(threshold=.4, runs=[dict(start=50, end=170, width=120,
                                                   interior=True, width_score=.6)])
        self.parse()

    def test_png_complete(self):
        arr = cli.image(self.png, (1, 8), 'PNG', 'L')
        self.assertEqual(arr.shape, (8, 1))

    def test_missing_end(self):
        with self.assertRaisesRegex(ValueError, 'end marker'):
            cli.image(self.png[:-12], (1, 8), 'PNG', 'L')

    def test_bad_chunk_checksum(self):
        buf = bytearray(self.png)
        buf[-13] ^= 1  # last byte of the preceding chunk's checksum
        with self.assertRaisesRegex(ValueError, 'PNG chunks'):
            cli.image(bytes(buf), (1, 8), 'PNG', 'L')

    def test_counts(self):
        self.row['col_count'] += 1
        with self.assertRaisesRegex(ValueError, 'count differs'):
            self.parse()

    def test_threshold(self):
        self.add_run()
        self.cols['threshold'] = 0
        with self.assertRaisesRegex(ValueError, 'detection threshold'):
            self.parse()

    def test_slice_product(self):
        self.row['slices'][1]['col_score'] = .5
        with self.assertRaisesRegex(ValueError, 'column score'):
            self.parse()

    def test_run_position(self):
        self.add_run()
        self.cols['runs'][0]['interior'] = False
        with self.assertRaisesRegex(ValueError, 'column run'):
            self.parse()

    def test_clipped_width(self):
        self.add_run()
        self.cols['runs'][0].update(start=0, end=120, interior=False)
        with self.assertRaisesRegex(ValueError, 'edge column'):
            self.parse()
        self.cols['runs'][0]['width_score'] = None
        self.row.update(col_median_width_px=0, col_width_conformity=0)
        self.parse()

    def test_median(self):
        self.add_run()
        self.row['col_median_width_px'] = 0
        with self.assertRaisesRegex(ValueError, 'median column'):
            self.parse()

    def test_conformity(self):
        self.add_run()
        self.row['col_width_conformity'] = .5
        with self.assertRaisesRegex(ValueError, 'width conformity'):
            self.parse()


if __name__ == "__main__":
    unittest.main()
