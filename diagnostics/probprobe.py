"""Compare two admissible probability fields in a controlled display test.
Run from this folder with one argument, a local pinned Villa spiral-fitting directory.
No model, registered inputs, network or persistent image files are used.
"""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np


def compare(villa):
    script = villa / 'get_ink_metrics.py'
    raw = script.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != '01f79c86003f76ca2100e29728455bf8527f56af00be72069933867431ff8bf8':
        raise ValueError('Requires Villa 54e1f07 get_ink_metrics.py')
    sys.path.insert(0, str(villa.resolve()))
    import get_ink_metrics as metric
    if Path(metric.__file__).resolve() != script.resolve():
        raise ValueError('Wrong local module')
    y, x = np.ogrid[:1024, :3300]
    # Three artificial groups of horizontal bars, with margins at both edges.
    ink = ((x % 1100 >= 125) & (x % 1100 < 975)) & (y % 96 < 22)
    gray = np.where(ink, 145, 93).astype(np.uint8)
    result = []
    with TemporaryDirectory() as temp:
        for index, (lower, upper) in enumerate(((0.02, 0.98), (0.45, 0.55))):
            out = Path(temp) / str(index)
            out.mkdir()
            p = np.where(ink, upper, lower).astype(np.float32)
            mask = p >= 0.5
            columns, detail = metric.score_columns(p)
            lines = metric.score_lines(p)
            runs = [(r['start'], r['end']) for r in detail['runs']]
            metric.save_predictions(str(out), 'w001-004_flat', gray, mask, runs)
            saved = {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(out.iterdir())}
            result.append(dict(low=lower, high=upper, size=int(mask.size),
                               foreground=int(mask.sum()), runs=runs, col_score=columns['col_score'],
                               line_score=lines['line_score'], files=saved))
    a, b = result
    assert a['runs'] == b['runs'] and a['foreground'] == b['foreground']
    assert len(a['files']) == 2 and a['files'] == b['files']
    assert abs(a['col_score'] - b['col_score']) > 0.1
    return result


if __name__ == '__main__':
    print(json.dumps(compare(Path(sys.argv[1])), indent=2))
