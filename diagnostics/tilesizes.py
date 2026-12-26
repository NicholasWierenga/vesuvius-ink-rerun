"""Additional compatibility checks against a local, pinned Villa source tree.

Use only a trusted checkout. In-memory probabilities and signals are synthetic.
The test runs the real report builder and image writers, with no model or scan.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def check(value, message):
    if not value:
        raise ValueError(message)


def call(tool, action, *args):
    proc = subprocess.run([sys.executable, "-B", str(tool), action, *map(str, args)],
                          check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def sample(base, tool, width, limit, m, report):
    stem = 'w014-021_flat'
    source, fresh, reused, recovery = [base / s for s in ('render', 'fresh', 'reused', 'recovery')]
    source.mkdir()
    fresh.mkdir()
    predictions = fresh / 'predictions'
    predictions.mkdir()
    y, x = np.ogrid[:72, :width]
    signal = ((13 * x + 7 * y + y * (x % 9)) % 256).astype(np.uint8)
    for i, a in enumerate(range(0, width, limit)):
        suffix = f'.{i:03d}' if width > limit else ''
        Image.fromarray(signal[:, a:a+limit]).save(source / (stem + suffix + '.jpg'), quality=95)
    Image.new('L', (251, 72), 170).save(source / 'w006-013_flat.jpg')
    stage = base / 'staged'
    opts = ['--stem', stem, '--tile-width', limit]
    call(tool, 'stage', source, stage, *opts, '--width', width, '--height', 72)
    name, paths = m.collect_tiles(str(stage / 'ink'))
    gray = m.load_concat_strip(paths)
    check(name == stem and gray.shape == signal.shape, 'wrong input geometry')
    p = np.where((x % 1100 < 820) & ((y*11+x) % 256 < 64), .87, .03).astype('f4')
    mask = p >= .5
    cols, detail = m.score_columns(p)
    line = m.score_lines(p)
    marks = [(z['start'], z['end']) for z in detail['runs']]
    m.save_predictions(str(predictions), stem, gray, mask, marks)
    names = [Path(f).name for f in paths]
    provenance = names[0] if len(names)==1 else f'{len(names)} tiles: {names[0]} .. {names[-1]}'
    n = int(mask.sum())
    summary = dict(ink_dir='generated/ink', model='synthetic, no inference', folds=[0],
                   fg_threshold=.5, col_width_px=850., col_width_tol=.15, line_pitch_px=[80,120],
                   total_fg_pixels=n, total_pixels=mask.size, overall_fg_fraction=n/mask.size,
                   overall_line_score=line['line_score'], overall_column_score=cols['col_score'])
    item = dict(strip=stem, source=provenance, width=width, height=72, total_pixels=mask.size,
                fg_pixels=n, fg_fraction=n/mask.size, columns=detail,
                slices=m.slice_metrics(p, mask, 850., .15, (80.,120.)), **cols, **line)
    (fresh / 'metrics.json').write_text(json.dumps(dict(summary=summary, strips=[item])), encoding='utf8')
    retained = call(tool, 'seal', fresh, *opts)['seal']
    shutil.copytree(fresh, reused)
    old = np.full((72, 16385 if width <= 16384 else 997), 37, dtype='u1')
    m.save_predictions(str(reused / 'predictions'), stem, old, old > 128)
    before = {f.name:f.read_bytes() for f in (reused / 'predictions').iterdir()}
    baseline = Path(report.build_report(str(fresh))).read_bytes()
    stale = Path(report.build_report(str(reused))).read_bytes()
    for flag, value in [('--ink', source), ('--seal', retained.upper())]:
        target = recovery.with_name('recovery-' + flag[2:])
        evidence = call(tool, 'recover', reused, target, *opts, flag, value)
        check(evidence['seal'] == retained, 'unexpected file set')
        check(Path(report.build_report(str(target))).read_bytes() == baseline, 'report differs')
    broken = base / 'missing'
    (broken / 'predictions').mkdir(parents=True)
    shutil.copyfile(fresh / 'metrics.json', broken / 'metrics.json')
    masks = []
    for path in sorted(predictions.glob('*_mask*.png')):
        shutil.copyfile(path, broken / 'predictions' / path.name)
        with Image.open(path) as im:
            masks.append(np.asarray(im) > 0)
    # Manual alternative supplied with the same decoded render, masks and column runs.
    # Neither reconstruction below uses probabilities.
    manual = base / 'official'
    manual.mkdir()
    m.save_predictions(str(manual), stem, gray, np.concatenate(masks, axis=1), marks)
    expected = {f.name: f.read_bytes() for f in predictions.iterdir()}
    check({f.name: f.read_bytes() for f in manual.iterdir()} == expected, 'manual recomposition failed')
    target = base / 'rebuilt'
    evidence = call(tool, 'recover', broken, target, *opts, '--ink', source, '--seal', retained, '--rebuild')
    check(evidence['seal'] == retained and len(evidence['regenerated']) == (width+16383)//16384,
          'wrong regenerated count or contents')
    check({f.name: f.read_bytes() for f in (target / 'predictions').iterdir()} == expected, 'rebuilt bytes differ')
    check(Path(report.build_report(str(target))).read_bytes() == baseline, 'rebuilt report differs')
    after = {f.name:f.read_bytes() for f in (reused / 'predictions').iterdir()}
    check(before == after, 'original files changed')
    return dict(width=width, renderer_limit=limit, source_files=len(paths), markers=len(marks),
                stale_html_differed=(stale != baseline), clean_reports=3, regenerated=len(evidence['regenerated']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('villa', type=Path, help='trusted Villa 54e1f07 spiral-fitting directory')
    parser.add_argument('tool', type=Path, help='path to ink_rerun.py')
    args = parser.parse_args()
    for filename, digest in [('get_ink_metrics.py','01f79c86003f76ca2100e29728455bf8527f56af00be72069933867431ff8bf8'),
                              ('make_ink_report.py','8e1386776280c565e97cce6d3f814056733b4537fd51b2823a036c2925348c68')]:
        data = (args.villa / filename).read_bytes().replace(b'\r\n', b'\n')
        check(hashlib.sha256(data).hexdigest() == digest, 'expected pinned Villa programs')
    sys.path.insert(0, str(args.villa.resolve()))
    import get_ink_metrics as metrics
    import make_ink_report as report
    for width, limit in [(8191, 4093), (16384, 16384), (16399, 7919), (33003, 42111)]:
        with tempfile.TemporaryDirectory() as directory:
            print(json.dumps(sample(Path(directory), args.tool.resolve(), width, limit, metrics, report)))


if __name__ == '__main__':
    main()
