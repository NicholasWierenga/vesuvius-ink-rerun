# Reused strip directories, downstream replay

**Use a fresh input and output directory when possible.** If a previous handoff must be reused, preserve an independently trusted record of which tiles and predictions belong to the intended generation. A matching file size, current-looking image or valid suffix cannot establish freshness.

This independent synthetic exercise calls genuine [Villa get_ink_metrics.py](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/get_ink_metrics.py) scoring and artifact functions and [make_ink_report.py](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/make_ink_report.py) report generation. The inputs are deterministic geometric pulses. There are no real images, readings, user messages, learned predictions or model calls. AI-developed and tested with OpenAI Codex.

## Reproduce

Use a trusted local checkout of commit `54e1f07ad8097953035351f4b1db834ee1d59c99` with the original LF source bytes. Install `requirements-replay.txt` from the repository root, then change into this directory. Set `$upstream` to the absolute path of the trusted spiral-fitting directory. The commands use the [bundled utility](../ink_rerun.py). The two upstream SHA-256 pins are enforced by [upstream_scores.py](upstream_scores.py). No upstream source is redistributed. Tested in Windows Python 3.12.16 with NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0 and Matplotlib 3.11.2. Use a writable private scratch area and fresh names for every run.

```powershell
$env:PYTHONUTF8 = '1'
$candidate = (Resolve-Path ../ink_rerun.py).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m unittest test_manual -q
python -B sanity.py $upstream
python -B bench.py $upstream run
python -B costs.py $upstream run time-study
python -B controls.py $upstream run extra --candidate $candidate
python -B check_candidate.py $upstream $candidate run candidate-check
```

Only the last two commands refer to the candidate. Omit the optional candidate flag on the controls to test stock behavior alone. The scripts call the genuine tile collector, gray concatenator, column, line and slice scorers, prediction writer and HTML builder. They supply the probability array at the post-inference boundary and construct a minimal compatible metrics document. No invocation of the full pipeline, renderer or nnU-Net occurs. A synthetic fold identifier [0] describes one supplied plane. The initial unbound report experiment used an empty fold list. Setting that identifier for the normal schema left all measured scores and embedded JPEGs unchanged.

## Scoring inputs

Each generated render is 512 rows high. The current and older patterns in the [predeclared plan](PLAN.md) use deterministic, whole-strip phase before splitting into grayscale quality-95 JPEGs. The fixture ledger records placement and hashes. To isolate selection, the benchmark concatenates synthetic probability blocks by the same file order that the stock reader uses for actual JPEGs. Threshold 0.5 yields the synthetic mask. This experiment does not predict how an inference model would react.

| Selected files | Width | Foreground | Fraction | Line | Column |
|---|---:|---:|---:|---:|---:|
| Intended B only | 24,576 | 2,289,120 | 0.181923 | 1.000000 | 0.907162 |
| Old A alongside current B | 45,056 | 3,412,320 | 0.147920 | 0.588764 | 0.462793 |
| Complete three-tile B | 36,864 | 3,433,680 | 0.181923 | 1.000000 | 0.907162 |
| Only .000 and .002 | 20,480 | 1,903,680 | 0.181549 | 1.000000 | 0.907234 |

A denotes w001-003_flat, B denotes w001-004_flat. The mixed folder is read under A in order A0, B0, A1, B1, at x offsets 0, 16384, 32768 and 36864. The intended B offsets were 0 and 16384. The large score differences include the **additional content**. With the same four blocks regrouped A0 A1 B0 B1, counts remain identical while the line score is 0.587896 and column score 0.459905. The missing middle tile moves the final 4,096 samples per row left by 16,384 even though the scores barely change.

## Reused prediction directories

The same stem first has a 16,384-pixel singleton. The official prediction writer saves fresh numbered masks and overlays beside it on a wider run. The HTML helper selects the stale singleton. The identical current metrics JSON and numbered files are present in the fresh and reused folders. **These report-only failures change no scores.**

| Current x interval, end exclusive | Changed RGB pixels in embedded figure, 16,385 run | Changed RGB pixels, 40,960 run |
|---|---:|---:|
| 0–8,192 | 202,128 | 202,128 |
| 8,192–16,384 | 201,789 | 201,788 |
| 16,384–24,576 | 0 for the sole current pixel column | 200,868 |
| 24,576–32,768 | — | 201,423 |
| 32,768–40,960 | — | 200,528 |

Differences are decoded pixels of the complete embedded chart JPEG after annotation, resizing and encoding. They are not original-resolution changed pixels. The stale singleton supplies the first two bands, then the original report helper supplies black padding beneath annotations. For the one-pixel tail, the embedded JPEG was byte-identical after resizing. It would be incorrect to call that tail visibly different. The 40,960-pixel current score row remained 3,805,200 foreground pixels, line 1.0, column 0.907110.

The extra shrink control went from 40,960 to 24,577. Surplus numbered .002 populated the supposed padding from x=24,577 through the end of the fourth display band. Only that last JPEG changed, by 195,976 pixels. This case leaves the current scored interval intact. The candidate refused the surplus.

## Manual and candidate controls

A careful explicit copy of current files to a new directory restored the intended grayscale and both layout scores. Copying the current report assets restored every embedded figure byte. The copied set was specified by known generation history. Without that evidence, the same observed files admit different intended generations. The candidate requires explicit scope and cannot independently identify who made an edit or whether a caller selected the intended generation.

The tested candidate staged clean and mixed B correctly and refused the missing middle tile. Recovery from matched grayscale plus masks and recovery from a retained clean seal each reproduced all current prediction bytes, metrics and three plus five embedded JPEGs. Both paths refused a missing required overlay and a same-size stale singleton substituted at .000. Recovery without either input was refused. The clean seal was computed on the separate known-clean reference, never on mixed artifacts. See [candidate observations](evidence/candidate.json).

On the larger rerun, one warm-up then three rotating trials gave these separate medians.

| Work | Files and logical bytes | Preparation wall ms | HTML wall ms |
|---|---:|---:|---:|
| Copy only the JSON and three current overlays | 4 / 2,841,460 | 14.113 | 1,858.755 |
| Copy those and three masks | 7 / 2,863,812 | 18.889 | 1,909.630 |
| Recompute scores and write JSON, overlays and masks | 7 / 2,863,812 | 1,393.459 | 1,995.494 |

The third arm begins with gray and probability arrays in memory. The historical timing label `rebuild` describes a score and prediction rerun from those arrays. The CLI option `--rebuild` instead reconstructs lost overlays from retained masks and does no scoring. Timings exclude model work, human identification, program startup and post-timing hash checks. HTML time covers the upstream builder. Raw [wall and process CPU observations](evidence/observations.json) include trial zero as warm-up. Candidate CLI wall observations include interpreter startup and are not comparable to these in-process timings. No speed or human productivity claim.

The frozen candidate run used the earlier `6b842a4e` source. A second build `b6206de5` added overlay reconstruction. The bundled [candidate results](evidence/candidate.json) and [surplus control](evidence/controls.json) are the new replay with the additional completeness checks in `cca3f99c`. All 14 original actions and the surplus refusal agree after excluding timing and code identity. These controls exercise ordinary recovery. The [separate comparison](../EVIDENCE.md) covers reconstruction of missing files.

Scope is direct scoring commands and handoff recovery. The renderer already cleans same-stem primary JPEGs, and the pinned single-run workflow uses fresh paths. No evidence here establishes frequency in actual research. Keep generated reports private. No real material is needed. The evidence folder contains only synthetic numeric results, generated artifact names and digests.

On Windows set UTF-8 before running the commands. The stock HTML contains em dashes. A default legacy code page can produce a page that a UTF-8 comparison cannot read. Use a disposable private working copy for the new output directories.
