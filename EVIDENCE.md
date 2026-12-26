# When current scores show an earlier image

**All three recovery routes matched a fresh report byte for byte.** A careful manual selection also worked when the files survived. When both overlays were omitted in a separate test, the utility reproduced them exactly. The practical benefit is a checked procedure that keeps the original folder untouched. There is no demonstrated improvement in reading accuracy, model quality or operator time.

## The direct rerun

In Villa [54e1f07](https://github.com/ScrollPrize/villa/commit/54e1f07ad8097953035351f4b1db834ee1d59c99), the [standalone scorer](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/get_ink_metrics.py#L435-L467) uses numbered files when an overlay exceeds 16,384 pixels. A previous single image can survive in a reused output directory. The [report builder](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/make_ink_report.py#L62-L91) chooses that single file first. A similar-looking input problem is distinct. The [collector](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/get_ink_metrics.py#L328-L362) can take images from multiple ranges in one folder. Correct the input **before** scoring.

We ran the direct scoring program twice with the [official three-fold model](https://huggingface.co/scrollprize/ink-coverage-32um/tree/d79c5860674fddd53370a59ee92f229c9b9de88c) in separate input folders but with the same output folder and test name. The first strip was 513 × 405. The second repeated that single crop 34 times, making a 17,442 × 405 test strip. Both commands completed successfully. We preserved the original outputs and checked the saved probability arrays, mask values and metrics. The second strip had 342,212 foreground samples among 7,064,010. All numerical results and the four new predictions were intact.

| Score interval in pixels, end excluded | RGB locations different from the fresh figure | Differences after recovery |
|---|---:|---:|
| 0 to 8,192 | 155,293 / 362,946 | 0 |
| 8,192 to 16,384 | 160,709 / 362,946 | 0 |
| 16,384 to 17,442 | 21,641 / 362,946 | 0 |
| Total | 337,643 / 1,088,838 (31.01%) | 0 |

We counted each position once if any RGB channel differed in the decoded figures embedded in the report. This includes borders, plot labels, the density chart and padding. The percentage describes displayed pixels on this single constructed example. It cannot estimate how often reports are affected. We have no evidence of an affected published score. The [standard runner](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/runners/run_single.py#L227-L232) already guards a fresh start.

## What was recoverable

1. **Surviving files.** We manually copied the current metrics and exactly two numbered mask and JPEG pairs into a new folder. The stock builder produced the same report as a fresh reference. Conversely, using the previous singleton with the new metrics reproduced the stale report. The source-backed recovery identified the same current set and omitted both old files.
2. **Previously recorded bytes.** We took a digest of the independently checked clean copy **after the original rerun**. Against that controlled reference, digest-based selection also restored the clean report. This was a retrospective test of a retained record.
3. **Missing displays.** In a separate experiment we omitted both current overlays from another copy after recording that digest. We kept the metrics and original masks. The program regenerated both JPEGs from the source, masks and column positions and verified all five files against the retained record. All three HTML figures and the complete report matched. Supplying only the render, only the digest, a different digest or no masks failed without publishing an output directory.
4. **Manual recomposition.** Using the same known source order, we decoded the original JPEGs with Villa, concatenated the two masks and supplied the recorded column intervals to Villa’s own `save_predictions`. This rebuilt the same predictions and report. Manual recomposition needs no prior digest if the operator trusts the inputs. The utility requires one for rebuilding so it can verify the exact original set. No inference was repeated for any recovery.

The stored-model example used Windows, Python 3.12.16, NumPy 2.5.5, Pillow 13.0.0, SciPy 1.18.1 and Matplotlib 3.11.2 with UTF-8. The original GPU job used PyTorch 2.9.1+cu128 and nnU-Net v2 2.6.2 with the three final checkpoints, run sequentially. Different JPEG encoders may not match. None of these checks certify model provenance. Even a working display can accompany unrelated scores.

## Repeatable checks without a model

Use Python 3.12, a clean environment, and a local copy of the two original Python files in the pinned Villa `spiral-fitting` folder. Keep LF endings. Run from this repository's root, substituting that local path.

```sh
python -m pip install -r requirements-replay.txt
python -X utf8 -B -m unittest discover -s . -q
python -X utf8 -B -m unittest discover -s downstream -q
python -X utf8 -B diagnostics/tilesizes.py /path/to/spiral-fitting ink_rerun.py
python -X utf8 -B diagnostics/probprobe.py /path/to/spiral-fitting
```

The [tile test](diagnostics/tilesizes.py) uses four synthetic widths and renderer limits. On each platform, all twelve reports from the three recovery routes matched fresh reports built there. The seven regenerated overlays also matched the original bytes. Tested on Windows and on Ubuntu 24.04 via WSL2. We did not compare HTML across platforms. The root suite contains 52 generated tests and there are five manual-control tests.

| Strip width | Renderer limit | Source files | Overlays regenerated | Did reusing the folder change the report? |
|---:|---:|---:|---:|---|
| 8,191 | 4,093 | 3 | 1 | No |
| 16,384 | 16,384 | 1 | 1 | No |
| 16,399 | 7,919 | 3 | 2 | Yes |
| 33,003 | 42,111 | 1 | 3 | Yes |

The [confidence example](diagnostics/probprobe.py) assigns two pairs of probabilities to the same geometric bars. Foreground counts, binary masks and overlays are identical. Column scores are 0.915 and 0.047. This is why a successful display check cannot establish the original confidence scores. See the [larger generated runs and controls](downstream/README.md) for missing tiles, multiple winding ranges and manual recovery.

## Source and scope

The [original public prediction](https://github.com/keethesh/vctomo-ink/blob/2ebb4ec429808a4f546ca1aad31b0d3d50d42a61/maps/w058a-old-tta.tif) is credited to keethesh, Youssef Nader for the PHerc. 1447 surface, Domenico Russo for Reader v3, vctomo-align and the Vesuvius Challenge. See the [map credits](https://github.com/keethesh/vctomo-ink/blob/2ebb4ec429808a4f546ca1aad31b0d3d50d42a61/README.md#credits) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We cropped x from 10 to 1,910 and y from 34 to 1,534 with exclusive ends, used Pillow BOX to reach 513 × 405, divided in float32 by the 95th percentile of 177, clipped to the unit interval, multiplied by 255 and truncated to uint8. Repetition was horizontal before grayscale JPEG encoding at quality 95. The test name was artificial.

The original utility and tests were developed and checked with OpenAI Codex. This repository distributes no source map, network checkpoint, private report, registered image or upstream code. The examples are software tests. No endorsement, human reading or adoption is implied.
