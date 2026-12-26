# Recover a clean spiral ink report

Use this local CPU tool when Villa has already scored a strip and an old overlay may still be in the output directory. It creates a checked set in a **new directory**. Run Villa’s existing report builder there. No model, probability maps or repeated inference are needed.

One example is a change from 16,384 to 16,385 pixels wide. The scorer writes two new numbered overlays while an earlier single JPEG can survive. The pinned report helper prefers the single file, so an apparently successful report can show the earlier image.

**First check what survives.** Use a fresh render and scoring folder for each new job. The [standard benchmark runner](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/spiral-fitting/runners/run_single.py#L1144-L1147) already checks for this. These commands address direct scoring reruns and damaged handoffs.

| What you have | What to do |
|---|---|
| All current predictions, trusted metrics and the original render | [Verify the overlays](#recover-from-the-original-render) and isolate the right files. |
| All current predictions and a digest saved from the clean set | [Verify that exact set](#recover-using-a-separately-saved-seal). |
| Missing or replaced overlays, intact masks and metrics, the original render and a prior digest | [Rebuild the JPEGs](#restore-missing-or-replaced-overlay-jpegs) and require an exact match. |
| A missing mask or a score computed from the wrong input | Recover an intact backup or rescore the intended input. |
| Several winding ranges in one input directory | [Select the intended series](#before-another-scoring-run) before running the scorer. |

## Try it on generated files

Use a fresh Python 3.12 environment in this directory.

```sh
python -m pip install -r requirements.txt
python -B demo.py
```

The offline demo recovers five files three times. It first skips an obsolete mask and JPEG using the original render or a stored digest. It then rebuilds two omitted JPEGs after creating a known-good reference. Each recovered file must match the reference byte for byte.

**Observed limit.** A direct GPU run on a repeated prediction crop produced three stale report figures. All three recovery modes matched the clean HTML. Careful manual copying also matched it where the files survived. A short script using Villa’s writer matched the reconstruction when the overlays were missing. See [measurements, controls and attribution](EVIDENCE.md) and [reproducible synthetic comparisons](downstream/README.md).

## Recover from the original render

Use Python 3.12, Pillow and NumPy. The examples assume a trusted local checkout and private input folders. Replace the paths and winding range with the intended job. Use a new destination with an existing parent and stop on any error.

```sh
python ink_rerun.py recover old/ink_metric clean_metric --stem w001-004_flat --ink original/ink
python -X utf8 /path/to/make_ink_report.py clean_metric
```

Use the actual input JPEGs that were scored and trusted `metrics.json`. If the renderer used a custom maximum tile width, append `--tile-width N` to this tool's commands. The default is 16384. Recovery keeps the exact JSON, mask and overlay bytes, excludes the opposite naming layout and writes a new `receipt.json`. Old reports, CSV files, work folders and unrelated files are left behind. The second command writes `clean_metric/report.html`. Check that every expected slice has a figure. The stock reporter also needs Matplotlib. No command here executes Villa on your behalf.

**This checks display consistency.** For each expected output JPEG we reconstruct the foreground tint and whole-strip column edges from the decoded input grayscale, saved binary masks and JSON runs. We require an identical quality-95 JPEG encoding and preserve the original bytes. Different codecs or library settings can cause a conservative refusal. The same-looking JPEG, identical counts and even complete masks cannot identify the original probabilities or authenticate any line or column score. JPEG is lossy. A matching replay does not establish chronology, model identity or who produced the files.

## Recover using a separately saved seal

At the end of a known clean score, before any directory reuse, run

```sh
python ink_rerun.py seal original/ink_metric --stem w001-004_flat
```

Retain the printed `seal` field outside that directory with the intended job identity. It covers the exact bytes of `metrics.json` and all expected mask and overlay files, including their names. It excludes source renders, models, logs, CSV and HTML. The seal is a SHA-256 digest. Anyone can generate one. Computing one on a suspect folder provides no independent evidence.

When the original render is no longer available, substitute the previously saved 64 hexadecimal digits below, then run the same stock report command on the new folder.

```sh
python ink_rerun.py recover old/ink_metric clean_metric --stem w001-004_flat --seal SAVED_HEX
```

Without trusted artifacts and either the original scoring render or a prior seal, stop. A folder with matching dimensions alone is ambiguous. If a scored strip already mixed different winding ranges, these operations cannot undo the inference.

## Restore missing or replaced overlay JPEGs

Both ordinary commands refuse missing or inconsistent required overlays. If you have **both the original render and the previously saved clean seal**, opt into reconstruction explicitly.

```sh
python ink_rerun.py recover old/ink_metric rebuilt_metric --stem w001-004_flat --ink original/ink --seal SAVED_HEX --rebuild
python -X utf8 /path/to/make_ink_report.py rebuilt_metric
```

The tool computes each expected JPEG using the original grayscale inputs, unchanged binary masks and saved column markers. It lists replaced or missing pictures under `regenerated` in the receipt. It checks the entire reconstructed set against the old seal and rereads the staged bytes before exposing a new directory. It will **never recreate a mask or score**. Even a re-encoded mask with the same pixels or a whitespace-only metrics change breaks the seal. An incompatible JPEG encoder can also prevent recovery. A passing reconstruction identifies the sealed artifacts. It cannot uniquely identify the source of a lossy image.

Keep only ordinary Villa job entries in the old metric folder. Rebuild allows `metrics.json`, `metrics.csv`, `report.html`, `receipt.json`, `predictions/` and `_work/`. It refuses loose files inside predictions apart from the explicitly excluded opposite naming layout. Never clear the old folder to make a check pass. Use a preserved copy for diagnosis.

## Before another scoring run

Use dimensions from the intended successful render. The ordinary scorer can combine every matching family in a shared input folder. Isolate one explicitly chosen range first.

```sh
python ink_rerun.py stage mixed/ink fresh --stem w001-004_flat --width 16385 --height 1200
```

Review `fresh/receipt.json` for the ordered names, input digests and excluded images. Staging checks both the chosen render size and the later fixed 16,384-wide prediction limit. The only images in `fresh/ink/` are the selected copies. For a future scoring job use that directory and explicitly specify `--output fresh/ink_metric` in your usual scorer command. Leave that output nonexistent until scoring. A stage check cannot detect a same-shape historical substitution without independent knowledge of the intended inputs.

Villa’s renderer already cleans previous JPEGs for the current stem when it publishes. The issues here involve **different stems** fed to the scorer and **old prediction files** across output reuse. A careful manual selection and clean copy followed by the same stock reporter can produce an equal result. This tool automates validation and exclusion, with a record of the exact files.

## Scope and checks

- One positive or zero-based canonical `wLLL-HHH_flat` range, one scored row and current 8,192-wide slices. Render input must be grayscale JPEG. Require exact heights, a singleton at or below the configured limit or contiguous numbered pieces with an exact tail. No fallback to arbitrary strip images, padding, resizing or mixed layouts.
- Check the source endpoints and count, prediction shapes, widths and numbering, single-channel 0/255 PNG masks, total and per-slice foreground counts and fractions. When there is one slice, its eight layout fields must match the strip. If a physical pixel size was given, both reported areas must agree with the foreground count times the squared pixel size in cm. The checker also verifies PNG completeness, the number and position of column runs, their width statistics and the product defining each column score. It cannot reconstruct probabilistic scores. Independently retain the original metrics, including chart data and the model identity. A missing mask, conflicting extra numbered tile or different prediction family is a refusal. Only an opposite single/numbered prediction layout can be discarded.
- Use trusted stationary files on local storage, a private writable destination parent and one writer. No links or shared hardlinks for selected files. No overwrite or in-place fixes. Do not feed untrusted data or HTML to the stock reporter. Paths and model details can appear in its report. Keep inputs, receipts and reports private.
- Limits include 1,000 tiles per layout, 128 Mi pixels and 256 MiB encoded per file, and 64 MiB of metrics JSON. Bytes are checked one tile at a time. A large tile and its temporary arrays can still consume substantial memory. Use a compatible Pillow build. This tool cannot guarantee a particular machine can render the subsequent HTML.
- Run `python -B -m unittest discover -s .` from this directory for purely generated CPU cases. Tested with Python 3.12, NumPy 2.5.5 and Pillow 13.0.0. The tests execute neither the scorer nor the stock report generator.

[Villa 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) defines the file conventions, report semantics and color recipe. This is independently written software developed with Codex AI agents. The [MIT license](LICENSE) applies to the original software. The repository contains generated tests and aggregate observations. No Villa source, real strip, private report, masks or model files are included.
