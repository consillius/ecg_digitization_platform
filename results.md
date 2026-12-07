# Build results

What was built, how it was run, and what the runs showed, plane by plane. Each technical decision is recorded in `adr.md` (ADR-nnn).

---

## Plane A: Shared core (2026-12-06)

**Verdict.** Plane A is built and verified. All four services carry out their responsibilities and meet their stated guarantees on 23 test pages: 20 synthetic pages with known truth and 3 real clinical scans. The automated suite passes in full (68 tests in 15 s, real digitizer included).

Two limits apply. Real ECG-Image-Database pages have not been run yet: the dataset needs Kaggle credentials (ADR-014). In-process timeouts cannot interrupt a hang inside native code (ADR-011).

### What was built

| Service | Module | Contents |
|---|---|---|
| A1 Contracts | `src/ecgqg/contracts/` | All seven section 4 formats as validated pydantic models, with the names and fields of `docs/contracts.py`: digitizer result, lead input, label row, split file, prediction row, calibration and bundle manifest, output summary and run report. It also holds the schema-version registry, provenance checks and atomic `save_*`/`load_*` functions. Every failure raises one `ContractError` naming the file and the field. |
| A2 Digitizer adapter | `src/ecgqg/core/adapter.py` | Runs Open-ECG-Digitizer, pinned at `345f44e` with its weights sha256-verified, through five read-only hooks. It returns a `DigitizerResult` whose geometry reproduces the digitizer's own pixel-to-signal mapping exactly, or an `ImageFailure` with a reason code. It is the only module that imports the digitizer, and a test enforces this. |
| A3 Overlay renderer | `src/ecgqg/core/renderer.py` | A pure `render(result, region_id, spec) -> LeadInput` producing a 6 × 384 × 768 uint8 tensor: RGB crop, redrawn trace, redrawn grid, trace probability. Output is pinned by golden hashes. |
| A4 Lead algebra | `src/ecgqg/core/lead_algebra.py` | The standard layout table, `window()`, the exact limb relations, and `repair()`: weighted least squares over accepted leads and rhythm tiles in the same window, with a triangle-inequality bound on each rebuild. |

Supporting files:

- `pyproject.toml` (Python 3.12, package `ecgqg`, CLI `ecgqg`) and `Makefile` (`setup`, `vendor`, `test`, `test-fast`, `lint`, `check-plane-a`, `golden`).
- `scripts/fetch_digitizer.sh` pins the digitizer and fetches its weights.
- `scripts/plane_a_check.py` is the end-to-end run reported below.
- `tests/` holds 68 tests, a hand-built fixture with exactly known geometry, a synthetic page generator, and golden files: 4 frozen digitizer results plus 94 render hashes.
- `ecgqg digitize-one <image>` is a diagnostic that runs A2 and A3 on one image. The other subcommands exist and report that their plane is not built yet.

### Environment

| Item | Value |
|---|---|
| Machine | Apple M5 Pro, 24 GB unified memory, no CUDA |
| Software | Python 3.12, torch 2.15.0 (MPS available), OpenCV 5.1.0, numpy 2.5.5, pydantic 2.14.4 |
| Digitizer device | U-Nets on MPS, geometry on CPU (ADR-008) |
| Digitizer load | 1.6–2.1 s per process |

### How it was verified

There are two layers of verification:

1. **Unit tests:** `make test`, 68 tests.
2. **End-to-end run:** `make check-plane-a`, which writes `data/plane_a_check/report.json`. It covers 20 synthetic pages (10 PTB-XL records, each printed in the standard 3×4 + II layout as a scan-like and a photo-like image) and the 3 real scans shipped with the digitizer. Each real scan is a Norwegian clinical page in a non-standard layout.

For every page the run records:

- the adapter outcome;
- whether a cache round trip is exact;
- whether the renderer is deterministic across that round trip;
- for every region, the share of the redrawn trace lying on ink (within 2 px) and the alignment of the grid channel with the printed grid;
- on synthetic pages, each region's error against the true PTB-XL signal. This uses the section 6.2 definition (shift up to 40 ms, free offset) as a test oracle.

### Guarantees and results

| Service | Guarantee (design contract) | How checked | Result |
|---|---|---|---|
| A1 | No service proceeds on a malformed artifact; validation on every read and write, naming file and field | 22 contract tests: bad ids, missing signal keys, finite samples outside a window, boxes outside the image, a tampered `meta.json`, a re-split record without a re-hash, a provenance mismatch, a manifest file-hash mismatch, inconsistent status counts | **Met.** Every malformed case raises `ContractError` with the field (and file); an invalid result is never written |
| A1 | Cache round trip is exact | `save` → `load` → `save` on the fixture and on all 23 pages | **Met.** Straightened image, signals, regions and trace probability are identical on 23/23 pages; the JPEG bytes stay identical across repeated round trips (ADR-004) |
| A2 | Every contract field, or derived fields listed | Adapter test, plus 23 pages | **Met.** All fields present. `derived_fields` = `mm_per_s`, `mm_per_mv`, `regions.box`, `regions.x_at_t0`, `regions.baseline_row`, `grid_origin` |
| A2 | Correct leads in correct windows | Region error vs truth on 320 synthetic regions | **Met.** Median 0.020 mV (scan) and 0.025 mV (photo). 83–87% of regions are ≤ 0.05 mV. The worst regions are real digitizer failures (below), not mapping errors |
| A2 | Geometry is the digitizer's own (the redrawn trace sits on the ink) | Trace-on-ink per region, 23 pages, 340 regions | **Met.** Per-region median 0.997 (scan), 1.000 (photo), 1.000 (real); minimum 0.889 |
| A2 | Implied paper speed and gain match the print | `mm_per_s`, `mm_per_mv` | Scans 24.78–25.04 mm/s and 10.00–10.01 mm/mV. Photos 25.04–25.06 mm/s and 9.59–10.22 mm/mV. The photo gain spread is a real digitizer trait: it scales voltage by the mean of the x and y pitch (ADR-010) |
| A2 | Failures are an `ImageFailure` with a reason, never a partial result | Tests: unreadable file, blank page, 0.05 s timeout | **Met.** `UNREADABLE`, `DIGITIZER_ERROR` (the digitizer throws on a page with no trace), `TIMEOUT`. The CPU run also hit `TIMEOUT` at 60 s as designed |
| A2 | Only module importing the digitizer; pinned version | Source scan test; commit and weight-hash check at load | **Met.** A wrong commit or a wrong weight hash refuses to load |
| A2 | Deterministic | Same image twice | **Met.** Identical straightened image, signals and regions |
| A3 | Byte-identical output for identical input | Golden hashes (94 renders: 2 fixtures, 4 frozen digitizer results); determinism across cache round trip on 23 pages | **Met.** Flipping one sub-pixel precision bit changes 94/94 hashes and fails the test |
| A3 | Channel 3 sits on the ink when the digitizer is right, and leaves it when wrong | Fixture with exact geometry; injected gain and offset error | **Met.** On-ink > 0.97 for all 16 fixture regions; a ×1.6 gain error drops it below 0.6 |
| A3 | Channel 4 sits on the printed grid; a wrong scale shows | Grid redness on drawn lines vs off-line (1 mm), and on 5 mm vs 1 mm lines; scale error injected | **Met** (after a fix, below). 5 mm/1 mm ratio is 2.83–2.91 (scans), 3.18–3.49 (photos) and 1.53–3.10 (real). A 7% scale error drops the 1 mm alignment by more than 30% |
| A3 | White padding past the image edge, fraction recorded | Corner-region test | **Met** |
| A4 | Exact relations on true PTB-XL signals (within 0.01 mV) | 13 PTB-XL records, all four derived limb leads | **Met.** Largest deviation 0.0015 mV, the PTB-XL quantisation |
| A4 | Repair from any two independent accepted measurements in the same window | Tests on true signals: (II, III) → I, (aVR, aVL) → aVF, (III, rhythm tile 0) → I and II | **Met.** Rebuild error ≤ 0.01 mV |
| A4 | No repair without redundancy; chest leads never repaired; non-standard layouts return nothing | Tests: only II and its rhythm tile, single lead, leads from different windows, `other` layout | **Met** |
| A4 | Propagated bound holds whenever the source bounds hold; inverse-square weighting | Noisy sources with known RMS; one bad source | **Met.** True error ≤ bound, and the bound equals Σ\|g\|·b. Weighting more than halves the error against equal weights |

### Timing (per page, MPS U-Nets)

| Page type | Median | Range |
|---|---|---|
| Synthetic scan, 2200 × 1700 | 1.5 s | 1.5–6.9 s |
| Synthetic photo, 2530 × 1954 | 5.1 s | 2.3–11.6 s |
| Real scan | 1.5 s | 1.4–1.5 s |

For comparison, the digitizer on CPU alone took 61–81 s per page, more than the 60 s timeout. The renderer takes milliseconds per region. The section 6.9 GPU budget should be re-measured on the RTX 5090 in Stage 0 (section 9).

### Problems found while running, and their fixes

1. **The redrawn trace was compressed horizontally on every page.** The digitizer's `SignalExtractor.preprocess_lines` crops the trace rows to their first defined column and discards the offset, 70–87 px on the test pages. A fifth read-only hook now records it. Afterwards the traces sit on the ink (on-ink 0.99–1.00).
2. **The digitizer crashes on MPS** because its cropper uses float64. Only the U-Nets were moved to MPS (ADR-008).
3. **Per-page time rose from 5 s to 80 s, and one run hung inside a Metal submit.** The MPS allocator was holding 23 GB on a 24 GB machine and the system was swapping. Emptying the MPS cache after each image fixed it: memory stays flat at 0.15 GB.
4. **The renderer cut 5 mm grid lines** where a 1 mm line crossed them. Grid crossings now keep the larger value (ADR-013).
5. **The 5 mm grid phase was wrong on 8 of 23 pages** (5 mm/1 mm ratio 0.64–0.69). The selector was replaced by a grid-probability window score (ADR-016). It now chose the right phase on all 23 pages, with an 8–20× margin.
6. **`.eval()` on the digitizer's wrapper raises** because its Dewarper is not a torch module. The adapter no longer calls it.

### Digitizer failures observed (inputs for planes B and C)

These are true digitizer errors that the adapter reports faithfully. The redrawn trace still matches the ink, because the digitizer traced the ink correctly and then interpreted it wrongly. They are what the learned inspector has to detect.

- **Time-scale error.** On PTB-XL record 00004, a sharp held step at the end of the record extended the traced span: implied 24.78 mm/s, with errors growing left to right up to 0.79 mV (V4).
- **Gaps from overlapping traces.** On record 00008, chest leads of 3–3.6 mV cross into neighbouring rows, and the digitizer returns all-NaN signals for aVL, V5 and III (6 of 320 synthetic regions).
- **Wrong layout and speed.** Real scan 10_1 is a 6 × 1 precordial page at 50 mm/s. The digitizer matched it as `6x4` and claims 25 mm/s.
- **Gain spread on photos.** The voltage scale is off by up to ±4% (9.59–10.22 mm/mV) where the x and y pitch differ after perspective correction.
- **Error distribution.** On the synthetic set, 11.6% of regions have error above 0.1 mV and 16.6% above 0.05 mV. This is a first indication for the τ discussion in section 1, to be redone on the real dataset in Stage 1.

### Open items handed to later planes

- **Dataset (plane B).** ECG-Image-Database must be downloaded with Kaggle credentials. Stage 0 also asks whether Open-ECG-Digitizer was trained on any of its images (section 9). Its development dataset is public on Hugging Face (`Ahus-AIM/Open-ECG-Digitizer-Development-Dataset`) and should be checked.
- **Process supervision (B3, D1).** The data engine and the runner must run adapters in supervised worker processes with a hard kill, because native-code hangs cannot be interrupted in-process (ADR-011).
- **Device class (C4).** The bundle must record the digitizer device class, because MPS, CUDA and CPU numerics differ slightly (ADR-008).
- **Repository hygiene.** `tests/golden/pages/` adds 7.6 MB of frozen digitizer results to the repository. Nothing has been committed yet.

### Reproduce

```bash
make setup            # venv (Python 3.12), package, pinned digitizer and weights
make test             # 68 tests, about 15 s on MPS
make check-plane-a    # 23-page end-to-end run -> data/plane_a_check/report.json
```

PTB-XL records for the tests are expected in `data/ptbxl/`. They were fetched from `physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/records500/00000/`.

## Dataset access validation (2026-12-07)

**Goal.** Prove that the Kaggle download path and the dataset reader work, without downloading the 36 GB release (the real run is on the 5090 machine). The design is in ADR-017; the discrepancies found are in ADR-018.

### What was built
- `src/ecgqg/build/fetch.py`: Kaggle REST client covering auth, retries, listing, signed-URL downloads, Range resume, ledger and sample planning. It is driven by `ecgqg fetch-dataset list|probe|sample|all`.
- `src/ecgqg/build/dataset.py`: on-disk layout reader (`discover`) and ground-truth loader (`load_truth`, 12 leads in mV, resampled to 500 Hz).
- `scripts/validate_dataset_sample.py`: checks downloaded files and records, and writes `_fetch/validation.json`.
- `tests/test_fetch.py`: 9 offline tests covering auth forms without echoing the secret, Retry-After, giving up on 403, the encoded path segment, the token not being sent to storage, resume, zip unwrap, size mismatch, sample planning and layout discovery.

### Live results (real Kaggle API, token from `.env`)

| Check | Result |
|---|---|
| Auth (`KGAT_` Bearer) + dataset metadata | physionet/ecg-image-database v2 |
| File listing (paged) | 22,806 files, 36.44 GB; one HTTP 429 retried after 5 s |
| Archive probe, `Range: bytes=0-65535` | HTTP 206, `PK` zip header, total 35,540,191,157 bytes, so resume works |
| Per-file sample, 3 records (one per D-group) | 29 files, 52.7 MB, all sizes exact |
| Re-run of the same sample | 29/29 skipped as existing |
| Validation script | **VALID**: 0 size mismatches, 0 unknown files, every image decodes |

| Record | Source | fs / duration | Range (mV) | Limb-relation max deviation | Images |
|---|---|---|---|---|---|
| D0_018718 | PTB-XL | 500 Hz, 10 s | −1.57 … 1.50 | 0.0015 mV | 10 + 2 PDF |
| D1_000339 | Emory | 500 Hz, 10 s | −0.92 … 0.96 | **0.2325 mV** (aVL, aVF) | 4 + 1 PDF |
| D2_000051 | AHUS | 1000 Hz, 5 s | −2.24 … 1.23 | 0.0074 mV | 6 (limb + precordial) |

### Findings handed to plane B (ADR-018)
- 15,366 raster images over 2,243 records, not 35,595 images.
- No acquisition or artifact metadata in the headers; a variant table is needed from the dataset paper.
- D2 is the digitizer authors' own data in a non-standard layout; it is proposed as train-only or excluded.
- `LabelRow.source` lacks `ahus`.
- Emory ground truth can violate the limb relations, which matters for repair evaluation.

### Compute plan
`docs/compute-plan-mac-vs-5090.md` (estimates only, nothing benchmarked). On the 5090 the whole accelerator workload is about 7–13 h. The full plan on this Mac would take about 2.5–4 days, so the Mac gets a reduced plan of about 10–16 h (ADR-019).

### Reproduce
```bash
.venv/bin/ecgqg fetch-dataset list                 # index only -> data/ecg-image-database/_fetch/files.json
.venv/bin/ecgqg fetch-dataset probe                # 64 KiB Range read of the archive
.venv/bin/ecgqg fetch-dataset sample --records 3   # whole records, one per D-group
.venv/bin/python scripts/validate_dataset_sample.py
# on the 5090 machine: .venv/bin/ecgqg fetch-dataset all   (35.5 GB archive, resumable, then extracted)
```

## Plane A on real ECG-Image-Database images (2026-12-07)

**Goal.** Run the shared core end to end on real dataset images with WFDB ground truth, not on synthetic pages. Input: the 20 raster images of the 3 downloaded records (D0_018718 PTB-XL × 10, D1_000339 Emory × 4, D2_000051 AHUS × 6). Command: `scripts/plane_a_check.py --dataset data/ecg-image-database --out data/plane_a_real`. Figures: `scripts/plane_a_figures.py` writes to `data/plane_a_real/figures/`.

### Guarantees

| Guarantee | Result |
|---|---|
| A2 returns a result or a typed failure, never a partial result | **Met.** 19 results and 1 `NO_LAYOUT`. In the first run, 6 `TIMEOUT`s fired correctly at about 60 s |
| A2 scale: mm/s and mm/mV from the digitizer's own grid | **Met.** 24.90–25.61 mm/s and 9.97–10.05 mm/mV on every result; the true values are 25 and 10 |
| A1 contract round trip: save, then load, is identical | **Met** on 19/19 |
| A3 renderer determinism across the cache round trip | **Met** on 19/19 (304 regions) |
| A2 determinism: the same image digitized twice | **Met**, byte-identical |
| Every result has 16 standard regions and the 13 signal keys | **Met** |

### Accuracy against ground truth

Error is the section 6.2 shift-tolerant RMSE. "Flat" is the error a flat line scores, i.e. the truth's own spread. r is Pearson correlation at the best shift.

| Image | Kind | Time | Median err (mV) | Err / flat | Median r | Regions r > 0.9 |
|---|---|---|---|---|---|---|
| D0_018718_02 | clean print | 2.4 s | 0.013 | 0.12 | 0.994 | 100 % |
| D0_018718_15 | clean print | 2.1 s | 0.012 | 0.12 | 0.994 | 100 % |
| D0_018718_04 / 05 | scans | 1.8–1.9 s | 0.041–0.046 | 0.36 | 0.93 | 62–69 % |
| D0_018718_12 / 13 | scans, artefacts | 2.0–2.2 s | 0.060–0.078 | 0.46–0.65 | 0.79–0.89 | 19–44 % |
| D0_018718_06 / 07 / 10 | 12 MP photos | 9.5–14.7 s | 0.021–0.040 | 0.18–0.35 | 0.94–0.99 | 75–100 % |
| D0_018718_11 | stained photo | 14.2 s | 0.110 | 1.11 | 0.35 | 0 % |
| D1_000339_04 / 05 | scans | 1.8–2.0 s | 0.032–0.045 | 0.40–0.43 | 0.92 | 50–62 % |
| D1_000339_06 | **upside-down photo** | 6.3 s | 0.136 | 1.27 | 0.04 | 0 % |
| D1_000339_07 | photo of a monitor | 7.8 s | `NO_LAYOUT` | | | |
| D2_000051_p00–p02 | AHUS precordial, 50 mm/s | 4.5–7.7 s | 0.115–0.127 | 0.25–0.27 | 0.985 | 83 % |
| D2_000051_l00–l02 | AHUS limb, 50 mm/s | 3.8–9.3 s | 0.056–0.058 | 0.66–0.68 | 0.76–0.77 | 40 % |

D2 is scored on the page's own time base: the 5,000 samples are drawn across the 10 s page width (see findings).

### Problems found, and their fixes
- **12 MP photos timed out on MPS (fixed, ADR-008 amendment).** 46–80 s per image, caused by the lead-name U-Net (about 17 GB at 1983 × 3000) swapping unified memory. Releasing the MPS cache after each U-Net call brought it to 6–15 s with byte-identical outputs. The full test suite passes (77).

### Findings handed on
- **Upside-down photos come out wrong but valid-looking** (D1_000339_06, r = 0.04, not flagged). Proposed fix in ADR-020.
- **D2 (AHUS) pages are 50 mm/s Schiller printouts** with 6 full-width leads in Cabrera order (aVL, I, −aVR, II, aVF, III; then V1–V6). The record is 5 s at 1000 Hz. The digitizer assumes 25 mm/s over 10 s, so its output is time-stretched 2×, and −aVR and the row order make limb leads II and aVR mismatch. On the page's own time base, the precordial leads reach r ≈ 0.985. This confirms that D2 cannot enter calibration or test as-is (ADR-018).
- **Two oracle metrics are colour-specific.** `trace_on_ink` assumes dark, unsaturated ink, and failed on D1's purple ink (0.01) although the error was low. `grid_alignment` assumes a red grid, and returns 0 on the grey-grid variants (05, 13, 15). Both are test-only checks, not plane A code. The figures confirm visually that the overlays sit on the ink and the grid.
- **Compute plan.** Measured per-image times on real data: scans 1.8–2.4 s and 12 MP photos 6–15 s on MPS. Photos are about 43 % of D0+D1 images, so the mean is about 5–6 s. The 17 GB U-Net peak limits B3 concurrency on every GPU (ADR-008 amendment).

### Reproduce
```bash
.venv/bin/python scripts/plane_a_check.py --dataset data/ecg-image-database --out data/plane_a_real
.venv/bin/python scripts/plane_a_figures.py
```
