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

## Plane B: Build plane (2026-12-07)

**Verdict.** Plane B is built and verified on real ECG-Image-Database images. All five services do their jobs and meet their stated guarantees: `scripts/plane_b_check.py` passes 17 of 17 checks on a 26-record sample. The automated suite passes in full (97 tests in 23 s, 20 of them new).

The sample is 13 PTB-XL records and 13 Emory records, 182 raster images, plus 12 AHUS records that are rejected by design. A real run went through every command in order: index, split, digitize-all (killed hard midway and restarted), labels, shards.

Three limits apply:
- The variant table (acquisition type and artifacts per file suffix) is inferred from the images. The dataset documents no such mapping (ADR-021).
- The sample is too small for the error statistics to stand in for the full dataset.
- Throughput was measured on the Mac (MPS), not on the RTX 5090.

### What was built

| Service | Module / command | Contents |
|---|---|---|
| B1 Dataset indexer | `build/index.py`, `ecgqg index` | One `IndexRow` per raster image, with the adapter's own `image_id` and decoder, acquisition, tags, layout, image size and ground-truth facts (sampling rate, duration, limb-relation deviation). An `IndexReject` with a reason for every other file. `index_report.json` compares the files on disk with the Kaggle listing. Variant table: `configs/variants.yaml` |
| B2 Split manager | `build/split.py`, `ecgqg split` | Hash-ranked exact quotas, stratified by source, with val taken from train per source (ADR-023). `--train-only` hook. A different split is refused without `--force`, and the refusal names the downstream artifacts |
| B3 Data engine | `build/engine.py`, `ecgqg digitize-all` | K supervised worker processes on private pipes, with a hard kill after timeout + grace and restart after a death. Optional GPU semaphore around the U-Nets (new `gpu_lock` hook in the adapter). Atomic per-image cache directories, a fsync'd ledger, recovery after a crash, and a device-class lock (ADR-024) |
| B4 Label builder | `build/labels.py`, `ecgqg labels` | The section 6.2 error, evaluated for all 41 shifts at once, plus the 24-slice map and the diagnostics. Gaps score as 0 mV (ADR-025). Writes `labels.parquet`, `label_diagnostics.parquet` and `labels_summary.json` (error distribution by split, source, acquisition, variant and lead) |
| B5 Shard writer | `build/shards.py`, `ecgqg shards` | Renders with A3, then encodes with the new shared codec `core/codec.py` (ADR-026). Deterministic tar shards, a `samples.parquet` table of byte offsets for random access, and a hash-checked `ShardManifest`. Readers: `iter_shard`, `read_sample` |

Supporting changes:
- Four new contract formats: `IndexRow`, `IndexReject`, `LabelDiagRow` and `ShardManifest` (ADR-022).
- `build/common.py` holds the JSON-lines service logs under `logs/<service>/` and the input stamps that let a step skip itself when its inputs are unchanged (ADR-027).
- The Makefile gains `build-all`, one target per step, `check-plane-b` and `variant-sheets`.
- `tests/fake_adapter.py` stands in for the digitizer, so that hangs, crashes and failures can be injected into the engine's real worker processes.

### How it was verified

1. **Unit tests** (20 new):
   - indexer: a defect for every reject reason, and skipping when the inputs are unchanged;
   - split: the quotas on the full record list, independence from input order, refusal and `--force`;
   - engine: priority order, supervisor TIMEOUT on a hang that ignores the alarm, a worker that kills itself, recovery of entries missing from the ledger, `--retry-failed`, the device-class lock, and a SIGKILL of the whole engine mid-run followed by a restart;
   - labels: the section 10 cases (a 10 % gain error, a 30 ms shift) and more;
   - shards: shard contents equal the canonical render, random access, byte-identical rebuilds, tamper detection.
2. **Real run** in `data/plane_b_real/`. `ecgqg fetch-dataset sample --records 36 --seed 1` added 36 records to the 3 already present. Then `index`, `split`, and `digitize-all --workers 2 --device mps`, killed with SIGKILL partway through calibration and restarted. A second cache was made with `--workers 1` for comparison. Finally `labels` and `shards --split all`.
3. **`scripts/plane_b_check.py`** re-derives every guarantee from the artifacts and writes `plane_b_report.json` and `label_examples.jpg`. Labels are compared with plane A's independent error oracle, and shard samples with fresh renders.

### Guarantees and results

| Service | Guarantee (design contract) | How checked | Result |
|---|---|---|---|
| B1 | Every image is indexed or rejected with a reason; nothing dropped silently | 293 files of 38 records on disk, against both tables; unit test with every defect type | **Met.** 182 indexed, 111 rejected (39 `NOT_RASTER` PDFs, 72 `EXCLUDED_SOURCE` D2 files), 0 unaccounted, none counted twice. The report also sees that 22,437 of the 22,806 listed files are not downloaded |
| B1 | (A1) the index agrees with what the engine reads | Re-hash of every indexed file | **Met.** 0 of 182 `image_id` mismatches |
| B2 | No record in two splits; every image follows its record | The split file maps records; every downstream step looks images up by record | **Met.** 26 records, each assigned once |
| B2 | 70/15/15, stratified by source; val = 10 % of train | Assignment applied to the full 1,977-record listing | **Met.** PTB-XL 615/68/147/147, Emory 630/70/150/150 (train/val/calib/test); 8,670/960/2,070/2,070 images |
| B2 | Re-running is refused without `--force`; split hash in every downstream artifact | Unit test; provenance of the label table and the shard manifests | **Met.** Exit 3 with a list of the downstream artifacts. The labels and all 4 manifests carry hash `c9d759481650…` |
| B3 | Test, then calib, then train processed first | Start order from the ledger | **Met.** 0 inversions (test → calib → val → train) |
| B3 | Per-image failures never stop the job | Real run; unit tests | **Met.** 3 `NO_LAYOUT` failures written as typed `failure.json` and the run continued. Supervisor hard kill and worker death were exercised in tests |
| B3 | Zero rework after a crash | SIGKILL of the engine during calibration, then a restart | **Met.** At the kill, 42 complete entries existed and the ledger had 40 lines: the two orphaned workers finished their images and then exited on the broken pipe. The restart skipped 40, recovered 2 without digitizing them again, and did the other 140. No image was digitized twice; no half-written entry existed |
| B3 | Output is the digitizer's, unchanged | Against plane A's direct adapter runs; 1-worker cache against 2-worker cache | **Met.** 13 of 13 and 28 of 28 byte-identical (straightened JPEG, regions, signals) |
| B4 | Deterministic, exactly reproducible labels | `--force` rebuild; independent oracle (`tests/checks.region_error`) | **Met.** Identical rows. Maximum difference from the oracle on 600 gap-free regions: 5.6e-17 mV |
| B4 | Section 10 test cases | Unit tests on a true signal | **Met.** A 10 % gain error gives exactly 0.1·σ(x) with gain 1.10; a 30 ms shift gives e = 0 at δ = 15 samples; a 60 ms shift stays wrong |
| B4 | An unlabelable region gets a row and a reason | Real run | **Met.** 2,848 rows: 2,768 `ok`, 48 `image_failed:NO_LAYOUT` (3 images × 16), 32 `non_standard_layout` (below) |
| B4 | ≥ 95 % of standard-layout regions labelled (Stage 0) | Real run | **Met.** 100 % |
| B4 | Label values match visual inspection (Stage 0) | `label_examples.jpg`: 12 regions at error quantiles, true signal drawn over the digitizer's trace | **Met.** Below 0.04 mV the two lines coincide; at 0.07–0.09 mV they differ in QRS amplitude; the worst labels (0.15 mV and 0.67 mV) are upside-down photos digitized as upright |
| B5 | Every labelled region packed with its label, or logged and skipped | Manifest counts against the `ok` label rows, per split | **Met.** 1,696 train, 208 val, 416 calib, 448 test; 0 skipped |
| B5 | Inputs identical to the runtime's (A3 promise, extended by ADR-026) | 60 random samples decoded against `codec.canonical(render(...))` of the cached result | **Met.** 60 of 60 byte-identical |
| B5 | Manifest with counts, hashes, split hash and renderer version; the loader stays fed | `load_shard_manifest(verify_files=True)`; sequential decode on one core | **Met.** Every hash verified. 188 kB per sample; 390–455 samples/s decoded per core |

### Real-data measurements

**Digitizer throughput (MPS, M5 Pro).** These numbers replace the compute plan's estimates for the Mac.

| Setting | Images / hour | Per image (median) |
|---|---|---|
| 1 worker, test split (28 images) | **815** | 4.4 s |
| 2 workers, 1 GPU slot, same test split | 644 | 9.2 s per worker (scans 5.2 s, photos 11.1 s) |
| 2 workers, calib + val + train (140 images) | 942 | — |

On this 24 GB machine a second worker does not pay: the two contend for unified memory and the GPU slot, and the same 28 test images go faster with K = 1. Use `--workers 1` on the Mac. At 815 images/h the 13,770 D0+D1 images take about 17 h, close to the compute plan's 15 h estimate. K must be swept on the 5090 in Stage 0.

**Storage.** The cache takes 371 MB for 182 images, about 2 MB per image, or about 28 GB for the full dataset. Shards take 188 kB per region, or about 41 GB for the full dataset's 220,000 regions, inside the plan's 40–80 GB. Decoding runs at 450 regions/s per core, so 2–3 loader workers keep a 5090 at its 500–900 regions/s; the plan assumed 8–12.

**Label error distribution** (2,768 labelled regions; section 6.2 error, mV). The τ discussion of section 1 needs these numbers.

| Group | n | Median | p90 | > 0.05 | > 0.1 | > 0.2 |
|---|---|---|---|---|---|---|
| All | 2,768 | 0.057 | 0.207 | 54 % | 31 % | 11 % |
| Generated (02, 15) | 416 | 0.017 | 0.080 | 13 % | 9 % | 5 % |
| Scans | 1,248 | 0.064 | 0.197 | 60 % | 32 % | 10 % |
| Photos | 1,104 | 0.068 | 0.230 | 63 % | 38 % | 14 % |
| D1/07 monitor photos (the 8 of 13 with a full page) | 128 | 0.034 | 0.119 | 35 % | 12 % | 1 % |
| D1/06 photos (8 of 13 rotated) | 208 | 0.142 | 0.281 | 91 % | 77 % | 31 % |

**Error by page column.** Error rises towards the right edge of the page. Column 3 (7.5–10 s) has 48 % (PTB-XL) and 57 % (Emory) of regions above 0.1 mV; column 1 has 14 % and 21 %. Between 8 % and 22 % of regions per column reach the 40 ms shift limit. Section 11 names exactly this as the signal of window-timing label noise.

**Rotation (ADR-020).** Share of regions above 0.1 mV:

| Variant | Upright | Turned 90° | Turned 180° |
|---|---|---|---|
| D1/06 | 51 % | 95 % (5 images) | 90 % (3 images) |
| D0/10 | 21 % | 100 % (1 image) | — |

D0/06's two 90° photos were no worse than upright ones (median 0.059 mV), so the digitizer's `rotate_on_resample` seems to handle some quarter turns.

**Ground truth.** PTB-XL obeys the limb relations exactly (0.0015 mV, the quantisation step). All 13 Emory records break them, entirely in aVL and aVF: median 0.39 and 0.42 mV, maximum 1.08 mV; III and aVR are exact. The pages print the stored signals, and Emory's aVL/aVF labels are its lowest of any lead (0.018 mV on scans), so the labels are sound. Repair of Emory aVL/aVF, however, would rebuild signals the page does not show.

### Problems found while building, and their fixes

1. **Shard byte offsets were wrong.** `TarInfo.offset_data` is filled in only when a tar is read. The writer now computes each data offset from the header length. Caught by the random-access test.
2. **Test expectations corrected, not code.** An all-gap region scores the flat-line error at the best shift, which is the minimum over ±40 ms windows, not the window's own spread. A partial-layout image has fewer than 16 regions, so it has fewer than 16 label rows.
3. **The first kill missed the engine.** In the crash test, `$!` was the PID of a wrapper shell, and the engine kept running until the real PID was killed. That second kill also produced the recovery case the restart then handled (ADR-024 consequence).

### Findings handed to later planes

- **Partial layouts on monitor photos (C3, D5).** 6 of 26 monitor photos matched a 1- or 2-row layout (`other`, 4 or 8 regions), and 3 more failed with `NO_LAYOUT`. In all, 9 of 26 monitor photos (35 %) yield no usable standard page. `other` regions are never labelled, so the calibrated guarantee does not cover them. The gate must flag every region of a non-standard result, and treat leads the result lacks as flagged.
- **D4 must call `codec.canonical(render(...))`** before scoring (ADR-026), and the bundle must record the codec version.
- **τ and window timing (Stage 1).** At τ = 0.1 mV, 31 % of labelled regions are bad, and the right-hand column is the worst. The full-dataset error review in Stage 1 should look at the shift-limit share and the column effect before τ is fixed.
- **Rotation (ADR-020)** is frequent in D1/06 and nearly always fatal there. Option (b), retrying with a 180° rotation, plus a 90° retry for `NO_LAYOUT`, now has a measured payoff.
- **Repair evaluation (E2)** must exclude Emory aVL/aVF (or Emory records entirely), using `truth_limb_dev_mv` from the index and diagnostics.
- **Mac runs use `--workers 1`.** Sweep K on the 5090 in Stage 0.

### Reproduce

```bash
.venv/bin/ecgqg fetch-dataset sample --records 36 --seed 1        # 36 more records (D0, D1, D2)
make build-all WORK=data/plane_b_real WORKERS=1 DEVICE=mps         # index, split, digitize-all, labels, shards
make check-plane-b WORK=data/plane_b_real                          # -> plane_b_report.json, label_examples.jpg
make variant-sheets WORK=data/plane_b_real                         # contact sheets behind configs/variants.yaml
```

## Plane C, C1: Trainer (2026-12-08)

**Verdict.** The C1 trainer is built and verified on the real plane-B shards. On the Mac it trains the design's pretrained ConvNeXt-Tiny with six input channels on MPS in bf16, and the inspector learns: validation Spearman ρ rises from 0.34 to 0.58, and AUROC at 0.1 mV from 0.69 to 0.84. The same code, with only the machine file changed, runs on the CPU, and the planned CUDA machines differ only by a machine file. `scripts/plane_c1_check.py` passes 11 of 11 checks, and the automated suite passes in full (155 tests in 145 s, 58 of them new).

Three limits apply:
- The real shard set is small (1,696 train regions from 16 records, 208 val regions from 2 records), so the ρ and AUROC figures show that the loop learns. They say nothing about how good the inspector will be.
- CUDA was not available, so the CUDA machine files are validated as configs but not run.
- Measured training throughput on the Mac is a third to a sixth of the compute plan's estimate (ADR-031, proposed). The Mac-sized plan therefore takes about 19 h, not 10–16 h.

### What was built

| Part | Module | Contents |
|---|---|---|
| Configs | `learn/config.py`, `configs/model*.yaml`, `configs/ablation_*.yaml`, `configs/smoke.yaml`, `configs/machine/*.yaml` | Strict model config (results) and machine config (speed), with `base:` inheritance (ADR-028). Model configs: the design defaults, the Mac plan, both ablations, and a smoke config. Machine files: `cuda` (5090), `cuda_12gb` (5070), `spark`, `mps`, `cpu` |
| Device profile | `learn/device.py` | The only module that names a device: device, autocast, grad scaler (fp16 only), memory format, RNG state, sync, cache flush, optional compile |
| Model | `learn/model.py` | `Inspector`: a timm backbone with a widened stem, the scalar head and the map head of section 6.4, normalisation inside the model (ADR-029). `inspector_loss` (Huber δ 0.5, map weight 0.5). `param_groups` (backbone/heads learning rates, no decay on 1-D parameters) |
| Data | `learn/data.py` | `ShardSplit` (manifest-checked random access by byte offset, refuses another split's manifest), `EpochSampler` (hard-case share, deterministic per seed and epoch, resumable mid-epoch), `augment` (section 6.7), `model_input` (shared with C2 and D4) |
| Metrics | `learn/metrics.py` | Spearman ρ, AUROC per τ (rank-based, ties averaged), the localisation hit rate, the share of bad regions per τ |
| Trainer | `learn/train.py`, `ecgqg train` | Gradient accumulation, clipping, warm-up + cosine schedule, validation every epoch, best-ρ selection, patience, time limit, atomic checkpoints every N minutes and at each epoch end, exact resume, a stop on a non-finite value. Writes `config.yaml`, `provenance.json`, `status.json`, `metrics_steps.csv`, `metrics_epochs.csv`, `tb/`, `checkpoints/{last,best}.pt` and `model.pt` |
| Tools | `scripts/c1_bench.py`, `scripts/plane_c1_check.py`, Makefile `train`, `train-ensemble`, `bench-train`, `check-plane-c1` | The Stage 0 throughput benchmark and the real-data guarantee check |

### How it was verified

1. **Unit and integration tests** (58 new, on the CPU with a 3.4 M-parameter ConvNeXt-Atto at 64 × 128, using shards built by B4 and B5 in the test):
   - configs: every shipped model × machine pair validates; misplaced keys are refused; the micro-batch rule holds; no learning module except `device.py` names a device;
   - model: the widened stem keeps the pretrained function when the overlays are empty; output shapes at 384 × 768, 320 × 640 and 64 × 128; the ResNet-34 fallback; loss values by hand; the parameter groups; the LR schedule;
   - data: hard share 30 % when the natural share is 10 %, and natural when it is 50 %; the sampler's order and mid-epoch restart; augmentation reproducible and never touching overlay values; translation fill; the same data stream with 0 and 2 loader workers;
   - metrics: AUROC against the pairwise definition with ties, ρ against scipy, the hit rate;
   - trainer: the run directory end to end; a crash mid-epoch then a resume gives bit-identical weights; a different micro-batch and worker count give the same weights to rounding; a NaN loss and an infinite gradient stop the run with exit 4 and keep the last good checkpoint; resume refuses another model config or seed and accepts another machine file; the time limit; early stopping; the CLI.
2. **Real run** in `data/plane_c_real/`. `configs/checks/c1_check.yaml` is `model_mac.yaml` (pretrained ConvNeXt-Tiny, 320 × 640, six channels) with 1,600-region epochs, at most 6, and 25 warm-up steps, on `data/plane_b_real/shards`. It ran on MPS (`mps.yaml`: bf16, micro-batch 8 × 8 accumulation), was **killed with SIGKILL** at step 16 of epoch 2, and was resumed with a different machine file. An uninterrupted run with the same config and seed is the reference.
3. **Cross-device runs.** The same model config ran for 10 optimiser steps with `cpu.yaml` (fp32), `mps.yaml` in fp32 and `mps.yaml` in bf16, and the trained `model.pt` was evaluated on the CPU and on MPS.
4. **`scripts/plane_c1_check.py`** re-derives every guarantee from the run directories and writes `data/plane_c_real/c1_report.json`.

### Guarantees and results

| Guarantee (design contract) | How checked | Result |
|---|---|---|
| Train one member from one config and one seed; the run directory holds the config copy, checkpoints, metric logs and final weights (section 3, C1) | Real run; unit test | **Met.** All files present; `model.pt` rebuilds the inspector from its own config, without the run directory |
| Model selection maximises validation Spearman ρ; AUROC per τ is reported (6.10) | Per-epoch CSV against `status.json` and `model.pt` | **Met.** ρ by epoch 0.336, **0.575**, 0.539, 0.505, 0.554. Epoch 1 kept; AUROC@0.05/0.1/0.2 at the best epoch 0.918/0.837/0.728 |
| At most 12 epochs or 3 h; early stop after 3 epochs without a ρ gain; keep the best checkpoint (6.6) | Real run (patience 3); unit tests for patience 2 and the time limit | **Met.** The real run stopped `early_stopped` after epoch 4, three epochs after its best. The time limit validates, saves and finishes with `time_limit` |
| A non-finite loss stops the run and keeps the last good checkpoint (section 3) | Unit tests: a NaN loss at step 4, an infinite gradient norm | **Met.** Exit 4, `status.json` `stopped_nonfinite` names the step, `last.pt` is the state after step 3 with finite weights, no `model.pt`. The gradient check was added because a bf16 overflow could otherwise reach the weights (ADR-030) |
| Any run resumes from its latest checkpoint; checkpoint every 30 min and at each epoch end (section 3) | SIGKILL on MPS between time-based checkpoints, resumed with another machine file; reference run | **Met, exactly.** It resumed at epoch 2, step 10 (the 30 s checkpoint). Global steps 1–125 with none lost or repeated. Final weights **identical bit for bit** to the uninterrupted run; every epoch's train loss and val ρ are equal |
| The code tested on the Mac is the code that runs on the RTX: only config differs (user requirement, ADR-019) | Static test; 25 config pairs; three machine files on one model config; one model on two devices | **Met.** No device branch outside `device.py`. The first 10 training steps' losses agree within 0.8 % (MPS fp32) and 1.3 % (MPS bf16) of the CPU's; at step 10: CPU 0.4232, MPS fp32 0.4240, MPS bf16 0.4217. The trained model's predictions: MPS fp32 vs CPU max diff 2.6e-6, so val ρ is identical (0.5753); MPS bf16 max diff 0.016 in log-error, rank correlation with the CPU's 0.9998 |
| Hard regions (> 0.1 mV) about 30 % of samples (6.6) | Unit test; real shards | **Met.** The real train shards are 28 % hard naturally, so sampling lifts them to 30 % |
| No flips, rotations or rescales; appearance augmentation on RGB only (6.7) | Unit test | **Met.** The overlay channels are bit-identical after appearance augmentation; translation moves all six channels together |
| Validation on the full val split every epoch (6.6) | Real run | **Met.** All 208 val regions every epoch, about 3 s on MPS |
| Provenance: shards, labels and device are named | `provenance.json` against the shard manifest | **Met.** Split hash, labels sha256, renderer and codec versions, device and dtype, timm and torch versions, code commit (`+dirty`: this run's code was not committed yet) |
| Resume with another model config or seed is refused | `ecgqg train --seed 1` into the seed-0 run; unit test | **Met.** Exit 3 with a message naming the problem |

### Real-data measurements

**Training throughput (full step: forward, loss, backward, clip, AdamW), `scripts/c1_bench.py` and the real run:**

| Backbone, size | Machine | regions/s | Peak memory |
|---|---|---|---|
| ConvNeXt-Tiny 384 × 768 | MPS bf16 / fp16 / fp32, micro-batch 16 | 13.1 / 13.0 / 6.0 | 8.0 / 7.8 / 13.1 GB |
| ConvNeXt-Tiny 320 × 640 | MPS bf16 / fp16 / fp32, micro-batch 16 | 19.3 / 19.0 / 9.7 | 5.6 / 5.6 / 8.8 GB |
| ConvNeXt-Tiny 320 × 640 | MPS bf16, micro-batch 8 / 32 | 21.1 / 17.1 | 3.5 / 10.2 GB |
| ConvNeXt-Tiny, channels_last | MPS bf16, micro-batch 16, 384 × 768 / 320 × 640 | 13.3 / 19.9 | as above |
| ConvNeXt-Tiny 320 × 640, real run with 5 loader workers | MPS bf16, micro-batch 8 | 20–21 | |
| ResNet-34 384 × 768 | MPS bf16, micro-batch 16 | 63.1 | 5.8 GB |
| ConvNeXt-Tiny 320 × 640 | CPU fp32 / bf16, micro-batch 8 | 0.64 / 0.09 | |

- **Precision.** bf16 and fp16 are equally fast on MPS, and fp32 is half as fast and uses 60 % more memory. `mps.yaml` uses bf16, which needs no loss scaling; fp16 would turn on the scaler. On the CPU, bf16 autocast is 7× slower than fp32, so `cpu.yaml` uses fp32.
- **The loader keeps up on the Mac.** One process decodes and augments about 150 regions/s; 5 workers sustain about 320 regions/s at 320 × 640 (measured over 20 s after a warm-up; see the readiness section), 15× what the GPU consumes. The real run matched the synthetic benchmark.
- **The bottleneck is ConvNeXt on MPS**, not the code: ResNet-34 runs 4.8× faster on the same GPU. One 60k-region epoch of the Mac plan takes about 48 min (ADR-031).

**Learning on the small real set (best epoch, val):** ρ 0.575, AUROC@0.1 mV 0.837. Localisation hit rate at 0.1 mV: 0.93; a randomly chosen slice of a bad val region is bad only 36 % of the time. The train loss kept falling (0.65 → 0.11) while val ρ peaked at epoch 1: with 16 training records the model overfits quickly. The best-ρ epoch also had the *largest* val loss (MAE 0.94 in log-error, against 0.44 at epoch 2). Its ranking is right but its absolute level is off. That is acceptable here, because selection is by ρ and calibration works on ranks (C3), but C2's raw log-error output should not be read as calibrated millivolts. The val split (2 records) is 71 % hard against 28 % in train, so the figures depend heavily on its composition.

### Problems found while building, and their fixes

- **A resume changed the dropout stream.** Each new `DataLoader` iterator draws its base seed from the global torch RNG, which also drives dropout. A run resumed after a checkpoint therefore drew different dropout masks, and its weights differed by up to 4.7e-4 from the uninterrupted run. Each loader now has its own generator, and the resume is exact (ADR-030).
- **The micro-batch was treated as a requirement, not a ceiling.** A machine with a larger micro-batch than a config's effective batch (the smoke config's 16 against `cuda.yaml`'s 32) was refused. The micro-batch is now `min(machine, batch)`.
- **A loss check on every micro-batch** synced the device eight times per step. It now runs once per optimiser step on the mean loss, before the weights change. A gradient-norm check was added for when no scaler is active.
- **`model.pt` could not be loaded safely**: `torch.__version__` is a `TorchVersion` object, which `weights_only` loading refuses. It is now stored as a string.

### Findings handed to later planes

- **C2 and D4:** call `learn.data.model_input()` after `codec.canonical` (ADR-026, ADR-029); the model normalises internally. bf16 inference on MPS moves the log-error by up to 0.016 against fp32. That confirms the compute plan's rule that calibration and runtime scores must come from the same device class and precision, so the bundle must record the machine's `amp_dtype` as well as the device class.
- **C3:** the raw output ranks well but is not calibrated in absolute terms (see above); calibrate on scores, as designed.
- **Before training on the Mac:** decide ADR-031 (keep ConvNeXt for about 19 h, switch to the ResNet-34 fallback, or shrink further). **On GPU day 1:** run `make bench-train MACHINE_CFG=configs/machine/cuda.yaml` first. The plan's 300 regions/s minimum at 384 × 768 is an estimate of the same kind as the Mac's, which missed by 3–6×.

### Reproduce

```bash
make test                                    # 155 tests, about 2.5 min
.venv/bin/python scripts/c1_bench.py --machine configs/machine/mps.yaml --out data/plane_c_real/bench_mps.json
# the real run, its kill and resume, the reference, and the cross-device steps:
C=configs/checks                             # c1_check.yaml reads data/plane_b_real/shards
.venv/bin/ecgqg train --config $C/c1_check.yaml --machine $C/mps_ckpt30s.yaml --seed 0 --out data/plane_c_real/run_mps
#   (kill -9 it during epoch 2, then run it again with --machine configs/machine/mps.yaml)
.venv/bin/ecgqg train --config $C/c1_check.yaml --machine configs/machine/mps.yaml --seed 0 --out data/plane_c_real/run_mps_ref
for m in cpu_log1 mps_fp32_log1 mps_bf16_log1; do  # stop each after 10 steps
  .venv/bin/ecgqg train --config $C/c1_check.yaml --machine $C/$m.yaml --seed 0 --out data/plane_c_real/xdev_$m; done
make check-plane-c1                          # -> data/plane_c_real/c1_report.json (11/11)
# a real ensemble member on the full shards:
make train MODEL_CFG=configs/model_mac.yaml SEED=0     # or configs/model.yaml on the 5090
```

## Readiness for the RTX 5090 (2026-12-08)

**Verdict.** On our side everything is ready for the build and training on the remote RTX 5090 (Linux). The blockers found in the readiness review are fixed, the upside-down-page decision (ADR-020) is implemented and verified on real pages, and what can only be measured on the 5090 is now one command per stage (`make preflight`, `preflight-digitizer`, `preflight-train`) with go/no-go criteria in `docs/runbook-rtx5090.md`. Nothing has been run on the remote machine.

### What the review found, and what was done

| Finding | Risk | Fix |
|---|---|---|
| Upside-down pages (ADR-020) undecided; the cache lock could not tell adapter behaviours apart | About 600 garbage pages in the full build, or a silently mixed cache after a later fix | 180° retry implemented (ADR-032); `ADAPTER_VERSION` 1.1 joins the cache lock; verified below |
| `make setup` installed only `.[dev]` | `ecgqg train` fails on `import timm` on a fresh machine | Setup installs the full lock |
| No version pins, no lock file | The 5090 resolves different numpy/OpenCV/timm/torch versions than those tested | `requirements/linux-cuda.txt` and `macos.txt`, identical versions; Linux adds PyTorch's CUDA 13.2 libraries (ADR-034) |
| The digitizer had never run on CUDA; float64 geometry on a GeForce card; the fallback was hard-coded to MPS | Slow digitization with no switch except a code edit on GPU day 1 | `--placement gpu|hybrid` (`make digitize-all PLACEMENT=`), separate device classes (ADR-033) |
| K digitizer workers on one GPU each keep their cached U-Net memory (about 17 GB peak on a large photo) | Out of memory on 32 GB with 2+ workers | Cached memory released after every U-Net call under the semaphore, and after every image (ADR-033) |
| `fetch_digitizer.sh` needs `shasum` (perl) | Fails on minimal Linux images | Uses `sha256sum` when present |
| The remote PC is shared (another Python job runs there), had 194 GB free on 2026-12-08, and has 30 GB of RAM | Another job on the GPU distorts timings or exhausts memory; with the 36 GB dataset archive kept, the build peaks at about 146 GB | Preflight warns about other GPU processes; the runbook deletes the archive after a verified extraction (about 110 GB in use) and forbids touching others' processes |
| The shard loader sustains about 320 regions/s with 5 workers on the Mac | Possibly too slow for a 5090 that needs 500–900 regions/s | `preflight-train` measures it on the remote; `loader_workers` and the new `loader_threads` machine settings are the levers |
| Unknowns only the 5090 can answer: sm_120 kernels, driver ≥ 580, float64 rate, digitizer and training throughput, best micro-batch, disk, network | A long job started on a wrong assumption (the Mac's throughput estimate missed by 3–6×, ADR-031) | `scripts/preflight.py`, three stages, each writing `data/preflight/<stage>.json` |

### ADR-032 verified on real pages

All 182 images of the plane-B sample were digitized again with adapter 1.1 (MPS, 1 worker, `data/plane_b_real/cache_v11`), labelled, and compared with the plane-B cache (adapter 1.0) by `scripts/adr032_check.py`.

| Check | Result |
|---|---|
| Pages not turned are unchanged | **169 of 169** pages done in both are **bit-identical** (straightened JPEG, regions, all 13 signals). One page that matched upside down in both orientations (D0_009380_07, a monitor photo) fell back to the pre-ADR-032 matching and is among them |
| Upside-down pages are found | 11 pages turned 180°: **8 of the 13 D1/06 phone photos**, the same 8 that plane B found rotated by eye, plus D0_002442_10 and two monitor photos |
| Turned pages are digitized better | All 9 turned pages labelled both times have a lower median region error. For example D0_002442_10: 0.258 → 0.041 mV; D1_000029_07: 0.137 → 0.031 mV; D1_000121_06: 0.304 → 0.123 mV |
| Garbage no longer becomes a label | D1_000339_06 (median r = 0.04 against the truth before, ADR-020) now matches a non-standard layout, so its 16 regions are unlabelled and the gate will flag them, rather than labelled as 0.14 mV errors |
| Failures unchanged | The same 3 images fail with `NO_LAYOUT` (monitor photos), before and after |
| Effect on the label set | 2,752 labelled regions (16 fewer); share above 0.1 mV 30.6 % → **27.7 %**; median 0.057 → 0.054 mV |
| Cost | A turned page takes two passes: median 17.6 s against about 8.7 s for an upright photo (MPS). Upright pages are not slower (test images, 1 worker: 1.93 s against 2.04 s before). The slowest page of any kind took 30.7 s, half the 60 s timeout |
| An old cache cannot be extended | `digitize-all` on the plane-B cache: `REFUSED … {'adapter_version': (None, '1.1')}` |

### Preflight tested on the Mac

- `preflight env --allow-non-linux`: 16 pass, 6 warn (not Linux, no CUDA, LightGBM's OpenMP runtime missing, dataset is a sample, uncommitted code, RAM), 0 fail. Packages match `requirements/macos.txt` (85 pins).
- A fresh `make setup`-style environment (`uv pip sync requirements/macos.txt` + editable install) imports everything and runs `ecgqg train --help`.
- `preflight train` on MPS (`c1_check.yaml`): step rates as in the C1 section (21 regions/s at 320 × 640, micro-batch 8; channels_last makes no difference). The loader measurement first reported 55 regions/s because it timed worker start-up. With a 15–30 s warm-up, 5 workers sustain **about 320 regions/s** at 320 × 640 (716 in a 2 s burst from pre-filled queues), 15× what the Mac GPU consumes. One process alone does about 150 regions/s, so the workers scale sub-linearly. For the 5090 (500–900 regions/s needed) this is the item to watch: `preflight-train` measures it with `cuda.yaml`'s 10 workers. The new machine setting `loader_threads` (OpenCV threads per worker) and `loader_workers` are the levers.
- `preflight digitizer` uses the same engine and adapter calls that `digitize-all` and the 182-image run above use; its CUDA placements can only run on the 5090.

### Still open (not blocking the build or member 0)

- ADR-031 (the Mac training plan) does not affect the 5090.
- LightGBM needs `libomp` on this Mac (`brew install libomp`) before E1/C3 run here.
- τ is reviewed at the Stage 1 exit, on the full error distribution, as planned.
- The scorer (C2), calibrator (C3), baselines (E1) and the rest are separate work. If the 5090 is available only for a limited time, C2 must exist before it is released.

### Reproduce

```bash
make test
.venv/bin/ecgqg digitize-all --index data/plane_b_real/index.parquet --splits data/plane_b_real/splits.json \
    --cache data/plane_b_real/cache_v11 --workers 1 --device mps
.venv/bin/ecgqg labels --cache data/plane_b_real/cache_v11 --index data/plane_b_real/index.parquet \
    --splits data/plane_b_real/splits.json --out data/plane_b_real/labels_v11.parquet
.venv/bin/python scripts/adr032_check.py --work data/plane_b_real     # -> adr032_report.json
.venv/bin/python scripts/preflight.py env --allow-non-linux
```

## Plane C, C3 and C4: Calibrator and bundle packager (2026-12-11)

**Verdict.** Plane C is complete: C1 trains, C2 scores, C3 calibrates and C4 packages.
- C3 calibrated the RTX ensemble scores (ens_v1, 30,912 calibration regions, 297 records) in 2 s on the Mac. All nine operating points received a threshold.
- On the held-out test split, which calibration never saw, every point keeps its promise:
  - the false-accept rate stays at or below α;
  - the error bound covers 90.8 % of regions, against the 90 % promised.
- C4 packaged the five members and the calibration as `data/bundles/v1-cuda`. The bundle loads by itself on the Mac, and its members reproduce the RTX scores to within 0.009 in log-error.
- The automated suite passes: 214 tests, 1 skipped, 38 of them new.

Two limits apply:
- The bundle is calibrated for the RTX: digitizer on CUDA with gpu placement, scorer on CUDA in bf16. A Mac run is a different device class. The Mac bundle (`v1-mps`) needs the overnight Mac calibration, which was **not run**, as decided.
- Nothing has been committed. The code is in the working tree for review.

### What was built

| Part | Module | Contents |
|---|---|---|
| Operating points | `configs/operating_points.yaml` | δ 0.10, α_b 0.10, `min_accept` 50, τ {0.05, 0.1, 0.2} × α {0.05, 0.10, 0.20}, headline τ 0.1 / α 0.10, strict seed |
| Calibrator | `learn/calibrate.py`, `ecgqg calibrate` | Percentile candidates, binomial p-values, the fixed-sequence walk, `accept_none`, the conformal q̂, the strict variant (one region per record) and its comparison, input checks, `calibration.json` and its report (ADR-041) |
| Bundle packager | `learn/bundle.py`, `ecgqg bundle` | Version and checksum checks, an atomic directory build, `runtime.yaml` with the device classes and precision, the manifest; `load_bundle()` with full verification; `device_mismatch()` for the runner (ADR-042) |
| Tests | `tests/test_learn_calibrate.py` (23), `tests/test_learn_bundle.py` (15) | The trained-ensemble fixture moved to `conftest.py`, shared with the C2 tests |

### How it was verified

1. **Unit tests against the definitions:**
   - the percentile grid, with ties and with too few units;
   - Learn-then-Test, against a literal transcription of section 7.2 (the binomial sum written out and the walk), on 5 random sets × 9 points;
   - q̂, against its rank definition;
   - the strict units: one per record, reproducible per seed;
   - the grid file's checks.
2. **The guarantee in simulation.** 400 calibration sets of 2,000 units where the true false-accept rate of a threshold λ is λ/2, at α = δ = 0.10. The chosen threshold's true rate exceeded α in **5.3 %** of sets, against the δ of 10 % allowed. Its median sat near the true limit. A fresh sample checked the conformal bound's coverage at 0.89–0.92.
3. **The chain C1 → C2 → C3 → C4** on the CPU with two tiny trained members:
   - the bundle, copied elsewhere, reproduces the calibration scores to 1e-5;
   - a changed byte in the calibration, runtime file or a member is refused at load;
   - each refusal of section 3 C4 is tested.
4. **Real data, on the Mac.** The RTX calib scores were calibrated and bundled. The thresholds were applied to the RTX test scores. The bundle's members were run on MPS over 512 test regions (35 s).

### Guarantees and results

| Guarantee (design contract) | How checked | Result |
|---|---|---|
| Threshold from Learn-then-Test; the loosest for which the guarantee is proven (3 C3, 7.2) | Literal transcription; simulation | **Met.** Identical thresholds, A and B on 45 cases. In simulation the rate exceeded α in 5.3 % of sets (≤ δ = 10 %) |
| A point where no threshold passes is `accept_none` (3 C3) | Unit tests; a 64-region file; the tiny chain (α 0.05) | **Met.** Threshold −∞, yield 0. It round-trips through the JSON |
| Error bound covers the true error with probability ≥ 0.90 (7.3) | Simulation; real test split | **Met.** 0.89–0.92 in simulation; **0.908** on the 30,864 test regions |
| Reads only the calibration split, verified against the split hash (3 C3) | Refusal tests (7 faults plus a record moved to test) | **Met.** Exit 2, nothing written |
| Strict variant reported beside the main one (7.1) | Report on real data | **Met.** Strict thresholds accept 95–102 % of what the main ones accept; none is much tighter, so the main file is bundled |
| A bundle is self-sufficient (3 C4) | Bundle copied and loaded; scores reproduced | **Met.** On the CPU to 1e-5; on MPS within 0.009 of the RTX scores |
| Refuses a digitizer, renderer or split mismatch between runs and calibration (3 C4) | Tests | **Met.** Also refused: another model, a calibration without a scorer report, a report of another file, members other than those scored, an existing output |
| Bundle manifest of hashes (4.6) | A changed byte in three files | **Met.** `sha256 mismatch` at load |

### Real-data results (RTX scores, ens_v1)

| Point | τ (mV) | α | Threshold u ≤ | Calib yield | Calib FAR | Test yield | Test FAR |
|---|---|---|---|---|---|---|---|
| tau0.05_alpha0.05 | 0.05 | 0.05 | −2.803 | 0.501 | 0.048 | 0.525 | 0.045 |
| tau0.05_alpha0.10 | 0.05 | 0.10 | −2.741 | 0.531 | 0.084 | 0.556 | 0.079 |
| tau0.05_alpha0.20 | 0.05 | 0.20 | −2.566 | 0.611 | 0.193 | 0.632 | 0.181 |
| tau0.10_alpha0.05 | 0.10 | 0.05 | −2.122 | 0.780 | 0.046 | 0.796 | 0.040 |
| **headline** | **0.10** | **0.10** | **−1.991** | **0.820** | **0.088** | **0.835** | **0.082** |
| tau0.10_alpha0.20 | 0.10 | 0.20 | −1.514 | 0.930 | 0.194 | 0.941 | 0.184 |
| tau0.20_alpha0.05 | 0.20 | 0.05 | −1.288 | 0.960 | 0.045 | 0.968 | 0.036 |
| tau0.20_alpha0.10 | 0.20 | 0.10 | 0.180 (all) | 1.000 | 0.083 | 1.000 | 0.067 |
| tau0.20_alpha0.20 | 0.20 | 0.20 | 0.180 (all) | 1.000 | 0.083 | 1.000 | 0.067 |

- **The headline.** The inspector accepts 82 % of lead regions and keeps the share of bad ones (error > 0.1 mV) among them at 8.8 %, against 25 % bad overall. It holds at 8.2 % on test.
- **τ = 0.2 at α ≥ 0.10 accepts everything.** Only 8.3 % of regions exceed 0.2 mV, which is already below α, so the gate adds nothing there.
- **The error bound.** q̂ = 1.113, so a region's bound is 1.11 × exp(u) − 0.01 mV. The median bound on test is 0.054 mV, against a median true error of 0.048 mV.
- **Device.** The bundle's members on MPS (bf16) against the RTX (bf16), on RTX-digitized test regions: max difference 0.0094 in log-error, mean 0.0008, Spearman 0.99999, and 0 of 512 headline decisions differ. The scorer's device barely moves the scores. The Mac calibration will measure the digitizer's.
- **Timing.** Calibration 2.2 s. Bundle 1.6 s for 546 MB. `load_bundle` 0.3 s.

### Problems found while building, and their fixes

- **The strict variant's error bound needs at least 9 units**, and the test fixtures have fewer records. A strict q̂ that cannot be computed no longer stops the main calibration; it only refuses `--units strict`.
- **The fixed sequence has a weak start.** The strictest candidate accepts only about `min_accept` units, and one failure there ends the walk: 12 % of the simulated sets ended `accept_none`. On the real data the first candidate accepts 320 regions and the problem does not arise, but it will for small sets (ADR-041).
- **The contract's interface names no prediction table for C4.** The calibration report now carries the scorer's device and member checksums, so `ecgqg bundle` keeps the contract's interface and still ties the weights to the calibrated scores (ADR-042).

### Findings handed to later planes

- **D1:** call `load_bundle()` once at start-up. Compare `device_mismatch()` with the machine (the scorer's `DeviceProfile` class and `amp_dtype`, the digitizer's `device_class(device, placement)`), and refuse to gate on a mismatch unless the user asks to run uncalibrated.
- **D5:** at an `accept_none` point, flag everything (its threshold is −∞ anyway). The bound is `q_hat × exp(u) − 0.01`.
- **The Mac bundle (overnight, when approved):**
  1. `digitize-all --device mps` on the 2,070 calib pages, already copied to `data/rtx/data/ecg-image-database/`;
  2. `labels`, then `shards --split calib`;
  3. `score` on MPS;
  4. `calibrate`;
  5. `bundle --digitizer-device mps --out data/bundles/v1-mps`.
- **E2:** C3 accepts baseline prediction tables too (no scorer report needed), so the baselines can be calibrated the same way for comparison.

### Reproduce

```bash
make test                                    # 214 passed, 1 skipped, about 3.5 min
cd data/rtx                                  # the RTX handover on the Mac
../../.venv/bin/ecgqg calibrate --pred data/build/predictions/calib_ens_v1.parquet \
    --labels data/build/labels.parquet --splits data/build/splits.json --out ../calibration/cuda/calibration.json
../../.venv/bin/ecgqg bundle --runs runs/ens_v1/seed{0,1,2,3,4} --calibration ../calibration/cuda/calibration.json \
    --digitizer-device cuda --out ../bundles/v1-cuda
```

## Plane D: Runtime plane (2026-12-11)

**Verdict.** Plane D is built, and the whole product runs end to end: a raw ECG page image goes in, and a package comes out with digitized signals, a per-lead accept/repaired/flagged decision from the learned inspector and the calibrated threshold, an error bound, suspect time spans, and an overlay image.
- **The run.** 14 files on the Mac (12 raw test-split pages, a PDF and a low-resolution image): 12 pages processed and 2 correctly rejected, in 99 s.
- **Against the ground truth:**
  - 6.2 % of accepted regions have an error above 0.1 mV;
  - every flagged region does;
  - the error bound covers 95.5 % of accepted regions.
- **Tests.** Every component was also checked on real data, and the automated suite passes: 233 tests, 1 skipped, 19 of them new.

Three limits apply:
- **The run is uncalibrated.** It used the RTX bundle `v1-cuda` on the Mac with `--allow-uncalibrated`, as decided, until the Mac calibration (`v1-mps`) runs overnight. The report says so on every page.
- **The end-to-end truth check is small:** 192 regions from 3 records. The 300-page component check below is the larger sample.
- **The repair rule needs a decision** (ADR-043): rebuilt leads are much less reliable than accepted ones.

Nothing is committed.

### What was built

| Component | Module | Contents |
|---|---|---|
| D1 Runner (with D3) | `runtime/runner.py`, `ecgqg run` | Bundle loaded once; device-class check, refused unless `--allow-uncalibrated`; folder walk; skip by content hash; `--overwrite`; one image never stops the run; a disk error does (exit 3) |
| D2 Intake | `runtime/intake.py` | JPEG/PNG/TIFF by their first bytes; `UNREADABLE`; `LOW_RESOLUTION` under 1000 px; content-hash image id |
| D4 Inspector | `runtime/inspector.py` | render → codec → model input (the calibration path); all regions in one batch per member; u, spread, error map; +∞ for a region that fails; worst tile for the rhythm lead |
| D5 Gate and repairer | `runtime/gate.py` | Threshold, bound, suspect spans, `accept_none`, non-standard layouts flagged; limb-lead repair through A4 with the bound ≤ τ rule |
| D6 Package writer and reporter | `runtime/package.py` | Atomic per-image package: `summary.json`, `signals.csv`, WFDB, `signals_digitizer.csv`, `overlay.png`, plus `inspection.json`; `run_report.json`, `run_report.md`, `run_info.json` |
| Tests | `tests/test_runtime.py` (19) | The trained and calibrated test chain moved to `conftest.py`, shared with the bundle tests |

### How each component was verified

| Component | Real-data check | Result |
|---|---|---|
| D2 | A real JPEG, the same page as TIFF, a 900 × 700 copy, a text file, a truncated JPEG, the dataset's PDF | Accepted, accepted, `LOW_RESOLUTION`, `UNREADABLE` ×3 |
| D4 | The runtime inspector (MPS, bf16) on 307 RTX-digitized **test** pages (4,912 regions), against the C2 scores (RTX) | Max difference 0.0094 in log-error, mean 0.0008; 1 headline decision of 4,912 differs; 0.96 s per page. On the CPU the test fixture matches C2 to 1e-5 |
| D5 gate | The same 4,912 regions against their true errors | Accepted 4,102 regions, **8.0 %** bad (α = 10 %); flagged 810, **99.6 %** bad |
| D5 repair | Every rebuildable flagged limb lead on 1,932 calibration pages against the truth (stored RTX scores, no model run) | 349 rebuildable, 47 applied (bound ≤ τ). Of those, 55 % really have error ≤ τ. The bound held in 82 %. Rebuilds improved the lead in 69 % of all cases (median error 0.150 → 0.133 mV) (ADR-043) |
| D6 | 5 real packages written and read back | CSV within 5e-6 mV, WFDB within 5e-4 mV (its 1 µV step), missing samples preserved exactly; all 7 files present |

Unit tests (19) cover:
- **D2:** the format rules.
- **D4:** the exact match with C2, a region that fails to render, the worst-tile rule.
- **D5:** the threshold edge (u equal to λ̂ is accepted), the bound and its floor, `accept_none`, non-standard layouts, suspect spans in seconds, a repair that recovers the true lead III, and a repair refused for its bound.
- **D6:** every file read back; a rejected package; a write that fails leaving nothing behind; overwrite.
- **D1:**
  - a folder with nested files, a page with no grid, a digitizer crash, a small image and a text file;
  - rerun skips;
  - `--overwrite`;
  - the device refusal and `--allow-uncalibrated`;
  - the CLI.

### End-to-end run on raw pages (Mac, MPS, bundle v1-cuda)

Input: `data/runtime_demo/in/`, with 6 scans and 6 phone photos of 3 test records, `D1_000121_01.pdf` and an 800 × 620 thumbnail. Output: `data/runtime_demo/out/`.

| Page | Result | Flagged leads | Digitize / inspect (s) |
|---|---|---|---|
| D1_000121_01.pdf | rejected `UNREADABLE` | | |
| photos/D1_000121_06 (turned 180°) | 6 accepted, 7 flagged | III, V1–V6 | 21.6 / 2.7 |
| photos/D1_000121_07 | 13 accepted | — | 9.7 / 2.6 |
| photos/D1_000800_06 (turned 180°) | 9 accepted, 4 flagged | V2, V3, V4, II-rhythm | 16.6 / 2.6 |
| photos/D1_000800_07 | 13 accepted | — | 5.1 / 1.4 |
| photos/D1_000861_06 (turned 180°) | 13 accepted | — | 8.1 / 2.0 |
| photos/D1_000861_07 | 13 accepted | — | 4.0 / 1.0 |
| scans/D1_000121_04 | 12 accepted, 1 flagged | V2 | 1.5 / 1.0 |
| scans/D1_000121_05 | 11 accepted, 2 flagged | I, III | 1.5 / 1.0 |
| scans/D1_000800_04, _05, D1_000861_04, _05 | 13, 12, 13, 13 accepted | V4 (D1_000800_05) | 1.4 / 1.0 |
| thumbnail_small.jpg | rejected `LOW_RESOLUTION` | | |

Each package was checked against the true recordings and against the RTX. Over 192 regions:

| Check | Result |
|---|---|
| Accepted regions (177): true error > 0.1 mV | **6.2 %** (median true error 0.035 mV) |
| Flagged regions (15): true error > 0.1 mV | **100 %** (median 0.175 mV) |
| Error bound covers the true error (accepted) | **95.5 %** |
| All regions above 0.1 mV, before gating | 13.5 % |
| Mac scores against RTX scores for the same pages | mean difference 0.004, max 0.078 in log-error; **0 of 192 decisions differ** |
| Mac digitizer against RTX digitizer | identical on 10 of 12 pages; 0.002 and 0.006 mV mean difference on the other two |

- **No lead was repaired in this run.** On scans/D1_000121_05, I and III were flagged in the first window, and the only accepted readings there are II and its rhythm tile. They measure the same lead, so I and III cannot be solved for (rank 1), as section 7.5 intends.
- **Throughput on the Mac.** About 2.5 s per scan and 5–25 s per photo, dominated by the digitizer (photos turned 180° take two passes). The inspector takes 1–2.7 s.
- **What the overlay shows.** Boxes are green (accepted), blue (repaired) or red (flagged), labelled with u, and suspect spans are shaded. Accepted leads also get light shading at their QRS complexes, where the error map predicts higher local error. This follows section 5.3 but is visually busy; showing spans only for flagged leads is a possible later change.

### Findings and open decisions

- **Repair rule (ADR-043): open decision.** Applied rebuilds are bad 45 % of the time, against 8 % for accepted leads. The options:
  - (a) keep the rule and report repaired leads separately;
  - (b) repair off by default;
  - (c) calibrate the repair cut-off on the calibration split.
- **The Mac calibration.** These 12 pages already show the Mac and the RTX agreeing closely: the digitizer was identical on 10 pages, and no decision differed. The overnight run will establish `v1-mps` properly and remove the uncalibrated warning.
- **E2 (evaluator)** is the remaining plane. It will replace the ad-hoc checks above with the section 8 results on the full test split.

### Reproduce

```bash
make test                                      # 233 passed, 1 skipped, about 3.5 min
.venv/bin/ecgqg run --input data/runtime_demo/in --output data/runtime_demo/out \
    --bundle data/bundles/v1-cuda --allow-uncalibrated        # on the Mac; on the RTX drop the flag
```

## Mac calibration: the v1-mps bundle (2026-12-12)

**Verdict.** The inspector is now calibrated for the Mac. On the Mac's own digitization and scores of a third of the calibration pages (591 pages, every one of the 297 records), the thresholds came out almost identical to the RTX calibration. Runs on the Mac with `data/bundles/v1-mps` are calibrated runs: no mismatch warning, and the false-accept guarantee applies. The subset size and its departure from section 7.1 are in ADR-044.

### What ran

| Step | Result | Mac time (work / elapsed) |
|---|---|---|
| Subset (`scripts/calib_subset.py --share 0.333`) | 591 pages: 260 photo, 242 scan, 89 other | seconds |
| Digitize (MPS, hybrid, 1 worker) | 587 done, 4 `NO_LAYOUT`: the same 4 that failed on the RTX | 34 min / 50 min (the Mac slept) |
| Labels | 8,848 ok regions (284 records); median 0.050 mV, 24.4 % above 0.1 mV | < 1 min |
| Shards | 8,848 samples, 1.6 GB | 1 min |
| Score (5 members, MPS bf16) | Spearman 0.984, AUROC@0.1 0.989 | 12 min / 33 min (the Mac slept) |
| Calibrate | 9 points, none `accept_none`, strict variant nowhere much tighter | 1 s |
| Bundle | `data/bundles/v1-mps`: scorer mps/bf16, digitizer mps (hybrid) | 2 s |

### The Mac calibration against the RTX calibration

| Point | Threshold u ≤ (RTX / Mac) | Calib yield (RTX / Mac) | Calib FAR (RTX / Mac) |
|---|---|---|---|
| tau0.05_alpha0.05 | −2.803 / −2.809 | 0.501 / 0.501 | 0.048 / 0.044 |
| tau0.05_alpha0.10 | −2.741 / −2.731 | 0.531 / 0.540 | 0.084 / 0.090 |
| tau0.05_alpha0.20 | −2.566 / −2.581 | 0.611 / 0.611 | 0.193 / 0.186 |
| tau0.10_alpha0.05 | −2.122 / −2.138 | 0.780 / 0.781 | 0.046 / 0.039 |
| **headline** | **−1.991 / −1.967** | **0.820 / 0.830** | **0.088 / 0.091** |
| tau0.10_alpha0.20 | −1.514 / −1.520 | 0.930 / 0.930 | 0.194 / 0.187 |
| tau0.20_alpha0.05 | −1.288 / −1.305 | 0.960 / 0.960 | 0.045 / 0.043 |
| tau0.20_alpha0.10, 0.20 | 0.180 / 0.130 (all) | 1.000 / 1.000 | 0.083 / 0.081 |

The error-bound factor q̂ is 1.1132 (RTX) and 1.1129 (Mac).

### End to end on the held-out test pages

The same 14 input files as the plane D run (`data/runtime_demo/in`), now with `--bundle data/bundles/v1-mps` and no override. Output in `data/runtime_demo/out_mps/`.

| | v1-cuda (uncalibrated on the Mac) | **v1-mps (calibrated)** |
|---|---|---|
| Pages processed / rejected | 12 / 2 | 12 / 2 |
| Accepted regions; bad among them | 177; 6.2 % | 178; **6.7 %** |
| Flagged regions; truly bad | 15; 100 % | 14; **100 %** |
| Bound covers the true error | 95.5 % | **95.5 %** |
| Run time, 14 files | 99 s | 69 s |

The one difference is one more region accepted on `photos/D1_000121_06`, because the Mac threshold is slightly looser. Only 3 test records have raw pages on the Mac, so this is a sanity check, not a measurement. A held-out check of a few hundred pages needs test pages copied from the RTX machine.

### Code changes made for this run (committed one by one)

- `04599c0` **fix(score):** the scorer refused shards from a new label table of the same split, which every device calibration produces. Now the split hash, digitizer commit and renderer version must match, and the label table is only recorded. New test.
- `1c4ba26` **feat(scripts):** `calib_subset.py` and `device_calibration.sh`, the latter running under `caffeinate` after the Mac slept mid-run.

### Reproduce

```bash
.venv/bin/python scripts/calib_subset.py --work data/rtx/data/build --dataset data/rtx/data/ecg-image-database \
    --share 0.333 --out data/calib_mps
scripts/device_calibration.sh --work data/calib_mps --device mps --runs data/rtx/runs/ens_v1 --bundle data/bundles/v1-mps
.venv/bin/ecgqg run --input data/runtime_demo/in --output data/runtime_demo/out_mps --bundle data/bundles/v1-mps
```

## Plane E, E2: Evaluator (2026-12-12)

**Verdict.** Plane E is complete, and with it all five planes. `ecgqg evaluate` produces every result of section 8 from the test split alone. `scripts/evaluate_all.sh` regenerates all of them with one command in 1.5 min on the Mac's CPU. A clean checkout of commit `0576ca3` reproduced every number, table and figure byte for byte (same digest `24c19a17…`).

**All four success criteria of section 1 are met:**

| Criterion | Measured on 30,864 test regions (1,929 pages, 297 held-out records) | Verdict |
|---|---|---|
| 1. The guarantee holds at the headline point (τ 0.1 mV, α 0.10, δ 0.10) | Realised false-accept rate **0.082** (90 % record bootstrap 0.077–0.087) | **Met** |
| 2. The learned inspector accepts more than both baselines under the same calibration | Yield **0.835** against 0.696 (baseline 1) and 0 (baseline 2, `accept_none`) | **Met** |
| 3. `ecgqg run` processes a folder end to end from the bundle alone | Both demo runs: 14 of 14 inputs packaged (12 processed, 2 rejected with a reason), every package file present; the `v1-mps` run is calibrated | **Met**, on the Mac that built the bundle, not a fresh machine |
| 4. Every number and figure regenerates from stored artifacts with one script | Clean clone + `scripts/evaluate_all.sh`: identical digest of metrics and tables, identical figure bytes | **Met** |

The test split's ground truth was not on the Mac. Its 594 truth files (36 MB) were fetched from Kaggle, and the test labels were rebuilt here from the RTX cache. They match the RTX labels exactly (largest difference 0 mV in error, 9e-16 in the log map), so the label builder reproduces across machines.

### What was built

| Part | Module | Contents |
|---|---|---|
| Evaluator | `eval/evaluate.py`, `ecgqg evaluate` | Input checks and refusals; guarantee and yield at every point (main and strict thresholds) with a record-level bootstrap; breakdown; ranking and detection; localisation; bound coverage; error anatomy; digitizer quality before and after gating; repair true error; Stage 4 consistency; runtime; success criteria; `metrics.json`, `tables/*.csv`, `digest.txt` (ADR-045) |
| Figure scripts | `eval/figures.py` | Figures 1–6 of section 8.2; palette validated for colour-vision deficiency; deterministic PNG bytes |
| Report | `eval/report.py` | `results/report.md` |
| One command | `scripts/evaluate_all.sh` | Single-member tables → calibrate all six scorers on `configs/eval_grid.yaml` → check against the bundle → check the relabelled test split → evaluate |
| Helpers | `scripts/fetch_truth.py`, `scripts/member_tables.py` | One split's truth from Kaggle plus a relabel work folder; member-k tables cut from the stored ensemble tables |
| Tests | `tests/test_eval_evaluate.py` (8) | Hand computation of the headline numbers, Spearman, intervals, groups; byte-identical reruns; refusals; bootstrap; anatomy rules |

Output: `data/eval/results/` (git-ignored, like all data). Inputs: the RTX handover `data/rtx/data/build`, the relabelled test split `data/eval_test`, the bundles, and the two `ecgqg run` demo outputs.

### How it was verified

| Guarantee (design contract) | How checked | Result |
|---|---|---|
| Every result regenerates with one command (3 E2) | Clean clone of `0576ca3`, the same command, digests compared | **Met.** Identical digest; all 9 figure files identical |
| Reads only the test split and refuses any other (3 E2) | Tests: a calib row in a test table, a missing region, another split hash, a calibrated scorer with no test table | **Met.** Exit 2, nothing written |
| Deterministic (section 10) | Two runs in tests and three real runs | **Met.** Same digest every time |
| Baselines and model treated identically (E1) | All six scorers through the same `ecgqg calibrate` and the same code | **Met** |
| The evaluation calibration is the bundled one | The release grid's 9 points recomputed on the evaluation grid | **Met.** Thresholds, q̂ and calibration yield/FAR identical to `v1-cuda` |
| Runtime statuses match the evaluator's gate decisions (Stage 4 exit) | All 12 processed demo pages of both runs, per lead | **Met.** 156 of 156 leads per run (312 of 312) |
| Numbers match hand computation | Unit test recomputes accepted count, FAR and Spearman from the raw tables | **Met** |

The full suite passes: 242 tests, 1 skipped (8 new).

### Results (section 8.1), test split, ens_v1 with the RTX scores

**Guarantee and yield at α = 0.10, across tolerances (Figure 1):**

| τ (mV) | Learned inspector: yield / FAR | Baseline 1: yield / FAR | Baseline 2 |
|---|---|---|---|
| 0.03 | 0.332 / 0.083 | 0.134 / 0.088 | accepts nothing |
| 0.05 | 0.556 / 0.079 | 0.260 / 0.080 | accepts nothing |
| 0.07 | 0.702 / 0.084 | 0.440 / 0.092 | accepts nothing |
| **0.10** | **0.835 / 0.082** | 0.696 / 0.095 | accepts nothing |
| 0.15 | 0.959 / 0.087 | 0.931 / 0.083 | accepts nothing |
| 0.20 | 1.000 / 0.067 (no gating needed) | 1.000 / 0.067 | 0.991 / 0.066 |

- **The guarantee.** It held at all 21 points of every scorer's main calibration: realised FAR ≤ α everywhere (Figure 2). Only 1 of 126 strict-variant cases went over: the single member at τ 0.05 / α 0.10, FAR 0.103 (0.098–0.109). The strict variant calibrates on 297 units, and δ = 10 % allows such misses.
- **The learned inspector's advantage is largest at tight tolerances.** At τ = 0.05 it accepts 2.1 times what baseline 1 does, at the same guarantee.
- **Baseline 2 (render and compare) does not rank errors at all:** Spearman −0.099, AUROC@0.1 0.51. Learn-then-Test therefore finds no passing threshold at any τ ≤ 0.15. Learning, not the overlay idea alone, makes the gate work.
- **The strict calibration** (one region per record) accepts 0.820 at the headline point, with FAR 0.066. It is not much tighter, so the main calibration stays in the bundle.

**Breakdown at the headline point (Figure 3).** The guarantee is marginal, and four of 13 groups go over α:

| Group | Regions | Bad share | Yield | FAR (90 % interval) |
|---|---|---|---|---|
| rotation (tag) | 6,976 | 0.336 | 0.761 | **0.127** (0.118–0.138) |
| mould (tag) | 6,864 | 0.328 | 0.764 | **0.122** (0.110–0.134) |
| grayscale (tag) | 6,944 | 0.263 | 0.817 | 0.101 (0.092–0.109) |
| scan | 13,888 | 0.269 | 0.811 | 0.100 (0.093–0.108) |
| photo | 12,320 | 0.264 | 0.811 | 0.094 (0.088–0.101) |
| other (generated) | 4,656 | 0.042 | 0.967 | 0.010 |

The hardest groups, rotated and mould-damaged pages, take up the rate that the easy generated pages leave unused. Baseline 1 is worse on them: 0.185 on rotation and 0.152 on mould. A per-group guarantee would need per-group calibration (a later decision).

**Ranking, detection, localisation and the error bound:**

| Scorer | Spearman ρ | AUROC@0.05 / 0.1 / 0.2 | Headline yield |
|---|---|---|---|
| **Ensemble ens_v1** | **0.987** | 0.993 / 0.995 / 0.996 | 0.835 |
| Single member (seed 0) | 0.985 | 0.992 / 0.994 / 0.996 | 0.835 |
| Ablation: no grid channel | 0.984 | 0.991 / 0.994 / 0.995 | 0.836 |
| Ablation: image only | 0.971 | 0.985 / 0.987 / 0.987 | 0.834 |
| Baseline 1 | 0.761 | 0.860 / 0.864 / 0.919 | 0.696 |
| Baseline 2 | −0.099 | 0.452 / 0.507 / 0.590 | 0 |

- **The ablations differ in ranking, not in yield (Figure 5).** The ensemble, the single member, the image-only and the no-grid models accept within 0.002 of each other at every τ ≥ 0.05; at τ 0.03 the ensemble leads, 0.332 against 0.315–0.324. Redrawing the digitizer's interpretation (channels 3–5) improves ranking from 0.971 to 0.987, but the accept decision at the guarantee depends on ranking near the threshold, where all four models are equally good. Neither the ensemble nor the overlays buy yield here.
- **The no-grid ablation on gain-off regions** (25,468 regions with best-fit gain off by more than 5 %) has ρ 0.983 against 0.987 for the full model. The grid channel adds little even where grid errors would show.
- **Localisation.** Among regions above 0.1 mV, the map head's worst slice is truly bad in **98.6 %** of cases; a random slice is bad in 24.5 %. The figure is 99.6 % at 0.05 mV and 98.1 % at 0.2 mV.
- **The error bound** covers **90.8 %** of all test regions (90.9 % of accepted), against the 90 % promised. The median bound of an accepted region is 0.045 mV, against a median true error of 0.039 mV.
- **Figure 6.** Predicted and true log-error lie along the diagonal, with the threshold u ≤ −1.991 separating the bulk below 0.1 mV.

**Error anatomy (bad regions, e > 0.1 mV, 7,181):**

| Grouping | Scale | Timing | Shape |
|---|---|---|---|
| Contract (8.1): gain off > 5 %, else shift at 40 ms, else shape | 7,093 (98.8 %), 71 % flagged | 14, 57 % flagged | 74, 50 % flagged |
| Shape-checked: scale only if Pearson r ≥ 0.9 | 515 (7 %), **45 %** flagged | 2,047 (29 %), **80 %** flagged | 4,619 (64 %), 69 % flagged |

- **The contract's rule calls almost every bad region a scale error.** A least-squares gain shrinks whenever the shape is wrong, so that grouping says little. The shape-checked grouping is the informative one.
- **Pure amplitude errors are the model's weak spot.** It catches 45 % of them, against 91 % for baseline 1, which flags far more overall.
- **Missed bad regions are near the line.** Their median true error is 0.113 mV, barely above τ. The 8.2 % of accepted regions that are bad are not gross failures.

**Digitizer quality before and after gating (headline point):**

| Regions | n | SNR median (dB) | SNR p10 (dB) | Pearson r median | Share r < 0.9 |
|---|---|---|---|---|---|
| All test regions | 30,864 | 8.5 | 0.6 | 0.928 | 42.6 % |
| Accepted by ens_v1 | 25,756 | **10.0** | 2.3 | **0.949** | 32.5 % |
| Flagged by ens_v1 | 5,108 | 1.2 | −1.7 | 0.591 | 94.3 % |
| Accepted by baseline 1 | 21,469 | 9.7 | 1.3 | 0.946 | 35.8 % |

SNR is 20 log10(truth spread / error), both offset-free at the best shift.

**Limb-lead repair (headline point, test pages, stored RTX scores):**

| Rebuilds | Leads | Median true error | Share ≤ τ | Bound holds | Digitizer's own error (median) | Rebuild better than digitizer |
|---|---|---|---|---|---|---|
| All rebuildable flagged limb leads | 262 | 0.136 mV | 22 % | 90 % | 0.148 mV | 68 % |
| **Applied** (bound ≤ τ) | **35** | **0.061 mV** | **71 %** | 57 % | 0.164 mV | 77 % |
| Not applied | 227 | 0.139 mV | 14 % | 95 % | 0.147 mV | 67 % |

Of 623 flagged limb-lead regions on the test pages, 35 were repaired, 20 of them aVR. The bound ≤ τ rule does select the good rebuilds: 71 % within τ, against 14 % for the rejected ones. Their median error falls from 0.164 to 0.061 mV. But at 29 % bad, repaired leads are still much less reliable than accepted ones (8.2 %), and their bound held only 57 % of the time (it is a triangle-inequality bound over bounds that each hold 90 % on average). This is the measurement for the open repair decision (ADR-043), now on the full test split: 71 % good here, against 55 % on the calibration pages before.

**Runtime (seconds per page):**

| Stage | Machine | Median | p90 |
|---|---|---|---|
| Digitizer | RTX 5090, gpu placement, 2 workers sharing the GPU (2,046 test pages) | 1.68 | 3.31 |
| Inspector, batched scoring | RTX 5090, bf16 (733 regions/s) | 0.022 | — |
| Digitizer | Mac MPS, hybrid (`ecgqg run`, 12 pages) | 2.46 | 8.07 |
| Inspector, one page | Mac MPS, bf16 | 1.16 | 1.80 |
| Whole page | Mac MPS (`ecgqg run`, v1-mps) | 3.64 | 9.76 |

### Figures (section 8.2)

All six are in `data/eval/results/figures/`, each with its numbers in `tables/`:
1. `fig1_yield_vs_tau.png`: yield against τ at α 0.10.
2. `fig2_far_realised_vs_target.png`: realised against target FAR, one panel per scorer, with intervals.
3. `fig3_breakdown.png`: yield and FAR per acquisition type and artifact tag.
4. `fig4_overlays.png`: an accepted scan, a page with one flagged chest lead and its suspect spans, and a page with aVR rebuilt from aVF and  the rhythm strip (0.219 → 0.031 mV).
5. `fig5_ablations.png`: Spearman and headline yield for every scorer.
6. `fig6_pred_vs_true.png`: predicted against true log-error.

The Figure 4 pages are chosen by a fixed rule (ADR-045), not by hand.

### Problems found while building, and their fixes

- **Baseline 2 scores some regions +∞** (62 test and 77 calibration regions with no ink near the trace). These are legal and rank last. A Spearman guard that used `np.std` turned them into a NaN warning, so it now checks for distinct values.
- **The contract's anatomy rule** puts 98.8 % of bad regions in "scale". A shape-checked grouping is reported beside it (ADR-045).
- **The Kaggle download hit one read timeout.** The fetch script skips complete files, so rerunning finished it.
- **Environment drift, fixed.** A `uv run` at the start of the session synced the venv to a new `uv.lock` and upgraded five packages beyond the ADR-034 pins: boto3, botocore, filelock, idna and wfdb 6.1.0 → 6.3.0. The pins were restored with `uv pip sync requirements/macos.txt`, the lock file deleted, and the test labels rebuilt under the pinned wfdb. Before and after, they match the RTX labels exactly. Use `.venv/bin/...`, not `uv run`, in this repository.

### Findings and open decisions

- **Repair rule (ADR-043), still an open decision**, now with test-split numbers: applied rebuilds are 71 % within τ, against 92 % for accepted leads, and their bound holds 57 % of the time. Options:
  - (a) keep the rule and report repaired leads separately;
  - (b) repair off by default;
  - (c) calibrate the repair cut-off on the calibration split.
  - The data favours (a) or (c), not repair as an equal of acceptance.
- **Per-group guarantee.** Rotated and mould-damaged pages exceed α (0.127, 0.122). If the product must promise α per page type, calibrate per acquisition type or artifact tag; with ~300 records a group, that is feasible for the larger groups.
- **The ensemble and the overlay channels do not raise yield** at the guaranteed rate, only ranking. A single member reaches the same yield and guarantee at a fifth of the inspector cost. That is worth knowing before any retraining.
- **Criterion 3 on a fresh machine** has not been tried. A fresh clone plus `make setup` plus `ecgqg run` with only the bundle would close it.

### Reproduce

```bash
# once: the test split's ground truth, and its labels rebuilt from the RTX cache (1 min)
.venv/bin/python scripts/fetch_truth.py --work data/rtx/data/build --split test \
    --dataset data/rtx/data/ecg-image-database --out data/eval_test
.venv/bin/ecgqg labels --cache data/rtx/data/build/cache --index data/eval_test/index.parquet \
    --splits data/eval_test/splits.json --out data/eval_test/labels.parquet --workers 6
# every result, figure and table (1.5 min) -> data/eval/results/
scripts/evaluate_all.sh
make test                                     # 242 passed, 1 skipped
```

## Release format: safetensors bundles, self-describing runtime.yaml, demo check (2026-12-13)

ADR-046. This prepares the bundles for public download.

### What was built

- **Bundle schema 1.1.** Members are `.safetensors`. `runtime.yaml` has a `model` section (architecture, input, normalisation, outputs, ensemble rule), and `load_bundle` rebuilds the members from it alone (`src/ecgqg/learn/bundle.py`).
- **`ecgqg bundle-convert`** rewrites a schema 1.0 bundle. It produced `data/bundles/v1.1-cuda` and `data/bundles/v1.1-mps` from `v1-cuda` and `v1-mps`, which are kept.
- **`demo/`**: five inputs and `expected/v1.1-mps.json`. `make demo` runs and checks them (`scripts/demo_check.py`).
- **`tests/test_release_pins.py`**: the fetch script and the adapter pin the same digitizer commit and weights, and every inference package is pinned in both locks.
- **`evidence/`** (`scripts/collect_evidence.py`): run reports, evaluation, training curves, bundle metadata and telemetry, about 8 MB. It is git-tracked, with private paths removed.

### How it was verified

- **Conversion is exact.** For each of the 5 members × 2 bundles, every tensor read back from safetensors equals the `.pt` tensor (`torch.equal`). `calibration.json` and its report are byte-identical. The two v1.1 bundles share the same five member hashes, as the v1 bundles did.
- **Same behaviour end to end.** `ecgqg run` with `v1.1-mps` on the 5 demo inputs (53 s on the M5 Pro) gives the same statuses, the same decisions for all 65 leads, and the same u for every lead as the `v1-mps` run of 2026-12-11, compared at zero tolerance.
- **The checker separates the cases.** `demo_check.py check` on that run prints MATCH. On the old uncalibrated `v1-cuda` run it reports the other bundle, and marks lead III of `photos/D1_000121_06` as borderline: u −1.9875 sits between the two bundles' thresholds, −1.9906 and −1.9672.
- **Full suite:** `make test` gives 271 passed, 1 skipped (was 242 passed, 1 skipped; the 29 new tests are the release-format and pin tests).
- **Refusals are tested.** Load refuses schema 1.0 bundles (naming the conversion command), changed normalisation, another ensemble rule and a missing model section. A wrong architecture fails when the weights are loaded.

### Open

- `demo/expected/v1.1-cuda.json`: one `make demo BUNDLE=data/bundles/v1.1-cuda` on the RTX 5090, then `scripts/demo_check.py record`.
- **Hosting the bundles.** A Hugging Face model repository is proposed. Before publishing, check the licences: the digitizer (CC BY-SA 4.0), ECG-Image-Database (also for the demo images), and the pretrained ConvNeXt weights.
