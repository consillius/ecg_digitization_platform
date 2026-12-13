# Architecture decision records

Each record states a technical decision taken while building the platform, why it was taken, and what it costs. Records refer to the design contract (`docs/Paper ECG Digitization Platform with Learned Error Inspection — Design Contract.md`) by section and service id. Records are append-only: a later decision that changes an earlier one is a new record that names the one it replaces.

Status values: **accepted** (in force), **superseded** (replaced by a later record).

---

## Plane A: shared core (2026-12-06)

### ADR-001. The repository root is the `ecgqg/` project root

**Status:** accepted.

**Context.** Section 10 lays out the code under an `ecgqg/` directory holding `pyproject.toml`, `configs/`, `vendor/`, `src/ecgqg/` and `tests/`. The git repository already exists as `ecg_digitilization/`, with the design documents in `docs/`.

**Decision.** The repository root plays the role of `ecgqg/`. `pyproject.toml`, `Makefile`, `configs/`, `vendor/`, `src/ecgqg/…`, `tests/`, `scripts/` and `data/` sit at the root. `adr.md` and `results.md` also live at the root. The service-to-module mapping follows section 10 exactly: A1 is `src/ecgqg/contracts/`, A2 is `core/adapter.py`, A3 is `core/renderer.py` and A4 is `core/lead_algebra.py`.

**Consequences.** There is no extra nesting level. Paths in the design contract read as relative to the repository root.

### ADR-002. The digitizer is pinned by a fetch script, not a git submodule

**Status:** accepted.

**Context.** Section 10 asks for `vendor/open_ecg_digitizer/` to be a git submodule of a pinned fork. Adding a submodule was refused by this environment's permission policy. A fork would also need a GitHub repository under the user's account. The upstream weights are stored in Git LFS, and `git-lfs` is not installed.

**Decision.** `scripts/fetch_digitizer.sh` clones upstream Open-ECG-Digitizer and checks out commit `345f44e3f94769be6c7eef43d30ec71a887d5fca` (v1.9.4, 2026-11-25) into `vendor/open_ecg_digitizer/`. The script refuses to continue if that clone has local modifications. It downloads the two weight files from GitHub's LFS media endpoint into `vendor/digitizer_weights/`, then checks each file's sha256 and size against the LFS pointer at the pinned commit. `vendor/` is git-ignored. Whenever the adapter loads, it checks the clone's HEAD commit and both weight hashes, and refuses to start on any mismatch.

**Consequences.** The pin is as strict as a submodule's: a fixed commit plus content hashes for the weights. A fresh checkout runs `make vendor` (or `make setup`). No source file of the digitizer is modified (see ADR-003), so a fork is unnecessary. The weight hashes are the values the bundle manifest will record (`digitizer_weights_sha256`, section 4.6).

### ADR-003. Read-only hooks are wrappers installed by the adapter, not patches to the vendored source

**Status:** accepted.

**Context.** Section 3 (A2) asks for read-only hooks where the digitizer computes each value. Most of what the contract needs is already in the digitizer's output dictionary: the straightened image, the trace and grid probability maps, the grid scale, the per-row lines and the layout name. Five quantities are computed internally and then discarded:

- the column offset that `SignalExtractor.preprocess_lines` crops off;
- the merged, top-to-bottom row order;
- each row's baseline, which is its nanmean;
- the column span `[first, last]` that `LeadIdentifier.normalize` resamples to 5000 samples;
- the raw result of `_match_layout`, taken before it falls back to the first layout.

**Decision.** The adapter wraps five bound methods on its own instances: `SignalExtractor.preprocess_lines`, `LeadIdentifier._merge_nonoverlapping_lines`, `.normalize`, `._match_layout` and `.detect_leads`. Each wrapper records the value exactly as the wrapped method computes it (the same expressions on the same tensors), calls the original, and returns the original's output unchanged. The vendored files stay byte-identical to upstream.

**Consequences.** The hooks rely on private method names at the pinned commit. Upgrading the digitizer means re-checking them, and the tests catch drift: a missing hook value raises `DIGITIZER_ERROR`, and the trace-on-ink checks fail. The contract rule "never modifies the digitizer's signals" holds by construction.

### ADR-004. The straightened image is passed through JPEG once, and its exact bytes travel with it

**Status:** accepted.

**Context.** Section 3 (A3) promises byte-identical renderer output at build time and at run time. Section 3 (B3) caches the straightened image as `straightened.jpg`. If the build plane rendered from a decoded cache JPEG while the runtime rendered from the in-memory array, the two inputs would differ and the guarantee would be broken. Storing the image losslessly would cost about 5–10× more disk across 35,595 images.

**Decision.** The adapter encodes the straightened image to JPEG once (quality 95) and keeps the decoded array as `DigitizerResult.straightened`, so the runtime path sees exactly the pixels the cache holds. The exact JPEG bytes are carried privately on the result. `save_digitizer_result` writes those bytes rather than re-encoding them, so any number of cache round trips is lossless. Tests cover a double round trip with byte-identical JPEGs.

**Consequences.** The renderer sees one mild compression step relative to the digitizer's internal image. Both planes see the same step, so the model and the calibration are unaffected.

### ADR-005. Contract amendment: `DigitizerResult.grid_origin`

**Status:** accepted.

**Context.** Channel 4 of the lead input draws "the digitizer's grid" so that it lies on the printed grid when the digitizer is right (section 6.3). The digitizer's `PixelSizeFinder` estimates only the grid pitch (mm per pixel, from autocorrelation). It never estimates where the lines are, so section 4.1's `px_per_mm` alone cannot place a single line.

**Decision.** `DigitizerResult` (schema 1.0) gains `grid_origin: (column, row)`, the straightened position of one 5 mm grid crossing. The adapter derives it from the digitizer's own outputs and lists it under `derived_fields`. The 1 mm phase is the one that maximises the digitizer's grid-probability map along lines spaced by its pitch. The 5 mm phase is then chosen among the five 1 mm phases as the one whose lines carry the most grid probability within ±1 px (ADR-016). The pitch is always the digitizer's own, so a wrong pitch still shows as drift between drawn and printed lines inside a crop. That drift is the scale-error signal the grid channel exists for.

**Consequences.** This is a field addition in `docs/contracts.py` terms, made before any artifact existed, so the schema stays at 1.0. The rule that changing a field means bumping the version applies from now on.

### ADR-006. The digitizer configuration is pinned in code

**Status:** accepted.

**Context.** The digitizer is driven by YAML configs with relative paths. ECG-Image-Database pages are printed in the PhysioNet Challenge 2024 style, and upstream ships `inference_wrapper_george-moody-2024.yml` and `lead_layouts_george-moody-2024.yml` for exactly that.

**Decision.** `ecgqg.core.adapter._digitizer_config` reproduces that upstream config with absolute paths and two changes. `target_num_samples = 5000` gives 10 s at 500 Hz, the contract's `fs`. The device is the adapter's. Wrapper settings stay as upstream: `resample_size 3000`, `rotate_on_resample`, no dewarping, seed 42. The contract's standard layout is the digitizer's `3x4+1R` matched with at least four rows. Any other match is `other`.

**Consequences.** The configuration is versioned together with the pinned commit, and the runtime needs no config file from the digitizer tree. Changing it changes digitizer outputs, so it is a new digitizer version for provenance purposes.

### ADR-007. Provenance: `code_commit` is recorded on every artifact but enforced only on request

**Status:** accepted.

**Context.** Section 10 says every artifact records schema version, digitizer commit, renderer version, split hash and code commit, and that loaders refuse a mismatch. The code commit changes with every commit. Enforcing it everywhere would invalidate every cached artifact on any edit, including edits to documentation.

**Decision.** `Provenance` carries all four non-schema values. Every parquet table stores them in its metadata. `check_provenance` compares only the fields the caller sets in `expect`: digitizer commit, renderer version and split hash in normal use, plus code commit where a caller explicitly asks for it. Schema versions are checked by every loader.

**Consequences.** The guarantee stays tied to the calibrated system (digitizer, renderer, split), and the code commit stays auditable.

### ADR-008. On Apple silicon, only the two U-Nets run on MPS; the MPS cache is emptied after every image

**Status:** accepted.

**Context.** The development machine is an Apple M5 Pro with 24 GB of unified memory and no CUDA. On CPU, segmentation takes 63 s per image, above the 60 s timeout. On MPS the full pipeline crashes, because the digitizer's cropper casts to float64, which MPS does not support. With MPS, the caching allocator grew to 23 GB after four pages and the machine started swapping, so per-image time rose from 5 s to 80 s. One run hung inside a Metal command-buffer submit.

**Decision.** With `device="mps"` the digitizer pipeline runs on CPU, and the segmentation U-Net and the lead-name U-Net are wrapped to run on MPS, taking and returning CPU float32 tensors. This changes where they run, not what they compute. After every image the adapter calls `torch.mps.empty_cache()`. On CUDA (the RTX 5090 of section 10) the digitizer runs unchanged on the GPU.

**Consequences.** It takes 1.4–6.8 s per page, and MPS memory stays at 0.15 GB. GPU numerics differ slightly between devices, so the build plane and the runtime must use the same device class. This becomes a bundle requirement in plane C.

**Amendment (2026-12-07, real ECG-Image-Database photos).** On 12 MP phone photos (4032 × 3024) the per-image call took 46–80 s and 6 of 20 images timed out. Profiling found 38 s inside the lead-name U-Net. Its input is the straightened page, about 1983 × 3000 for these photos, and at that size it needs about 17 GB of MPS memory against a recommended maximum of 19.1 GB. Run alone it takes 0.9 s. Run after the segmentation U-Net, whose freed buffers were still held in the allocator cache, unified memory swapped. The shim now calls `torch.mps.empty_cache()` after each U-Net call as well as after each image. The same photo takes 8.3 s, and outputs are byte-identical to the earlier run (checked on 3 images and by the full test suite). **Consequences for CUDA:**
- That 17 GB fp32 activation peak per straightened photo holds on any device.
- On the RTX 5090 (32 GB), B3 cannot let K workers run this U-Net at the same time. It needs a GPU semaphore so that only one or two workers run the U-Nets at a time while the others do CPU geometry.
- On a 12 GB card (RTX 5070) the U-Net does not fit in fp32 at all. It needs fp16 inference or a capped input size, either of which changes numerics and therefore the device class.

### ADR-009. Signals are taken from the digitizer's per-row lines, not its `canonical_lines`

**Status:** accepted.

**Context.** For the `3x4+1R` layout, the digitizer's `_canonicalize_lines` writes the rhythm row into lead II after the 2.5 s lead II segment has been placed. For layouts with `rhythm_leads`, a cosine-similarity match overwrites a whole canonical lead with the rhythm strip. Either way the 2.5 s lead II segment is lost, while the contract needs both `II` and `II-rhythm`.

**Decision.** The adapter cuts each printed row of the digitizer's normalised `lines` into its `cols` chunks, which is the digitizer's own chunking (`width // cols` = 1250 samples). It assigns each chunk to the lead named at that position in the matched layout. An all-II fourth row becomes `II-rhythm`. Values are divided by 1000 (µV to mV) and never otherwise altered. The digitizer's lead sign convention (`-aVR` in Cabrera layouts) is honoured.

**Consequences.** Every digitizer sample reaches exactly one contract key. Nothing is invented and nothing is dropped for the standard layout.

### ADR-010. Region geometry reproduces the digitizer's own pixel-to-signal mapping exactly

**Status:** accepted.

**Context.** Section 4.1 gives `x = x_at_t0 + (t − t0)·mm_per_s·px_per_mm[0]` and `y = baseline_row − v·mm_per_mv·px_per_mm[1]`. The digitizer, however, does not use its grid estimate for time. It assumes the traced span is 10 s. For voltage it uses the average of the x and y pitch.

**Decision.** The adapter sets the contract fields so the formulas reproduce the digitizer's mapping exactly:

- `px_per_mm` is the `PixelSizeFinder` estimate.
- `mm_per_s = 500·(last − first)/4999 / px_per_mm[0]`, the paper speed the digitizer implicitly assumed.
- `mm_per_mv = 10·avg_px_per_mm / px_per_mm[1]`.
- `x_at_t0 = col_offset + first + 500·t0·(last − first)/4999`.
- `baseline_row` is the row nanmean.
- The box spans the region's time window horizontally. Vertically it runs to the midpoints between neighbouring row baselines.

All of these except `px_per_mm` are listed under `derived_fields`.

**Consequences.** The redrawn trace lies on the pixels the digitizer traced (trace-on-ink ≥ 0.96 on all 23 test pages). When the digitizer's implicit assumption is wrong, the channels disagree with the ink in a way the model can see. For example, on a 50 mm/s page the digitizer still claims 25 mm/s (`mm_per_s` = 24.95), which conflicts with the printed grid. `mm_per_s` and `mm_per_mv` close to 25 and 10 are also a cheap health check of the digitizer.

### ADR-011. The timeout is enforced in-process; native hangs are left to process supervisors

**Status:** accepted.

**Context.** A2 must return `TIMEOUT` after 60 s. Python can interrupt only between bytecodes, and a native call such as a Metal or CUDA submit or an OpenCV loop cannot be interrupted from inside the process.

**Decision.** The adapter arms `SIGALRM` (main thread) for the timeout and also checks elapsed time after the call. Either one yields `ImageFailure(TIMEOUT)`. Any exception yields `DIGITIZER_ERROR`. A result that fails its contract validation also yields `DIGITIZER_ERROR`, so a partial result is never returned.

**Consequences.** A call that never returns from native code is not covered. The data engine (B3) and the runner (D1) must supervise adapter processes with a hard kill, which also covers crashes. That is planned for planes B and D.

### ADR-012. Non-standard layouts expose only the 13 contract keys

**Status:** accepted.

**Context.** The digitizer can match layouts other than `3x4+1R`, such as `6x4` with three rhythm rows. The contract's signal keys are fixed at 12 leads plus `II-rhythm`.

**Decision.** For `other` layouts, regions come from the matched layout's grid. Each lead is taken at its first position, and an all-II row from row 4 onward becomes `II-rhythm`. Rhythm rows of other leads (`V1`, `V5`) are not exposed. Lead algebra returns the digitizer-reported window and never repairs (section 3, A4).

**Consequences.** Non-standard pages are digitized and inspected but carry less than the digitizer produced. This matches the contract's non-goals (section 1).

### ADR-013. Renderer conventions not fixed by section 4.2

**Status:** accepted.

**Decision.**

- **Channel 3** draws only the region's own signal over its own window. Neighbouring rows intruding into the enlarged crop are visible in RGB but not in the trace channel, so channel 3 is exactly "this region's claim".
- **Drawing.** Overlays are drawn directly at 384 × 768 input resolution, with sub-pixel fixed-point coordinates, so the trace is exactly 2 px and anti-aliased.
- **Grid.** Lines are 1 px wide. Where lines cross, the larger value wins, so a 5 mm line is never cut by a 1 mm line. This was a bug, caught by the grid test.
- **Resizing.** RGB and trace probability are resized with `INTER_AREA`.
- **Shape.** The 4.2 shape is enforced strictly. The 320 × 640 fallback of section 6.9 would be a schema change.
- **Version.** `RENDERER_VERSION = "1.0"`. Golden hashes in `tests/golden/renders.json` pin the output, and any change to them requires a version bump.

### ADR-014. Plane A is verified on synthetic pages printed from PTB-XL, plus the digitizer's real test scans

**Status:** accepted.

**Context.** ECG-Image-Database is distributed through Kaggle and needs an authenticated download. Its PhysioNet location could not be confirmed. Plane A needs pages with known truth now.

**Decision.** `tests/synth_pages.py` prints PTB-XL records (downloaded from PhysioNet's open S3 mirror) in the standard layout, at 25 mm/s and 10 mm/mV on red ECG paper, as ECG-Image-Kit does. It then makes a scan-like variant (rotation, tint, noise, JPEG) and a photo-like variant (perspective, lighting, blur, noise, JPEG). The three real scans in the digitizer repository (Norwegian clinical pages, non-standard layouts) are added. There are 23 pages in total.

**Consequences.** Geometry, contract and determinism checks are fully exercised. Error statistics on real ECG-Image-Database photos remain unmeasured until plane B downloads the dataset, which needs Kaggle credentials.

### ADR-015. Contract models always raise `ContractError`

**Status:** accepted.

**Decision.** `ContractModel` converts pydantic's `ValidationError` into `ContractError(field, message, file)` however a model is built: through the constructor, `checked()`, a `load_*` function or `revalidate()` before a `save_*`. Writes are atomic: temp file, then rename.

**Consequences.** Every service handles one exception type, which always names the field and, for files, the path.

### ADR-016. The 5 mm grid phase is chosen by grid probability within ±1 px

**Status:** accepted. It refines ADR-005.

**Context.** The first version of `grid_origin` chose the 5 mm phase by grid-probability-weighted mean darkness per column of the straightened image. On the 23-page check it put the 5 mm phase on a 1 mm line on 8 pages: the 5 mm/1 mm redness ratio was 0.64–0.69 instead of about 3. The column mean is dominated by traces and text.

**Decision.** Two candidates were prototyped on 7 pages: per-column median darkness of the image, and the digitizer's grid probability averaged along each line, taking its maximum within ±1 px. They agreed on every page and axis. The grid-probability score had much larger margins between the best and second-best phase (8–20×, against 1.1–3.4× for median darkness). It also uses only the digitizer's own map, so it works for any grid colour. It was adopted: the score of a phase is the mean over its lines of the ±1 px maximum of the line-averaged grid probability, and the highest score wins.

**Consequences.** All 23 pages now get the right 5 mm phase: the ratio is 2.83–3.49 on synthetic pages and 1.53–3.10 on real ones (results.md). The 1 mm phase is unchanged.

## Dataset access (2026-12-07)

### ADR-017. ECG-Image-Database is fetched from Kaggle by a small REST client, archive-first and resumable

**Status:** accepted.

**Context.** The dataset (physionet/ecg-image-database, version 2) is on Kaggle only, behind an account. Access uses a Kaggle `KGAT_` access token, kept as `KAGGLE_KEY` in a git-ignored `.env` file. The full release is 22,806 files and 36.44 GB. The real run happens on another machine, so the download path had to be proven here without fetching it all. The official `kaggle` CLI adds a dependency and hides retries and resume.

**Decision.** `src/ecgqg/build/fetch.py` talks to the Kaggle v1 REST API with the standard library, and `ecgqg fetch-dataset list|probe|sample|all` drives it. These rules apply:
- **Credentials.** `KAGGLE_API_TOKEN` or `KAGGLE_KEY` holding a `KGAT_` token is sent as `Bearer`. `KAGGLE_USERNAME` + `KAGGLE_KEY` falls back to basic auth. Values are read from the environment or the repository-root `.env`, and are never logged or echoed in errors. `.env` was moved out of `vendor/open_ecg_digitizer/` to the repository root (chmod 600) and is gitignored.
- **The token never leaves kaggle.com.** Download requests are made without following redirects. The 302 `Location` (a signed storage URL) is then fetched without the `Authorization` header.
- **Retries.** HTTP 429, 5xx and network errors are retried up to 8 times, honouring `Retry-After`, otherwise with exponential backoff to 120 s. Other 4xx statuses fail immediately.
- **Per-file paths.** A file path is one URL path segment, `quote(name, safe='')`. An unencoded `/` returns 404.
- **Whole-dataset mode.** `all` downloads the single 35.5 GB archive into `_fetch/ecg-image-database.zip.part` with HTTP Range resume, then extracts it. `--per-file` (22,806 requests) is the alternative if the archive endpoint misbehaves.
- **Integrity.** Every file is checked against the listed size. A single file served zipped is unwrapped. Each result goes to `_fetch/ledger.jsonl`, and existing files are skipped on re-runs.
- **Validation without the full dataset.** `probe` reads the first 64 KiB of the archive through a Range request. `sample --records N` downloads every file of N whole records, chosen round-robin across D0/D1/D2. `scripts/validate_dataset_sample.py` checks them.

**Consequences.** The full download is one resumable command on the target machine: `ecgqg fetch-dataset all`. It needs about 72 GB for the archive plus the extracted copy. The listing is cached in `_fetch/files.json` and is what B1 compares against. The probe and the sample run passed here (results.md).

### ADR-018. The released dataset differs from the design's assumptions; D2 handling is an open decision

**Status:** closed by ADR-021 (items 1–3) and ADR-025 (item 4).

**Context.** The validated release differs from section 6.9 and section 4:
- It holds 15,366 raster images over 2,243 records, not 35,595 images: D0 PTB-XL 977 × 10, D1 Emory 1,000 × 4 and D2 AHUS 266 × 6.
- The headers carry no acquisition or artifact metadata. D1 headers have only Age, Sex and Labels.
- D2 (Akershus) is 1000 Hz × 5 s, with each record split over a limb image (`l00–l02`) and a precordial image (`p00–p02`). Akershus is the Open-ECG-Digitizer authors' own data, so it is likely in the digitizer's training or development set.
- The `LabelRow.source` validator admits only `ptbxl` and `emory`.
- On the Emory sample record, the ground-truth aVL and aVF deviate from the limb relations by up to 0.23 mV, while III and aVR are exact.

**Decision (proposed).**
1. D2 goes to the train split only, or is excluded entirely, pending the Stage 0 check of the digitizer's training data. Calibration and test hold D0 and D1 only.
2. The variant → acquisition / artifact table is transcribed from the dataset paper into `configs/variants.yaml`, and B1 joins on it.
3. `source` gains `ahus` only if D2 is kept.
4. B4 records the limb-relation deviation per record, so E2 evaluates repair only on records where the truth satisfies the relations.

**Consequences.** The workload shrinks about 2.3 times, which changes the compute plan (`docs/compute-plan-mac-vs-5090.md`). Until the variant table exists, the per-acquisition breakdown of section 8 cannot be computed.

### ADR-019. One codebase for both machines; the machine is chosen by config files

**Status:** accepted for C1 by ADR-028 (B3 takes its device from `--device`). Proposed for the rest.

**Context.** Development happens on an Apple M5 Pro (MPS, 24 GB unified memory). The build run happens on an RTX 5090 (CUDA, 32 GB); an RTX 5070 (12 GB) or a DGX Spark (aarch64, 128 GB unified) are the alternatives. They differ in precision support, compile support, memory and the timeout mechanism (`docs/compute-plan-mac-vs-5090.md`).

**Decision.** There are no device branches outside a small device-profile module.
- `configs/model.yaml` (design defaults) and `configs/model_mac.yaml` (320 × 640 downsampled in the loader, 60k-region epochs, ≤ 8 epochs, 3 members) hold what changes results.
- `configs/machine/{cuda,cuda_12gb,spark,mps}.yaml` hold what changes only speed: device, micro-batch / accumulation split with a fixed effective batch, worker counts, compile, AMP dtype.
- The renderer contract stays at 384 × 768. Any downsampling is the model's, and the bundle records the model input size and the device class.
- The 5090 runs Linux or WSL2, so the SIGALRM timeout works, with a PyTorch CUDA 12.8+ build.

**Consequences.** A Mac-trained bundle is a different, reportable config. Scores used for calibration and scores at runtime must come from the same device class.

### ADR-020. Upside-down and rotated pages are not handled by plane A today

**Status:** decided: option (b), implemented by ADR-032 (2026-12-08).

**Context.** The real-data check (results.md) found two orientation cases:
- D1_000339_06 is an upside-down photo. The digitizer runs with `possibly_flipped: false`, the upstream default in all three of its configs, and the adapter rejects a layout that matches only when flipped (ADR-010 geometry assumes an upright page). So the page is digitized as if upright and returns a valid-looking result whose signals are inverted, time-reversed and assigned to the wrong leads: median r = 0.04 against the truth. Nothing is flagged as failed.
- D1_000339_07 is a photo of a monitor. It returns a typed `NO_LAYOUT` failure, which is correct contract behaviour.

**Options.**
- (a) Leave it to the learned inspector, which should score such pages as very wrong.
- (b) Enable `possibly_flipped`. When the match is flipped, rotate the input 180° and re-run the digitizer, so the ADR-010 geometry stays exact. The extra cost falls only on flipped pages.
- (c) Also try 90° rotations on `NO_LAYOUT`.

**Recommendation.** (b): it is deterministic, cheap, and keeps the geometry exact. Measure the share of flipped pages over the indexed dataset in B1 first.

## Plane B: build plane (2026-12-07)

### ADR-021. Variant table inferred from the images; D2 (AHUS) excluded at the index

**Status:** accepted. It closes items 1–3 of ADR-018 and adds evidence to ADR-020.

**Context.** B1 must record each image's acquisition type and artifact tags (section 4.3), and ADR-018 left D2 open. The dataset has no per-image metadata. Neither the dataset paper (arXiv 2409.16612, section 5) nor the Kaggle page maps file suffixes to variants, and the PhysioNet page returned 404. On D2, the vendored digitizer ships `inference_wrapper_ahus_testset.yml`, and its paper validates on "1,596 images derived from 266 unique ECGs", which is exactly D2's 266 × 6. Its two U-Nets were trained on synthetic ECG-Image-Kit renders (`unet.yml`, `lead_name_unet.yml`). No document says that D0 or D1 images were used in training.

**Decision.**
- `configs/variants.yaml` maps each `(group, suffix)` to acquisition, tags, printed layout and a paper section, and is marked `provenance: inferred_from_images`. The mapping was read off contact sheets of 26 records (`scripts/variant_sheets.py`). Every suffix showed the same kind of image in all 26: D0 `02`/`15` generated (red/green grid), `04`/`05` colour/greyscale scan, `06` phone photo, `07` photo of a monitor, `10` stained photo, `11` mould photo, `12`/`13` colour/B&W scan of mouldy paper; D1 `04`, `05`, `06`, `07` the same as D0's. PDFs (`01`, `14`) are rejected as `NOT_RASTER`.
- D2 is **excluded** at the index (`EXCLUDED_SOURCE`). It is the digitizer's own test set, its layout and 5 s time base are non-standard (so it could never be labelled, per section 11), and keeping it would only cost digitization time. `LabelRow.source` stays `ptbxl | emory`.
- No record is forced to train-only (B2 `--train-only` exists for that purpose). Nothing ties D0/D1 to the digitizer's training data. One residual risk is recorded: the digitizer's synthetic training renders may have used PTB-XL waveforms, which nobody has documented.
- The tag `rotation` marks variants whose photos are sometimes turned 90° or 180°: D1/06 in 8 of 13 sampled records, D0/06 in 2, D0/10 in 1.

**Consequences.** The per-acquisition and per-tag breakdowns of section 8 can be computed. They rest on an inference that a reader can check against the contact sheets. Rotation is common enough in D1/06 that ADR-020 should be decided with these numbers (results.md, plane B).

### ADR-022. Contract amendment: four build-plane formats

**Status:** accepted.

**Context.** Section 4 lists seven formats as the only coupling between services. In practice B1's index, B4's diagnostics and B5's shard manifest are also read by other services: the index by B2–B5, the manifest by C1 and C2. Section 3 (A1) says no service proceeds on a malformed artifact.

**Decision.** Four formats are added to the contracts, each at schema 1.0 in the version registry and validated on every read and write:
- `IndexRow` (`index.parquet`): image id, record, group, source, variant, relative paths, acquisition, tags, layout, size, and the truth's sampling rate, duration and limb-relation deviation;
- `IndexReject` (`index_rejects.parquet`), with a closed list of reasons;
- `LabelDiagRow` (`label_diagnostics.parquet`): gap fraction, flat-line error, Pearson r, compared samples and limb deviation per region;
- `ShardManifest` (`manifest.json`): provenance, codec version, label-table hash, counts, per-shard size and sha256, samples-table hash, and skipped regions. With `verify_files`, it checks every shard against its hash.

Tables keep their provenance in the parquet metadata, as plane A's do. An empty table now round-trips with its schema.

**Consequences.** The seven section-4 formats are unchanged. B1–B5 consume each other's outputs only through validated loaders.

### ADR-023. Split assignment: hash-ranked exact quotas per source

**Status:** accepted.

**Context.** B2 needs a 70/15/15 split stratified by source, plus a 10 % val slice of train, and it must be reproducible from the seed.

**Decision.** Within each source, records are sorted by `sha256("<seed>:<record_id>")`. The first `round(0.15 n)` go to test, the next `round(0.15 n)` to calib and the rest to train. Val is the first `round(0.10 n_train)` train records in `sha256("<seed>:val:<record_id>")` order, so val is also stratified by source. The result depends only on the seed and the set of records, not on file or index order. Re-running with an identical result is a no-op. A different result is refused while a split file exists (exit 3), and the refusal names the downstream artifacts that recorded the old hash. `--force` replaces the file.

**Consequences.** Quotas are exact. On the full listing (seed 17) they give train/val/calib/test = 615/68/147/147 PTB-XL and 630/70/150/150 Emory records, i.e. 8,670/960/2,070/2,070 raster images. Adding records moves the cut points, so the split is computed once on the full index, as section 3 (B2) says. Splits made on a downloaded sample are for validation only.

### ADR-024. Data engine: supervised workers on private pipes, atomic cache entries, split-agnostic cache

**Status:** accepted. It implements ADR-011 and the ADR-008 amendment for B3.

**Decision.**
- **Workers.** K spawned processes each load the digitizer once. The parent talks to each over its own `Pipe`, never a shared queue, because a process killed while writing to a shared `multiprocessing.Queue` can corrupt it for everyone.
- **Supervision.** A worker that overruns the adapter timeout plus a grace period (default 60 + 30 s) is SIGKILLed, and its image is recorded as `TIMEOUT` by the supervisor. A worker that dies is recorded as `DIGITIZER_ERROR` ("worker process died"). Either way a fresh worker is started (at most 50 restarts). Workers ignore SIGINT; on SIGINT or SIGTERM the parent finishes the images in progress and stops. A worker whose parent is gone finishes its image, then exits on the broken pipe.
- **GPU semaphore.** `DigitizerAdapter(gpu_lock=…)` holds a cross-process semaphore around each U-Net call (`_Locked`, placement only), so at most `--gpu-slots` workers are in a U-Net at once while the others do CPU geometry. The default is 1 on a GPU when K > 1, because of the ~17 GB activation peak per photo.
- **Cache entries.** An entry is a directory per `image_id` holding either a `DigitizerResult` or `failure.json` (an `ImageFailure`). It is written under `.tmp/` and renamed into place, so it is complete or absent. A crashed run's `.tmp/` is deleted at start.
- **Ledger.** The ledger is append-only and fsync'd: one `run` line per invocation and one `image` line per finished image. On restart, done and failed images are skipped. An entry on disk that the ledger lacks (a crash between rename and ledger write) is recovered without being digitized again. `--retry-failed` re-queues failures.
- **Order.** Test, then calib, then val, then train; within a split, by `image_id`, which is a hash, so a partly digitized train split covers many records.
- **Cache keying.** The cache is keyed by image and does not depend on the split. The split hash is recorded in each run line, but a new split does not invalidate cached results. B4 and B5 take the split from `splits.json` and record its hash.
- **Device class.** A cache refuses to mix device classes or digitizer commits (`--force` overrides), because MPS, CUDA and CPU numerics differ (ADR-008).

**Consequences.** A crash costs at most the images in flight. The `$!` of a backgrounded shell command can be a wrapper shell rather than the engine; scripts that must kill the engine should use the PID from the ledger's run line.

### ADR-025. Label builder conventions: gaps score as 0 mV, deterministic shift choice

**Status:** accepted. It also closes ADR-018 item 4.

**Context.** Section 6.2 defines the error over samples "where both signals are defined", yet requires that "gaps … remain in e". Taken literally, the first part removes the digitizer's NaN gaps from the error, and an all-NaN lead (plane A saw them) would have no label at all.

**Decision.**
- A window sample the digitizer left NaN is scored as 0 mV, i.e. as a flat line at the baseline. Only truth availability (a shift past the record's ends) limits T_δ. An all-gap region therefore scores the error of a flat line at the best shift.
- Shifts are searched in order of |δ| and the first minimum wins, so ties go to the smaller shift and the result is deterministic. A shift must compare at least half the window, otherwise the region is `too_few_pairs`.
- The diagnostics: `offset_mv` is the error's own best c; `gain` is the least-squares slope of x̂ on x at the best shift; `best_shift_ms` = 2 δ.
- The map uses slice boundaries `round(k·n/24)`. Its mean-square average over slices equals e² (tested).
- Every digitized image yields one row per region. An `ImageFailure` gives 16 rows `image_failed:<REASON>`; a non-standard layout gives `non_standard_layout`; a region window that disagrees with lead algebra by more than one sample gives `window_mismatch`. Images not yet digitized are counted as `pending` in `labels_summary.json` and get no rows.
- The record's limb-relation deviation, computed by B1, is copied into the diagnostics so that E2 can restrict the repair evaluation to records whose truth obeys the relations.

**Consequences.** The 10 % gain and 30 ms shift tests of section 10 pass exactly. Labels equal plane A's independent oracle to within 1e-9 on gap-free regions (results.md).

### ADR-026. The model input is the codec round trip of the render

**Status:** accepted. It binds C1, C2 and D4.

**Context.** Section 3 (B5) stores RGB as JPEG. The calibrator works on scores of shard inputs, while the runtime inspector (D4) would score raw renders. The two inputs differ by JPEG loss, so the calibrated threshold would not describe the live system exactly. That breaks the promise of "exactly the same rendering and model as the calibration run".

**Decision.** `ecgqg.core.codec` (version 1.0) is shared code. RGB is stored as JPEG at quality 95 with 4:4:4 chroma; channels 3–5 are stored as one lossless 3-channel PNG. The model input is defined as `canonical(render) = decode(encode(render))`. B5 stores `encode(render)`, C1 and C2 decode it, and **D4 must feed `canonical(render)`**. Both paths give byte-identical tensors (tested). The shard manifest records the codec version.

**Consequences.** The model sees one extra mild JPEG step, identically everywhere. Measured shard cost on real data is in results.md. JPEG output can differ between libjpeg builds, so the OpenCV build belongs to the device class just as the digitizer's numerics do. Changing the codec means a new codec version and re-sharding.

### ADR-027. Skipping a build step whose inputs have not changed

**Status:** accepted.

**Decision.** Section 5.1 skips a step when its output exists with matching input hashes. Each step does this as follows:
- `index` and `labels` write `<output>.stamp.json` with the hashes of their inputs: the dataset file list with sizes and mtimes plus the variant table; or the index hash, the split hash and a fingerprint of the cache entries' states.
- `split` compares the split hash.
- `digitize-all` is incremental through its ledger.
- `shards` compares its manifest with the label table's sha256, the split hash, the renderer version and the codec version, after verifying every shard file.

`--force` rebuilds. Tar members carry no times or owners, so a rebuild from the same inputs is byte-identical (tested).

## Plane C: learning plane, C1 trainer (2026-12-08)

### ADR-028. Two config files per training run: the model's and the machine's

**Status:** accepted. It puts ADR-019 into effect for C1.

**Context.** The trainer must run unchanged on Apple silicon (MPS), a CPU and CUDA (RTX 5090, RTX 5070, DGX Spark). Section 10 says CLI flags only choose files and seeds. ADR-019 proposed separating what changes results from what changes only speed.

**Decision.**
- `ecgqg train --config <model.yaml> [--machine <machine.yaml>] --seed <s> --out <dir> [--shards <dir>]`. Without `--machine`, the trainer picks `configs/machine/{cuda,mps,cpu}.yaml` by what the computer has. The choice is still a file, and its contents are copied into the run directory.
- **Model config** (`configs/model.yaml`, `model_mac.yaml`, `ablation_image_only.yaml`, `ablation_no_grid.yaml`, `smoke.yaml`): backbone, input channels and size, loss, optimiser (including the *effective* batch), schedule, sampling, augmentation, validation thresholds, ensemble seeds, and the shard root. Everything here changes results.
- **Machine config** (`configs/machine/{cuda,cuda_12gb,spark,mps,cpu}.yaml`): device, AMP dtype, micro-batch, eval batch, channels_last, compile, TF32, cudnn.benchmark, fused AdamW, loader workers, prefetch, pin_memory, shard verification, checkpoint interval, log interval, cache flush. Nothing here changes what is computed beyond float rounding.
- Both files are strict: an unknown key is an error, so a machine setting placed in a model file is refused, and the reverse too (tested). A file may name a `base:` file and override parts of it (deep merge).
- The micro-batch is a memory ceiling. The trainer uses `min(micro_batch, batch)` and accumulates `batch / micro` micro-batches per optimiser step; a micro-batch that does not divide the batch is refused.
- `learn/device.py` is the only learning module that names a device. It turns the machine config into the device, the autocast context, the gradient scaler (enabled only for fp16), the memory format, RNG state, synchronisation and cache flushing. A test asserts that no other learning module mentions `cuda`, `mps` or `torch.cuda/mps/backends`.
- Resuming a run directory with a different model config or seed is refused (exit 3). A different machine config is allowed and logged, so a run started on one machine file can be finished with another.

**Consequences.** The Mac and the RTX run the same code; only the machine file differs. A Mac-trained bundle uses `model_mac.yaml`, so it remains a different, reportable model config, as ADR-019 says.

### ADR-029. Training details that section 6 leaves open

**Status:** accepted.

**Decision.**
- **Normalisation lives in the model.** The inspector takes the lead input as stored (0..255) and normalises internally: the RGB channels with the backbone's own pretrained mean and std, the overlay channels divided by 255. C2 and D4 therefore cannot normalise differently from training.
- **`learn.data.model_input()`** (select the configured channels, then resize to the configured size with INTER_AREA) is the only function that turns a 6 × 384 × 768 lead input into a model input. C2 and D4 must call it. For D4 this comes after `codec.canonical` (ADR-026).
- **Widened stem.** For channels 3–5 the filter is the mean of the RGB filters (section 6.4). With the overlays empty (zero) the widened model computes exactly what the pretrained 3-channel model does (tested).
- **Map head at other input sizes.** ConvNeXt's stride is 32, so 384 × 768 gives exactly 24 columns. At 320 × 640 it gives 20, and the pooled columns are resampled linearly to 24 before the map head, so the map always has the 24 slices of the label.
- **No weight decay on 1-D parameters** (norm scales and biases), the usual AdamW practice for ConvNeXt; `optim.decay_norm_and_bias: true` restores decay on everything.
- **Schedule length.** The cosine runs over `max_epochs × steps_per_epoch` optimiser steps, with `steps_per_epoch = epoch_regions // batch`. A run that stops early never reaches the 1 % floor.
- **Hard-case sampling.** Regions with e > 0.1 mV are drawn with total probability max(30 %, their natural share) and the rest share the remainder, with replacement. The real shards hold 28 % hard regions naturally, so the oversampling is mild there.
- **Augmentation specifics.** Brightness and contrast act on RGB as `(x − mean)·(1 + c) + mean·(1 + b)`. Blur σ is uniform in [0.1, 1.0]. JPEG quality is a uniform integer in [60, 95]. A translation moves all six channels together and fills with white paper (RGB 255) and empty overlay (0).
- **Validation** runs on the whole val split at every epoch end, in eval mode, and also when the time limit stops a run mid-epoch.
- **The final model** (`model.pt`) is the best epoch's weights with the model config, seed, best epoch, its validation metrics, provenance and the stop reason. That is enough to rebuild the inspector without the run directory.

### ADR-030. One data stream per seed, and a resume that equals the uninterrupted run

**Status:** accepted.

**Context.** Section 3 requires that any run resume from its latest checkpoint, and section 6 asks for a checkpoint every 30 minutes as well as at each epoch end. A resume that silently changes the data order or the dropout stream would make an interrupted ensemble member a different model from an uninterrupted one.

**Decision.**
- An epoch's sample order is drawn from a generator seeded with (seed, epoch). The sampler yields keys (epoch, position, index), and each sample's augmentation draws from a generator seeded with (seed, epoch, position). Worker processes and their seeds play no part, so the stream is identical for any number of loader workers (tested with 0 and 2).
- The checkpoint (`checkpoints/last.pt`, written atomically) holds the model, the optimiser, the scheduler, the scaler, the loop state (epoch, step within the epoch, the epoch's running loss, best ρ, the patience counter and the history) and the torch RNG state of the CPU and of the device. A resume restarts the sampler at `step_in_epoch × batch`.
- Each DataLoader gets its own `torch.Generator`. Without it, every new loader iterator draws its base seed from the global RNG, which also drives dropout. A resume then shifts the dropout stream and the weights differ from the uninterrupted run; that showed up as a 4.7e-4 weight difference until this was fixed.
- The non-finite check runs once per optimiser step, on the mean loss of its micro-batches and, when no fp16 scaler is active, on the gradient norm, before anything touches the weights. A non-finite value ends the run with exit 4 and `status.json` `stopped_nonfinite`, and nothing is saved after it, so `last.pt` is the last good state.

**Consequences.** On the CPU (unit test) and on MPS (the real run in results.md), a run killed mid-epoch and resumed ends with weights identical bit for bit to the uninterrupted run. That holds even when the resume uses a different machine file, provided the file changes only checkpoint and log intervals; a different micro-batch changes the float summation order, so results then agree only to rounding. One device sync per optimiser step remains, for the loss check and the logs.

### ADR-031. Measured training throughput on the Mac is a third to a sixth of the plan's estimate

**Status:** proposed. The user should decide before the first Mac training run.

**Context.** The compute plan (`docs/compute-plan-mac-vs-5090.md`) estimated ConvNeXt-Tiny training on the M5 Pro at 40–80 regions/s at 384 × 768 and 60–115 regions/s at 320 × 640. Measured with `scripts/c1_bench.py` (full training step, bf16), and confirmed by the real run: **13 regions/s at 384 × 768 and 20–21 at 320 × 640**. ResNet-34, the design's fallback backbone, trains at **63 regions/s** at 384 × 768 on the same GPU. ConvNeXt itself is the slow part on MPS (likely its depthwise 7×7 convolutions), not the loader (5 workers supply about 200 regions/s each), the precision (bf16 = fp16), the memory format (channels_last changes nothing) or the micro-batch (8: 21, 16: 19, 32: 17 regions/s).

**Consequence for the Mac-sized plan.** 60,000-region epochs at about 21 regions/s take about 48 min each, so ≤ 8 epochs × 3 members come to about 19 h, against the plan's 10–16 h.

**Options.**
- (a) Keep ConvNeXt-Tiny at 320 × 640 and accept about 19 h (two nights).
- (b) Use the ResNet-34 fallback, about 3× faster at the full 384 × 768. Section 6.4 names it as the fallback for weak results, not for speed, so it would be a reportable change of model config.
- (c) Keep ConvNeXt but shrink the plan further (for example 40k-region epochs, or 2 members).

**Recommendation.** Decide after the full-size shards exist. Train one ConvNeXt member and one ResNet-34 member with the same config otherwise, compare validation ρ, and choose. For the RTX 5090, the plan's 300 regions/s minimum must be measured with `scripts/c1_bench.py --machine configs/machine/cuda.yaml` on GPU day 1, because the Mac estimate missed by this much.

## Readiness for the RTX 5090 (2026-12-08)

### ADR-032. An upside-down page is digitized again turned 180°

**Status:** accepted (option (b) of ADR-020 was chosen).

**Context.** Plane B found that 8 of 13 D1/06 phone photos were upside down. The adapter ran the digitizer with `possibly_flipped: false`, so these pages were matched as if upright. That gave valid-looking results whose signals were wrong (D1_000339_06: median r = 0.04 against the truth). Turning the flip check on is not enough: the digitizer then only flips its extracted signal lines (`_canonicalize_lines`), so the straightened image, regions and baselines that the renderer draws on would still be upside down.

**Decision.**
- The digitizer runs with `possibly_flipped: true`. If its best layout match is upright, the result is used as before. The flip option only adds candidate matches, so an upright winner gives exactly the earlier result.
- If the best match is upside down, the adapter turns the input image 180° and runs the digitizer again. If that pass matches upright, its result is used, and every field describes the turned page's straightened image exactly.
- If the turned page also matches upside down, the orientation is ambiguous. The adapter then runs the original page with flip candidates off, which is the behaviour before ADR-032.
- One timeout covers all passes. `DigitizerAdapter.last_info` reports `orientation_deg` (0 or 180) and `passes`, and B3 writes both into each image's ledger line. The result contract is unchanged.
- `ADAPTER_VERSION = "1.1"` is recorded with every B3 run and joins the digitizer commit and the device class in the cache lock. A cache made by adapter 1.0, such as the Mac's plane-B cache, is refused rather than extended.

**Consequences.** Measured on the 182 plane-B images (results.md): 169 of 169 pages not turned are bit-identical to before. 11 pages were turned, including exactly the 8 rotated D1/06 photos, and each turned page that has labels has a lower error. The share of regions above 0.1 mV fell from 30.6 % to 27.7 %. A turned page costs a second pass, about +9 s per page on the Mac.

### ADR-033. Digitizer placement on CUDA is a setting, and accelerator memory is released between workers

**Status:** accepted. The placement value is chosen on the 5090 by `make preflight-digitizer`.

**Context.** On MPS the adapter runs the digitizer's pipeline on the CPU and only its two U-Nets on the GPU, because MPS has no float64 (ADR-008). On CUDA it ran the whole pipeline on the GPU, which had never been measured. The geometry is float64, and GeForce cards run float64 at 1/64 of the float32 rate. If that turned out slow, switching to the Mac's arrangement meant editing code on GPU day 1. Separately, B3 runs K worker processes on one GPU. Each keeps PyTorch's cached memory after its U-Net calls, and the lead-name U-Net needed about 17 GB of activations on a large photo (ADR-008). Two workers could therefore exhaust 32 GB, even with the `--gpu-slots` semaphore.

**Decision.**
- `DigitizerAdapter(placement=...)` and `ecgqg digitize-all --placement auto|gpu|hybrid` (`make digitize-all PLACEMENT=...`):
  - `gpu` runs the whole pipeline on the device;
  - `hybrid` runs the pipeline on the CPU and only the U-Nets on the device;
  - `auto` means hybrid on MPS (forced) and gpu on CUDA; `gpu` on MPS is refused.
- Geometry on the CPU and on the GPU gives different floats, so they are different device classes: `cuda` and `cuda-hybrid`. One cache holds one device class (ADR-024), and a cache cannot be extended with the other placement.
- After every U-Net call made under the GPU semaphore, the worker synchronises and releases cached CUDA memory before releasing the semaphore. After every image, the adapter releases cached memory on CUDA as well as on MPS.
- `make preflight-digitizer` times both placements on real pages, compares their outputs and failures, sweeps 1–4 workers with the real engine, and recommends the faster placement and worker count.

**Consequences.** On GPU day 1 the choice is a Make variable, made from a measurement. Releasing the cache costs some allocator work per call; it is part of the measured rate.

### ADR-034. Exact package versions on both machines, and a measured preflight before long jobs

**Status:** accepted.

**Context.** `pyproject.toml` gave lower bounds only, and there was no lock file, so a fresh install on the 5090 would have pulled whatever versions were newest, not the ones tested on the Mac. `make setup` installed only the `dev` extra, so `ecgqg train` would have failed on `import timm`. Several facts can only be checked on the 5090 itself: whether the PyTorch build has kernels for sm_120, the driver version, the speed of float64, digitizer and training throughput, disk and network.

**Decision.**
- `requirements/linux-cuda.txt` (x86_64) and `requirements/macos.txt` pin every package to the version installed in the tested Mac environment (`make lock`). The two files agree on every package they share. Linux adds only PyTorch's CUDA 13.2 runtime libraries and triton (torch 2.15.0, the PyPI wheel, needs driver ≥ 580). `make setup` runs `uv pip sync` on the lock for the current OS, installs the project without dependencies, and fetches the digitizer.
- `scripts/fetch_digitizer.sh` uses `sha256sum` when it exists (`shasum` needs perl, which minimal Linux images lack).
- `scripts/preflight.py` has three stages, each writing `data/preflight/<stage>.json` and exiting 1 on any FAIL:
  - `env`: OS and architecture, Python, SIGALRM, cores and RAM, installed versions against the lock, imports, CUDA, sm_120 in the build's architecture list, the driver, a bf16 convolution forward and backward, the float32 and float64 matmul rates, the digitizer commit and weights, every model config with `cuda.yaml`, free disk, pretrained weights, the Kaggle token, dataset completeness, and a clean commit;
  - `digitizer`: the placements and the worker sweep (ADR-033);
  - `train`: the training step at micro-batches 16, 32 and 64 with and without channels_last, against the plan's 300 regions/s, plus the shard loader's rate.
- `docs/runbook-rtx5090.md` is the order of work on the remote machine, with go/no-go criteria and the files to send back.

**Consequences.** The code and versions tested on the Mac are the code and versions that run on the 5090. LightGBM needs the system OpenMP runtime (`libomp` on macOS, `libgomp1` on Linux). It is missing on this Mac today, so the preflight warns about it; it is needed only for E1 and C3.

### ADR-035. The renderer resizes with exact integer arithmetic (renderer 1.1)

**Status:** accepted (GPU stage 1, 2026-12-08).

**Context.** The renderer must give byte-identical lead inputs on every machine (A3; GPU stages, stage 2). On the RTX 5090 machine (x86_64, Linux), the golden render `00002_photo/III` differed from the Mac's in one pixel of channel 5 (trace probability), by 1 level. Package versions were identical (the lock, ADR-034). The cause was `cv2.resize(..., INTER_AREA)` on the float32 probability map: OpenCV adds the weighted terms in float32 in an order that depends on the SIMD code path (NEON on the Mac, AVX on x86), and a value near a .5 boundary rounded differently. The RGB channels passed only because, for an image enlarged along either axis, OpenCV replaces INTER_AREA with its 8-bit fixed-point bilinear path, which happens to be exact; nothing guaranteed it.

**Decision.**
- Channels 0–2 and 5 are resized by `_area_resize`: the area average with integer overlap weights (output pixel i and input pixel j overlap by an integer in units of 1 / (n_in · n_out)). The probability map is first quantized to 16 bits (`rint(p × 65535)`, one IEEE multiply). The weighted sums are integers below 2^52, which float64 BLAS computes exactly in any order and with or without FMA. The result is rounded half up by integer division.
- This is a true area average in both directions. Where OpenCV fell back to bilinear (an axis enlarged, which is common: lead strips narrower than 768 px), the new output is a box blend instead. Where both axes shrink, it equals OpenCV's INTER_AREA exactly.
- `RENDERER_VERSION` is 1.1 and the golden renders are regenerated. Channels 3 and 4 are unchanged: they already use only element-wise IEEE float64 and OpenCV's integer line drawing.

**Consequences.** Rendering is identical on ARM and x86 by construction, not by luck. It costs about 10–25 ms per region on the CPU (BLAS), which the build's label and shard workers absorb. Shards made with renderer 1.0 (on the Mac: `data/plane_b_real`, `data/plane_c_real`) are refused by the trainer until rebuilt with `make shards`; the cache is not affected.

### ADR-036. Shard reads are positional and never share a file handle across processes

**Status:** accepted (GPU stage 1, 2026-12-08).

**Context.** `ShardSplit.__getstate__` gave each DataLoader worker fresh file handles, which works when workers are spawned (macOS) and the dataset is pickled. Linux forks its workers: nothing is pickled, every worker inherits the parent's open file objects, and with them one file position shared by all processes. Concurrent `seek` + `read` then read the wrong bytes. On the RTX machine `test_the_data_stream_does_not_depend_on_the_number_of_workers` failed with "lead-input decode failed" once the main process had read the split before the workers forked, which training also does.

**Decision.** `ShardSplit` keeps raw file descriptors owned by the process that opened them (checked against `os.getpid()`; a forked worker opens its own) and reads with `os.pread`, which takes the offset as an argument and never moves a shared position. Short reads raise. The test now also forces the `fork` start method on Linux, after a read in the main process (fork is not safe with OpenCV on macOS, so the Mac runs it with `spawn` only).

**Consequences.** The loader is safe with fork, spawn and forkserver. Fork remains the Linux default, which starts workers faster and shares the parent's memory copy-on-write.

### ADR-037. An overfit mode for the capacity check, and device-class comparison by digests

**Status:** accepted (GPU stage 2 preparation, 2026-12-08).

**Context.** GPU stage 2 asks for an overfit test (about 64 fixed regions, augmentation off, the loss must fall almost to zero) to show that the model learns under CUDA and bf16. The trainer could only train on a whole split. Stage 2 also compares the RTX digitizer with the Mac's on the 182 pages digitized there with adapter 1.1; the two are different device classes, so the comparison is statistical, and the Mac's cache must never enter the RTX build.

**Decision.**
- `schedule.overfit_regions: N` (default 0, off) trains on N train regions picked by the seed and validates on the same N. `ShardSplit.subset()` is a view of the same files. `configs/overfit.yaml` sets N = 64, augmentation and dropout off, 10 steps of 64 per epoch, 30 epochs, and no early stopping. It is a check, not a result.
- `scripts/pilot_slice.py` cuts the pilot work folder (the 182 Mac images listed in `configs/pilot/mac182.txt`, plus 18 images of other records, half scans and half photos) out of the full build's index and split file.
- `scripts/compare_device_classes.py digest` reduces a cache and its label table to a ~150 kB digest (per image: outcome, reason, orientation; per region: label status and error). `compare` checks the failure rate and reasons, the median error, the share above 0.1 mV, the pages turned 180°, and a paired sign test over the regions labelled on both sides; changed pages are listed. Only digests move between machines.

**Consequences.** On the Mac (MPS, 8 epochs), the overfit run on 64 regions of `data/plane_b_real/shards` took the train loss from 1.155 to 0.031 and validation Spearman to 0.999. The comparison tool, run on the Mac's adapter 1.0 and 1.1 caches, flags exactly the 11 pages adapter 1.1 turns 180°.

### ADR-038. Out of GPU memory is retried, never recorded as a page's failure

**Status:** accepted (GPU stage 2, 2026-12-08).

**Context.** The digitizer preflight on the shared RTX 5090 (other jobs held about 9 GB) ran 1–4 engine workers on 40 test pages. With 4 workers, 2 pages failed with `DIGITIZER_ERROR: CUDA out of memory`; with 1–3 workers none did. The GPU lock (ADR-024) serialises only the U-Net calls (the 13 GB peak); with `gpu` placement each worker's float64 geometry also runs on the GPU, outside the lock. The engine cached such a failure like any other, so a page would have been lost from the dataset, and the failure rate inflated, by whatever else happened to be on the GPU at that moment.

**Decision.**
- The adapter retries a page that runs out of memory: it releases the cache, waits 2, 5, then 10 s, and digitizes the page again from a clean state, inside the page's time limit. The retry count is recorded in `last_info` (`oom_retries`). Any other exception fails at once, as before.
- A page that still fails with out of memory is recorded as failed, but `engine.transient_failure` marks it as not final: the next run of `digitize-all` digitizes it again, without `--retry-failed`.
- The failure reasons of the contract are unchanged.

**Consequences.** Contention changes how long a build takes, not what it contains. The worker count stays a speed setting: on the shared card the build uses 2 workers (2,508 pages/h, 3 % below 3 workers' 2,594) to keep memory headroom for the other jobs.

### ADR-039. The E1 baselines, as built

**Status:** accepted (GPU stage 4, 2026-12-09).

**Context.** Design section 6.11 specifies two baselines that the learned inspector must beat (GPU stage 5's go/no-go): baseline 1, a LightGBM regressor on digitizer internals, and baseline 2, render-and-compare with no learning. Both are needed in the prediction format so the evaluator treats them like the model. Two details of the specification met the data in a form it did not foresee, and both were found on the Mac sample (`data/plane_b_real`) and judged on its train split only.

**Decision.**
- `ecgqg baselines` (`src/ecgqg/eval/baselines.py`) renders every labelled region once with the renderer (the same lead input the model sees) and stores its features in `<out>/baseline_features.parquet`, reused while the label table, the renderer and the module's own source hash are unchanged. It writes `<split>_baseline1.parquet` and `<split>_baseline2.parquet` (PredictionRow: sigma 0, no error map, `members = [u]`) and `baselines_report.json` (Spearman and AUROC at 0.05/0.1/0.2 mV, with the trainer's metric functions).
- Baseline 1 features: mean binary entropy of the trace probability along the redrawn trace, gap share, largest column-to-column jump in mm, pad fraction. The adapter has no grid-fit residual, so that optional feature is absent. LightGBM settings are fixed and deterministic (400 trees, learning rate 0.05, 31 leaves, at least 50 samples a leaf, seed 0), fitted on the train split's labelled regions.
- **Gap, relative.** The trace-probability channel is area-averaged down to input resolution, so a sharp 1-pixel trace arrives at 0.1–0.4. With the fixed 0.5 threshold, 90 % of columns were "gaps" in every region. A column is now a gap when its strongest probability within 1 mm of the trace is below half the region's median column strength. That gives a median gap of 0.003, and Spearman with log-error on train is 0.14.
- **Ink for baseline 2.** Each lead-input crop also shows the neighbouring leads (it adds 50 % of the box height above and below), and photographed or photocopied grids are dark, not red. Ink is therefore the dark, non-reddish pixels of the crop that are not on a long straight run (a third of the crop's width or height, searched over dark and red pixels together, because the lines cross). The digitizer's own grid fit is deliberately not used, because baseline 2 judges the digitizer. Ink only counts within 3 mm of the redrawn trace's vertical extent in each column. The 3 mm was fixed in advance, not picked for the best score.
- Without LightGBM (macOS needs `brew install libomp`), baseline 2 is still written, the report records the problem, and the command exits 1.

**Consequences.** On the Mac sample (1,696 train regions), Spearman with log-error was 0.47 for jump, 0.39 for entropy, 0.14 for gap and −0.07 for pad. Baseline 2 is near zero (−0.10 to 0.04 over band widths of 1.5, 3 and 6 mm, and either term alone). On these pages most label error does not show as a redrawn trace off its ink: a trace can sit on the printed ink and still be wrong in calibration, timing or lead. Baseline 2 is kept as specified. It is the bar for "the model sees more than the overlay", not a strong competitor. The numbers that count are the full build's (GPU stage 4 report).

### ADR-040. The C2 scorer, as built

**Status:** accepted (GPU stage 7 preparation, 2026-12-11).

**Context.** Calibration (C3) and evaluation (E2) need every calibration and test region scored by the ensemble and by each ablation, in the prediction format the baselines already use (section 4.5). Validation scores cannot stand in: the validation split chose each member's best epoch.

**Decision.**
- `ecgqg score --runs <run dirs> --split S --out <table>` (`src/ecgqg/learn/score.py`) decodes each shard sample once, passes it through `model_input()` (the trainer's own function) and runs every member on it. Per region: u is the members' mean scalar output, sigma their population standard deviation (0 for one member), the error map their position-wise mean, and `members` each member's u. An ablation is an ensemble of one, named with `--model-id` or by its runs' parent directory.
- Members must agree with the shards on split hash, digitizer commit, renderer version and label table, and with each other on the input definition. Otherwise the command refuses with exit 2 and writes nothing.
- Precision, batch size and loader workers come from the machine config (bf16 autocast on CUDA, as in validation). torch.compile and cuDNN autotuning are off and cuDNN's deterministic kernels are on (`DeviceProfile.deterministic()`), so a rerun on the same machine reproduces every number.
- Beside the table go `<table>.report.json` (the split's metrics against its labels, per-member metrics, device and precision, member checksums, timing) and a stamp. A table whose stamp records the same members, shards, code, device class, precision and batch size is not recomputed. `scripts/gpu_session.sh` gains a `score:<run group>:<split>` step that writes `$WORK/predictions/<split>_<group>.parquet`.

**Consequences.** On the Mac, a 512-region sample of the real calib split gave ensemble Spearman 0.990 (members 0.987–0.989) at 47 region-scores/s on MPS, so a full Mac scoring of calib and test for all seven models would take about 2.5 h. The RTX does it in minutes. The batch size is fixed for the scoring run, but the runtime inspector (D4) scores 16 regions an image, so the two can differ at bf16 rounding level for the same region. That is within one device class and does not touch the guarantee, which needs calibration and test to be scored the same way. D4 must still use the bundle's precision.

### ADR-041. The C3 calibrator, as built

**Status:** accepted (plane C, 2026-12-11).

**Context.** Section 7 fixes the method: Learn-then-Test over the percentiles of the calibration scores for the accept threshold, a conformal factor for the error bound, and a strict variant with one region per record. Building it raised details the text leaves open: how ties and infinite scores enter the percentile grid, what an `accept_none` point stores as its threshold, how the strict variant is compared with the main one, and how the calibration stays tied to the scores and the device that produced them.

**Decision.**
- `ecgqg calibrate --pred --labels --splits [--grid configs/operating_points.yaml] --out calibration.json [--units regions|strict]` (`src/ecgqg/learn/calibrate.py`). The grid file holds δ = 0.10, α_b = 0.10, `min_accept` 50, τ ∈ {0.05, 0.1, 0.2} mV × α ∈ {0.05, 0.10, 0.20}, the headline point (τ 0.1, α 0.10, named `headline`; the others are `tau<τ>_alpha<α>`) and the strict variant's seed.
- **Candidates** are the 1st–100th percentiles as observed values (`inverted_cdf`), with ties merged and non-finite values dropped, starting at the first that accepts `min_accept` units. The p-value is the binomial CDF, and the walk stops at the first p > δ.
- **`accept_none`** stores `threshold_u = -inf` (written as `-Infinity` in the JSON), so even a consumer that ignores the flag accepts nothing. Its yield and false-accept rate are 0.
- **q̂** is the same at every point, because it depends only on α_b.
- **Both variants are always computed.** The report gives each point's search for both: candidates, number passed, A, B, p at λ̂, and p at the next candidate. `--units` chooses which variant goes into `calibration.json` (default `regions`). The strict threshold is also applied to every calibration region. It counts as **much tighter** when it accepts less than 80 % of what the main threshold accepts there, and the design then asks for the strict file to be bundled. Too few records for a strict q̂ does not stop the main calibration; it only refuses `--units strict`.
- **Refusals (exit 2, nothing written):**
  - predictions or labels with another split hash than the split file;
  - predictions and labels from different digitizer commits;
  - more than one `model_id`;
  - a prediction outside the calibration split;
  - a label whose record the split file does not put in calib;
  - any calibration region with an ok label but no score, or a score without an ok label;
  - a NaN score;
  - an invalid grid.
- **The report** (`calibration.json.report.json`) records the inputs and their sha256, the grid, the code hash, the sha256 of the `calibration.json` it describes, and the scorer report's device class, precision, batch and member checksums. A table with no scorer report beside it can still be calibrated (baselines for E2), but C4 refuses it.

**Consequences.**
- **On the RTX scores** (ens_v1, 30,912 calibration regions, 297 records), all nine points have a threshold. At the headline point the threshold is u ≤ −1.991: 82.0 % of regions are accepted, with an 8.8 % false-accept rate. Applied to the held-out test split it gives 83.5 % and 8.2 %, and every point's test rate stays at or below its α. q̂ = 1.113, and the bound covers 90.8 % of test regions. The strict variant is nowhere much tighter (ratios 0.95–1.02), so the main file is bundled.
- **The fixed sequence has a weak start.** The strictest candidate accepts only about `min_accept` units, and the walk ends at its first failure, so a calibration set that is noisy there can end `accept_none` although looser thresholds would pass. This is the price of the guarantee without a multiple-testing correction. In a simulation with 2,000 units, 12 % of sets ended `accept_none`. On the real data the first candidate accepts 320 regions, the first 50 candidates pass at the tightest points, and the problem does not arise. It matters for small calibration sets: the strict variant (297 units) or a reduced Mac calibration.
- The percentile grid is computed from the calibration scores themselves, as section 7.2 specifies; the binomial test does not account for that. The held-out test rates above are the practical check.

### ADR-042. The C4 bundle packager, as built, and one bundle per device class

**Status:** accepted (plane C, 2026-12-11).

**Context.** Section 4.6 gives the bundle's layout and section 3 C4 its refusals. The device-class rule (GPU stages document; `docs/status-questions-2026-12-11.md`) adds a requirement the contract does not state: a calibrated threshold holds only for the digitizer device class and scorer precision that produced the calibration scores, and the MVP demo will likely run on the Mac while the scores so far come from the RTX. The contract's interface also names no prediction table, so the bundle must reach the scores through the calibration.

**Decision.**
- `ecgqg bundle --runs <run dirs> --calibration calibration.json --digitizer-device cpu|mps|cuda [--digitizer-placement auto|gpu|hybrid] --out bundles/<version> [--version] [--timeout] [--operating-point]` (`src/ecgqg/learn/bundle.py`). The version defaults to the directory name.
- **Bundle contents:**
  - `model/member_k.pt`;
  - `calibration.json`, plus C3's `calibration.report.json`;
  - `runtime.yaml`, holding its schema version, the bundle version, `model_id`, the default operating point, the calibration units, the scorer's device class, precision, GPU, torch version and batch (from the scorer report, through the calibration report), the digitizer's device class, placement and time limit, and each member's file, seed, sha256 and source;
  - `manifest.json`, holding the sha256 of every other file and the digitizer weights' hashes.
- The bundle is assembled in a hidden temporary directory and renamed into place, so it either appears complete or not at all.
- **The digitizer's device class is given on the command line.** The scores do not record how their pages were digitized (the cache ledger does). It is required, with no default, so a Mac bundle cannot be labelled CUDA by accident.
- **Refusals:**
  - the output exists (a bundle is never overwritten);
  - the default operating point is missing;
  - the calibration's digitizer commit or renderer version differs from this code's;
  - the calibration report is missing or describes another file;
  - the report names no scorer;
  - the scores are of another model or another split;
  - a run's split hash, digitizer commit or renderer version differs from the calibration's;
  - the members' input definitions differ;
  - the runs' checksums, as a multiset, differ from those that produced the calibration scores (this catches a missing, extra or retrained member);
  - a copy that does not hash like its source.
- **`load_bundle()`:**
  - verifies every manifest file's hash;
  - checks that `calibration.json`, `runtime.yaml` and each member are listed;
  - checks the renderer version, digitizer commit and weights against this code, and the calibration's provenance against the manifest;
  - checks the runtime schema, the default point and a shared input definition;
  - loads the members on the CPU.
- **`device_mismatch()`** lists the differences between a machine and the bundle in scorer device class, precision and digitizer device class. The runner (D1) will refuse to gate on a mismatch unless told to run uncalibrated.
- **One bundle per device class.** `v1-cuda` comes from the RTX scores (built 2026-12-11). `v1-mps` comes from a Mac calibration: digitize the 2,070 calib pages on MPS (hybrid), then labels, shards, scoring on MPS, calibrate, and `bundle --digitizer-device mps`. That run takes about 4–5 h and is scheduled for a night, not yet run.

**Consequences.**
- `data/bundles/v1-cuda` (546 MB, 5 members) loads on the Mac in 0.3 s.
- Its members, run on MPS in bf16 over 512 test regions of the RTX-digitized shards, differ from the RTX scores by at most 0.009 in log-error (mean 0.0008, Spearman 0.99999), and change no headline decision (426 of 426 accepts agree).
- So the scorer's device moves scores very little. The open question for the Mac is the digitizer, which the Mac calibration answers.
- `device_mismatch` on the Mac correctly reports the scorer and digitizer classes, `cuda` against `mps`.

### ADR-043. The runtime plane (D1–D6), as built

**Status:** accepted (plane D, 2026-12-11).

**Context.** Plane D turns a folder of ECG page images into packages using one release bundle (sections 3 D1–D6, 4.7, 5.2, 5.3, 7.4, 7.5). Four questions arose that the contract leaves open:
- what the runtime does on a machine the bundle was not calibrated for (the RTX bundle on the Mac);
- what a non-standard layout gets;
- where per-region detail goes, since `summary.json` is per lead;
- how a re-run recognises its own packages.

**Decision.**
- **Modules** (`src/ecgqg/runtime/`):
  - `intake.py` (D2);
  - `inspector.py` (D4);
  - `gate.py` (D5);
  - `package.py` (D6);
  - `runner.py` (D1, plus D3: the adapter call with the bundle's time limit).
- **The command:**
  ```
  ecgqg run --input --output --bundle [--operating-point] [--overwrite] [--allow-uncalibrated]
            [--machine] [--digitizer-device] [--digitizer-placement]
  ```
- **D2.** The format is told by the file's first bytes (JPEG, PNG, TIFF), not its name. A file that is not an image, or does not decode, gets `UNREADABLE`. A short side under 1000 px gets `LOW_RESOLUTION` (B1's `MIN_SHORT_SIDE`, so build and run accept the same images).
- **D4.** Each region goes through `render` → `codec.canonical` → `model_input`, the exact path of the shards the scores were calibrated on (ADR-026). All regions of an image go through each member in one batch, in the machine's precision.
  - A region that fails to render, or whose output is not finite, gets u = +∞ and is flagged with its reason.
  - The rhythm lead takes its worst tile.
- **D5.**
  - Accept u ≤ λ̂; never at `accept_none`.
  - Bound = max(q̂ · e^u − 0.01, 0).
  - Suspect spans are error-map positions above log(τ + 0.01), merged.
  - Repair calls A4's `repair()` with the accepted regions and their bounds, and applies a rebuild only when its bound is ≤ τ. A repaired lead's signal is replaced in its window wherever the rebuild has a value, and its spans are cleared.
  - **A non-standard layout is flagged whole.** Its regions were never labelled (ADR-032), so no threshold describes them.
- **D6.**
  - A package is built in a hidden directory and renamed into place. `--overwrite` swaps it with the old one.
  - Signals: CSV (13 columns, 5 decimals, empty cell for no sample) and WFDB (16 bit, 1 µV units, missing samples as WFDB's NaN code). The digitizer's own signals are always written beside them.
  - The overlay is drawn on the straightened page. Box colour: green accepted, blue repaired, red flagged; rhythm tiles by their own decision. Suspect spans are shaded and each box is labelled with its u.
  - **Additive files, outside section 4.7:** `inspection.json` per package (each region's u, members, spread, bound, decision and render error; per-lead notes; the digitizer's orientation and passes; stage timings; whether the run was calibrated) and `run_info.json` beside the run report (bundle, devices, operating point, calibration match, timings). `summary.json` and `run_report.json` keep their contract schemas.
- **D1.**
  - The bundle is loaded and verified once. Both models are held for the whole run.
  - **On a machine whose scorer device class, precision or digitizer device class differs from the bundle's `runtime.yaml`, the run is refused (exit 2)**, unless `--allow-uncalibrated`. Then it runs with the bundle's thresholds, and `run_report.md` (a warning box), `run_info.json` and every `inspection.json` say that the guarantee does not cover this device.
  - Every non-hidden file under `--input` is a job, so stray files show up as rejected rather than disappear.
  - A package is matched to its input by the content hash in `summary.json`, so a renamed or moved file is still skipped.
  - Package names are the file stem, prefixed with any subfolders and suffixed with the image id when taken.
  - An exception anywhere in an image's processing writes a rejected package (`DIGITIZER_ERROR`, with the traceback in `inspection.json`). An inspector exception after digitization flags that image's leads instead. A disk error aborts the run (exit 3).

**Consequences.** The product runs end to end on the Mac with the CUDA bundle, as an uncalibrated run until the Mac bundle exists (results.md, plane D).

**Open question, for a decision: the repair rule.** On 1,932 RTX-digitized calibration pages:
- 349 flagged limb leads could be rebuilt, and 47 passed the bound ≤ τ rule and were applied;
- only **55 %** of the applied rebuilds have a true error ≤ τ, against about 92 % for accepted leads;
- the propagated bound held for 82 % of rebuilds.

The triangle-inequality bound needs every source's bound to hold at once. Each source holds about 90 % of the time on its own, and the sources' errors on one page are correlated, through shared calibration, timing and gain. So "repaired" is currently much less reliable than "accepted". The options are:
- (a) keep the contract rule and report repaired leads separately (the current behaviour);
- (b) turn repair off by default;
- (c) calibrate the repair cut-off on the calibration split, the way the gate is calibrated.

Until this is decided, consumers should treat `repaired` as "rebuilt, not verified".

### ADR-044. The Mac bundle v1-mps, calibrated on a third of the calibration pages

**Status:** accepted (2026-12-12).

**Context.** The MVP demo runs on the Mac, and the calibrated threshold holds only for the device class that produced the calibration scores (ADR-042). The RTX bundle `v1-cuda` therefore runs on the Mac only as an uncalibrated run. Section 7.1 calibrates on every calibration-split region, but on the Mac every page must be digitized again: 2,070 pages at about 815 pages/h, so 3.5–4.5 h in all. The user asked for a shorter run.

The size was chosen by recalibrating on random page subsets of the RTX calibration scores and applying each result to the full RTX test split (20 draws per size). At ⅓ of each record's pages (591 pages, 9,456 regions):
- 83.0–84.2 % of test leads were accepted, against 83.4 % with every page;
- the share of accepted test leads that were bad stayed at most 9.0 % (α = 10 %);
- at every operating point the worst draw stayed at or below 0.95 α, and no point ended `accept_none`.

Even one page per record kept every point within its α. Pages of one record show the same recording, so most of the information is in the 297 records, not in their ~7 pages each.

**Decision.**
- **The subset.** `scripts/calib_subset.py` keeps every calibration record and takes max(1, round(⅓ n)) of its n pages in a fixed hash order (salt `calib-subset-v1`), so the scan/photo mix is sampled, not chosen. Pages that failed on the RTX stay eligible. That gave 591 pages: 260 photos, 242 scans, 89 other, against 888 / 888 / 294 in the split. The list is in `data/calib_mps/calib_subset.json`.
- **The run.** `scripts/device_calibration.sh` runs digitize-all (MPS, hybrid placement, 1 worker), labels, shards, score, calibrate and bundle, each resumable, at `nice 10`, and under `caffeinate -ims` on macOS: an idle Mac slept 15 min in the first run.
- **The scorer.** C2 no longer requires the members' training label table: a device calibration labels its own digitization (fix commit 04599c0). The split hash, digitizer commit and renderer version still must match, and the report records whether the label table is the training one.
- **Scope.** `v1-mps` is the bundle for runs on this Mac (scorer MPS/bf16, digitizer MPS/hybrid). The research results (E2, the write-up) stay on the full calibration split with the RTX scores, as section 7 specifies. The subset is a departure from section 7.1 and holds only for the device bundle.

**Consequences.**
- **Digitizing.** 587 of the 591 pages were digitized and 4 failed with `NO_LAYOUT`, the same 4 that failed on the RTX. Two pages that failed on the RTX succeeded on the Mac.
- **Labels.** 8,848 regions labelled (284 records; 332 regions of non-standard layouts are unlabelled, by design). Median error 0.050 mV and 24.4 % above 0.1 mV, as on the RTX.
- **Scores.** Scoring took 11.6 min on MPS. The Mac scores rank the Mac's own errors as well as the RTX's did: Spearman 0.984, AUROC at 0.1 mV 0.989.
- **Calibration.** It matches the RTX one closely. Headline u ≤ −1.967 against −1.991; yield 0.830 against 0.820; false-accept rate 0.091 against 0.088; q̂ 1.1129 against 1.1132. The other eight points' thresholds are within 0.05, and the strict variant is nowhere much tighter.
- **End to end.** With `v1-mps`, the 12 held-out test pages run as a calibrated run, with no mismatch. Against the truth, 6.7 % of 178 accepted regions are bad, all 14 flagged regions are bad, and the bound covers 95.5 %.
- **Limits.** That last check covers only 3 test records, since only they have raw pages on the Mac. A larger held-out check needs test pages copied from the RTX machine. The Mac's elapsed time was 50 min digitizing (34 min of work), 1 min labels and shards, and 33 min scoring (12 min of work); both gaps were sleep.

## Plane E, E2 (2026-12-12)

### ADR-045. The E2 evaluator, as built

**Status:** accepted (2026-12-12).

**Context.**
- **The interface is underspecified.** The contract's interface (`ecgqg evaluate --pred predictions/ --labels labels.parquet --calibration calibration.json --out results/`) names one calibration. But section 8 compares the model, both baselines, the ablations and the strict variant, each under its own calibration.
- **Some inputs are missing.** Section 8 needs page-level work (repair true error, example overlays, the Stage 4 consistency check) and per-region SNR and Pearson. That needs the test split's ground truth and label diagnostics, which stayed on the RTX machine.
- **Figure 1 needs more points.** It plots yield against τ, and the release grid has only three tolerances.

**Decision.**

*Inputs.*
- **`--pred`** takes several directories, and every `test_*.parquet` in them is one scorer (other files are never opened).
- **`--calibration`** takes one `calibration.json` per scorer. The strict thresholds come from the calibration report beside each file, so no extra files are needed.
- **`--model`** names the scorer the guarantee and the success criteria are about.
- **Optional inputs:** `--diagnostics` (default beside the labels), `--cache` with `--index` (for repair, overlays and consistency), and `--runtime-out` (runtime folders). When absent, their results are left out and `metrics.json` lists what is missing.

*Refusals.* Exit 2, with nothing written, for:
- a prediction row outside the test split;
- a scorer that does not cover the labelled test regions exactly;
- another split hash or digitizer commit;
- two tables of one scorer;
- a calibration with no test predictions.

*Evaluation grid.* `configs/eval_grid.yaml` holds τ {0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3} × α {0.05, 0.10, 0.20}. Each Learn-then-Test search is independent, so the release grid's nine points come out identical to the bundle's. `scripts/evaluate_all.sh` checks this on every run. The grid is never bundled.

*Single member.* `scripts/member_tables.py` cuts member 0's tables from the stored ensemble tables (u = members[0]), which are then calibrated like any scorer. Only the ensemble's mean map is stored, so the member's localisation is not measured.

*Statistics.*
- **Intervals.** 90 % record-level bootstrap: 1,000 multinomial draws of the 297 records, seed 0. The same draws serve every scorer and point, so comparisons are paired.
- **SNR** = 20 log10(flat_mv / error_mv) from the label diagnostics, both offset-free over the window at the best shift.
- **Error anatomy** follows 8.1 (scale first, then timing, then shape). Beside it, a second grouping counts a scale error only when Pearson r ≥ 0.9, because the contract's rule puts 98.8 % of bad regions in scale.

*Page level.*
- **Gate decisions** come from the runtime's own `decide()` (D5), fed with the stored scores and the cached digitizer result. Regions without a label have no stored score and are flagged, as an unscorable region is at run time.
- **Repair.** Every rebuild `repair()` offers is scored against the truth with the label builder's `region_error()`, applied or not. The evaluator stops if its bound ≤ τ rule disagrees with the gate's repaired status.
- **Consistency** (Stage 4). Each runtime package's lead statuses are compared with `decide()` under the bundle and operating point named in its `run_info.json`.

*Figure 4's pages* are chosen by rule:
- the scan of median worst score among pages with every region accepted;
- the applied repair with the smallest true error;
- from another record, the page of median error among those whose only non-accepted region is a chest lead with suspect spans.

*Determinism.* `digest.txt` hashes `metrics.json` (without its timestamp, commit and run times) and every table. PNGs are written without the software tag.

*The test truth.* `scripts/fetch_truth.py` fetches the 297 test records' `.hea`/`.dat` from Kaggle (594 files, 36 MB) and cuts a relabel work folder. `ecgqg labels` then rebuilds the test labels and diagnostics from the RTX cache. `scripts/evaluate_all.sh` checks they equal the RTX labels.

**Consequences.**
- **One command and a clean checkout.** Every result regenerates with `scripts/evaluate_all.sh` in 1.5 min on the Mac's CPU. The clean clone of `0576ca3` reproduced the digest `24c19a17…` and every figure byte.
- **The labels reproduce.** The rebuilt test labels equal the RTX labels exactly, which is also a cross-machine check of B4.
- **Stage 4 passes.** The runtime and build paths agree on 312 of 312 lead statuses over two demo runs.
- **The results that change the picture:**
  - the ablations and the single member match the ensemble's yield at every τ ≥ 0.05;
  - four acquisition or artifact groups exceed α (marginal guarantee);
  - applied repairs are 71 % within τ;
  - baseline 2 accepts nothing at τ ≤ 0.15.
- **Not covered.** Criterion 3 is checked on the machine that built the bundle, not a fresh one. The evaluation is about the RTX device class (`v1-cuda`); `v1-mps` has only the 12-page check.

## Release format (2026-12-13)

### ADR-046. Release bundles hold safetensors members and describe the model in runtime.yaml; a demo with expected results checks a setup

**Status:** accepted (2026-12-13).

**Context.** The bundles are to be published for others to download and run. A review of the release raised three points:
- **Pickles.** A `.pt` member is a pickle, and loading an untrusted pickle can run code. Every load already used `torch.load(..., weights_only=True)`, but a public release should not depend on that flag.
- **Training config inside the weights.** The architecture and input definition came from the training config stored inside each `.pt` member, not from the bundle's own description. `runtime.yaml` did not name the architecture, input, normalisation, output meaning or ensemble rule.
- **The digitizer and the demo.** The digitizer is part of the inference environment, and someone who clones the repository needs a way to confirm their setup reproduces ours.

**Decision.**
- **Bundle schema 1.1.** Members are `model/member_k.safetensors`: tensors only, nothing executable. Training still writes `.pt` (it also carries optimiser state and provenance), and `ecgqg bundle` converts each member when it packages it.
- **`runtime.yaml` gains a `model` section:**
  - `architecture`: the class, timm backbone, head width, dropout and map length;
  - `input`: channels, size, dtype and value range, and where the input comes from (the renderer version is in the manifest);
  - `normalization`: per-channel mean and std, read from the weights' own buffers;
  - `outputs`: what the scalar and the map mean;
  - `ensemble`: u is the mean of the members' scalars, σ their population std, the map their position-wise mean, and II-rhythm the largest tile u;
  - `timm`: the version used.
- **`load_bundle` rebuilds members from `runtime.yaml` alone.** It refuses:
  - normalisation that differs from the weights' buffers;
  - an ensemble rule other than the one the code implements;
  - any member format but safetensors.
  An architecture that does not fit the weights fails when the weights are loaded into it. Each member records `source_sha256`, the `.pt` checksum the calibration report names, so the chain from bundle to calibration scores stays checkable.
- **Schema 1.0 bundles are refused** with the conversion command. `ecgqg bundle-convert --src <1.0> --out <new>` rewrites one:
  - the calibration and its report are copied byte for byte;
  - every tensor is written, read back and compared with `torch.equal`;
  - the manifest's provenance is carried over.
  `v1-cuda` and `v1-mps` were converted to `v1.1-cuda` and `v1.1-mps`; the originals are kept.
- **Digitizer pin.** The digitizer stays outside the pip lock (ADR-002): `make setup` fetches the pinned commit and checks its weights, and the adapter refuses any other commit or weights at run time. `tests/test_release_pins.py` checks that `scripts/fetch_digitizer.sh` and the adapter name the same commit and weight hashes. It also checks that every package on the inference path is pinned exactly in both locks. `safetensors` is now a declared dependency (the learn extra); the locks already pinned it (0.8.0), through timm.
- **Demo.** `demo/inputs` holds five inputs: two photos, a scan, a PDF and a thumbnail. `demo/expected/v1.1-mps.json` holds each image's status and each lead's decision and u. `make demo` runs them and `scripts/demo_check.py` compares:
  - statuses and reasons must match exactly;
  - |Δu| must be at most 0.05;
  - a decision may differ only where the recorded u is within 0.05 of the threshold (reported as borderline).
  A run on another device class lists its differences without failing. `evidence/runtime/` uses the same five inputs rather than its own copies.

**Consequences.**
- A downloaded bundle can be loaded without trusting it to run code, and read without the training config.
- The converted Mac bundle reproduces the old one exactly: on the five demo inputs, every u and decision equals the `v1-mps` run's at zero tolerance.
- `expected/v1.1-cuda.json` still needs one demo run on the RTX 5090.
- Bundles are the same size, because safetensors stores the same float32 tensors.
