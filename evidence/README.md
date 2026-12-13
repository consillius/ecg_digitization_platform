# Run evidence

This folder holds what the pipeline produced when we ran it: example inputs and outputs, run reports,
the test-split evaluation, training curves, bundle metadata and telemetry logs. It lets you check the
results in `docs/results.md` and the paper without downloading 30 GB of data or the model weights.

It is generated, not hand-edited. `scripts/collect_evidence.py` copies a selection from the git-ignored
`data/` and `logs/` folders. On the way it replaces machine-specific paths (`/Users/…`, `/srv/…`) with
repository-relative ones and resizes overlay images above 2000 px to JPEG. Every file's sha256 is in
`SHA256SUMS`.

```
.venv/bin/python scripts/collect_evidence.py      # rebuilds evidence/ (README files are kept)
```

| Folder | What it shows | Produced by |
|---|---|---|
| `runtime/` | Real inputs, the packages the runner wrote for them, and the run reports | `ecgqg run` (D1) on the Mac |
| `evaluation/` | Every metric, table and figure on the held-out test split | `ecgqg evaluate` (E2) via `scripts/evaluate_all.sh` |
| `training/` | Config, provenance, final status and loss/metric curves of every trained model | `ecgqg train` (C1) on the RTX 5090 |
| `bundles/` | The release bundles without their weights: manifest, runtime settings, calibration | `ecgqg calibrate` + `ecgqg bundle` (C3, C4) |
| `telemetry/` | Raw logs from the GPU sessions and the Mac runs | every `ecgqg` command (JSONL) and `scripts/gpu_session.sh` |

---

## runtime/: what a user gets for a page

The command:

```
ecgqg run --input data/runtime_demo/in --output data/runtime_demo/out_mps --bundle data/bundles/v1-mps
```

Five of the 14 inputs are in `demo/inputs/`: two phone photos, one scan, and two inputs the runner
rejected. `demo/` also records what each should give, and `make demo` repeats this run and checks
the result.

| Input | Result |
|---|---|
| `photos/D1_000121_06.jpeg` | Photo taken upside down. Turned 180°, 13 leads digitized: 7 accepted, 6 flagged (V1–V6) |
| `photos/D1_000800_06.jpeg` | Photo, upside down. 9 accepted, 4 flagged (V2, V3, V4, II-rhythm) |
| `scans/D1_000861_04.jpeg` | Scan. All 13 leads accepted |
| `D1_000121_01.pdf` | Rejected: `UNREADABLE` (PDF is not an accepted format) |
| `thumbnail_small.jpg` | Rejected: `LOW_RESOLUTION` |

`calibrated_v1-mps/<image>/` is the package written for each input:

| File | Contents |
|---|---|
| `summary.json` | Per lead: `accepted` / `repaired` / `flagged`, the inspector's score `u`, the error bound in mV, and suspect time spans in seconds |
| `inspection.json` | The full record: digitizer geometry (orientation, px/mm, layout), calibration status, timings per stage, per-lead detail |
| `signals.hea` + `signals.dat` | The 13 leads as a WFDB record: 500 Hz, 10 s, 16-bit, 1000 units/mV. Read it with `wfdb.rdrecord("signals")` |
| `signals.csv` | The same signals in mV, one column per lead. Empty cells are parts of the strip the lead does not cover |
| `signals_digitizer.csv` | The digitizer's raw output before repair. It equals `signals.csv` when no lead was repaired |
| `overlay.jpg` | The straightened page. Each lead region is outlined in its decision's colour and suspect spans are shaded (the runner writes `overlay.png`; it is resized here) |

A rejected input's package holds only `summary.json` and `inspection.json`, which give the reason.

`run_report.md` is the per-run summary table. `run_report.json` and `run_info.json` hold the same
content for machines: the bundle used, the operating point and threshold, the machine's device class,
whether the run is calibrated, and timings.

`uncalibrated_v1-cuda_on_mac/` is the same 14 inputs run on the Mac with the CUDA bundle. The runner
detects the device mismatch, runs only because `--allow-uncalibrated` was passed, and puts a warning at
the top of the report. It shows why each device class needs its own bundle (see `bundles/`).

`demo_v1.1-mps/` is the same five inputs run with the bundle converted to the release format
(see `bundles/`). Every score and decision equals the `calibrated_v1-mps` run's.

`e2e_check.json` compares the Mac and RTX 5090 digitizer outputs on the same pages.

## evaluation/: does the guarantee hold on unseen data?

`report.md` covers 30,864 lead regions from 1,929 pages of 297 records that no training or
calibration step saw. It starts with the four success criteria. At the headline point (τ = 0.1 mV,
α = 0.1) the realised false-accept rate is 0.082 (90 % CI 0.077–0.087), below the target 0.10, and
83 % of regions are accepted. That beats both baselines. `metrics.json` holds the same numbers in
machine form. `tables/*.csv` and `figures/` are what the paper uses. `calibration/` holds the
thresholds fitted for each scorer, including the baselines and ablations. `digest.txt` is a hash of
the results: rerun `scripts/evaluate_all.sh` and compare it to confirm a clean regeneration.

## training/: how each model was trained

One folder per model: `ens_v1/seed0…4` are the five ensemble members. `abl_image_only` and
`abl_no_grid` are ablations.

| File | Contents |
|---|---|
| `config.yaml` | The full training config: backbone (ConvNeXt-Tiny), input 6 × 384 × 768, loss, optimiser, schedule, augmentation |
| `provenance.json` | What the model was trained on: split hash, labels sha256, digitizer commit, code commit, torch/timm versions, GPU |
| `status.json` | Final state: epochs, best epoch, best validation Spearman, stop reason |
| `metrics_epochs.csv` | Train loss and validation metrics per epoch |
| `metrics_steps.csv` | Loss and throughput every 50 steps |

| Model | Best epoch | Val Spearman |
|---|---|---|
| ens_v1 seed 0–4 | 10–11 of 12 | 0.983–0.984 |
| abl_no_grid | 5 | 0.982 |
| abl_image_only | 5 | 0.970 |

The weights themselves (`model.pt`, 114 MB each) are not in git. See "What is not here".

## bundles/: the release, minus the weights

A bundle is what `ecgqg run` loads:
- 5 member weight files;
- `calibration.json`: the accept threshold and error-bound factor per operating point;
- `runtime.yaml`: device class, precision, batch size, digitizer placement, and the `model` section
  (see below);
- `manifest.json`: the sha256 of every file, plus the digitizer commit and its weights' sha256.

`v1.1-cuda` and `v1.1-mps` are the release format (schema 1.1). Members are `.safetensors` files,
which hold tensors only, so loading them cannot run code. The `model` section of `runtime.yaml` says
everything needed to rebuild and feed a member without the training config: architecture, input
channels and size, normalisation, what the outputs mean and how the five members are combined.

`v1-cuda` and `v1-mps` are the same bundles in the earlier schema 1.0, with pickled `.pt` members. The
code no longer loads them. `ecgqg bundle-convert` produced the v1.1 bundles from them, with
tensor-identical weights and byte-identical calibration (ADR-046).

Both device classes share the **same five weight files** (identical sha256). They differ only in
calibration. MPS and CUDA compute slightly different numbers, and a calibrated threshold only carries
its false-accept guarantee for the device class it was fitted on. `v1-mps` was calibrated on the Mac,
on a third of the calibration pages.

## telemetry/: raw logs

- `rtx5090/sessions/*.log`: console output of every GPU session: digitizing the dataset, building
  labels and shards, training the five members (about 490 regions/s on the RTX 5090), scoring and
  calibration.
- `rtx5090/{calibrate,bundle}/*.jsonl` and `mac/{run,score,bundle,evaluate}/*.jsonl`: structured logs.
  There is one JSON object per line with `t` (UTC), `service`, `event` and either `message` or a
  payload such as `provenance`.
- `mac/sessions/device-calibration-*.log`: the Mac calibration run that produced `v1-mps`.

## What is not here

| Item | Size | Where it lives |
|---|---|---|
| Model weights (5 members, plus ablations) | 114 MB each | Published with each bundle release (see the top-level README) |
| ECG-Image-Database, PTB-XL | ~35 GB | Downloaded with `make fetch-all` (Kaggle) |
| Digitizer code and U-Net weights | 147 MB | Downloaded with `make vendor` (pinned commit, sha256-checked) |
| Digitizer cache, labels, shards | ~19 GB | Rebuilt with `make build-all` |

The example input images come from ECG-Image-Database and are redistributed under that dataset's licence.
