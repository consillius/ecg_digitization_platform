# ECG digitization with learned error inspection

Paper ECGs are still everywhere: printed, photographed with a phone, scanned. Digitizers can turn
such an image into signals, but they do not tell you which leads came out right. A misread lead
looks just as clean in a CSV as a correct one.

This project wraps an open-source digitizer ([Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer))
with a **learned inspector**. For every lead it digitizes, a neural network predicts how far the
extracted signal is from the true signal, in mV. A calibrated threshold then **accepts** the lead
or **flags** it for review. The threshold comes with a statistical guarantee: at the default
setting, **at most 10 % of accepted leads have an error above 0.1 mV** (with 90 % confidence), for
pages like those it was calibrated on.

On 297 held-out records (1,929 pages), the inspector accepts **83.5 %** of leads. Only **8.2 %** of
the accepted leads have an error above 0.1 mV, against the 10 % target.

> Research software. It judges digitization quality, not the ECG itself, and is not a medical device.

---

## Example

**Input:** a phone photo of a printed 12-lead ECG, taken sideways
(`demo/inputs/photos/D1_000121_06.jpeg`).

<img src="docs/images/example_photo_input.jpg" alt="Phone photo of a printed 12-lead ECG, taken sideways" width="420">

**Output 1: the overlay.** The page is straightened, and each lead region is outlined in its decision.
<span>🟩</span> accepted, <span>🟥</span> flagged; shaded columns are spans the model marks as suspect.
Each box carries the lead's score u: lower is better, and a lead is accepted when u ≤ −1.967.

![Overlay: 7 leads accepted (green), V1–V6 flagged (red)](docs/images/example_photo_overlay.jpg)

The limb leads and the rhythm strip are accepted. All six chest leads (V1–V6) are flagged: their
error bounds are 0.19–0.49 mV, above the 0.1 mV tolerance.

**Output 2: the signals.** All 13 leads in mV at 500 Hz, as CSV and as a WFDB record, each with its
decision, score and an error bound.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/example_photo_signals_dark.png">
  <img src="docs/images/example_photo_signals_light.png" alt="Extracted signals of II-rhythm, II, I (accepted) and V2, V1 (flagged), with score and error bound per lead">
</picture>

**Output 3: the per-lead summary** (`summary.json`, shortened):

```json
{
  "source_path": "photos/D1_000121_06.jpeg",
  "bundle_version": "v1.1-mps",
  "operating_point": "headline",
  "status": "processed",
  "leads": {
    "II": { "status": "accepted", "u": -3.05,  "error_bound_mv": 0.043, "suspect_spans_s": [] },
    "I":  { "status": "accepted", "u": -2.10,  "error_bound_mv": 0.126, "suspect_spans_s": [[0.31, 0.52], [0.94, 1.04], [1.67, 1.77]] },
    "V2": { "status": "flagged",  "u": -0.80,  "error_bound_mv": 0.488, "suspect_spans_s": [[5.00, 5.10], [5.52, 5.63], "..."] }
  }
}
```

A clean scan, for contrast (`demo/inputs/scans/D1_000861_04.jpeg`): all 13 leads accepted.

| Input | Output overlay |
|---|---|
| <img src="docs/images/example_scan_input.jpg" alt="Scanned 12-lead ECG" width="400"> | <img src="docs/images/example_scan_overlay.jpg" alt="Overlay: all 13 leads accepted" width="400"> |

An input the product cannot use is rejected with a reason and never half-processed. In the demo,
a PDF is rejected as `UNREADABLE` and an 800 × 620 px thumbnail as `LOW_RESOLUTION`.

---

## How it works

```mermaid
flowchart LR
    A[ECG image<br/>photo or scan] --> B[Intake<br/>format, resolution]
    B --> C[Open-ECG-Digitizer<br/>pinned commit]
    C --> D[Renderer<br/>6-channel image<br/>per lead region]
    D --> E[Inspector<br/>5-model ensemble<br/>→ score u per lead]
    E --> F[Gate<br/>u ≤ threshold?]
    F -->|yes| G[accepted]
    F -->|no| H[flagged]
    G & H --> I[Package<br/>signals, summary,<br/>overlay, report]
```

1. **Digitize.** Open-ECG-Digitizer finds the grid and the leads, straightens the page and extracts
   13 signals: 12 leads plus the lead II rhythm strip.
2. **Render each lead region** as a 6-channel image: the RGB crop of the page, the extracted signal
   drawn back onto it, the detected grid, and the digitizer's trace probability. The inspector sees
   both the page and what the digitizer made of it.
3. **Inspect.** Five ConvNeXt-Tiny networks (same architecture, different seeds) each predict the
   region's error, ln(e + 0.01) where e is the RMS error in mV, plus where along the lead it sits.
   Their mean is the score u.
4. **Gate.** u is compared with a threshold found by Learn-then-Test calibration on held-out pages.
   That calibration is what makes the guarantee hold. u also converts to an error bound in mV.

The model was trained on the digitizer's own mistakes. Every page of the
[ECG-Image-Database](https://www.kaggle.com/datasets/physionet/ecg-image-database) (PTB-XL and Emory subsets) was digitized, and each lead
was compared with its ground-truth signal. The network learned to predict that error from the image.

### Results on the test split

297 records, 1,929 pages and 30,864 lead regions that no training or calibration step saw.

| Scorer | Leads accepted | Accepted leads that are bad (target ≤ 0.10) | Spearman ρ |
|---|---|---|---|
| **Inspector (this project)** | **83.5 %** | **0.082** (90 % CI 0.077–0.087) | 0.985 |
| Baseline 1: LightGBM on digitizer internals | 69.6 % | ≤ 0.10 | 0.761 |
| Baseline 2: render-and-compare, no learning | 0 % | — | −0.099 |

The guarantee covers the population as a whole. On rotated (0.127) and mould-damaged (0.122) pages
the bad share among accepted leads is above the target. See [Limitations](#limitations) and the
full report in [evidence/evaluation/report.md](evidence/evaluation/report.md).

---

## Quick start: run it on your own images

**Requirements:**
- macOS on Apple silicon, or Linux x86_64 with an NVIDIA GPU (driver ≥ 580; the lock installs
  PyTorch for CUDA 13);
- [uv](https://docs.astral.sh/uv/) and git.

Python 3.12 is installed by `make setup`.

```bash
git clone https://github.com/consillius/ecg_digitization_platform
cd ecg_digitization_platform
make setup          # .venv with exact package versions + the digitizer at its pinned commit (~150 MB)
```

Download the trained model from Hugging Face, `v1.1-mps` on a Mac or `v1.1-cuda` on NVIDIA:

```bash
hf download consillius/ecg_digitizer_inspector --include "v1.1-mps/*" --local-dir data/bundles
```

Check that your setup reproduces ours. This runs 5 demo inputs, takes about a minute, and prints `MATCH`:

```bash
make demo BUNDLE=data/bundles/v1.1-mps
```

Run it on a folder of your own images (JPEG, PNG or TIFF; short side ≥ 1000 px):

```bash
.venv/bin/ecgqg run --input my_ecgs/ --output out/ --bundle data/bundles/v1.1-mps
```

On a CPU or another GPU, add `--allow-uncalibrated`. It runs, but the 10 % guarantee only holds on
the hardware class a bundle was calibrated for, so the run report and every package say the guarantee
does not apply.

### What you get

```
out/
  run_report.md            one line per image: status, accepted / repaired / flagged leads
  run_report.json, run_info.json
  <image name>/
    summary.json           per lead: accepted | repaired | flagged, score u, error bound (mV), suspect spans (s)
    signals.csv            5000 rows (10 s × 500 Hz) × 13 leads, in mV; empty cell = lead not printed there
    signals.hea/.dat       the same as a WFDB record (wfdb.rdrecord("signals"))
    signals_digitizer.csv  the digitizer's raw output, before repair
    overlay.png            the straightened page with each lead's decision
    inspection.json        everything else: geometry, timings, per-member scores, calibration status
```

A flagged limb lead can be **repaired**: rebuilt from the accepted limb leads through the fixed
relations between them (I + III = II, and the augmented leads). This happens only when the
propagated error bound stays within the tolerance. Repaired leads are still less reliable than
accepted ones, so treat them as needing review.

---

## Reproduce from scratch

Everything, from the raw dataset to the published bundles, runs through `make` targets and the
`ecgqg` command. Each step skips work that is already done, so an interrupted run can be resumed.
We built on an Apple M5 Pro (development) and an RTX 5090 (the dataset build and training);
[docs/runbook-rtx5090.md](docs/runbook-rtx5090.md) is the GPU playbook.

```bash
# 1. data: ECG-Image-Database from Kaggle (35.5 GB); put KAGGLE_API_TOKEN=... in .env
make fetch-all

# 2. build plane: index, record-level split, digitize every page, error labels, training shards
make build-all DEVICE=cuda                 # DEVICE=mps on a Mac

# 3. train the 5-member ensemble (about 1 h per member on an RTX 5090)
make train-ensemble MODEL_CFG=configs/model.yaml

# 4. score the calibration split, calibrate, package
.venv/bin/ecgqg score --runs runs/ens_v1/seed* --split calib --out predictions/calib_ens_v1.parquet
.venv/bin/ecgqg calibrate --pred predictions/calib_ens_v1.parquet --labels data/build/labels.parquet \
    --splits data/build/splits.json --out calibration/calibration.json
.venv/bin/ecgqg bundle --runs runs/ens_v1/seed* --calibration calibration/calibration.json \
    --digitizer-device cuda --out data/bundles/v1.1-cuda

# 5. evaluate: baselines, then every metric, table and figure on the test split
.venv/bin/ecgqg baselines --labels data/build/labels.parquet --cache data/build/cache --out data/build/baselines
WORK=data/build scripts/evaluate_all.sh    # its header lists the inputs it expects
```

`ecgqg --help` lists every command, and each prints its own `--help`.

The thresholds only hold for the hardware class that produced the calibration scores. A bundle for
another class needs its own calibration, not retraining: `scripts/device_calibration.sh` digitizes
and scores a share of the calibration pages on the new machine. That is how `v1.1-mps` was made.

---

## Repository layout

| Path | What it holds |
|---|---|
| `src/ecgqg/core/` | Shared core: the digitizer adapter (pinned and verified), the lead renderer, lead algebra, the image codec |
| `src/ecgqg/build/` | Build plane: dataset fetch, index, split, batch digitization, error labels, training shards |
| `src/ecgqg/learn/` | Learning plane: the inspector model, training, scoring, calibration, bundle packaging |
| `src/ecgqg/runtime/` | The product (`ecgqg run`): intake, inspection, gating, repair, output packages |
| `src/ecgqg/eval/` | Baselines, evaluator, report and figures |
| `src/ecgqg/contracts/` | Every file format and table schema, validated on read and write |
| `configs/` | Model, machine, operating-point and evaluation-grid configs |
| `scripts/` | GPU sessions, device calibration, checks, demo check, evidence and figure generation |
| `demo/` | 5 sample inputs and the expected result per bundle ([demo/README.md](demo/README.md)) |
| `evidence/` | What the real runs produced: run reports, evaluation, training curves, bundle metadata, telemetry ([evidence/README.md](evidence/README.md)) |
| `docs/` | Design contract, decision records ([docs/adr.md](docs/adr.md)), build results ([docs/results.md](docs/results.md)), runbook |
| `tests/` | `make test`: 271 tests, about 3 minutes (`make test-fast` skips those that run the digitizer) |

Not in git, and fetched or rebuilt instead:
- `vendor/`: the digitizer, fetched by `make setup`;
- `data/`: the dataset, caches and bundles;
- `runs/`: training runs;
- the trained models, which are on Hugging Face.

---

## Limitations

- **The guarantee holds on average, not for every kind of page.** At the default point, rotated pages
  (0.127) and mould-damaged pages (0.122) exceed the 10 % target. Clean and generated pages are far
  below it (0.01).
- **One digitizer version.** The model learned the errors of Open-ECG-Digitizer at commit `345f44e`
  (v1.9.4). Another version invalidates the calibration, and the bundles refuse it.
- **Calibrated hardware:** Apple MPS and NVIDIA CUDA, both in bf16. Elsewhere it runs uncalibrated.
- **Standard layouts only** (3 × 4 plus a rhythm strip). Leads of other layouts are flagged.
- **Training data comes from one dataset** of PTB-XL- and Emory-derived printouts. Other printers,
  paper formats or populations may behave differently.

## Licence, credits and citation

The code in this repository is licensed under the [Apache License 2.0](LICENSE) (copyright notice in
[NOTICE](NOTICE)). The trained model on Hugging Face is not covered by it: its licence is still to be
decided, because it was trained on CC BY-ND data. Third-party software and data,
their licences and their citations are listed in [THIRD_PARTY.md](THIRD_PARTY.md). To cite this work,
use [CITATION.cff](CITATION.cff) (GitHub shows it as "Cite this repository").

It runs with, but does not include:
- [Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) (CC BY-SA 4.0), fetched at
  setup;
- the [ECG-Image-Database](https://www.kaggle.com/datasets/physionet/ecg-image-database), the training
  data and the source of the demo images. PTB-XL and the Emory records are its ground truth;
- [timm](https://github.com/huggingface/pytorch-image-models)'s ImageNet-22k pretrained ConvNeXt-Tiny.
