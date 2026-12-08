# Runbook: build and train on the RTX 5090 (Linux)

This runbook takes a fresh Linux machine with an RTX 5090 from `git clone` to a trained ensemble
member. Every step can be repeated: re-running a step resumes it or skips finished work. Do the
steps in order. Each step says what must be true before you go on, and what to send back.

**Ground rules**
- Never copy a cache, shards or runs from the Mac. A cache belongs to one device class and one
  adapter version, and the engine refuses to mix them (ADR-024, ADR-032).
- Run long jobs inside `tmux` (or `nohup`) so that a dropped SSH session does not kill them.
- The machine is shared. Before each long job, look at `nvidia-smi` and `df -h`. Never stop or
  touch other people's processes or files. If someone else's job holds the GPU, the measurements
  and the timings will be off: note it in what you send back.
- Settings come from files and Make variables, not from code edits. If a measurement says a
  setting should change (micro-batch, placement, workers), change the Make variable or
  `configs/machine/cuda.yaml` and commit that change.

## 0. Requirements

| Item | Requirement | Checked by |
|---|---|---|
| OS | Linux x86_64 (Ubuntu 22.04/24.04 or similar) | `make preflight` |
| NVIDIA driver | ≥ 580 (PyTorch 2.15 wheels are built for CUDA 13.2) | `make preflight` |
| Disk | ≥ 150 GB free on NVMe for `data/`: 72 GB while the dataset is extracted, then about 110 GB in use (dataset 36 GB, cache 28 GB, shards 41 GB, runs) once the archive is deleted (step 2). On 2026-12-08 the PC had 194 GB free | `make preflight` |
| Tools | `git`, `curl`, `make`, `tmux`, [`uv`](https://docs.astral.sh/uv/) | — |
| Network | github.com (code, digitizer weights), huggingface.co (ConvNeXt weights), kaggle.com (dataset) | `make preflight` |
| Secret | the Kaggle token, in `.env` as `KAGGLE_KEY=KGAT_...` (copy it by hand; it is not in git) | `make preflight` |

## 1. Install

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
git clone https://github.com/consillius/ecg_digitization_platform.git && cd ecg_digitization_platform
source scripts/remote_env.sh   # every shell: caches stay inside the checkout; git works in a shared folder
make setup          # exact versions from requirements/linux-cuda.txt, then the digitizer at its pinned commit
# put the Kaggle token in .env
make preflight      # -> data/preflight/env.json
make preflight-machine   # GPU stage 1: bf16 vs fp32, largest micro-batch, CUDA resume, offline weights
```

On a shared GPU, `preflight-machine` and `preflight-train` cap their own memory at what is free minus
3 GB (`--headroom-gb`), so a probe can never push someone else's job out of memory.

**Go on when** `make preflight` reports **0 FAIL**. Expected WARNs at this point: the dataset
is not downloaded yet; on a dirty checkout, the code is not a clean commit. If `import lightgbm`
warns, run `sudo apt install libgomp1`. LightGBM is needed only later (E1 baselines), not for
building or training.

Then run the test suite once: `make test`. Every test must pass or be skipped. Tests that need
PTB-XL records in `data/ptbxl` (not in git) skip here; the digitizer is exercised on real dataset
pages in step 4 instead.

## 2. Dataset

```bash
make fetch-all      # 36 GB archive, resumable, then extracted to data/ecg-image-database
make preflight      # the dataset line must now say 13770 of 13770
# only after the line above passes: free the 36 GB the archive still takes
rm data/ecg-image-database/_fetch/ecg-image-database.zip
```

## 3. Index and split (CPU, minutes)

```bash
make index split WORK=data/build
```

**Go on when** both commands exit 0. `data/build/index_report.json` shows `unaccounted_files: []`.

## 3b. Pilot slice (GPU stage 2)

```bash
.venv/bin/python scripts/pilot_slice.py --work data/build --out data/pilot   # the Mac's 182 images + 18 others
```

After step 4, digitize, label and shard `WORK=data/pilot` with the recommended placement, then compare
with the Mac by digests (`scripts/compare_device_classes.py`), run `make preflight-train
WORK=data/pilot` for the loader rate, and the overfit check (`make train MODEL_CFG=configs/overfit.yaml
WORK=data/pilot`). See `docs/gpu-stage-reports.md`.

## 4. Digitizer preflight (GPU, about 15–30 min)

```bash
make preflight-digitizer WORK=data/build     # -> data/preflight/digitizer.json
```

This stage:
- times 24 images of mixed variants with the whole digitizer on the GPU (`gpu`), then with
  only its U-Nets on the GPU (`hybrid`);
- compares the two placements' outputs;
- runs the real engine with 1, 2, 3 and 4 workers on 40 test images.

It ends with a **recommended placement** and a **recommended worker count**, and projects the
hours for the whole dataset.

**Go on when** it reports 0 FAIL. Note the two recommendations, and check that the projected
time fits the plan: test, calib and ≥ 5,000 train images on day 1. **Send back**
`data/preflight/digitizer.json`.

## 5. Digitize, label, shard (GPU, then CPU)

```bash
tmux new -s build
make digitize-all WORK=data/build DEVICE=cuda PLACEMENT=<gpu|hybrid> WORKERS=<k>
```

- The order is test, then calib, then val, then train. A restart (the same command) continues
  where it stopped, without digitizing anything twice. Ctrl-C finishes the images in progress,
  then stops.
- Progress is in the console and in `logs/digitize-all/*.jsonl`. Pages turned 180° are recorded
  in `data/build/cache/ledger.jsonl` (`"orientation_deg": 180`).
- Once test and calib are complete, labels and shards can start on the CPU while train digitizes
  (re-run them later for the rest):

```bash
make labels shards WORK=data/build
make check-plane-b WORK=data/build          # -> data/build/plane_b_report.json
```

**Stage 1 exit criteria (design contract, section 9):**
- test and calib fully digitized, labelled and sharded;
- train shards cover at least 5,000 images;
- the error distribution has been reviewed, including the share above each τ (see
  `data/build/labels_summary.json`), and the headline τ is confirmed or changed.

**Send back** `plane_b_report.json` and `labels_summary.json`.

## 6. Training preflight (GPU, about 5 min)

```bash
make preflight-train WORK=data/build         # -> data/preflight/train.json
```

This stage times the training step at 384 × 768 in bf16, with micro-batches 16, 32 and 64 and
with channels_last on and off; it also measures the shard loader with 10 workers. If the best
micro-batch or the channels_last setting differs from `configs/machine/cuda.yaml`
(micro-batch 32, channels_last true), change the file and commit it. Machine settings change
speed, not results (ADR-028).

The loader must outpace the GPU by 20 %. On the Mac, 5 workers sustained about 320 regions/s,
which is enough there but not obviously enough for a 5090. If preflight warns, raise
`loader_workers` towards the core count, try `loader_threads: 1` or `2` in
`configs/machine/cuda.yaml`, and re-run `make preflight-train` until the loader line passes.

**Go on when** the best rate is reported. If it is below 300 regions/s (the plan's minimum), the
design's answer is a smaller epoch or the 320 × 640 input before any other cut (section 6.6).
Decide that before training. **Send back** `data/preflight/train.json`.

## 7. Train ensemble member 0

```bash
tmux new -s train
make train WORK=data/build MODEL_CFG=configs/model.yaml SEED=0      # -> runs/ens_v1/seed0
```

- Resume after any interruption by running the same command: the run continues from its last
  checkpoint (every 30 min and at every epoch end), and gives exactly the result an
  uninterrupted run would (ADR-030).
- `runs/ens_v1/seed0/status.json` shows the state; `metrics_epochs.csv` has val Spearman ρ and
  AUROC per epoch; `tensorboard --logdir runs` shows the curves.
- Exit 4 means a non-finite loss stopped the run; `last.pt` is the last good state. Send back the
  log before retrying.

**Stage 2 exit criterion:** member 0's validation ρ beats both baselines' (E1, built separately).
**Send back** `runs/ens_v1/seed0/{status.json,metrics_epochs.csv,provenance.json}`.

Members 1–4: `make train-ensemble WORK=data/build SEEDS="1 2 3 4"`.
