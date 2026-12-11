# GPU machine: stage reports

One section per stage of `docs/ECG GPU Machine Stages.md`, written as each stage runs on the RTX 5090
machine. The raw outputs stay on that machine
in `data/preflight/*.json` and `logs/stage*/`, and are copied to the Mac in `data/preflight_rtx/`.

## Stage 1: Machine check (2026-12-08)

**Machine.** Ubuntu 24.04 (kernel 7.0), x86_64, 24 cores, 32 GB RAM (swap full before we started),
RTX 5090 32 GB (sm_120), driver 595.99, PyTorch 2.15.0+cu132. Free disk 199 GB.

**Shared GPU.** During the whole stage, other jobs on the same login were training on the GPU: about
15 GB of the 32 GB in use and 70–85 % utilisation. Every timing below is therefore a lower bound, and
the largest micro-batch is bounded by the memory free at the time, not by the card.

**Network.** The remote connection to the machine dropped twice for a few
minutes. Long jobs run in tmux on the machine, so a drop does not stop them.

### Setup and environment

| Check | Result |
|---|---|
| `make setup` (lock `requirements/linux-cuda.txt`, digitizer at the pinned commit) | exit 0; caches kept inside the checkout (`scripts/remote_env.sh`) |
| `make preflight` (env) | 27 pass, 3 warn, 0 fail. Warns: GPU shared; dataset not downloaded yet; 199 GB free (150 GB needed) |
| PyTorch has sm_120 kernels; bf16 supported; bf16 conv forward + backward | pass |

### Test suite on Linux: two platform defects found and fixed

The first `make test` on the machine: 133 passed, 10 skipped, **2 failed**. Both are real differences
between macOS and Linux that the Mac could not show.

| Failure | Cause | Fix |
|---|---|---|
| `test_golden_files`: render `00002_photo/III` changed | One pixel of channel 5 (trace probability) differed by 1 level. OpenCV's float `INTER_AREA` sums in a SIMD-dependent order (NEON vs AVX); package versions were identical | Exact integer area resize for channels 0–2 and 5; renderer 1.1, goldens regenerated (ADR-035) |
| `test_the_data_stream_does_not_depend_on_the_number_of_workers`: "lead-input decode failed" in a loader worker | Linux forks DataLoader workers; they inherited the parent's open shard files and shared one file position | Per-process descriptors and `os.pread` (ADR-036); the test now also runs with `fork` on Linux |

Fixed in commit `480dd68`. On the Mac: 161 passed.

After the fixes, `make test` on the machine: **135 passed, 10 skipped, 0 failed** (the skips need PTB-XL
records, which are not in git). The golden renders were regenerated on the Mac and pass unchanged on
x86, so the renderer is byte-identical across the two machines.

### Machine check (`make preflight-machine`, `data/preflight/machine.json`)

Our process was capped at 18.9 GB (free memory 21.9 GB minus 3 GB left for the other jobs).

| Check (stage document) | Result |
|---|---|
| PyTorch recognises the RTX 5090 and has sm_120 kernels | pass (torch 2.15.0+cu132, arch list up to sm_120) |
| bf16 training step loss close to fp32 (same weights, same real batch of golden lead inputs, 8 × 384 × 768, TF32 off, dropout off) | step 1: fp32 0.56093, bf16 0.56091, **relative difference 0.005 %**; over 5 steps the runs drift apart by at most 1.7 % (normal: different rounding feeds back through the optimiser) |
| Largest micro-batch at 384 × 768, bf16, channels_last | 8: 3.5 GB; 16: 6.5 GB; **32: 12.5 GB peak**; 64: out of memory under the 18.9 GB cap. 32 × 2 (the value in `configs/machine/cuda.yaml`) fits with room to spare |
| Interrupt and resume on synthetic shards, CUDA settings (bf16, cudnn.benchmark, fused AdamW) | killed after global step 5: checkpoint holds step 5, epoch 1, position 1 in the epoch, and the CPU and CUDA random states; the resumed run finished at step 8; step losses equal to the logged precision, final weights within 6.4e-5 relative |
| Pretrained backbone loads with the network off (`HF_HUB_OFFLINE=1`) | pass, 27.8 M parameters, from the checkout's own cache |

**A false alarm worth knowing.** The first version of the bf16 check showed a 3.2 % loss difference.
It came from dropout, not from bf16: CUDA's dropout kernel draws a different random mask for a bf16
tensor than for an fp32 one, so the two runs dropped different units. In eval mode, bf16 on the RTX is
within 0.13 % of fp32 on the CPU (the Mac: 0.12 %), and fp32 on CUDA equals fp32 on the CPU.

**First speed reading (shared GPU, not for planning).** Training step on synthetic inputs: 190 regions/s
at micro-batch 8, 193 at 16, 221 at 32. The plan's minimum is 300. The other jobs held 51–71 % of the
GPU at the time, so this is a lower bound; Stage 2 measures again, ideally on a free GPU, before
Stage 3 plans with it.

### Stage 1 result: **passed**

| Hands on | Value |
|---|---|
| Environment | `make setup` on lock `requirements/linux-cuda.txt`, `source scripts/remote_env.sh` before every command |
| Largest usable micro-batch | 32 (× 2 accumulation = 64), peak 12.5 GB |
| Code | commit `ecf5906` and later; fixes ADR-035 (renderer 1.1) and ADR-036 (fork-safe shard reads) |

Consequence for the Mac: shards built there with renderer 1.0 (`data/plane_b_real`, `data/plane_c_real`)
are refused by the trainer until `make shards` rebuilds them. The digitizer cache is not affected.

## Stage 2: Pilot run on a small slice

### Preparation on the Mac (2026-12-08)

| Prerequisite (stage document) | Done |
|---|---|
| The trainer can train on a fixed small set of regions | `schedule.overfit_regions` and `configs/overfit.yaml` (64 regions, augmentation and dropout off, 30 epochs), ADR-037 |
| Overfit test tried on the Mac first | MPS, 8 epochs on 64 regions of `data/plane_b_real/shards`: train loss 1.155 → 0.031, val Spearman 0.999 |
| The 182 Mac images identified on the remote | `configs/pilot/mac182.txt` (image ids are content hashes, so they match on any machine); `scripts/pilot_slice.py` adds 18 images of other records |
| Mac results available for comparison, never mixed into the build | not copied as a cache: `scripts/compare_device_classes.py` reduces each side to a ~150 kB digest; the RTX digest comes back to the Mac |
| Mac reference | 182 images, 3 failed (all `NO_LAYOUT`), 11 turned 180°, 2,752 labelled regions, median error 0.054 mV, 27.7 % above 0.1 mV |

### Dataset, index and split (2026-12-08)

`make fetch-all`: 36.4 GB archive, 22,806 files, extracted; the archive was deleted after `make preflight`
counted all 13,770 raster images (28 pass, 2 warn, 0 fail; 161 GB free). `make index split`: 13,770
images from 1,977 records indexed, 4,550 files rejected by design (2,954 PDFs, 1,596 excluded D2 files),
0 unaccounted. Split (seed 17, by record): train 8,670 images, val 960, calib 2,070, test 2,070.
Pilot folder `data/pilot`: the 182 Mac images plus 18 others (9 scans, 9 photos) = 200 images.

### Where the digitizer runs (`make preflight-digitizer`, `data/preflight/digitizer.json`)

24 pages over all 14 variants, GPU shared (about 9 GB and 55–75 % held by other jobs):

| Placement | Median s/page | p90 s/page | Failed | Turned 180° | Peak GPU memory |
|---|---|---|---|---|---|
| `gpu` (whole digitizer on the GPU) | **1.04** | 2.38 | 0 / 24 | 1 | 13.1 GB |
| `hybrid` (only the U-Nets on the GPU) | 2.78 | 4.46 | 0 / 24 | 1 | 13.2 GB |

Both fail on the same pages and turn the same page. Their signals agree with a median difference of
0 mV; the largest difference, 0.93 mV, is one region where a discrete decision went the other way.
**Chosen: `gpu`**, 2.7 times faster; whether its outputs are worse is decided by the comparison with the
Mac below, which uses it.

Engine worker sweep, 40 test pages each, `gpu` placement:

| Workers | Pages/hour | Failed | Full dataset |
|---|---|---|---|
| 1 | 2,201 | 0 | 6.3 h |
| 2 | 2,508 | 0 | 5.5 h |
| 3 | 2,594 | 0 | 5.3 h |
| 4 | 2,559 | **2 (CUDA out of memory)** | 5.4 h |

The Mac does 815 pages/hour. The two failures at 4 workers were not about the pages: the card ran out
of memory. They would have been cached as page failures, so out of memory is now retried in the adapter
and never final in the engine (ADR-038). **Chosen: 2 workers**: 3 % slower than 3, with memory headroom
left for the other jobs on the card.

### The pilot: 200 images digitized, labelled and sharded (`data/pilot`)

`make digitize-all WORK=data/pilot DEVICE=cuda PLACEMENT=gpu WORKERS=2`: 200 images in 215 s,
**3,356 pages/hour**, 5 failed (all `NO_LAYOUT`). `make labels shards`: 3,148 regions, 3,024 labelled,
median error 0.055 mV, 27.9 % above 0.1 mV.

**Shards were 30 times too slow, now fixed.** The first shard build took 718 s for 3,024 regions
(4 regions/s with 8 workers; load average 81 on 24 cores). The exact area resize of renderer 1.1 used
dense float64 matrix products, and on Linux every shard worker started an OpenBLAS pool of 24 threads.
The resize now uses sparse products (each output pixel overlaps only 1–3 input pixels): the same exact
integer sums, the golden renders unchanged, no BLAS threads. The same shards then took **24 s**
(125 regions/s; one process renders 76 regions/s). The full dataset's ~220,000 regions: about 30 min.

### Does the RTX digitizer behave like the Mac's? (`scripts/compare_device_classes.py`)

The 182 pages digitized on both machines (Mac: MPS, `hybrid` by necessity; RTX: CUDA, `gpu`):

| | Mac | RTX | Check |
|---|---|---|---|
| Failed pages | 3 (NO_LAYOUT) | 4 (NO_LAYOUT) | pass (≤ 2 apart) |
| Median error, labelled regions | 0.0536 mV | 0.0535 mV | pass (ratio 0.998) |
| 90th percentile | 0.191 mV | 0.191 mV | |
| Share above 0.05 / 0.1 / 0.2 mV | 52.3 / 27.7 / 8.8 % | 52.3 / 27.7 / 8.8 % | pass |
| Pages turned 180° | 11 | the same 11 | pass |
| Paired over 2,752 regions labelled on both | | mean difference 0.0007 mV; 704 identical; 5 regions cross 0.1 mV | pass |

The RTX is worse on 57 % of the regions that differ (statistically detectable, z = 6.6) but by a mean
of 0.0007 mV: no systematic shift that matters. One page changed outcome: `D0_002809_07`, a photo of a
screen at an angle. The Mac matched a non-standard layout (4 regions, all unlabelable); the RTX found
no layout. It gives no labels either way.

**Verdict: the `gpu` placement's outputs are as good as the validated Mac digitizer's.** It stays
chosen.

### Training on this machine

`make preflight-train WORK=data/pilot` (shared GPU, eager mode): micro-batch 32 is fastest, 228
regions/s, 12.5 GB; channels_last makes no difference here; micro-batch 64 does not fit beside the
other jobs. The shard loader alone: **531 regions/s** with 10 workers.

`torch.compile`, measured back to back on the same GPU: 339 against 273 regions/s (+24 %), 11.1
against 12.5 GB. The overfit run with compile converged like the eager one; the resume check passes
with compile. **Turned on in `configs/machine/cuda.yaml`.** The machine check then measured 354
regions/s at micro-batch 32.

**Overfit test** (`configs/overfit.yaml`, 64 fixed train regions, augmentation and dropout off,
30 epochs): train loss 1.153 → **0.0001**, val Spearman (same 64) **0.9999**, 2.4 min. The model
learns under CUDA and bf16.

**Short real run** (`configs/model.yaml`, 2 epochs of 9,600 regions on the pilot shards,
augmentation on, compile on): 306–392 regions/s after compilation, peak 12.5 GB. `nvidia-smi pmon`:
our trainer used 54 % of the GPU's compute and the other job's trainer 39 %. The loader keeps up
(531 regions/s against 392 needed).

### Stage 2 result: **passed**

| Hands on | Value |
|---|---|
| Digitizer placement | `gpu` (2.7× faster than `hybrid`; outputs match the Mac's) |
| Digitizer processes | 2 workers |
| Loader workers | 10 (531 regions/s); raise if the GPU becomes free (see below) |
| Micro-batch | 32 × 2, `torch.compile` on |
| Digitizer speed | 3,356 pages/h (pilot, 2 workers, shared GPU) |
| Training speed | 350–390 regions/s (compiled, shared GPU, our share about 54 %) |
| Loader speed | 531 regions/s (10 workers) |
| Peak training memory | 12.5 GB (11.1 GB in the compiled step benchmark) |

**Caveat for Stage 3.** Every speed above was measured beside another person's training job that took
about 40 % of the GPU. On a free GPU, training should run up to about twice as fast; the loader
(531 regions/s with 10 workers) would then be the limit, and its workers should be raised, which
RAM (30 GB, shared) allows only within limits. The digitizer and training must not share the GPU:
digitizer peak 13 GB + training 12.5 GB + the other jobs' 9.4 GB exceeds the card's 32 GB.

## Stage 3: Time plan (2026-12-09, 00:20)

**Budget (the user's decision).** About 8 hours tonight, until 09:00, then further sessions during the
week. Every job must therefore be resumable and stop cleanly at a set time, and the work is spread over
sessions instead of done at once. `scripts/gpu_session.sh --until HH:MM` runs the steps in order, each
resuming where it stopped; at the deadline the running step is asked to stop (the digitizer finishes
its pages in progress; the trainer finishes its step and writes `last.pt`, then exits 5) and the next
session continues. Tested on the pilot: stop at the deadline, then resumed and finished.

**Measured rates used** (shared GPU, so conservative): digitizer 3,356 pages/h with 2 workers; shards
about 125 regions/s with 8 CPU workers; training 350 regions/s (compiled, micro-batch 32 × 2).

| Job | Size | Estimate |
|---|---|---|
| Digitize test, calib, val (must be complete) | 5,100 pages | 1.5 h |
| Digitize train | 8,670 pages (all; the minimum is 5,000) | 2.6 h |
| Labels, shards, plane-B check (CPU) | about 220,000 regions | about 45 min |
| One ensemble member | 12 epochs × 150,000 regions | about 1.6 h (config cap 3 h) |
| Remaining 4 members | | about 6.4 h |
| 2 ablations (6 epochs each) | | about 1.6 h |
| **Total** | | **about 14 h**, in several sessions |

**Decisions.**

| Setting | Decision | Why |
|---|---|---|
| Train pages digitized | all 8,670 | only 2.6 h; nothing to gain by cutting |
| Epoch size | 150,000 regions (unchanged) | about 1.1 passes over the ~139,000 train regions per epoch |
| Input resolution | 384 × 768 (unchanged) | the measured rate exceeds the plan's 300 regions/s |
| Ensemble members | 5, trained one per session as time allows; member 0 tonight | the budget comes in sessions |
| Ablations | both, after the members (image-only first) | 1.6 h; the first thing cut if time runs short |
| Digitizer and training on the GPU at once | never: one after the other | 13 GB + 12.5 GB + the other jobs' 9.4 GB exceeds 32 GB |

**Tonight (session 1, deadline 08:45):** digitize all → labels → shards → plane-B check → train member
0. Estimated 6.6 h. Meanwhile the E1 baselines, which Stage 4's check and Stage 5's go/no-go need, are
built and tested on the Mac (CPU only).

### E1 baselines, built during session 1 (ADR-039)

`ecgqg baselines` writes both baselines per split in the prediction format. It was tested on the Mac
(LightGBM's test is skipped there: no libomp) and on this machine (6 of 6 tests pass). Its first
numbers come from the pilot (`data/pilot/baselines`, 1,584 train regions; few records per split, so
these are a first look, not the bar):

| Split (regions) | Baseline 1 Spearman | Baseline 1 AUROC@0.1 | Baseline 2 Spearman | Baseline 2 AUROC@0.1 |
|---|---|---|---|---|
| val (320) | 0.49 | 0.74 | 0.05 | 0.49 |
| calib (912) | 0.69 | 0.80 | −0.14 | 0.47 |
| test (208) | 0.54 | 0.78 | −0.36 | 0.40 |

Baseline 1, the LightGBM model on digitizer internals, is a real bar. Its strongest inputs are the
largest trace jump (Spearman 0.54 with log-error on train) and the trace-probability entropy (0.42).
Baseline 2, render-and-compare, carries no signal on these pages: a redrawn trace usually sits on the
printed ink even when the label error is large. The full build's baselines run automatically on the
remote once the session's shards are done (tmux `ecg_e1`, log `logs/sessions/e1_baselines_build.log`,
output `data/build/baselines`). The Stage 5 go/no-go compares member 0 against these.

## Stage 4: Full data build (session 1, 2026-12-09 00:21–05:30)

Run by `scripts/gpu_session.sh --until 08:45` (commit 72ecffa, log `logs/sessions/20261209T002115.log`;
copies of every artefact below in the Mac's `data/preflight_rtx/stage4/`).

| Step | Time | Result |
|---|---|---|
| Digitize (gpu placement, 2 workers) | 4 h 20 min (3,173 pages/h) | 13,770 pages: 13,591 done, 179 failed (1.3 %), all `NO_LAYOUT`; no out-of-memory failure |
| Labels (12 CPU workers) | 1.6 min | 215,484 regions: 206,512 labelled, 8,972 unlabelable (4.2 %: 6,108 regions of partial layouts, 2,864 of failed pages) |
| Shards (12 CPU workers) | 27 min | train 130,288, val 14,448, calib 30,912, test 30,864 samples; 38 GB; 0 skipped |
| Plane-B check | 20 min | all 15 checks pass (`plane_b_report.json`) |
| E1 baselines (4 CPU workers, beside training) | 1 h 40 min | every val, calib and test region scored |

**Checks.**

| Check | Result |
|---|---|
| Test and calibration fully digitized | yes: test 2,046 + 24 failed, calib 2,043 + 27 failed; val 951 + 9; train 8,551 + 119 (all pages, not the minimum) |
| Failure rate and reasons like the pilot's | 1.3 % `NO_LAYOUT` (pilot 2.5 %, same reason) |
| Overlays sit on the ink | yes, on 6 random regions (`overlays/`), errors 0.022–0.215 mV; the larger errors are amplitude or timing differences under a millimetre, not traces off their ink |
| Few unlabelable regions | 4.2 % (pilot 3.9 %); the label check requires ≥ 95 % of standard-layout regions labelled: 100 % |
| Error distribution, tolerance review | median 0.049 mV; share above 0.05 / 0.1 / 0.2 / 0.5 mV: 49 / 24 / 7 / 0.6 % (train), within 1.3 points on every split. Bad regions are far from rare, so the headline tolerance of 0.1 mV stays |
| Shard counts match the label table, one split fingerprint | yes: per split, samples = labelled regions; the plane-B check verifies hashes and the split hash |
| Baselines score every val, calib, test region | yes: 14,448 / 30,912 / 30,864 |

**Baselines on the full build** (`data/build/baselines/baselines_report.json`):

| Split | Baseline 1 Spearman | AUROC@0.1 | Baseline 2 Spearman | AUROC@0.1 |
|---|---|---|---|---|
| val | 0.757 | 0.863 | −0.078 | 0.515 |
| calib | 0.761 | 0.867 | −0.105 | 0.494 |
| test | 0.761 | 0.864 | −0.099 | 0.507 |

### Stage 4 result: **passed**

## Stage 5: First model and the go/no-go decision (session 1, 05:30–07:12)

Member 0 (`configs/model.yaml`, seed 0, `runs/ens_v1/seed0`): 12 epochs of 2,343 steps (150,000 regions),
about 8.4 min each (≈ 300 regions/s on the shared GPU, as Stage 2 measured); stopped at max_epochs, best
epoch 10. Train loss 0.114 → 0.015 with no non-finite value; checkpoints every epoch; validation Spearman
rose every epoch:

| Epoch | 0 | 1 | 2 | 3 | 5 | 7 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|
| val Spearman | 0.943 | 0.956 | 0.969 | 0.972 | 0.978 | 0.982 | 0.983 | **0.983** | 0.983 |
| val AUROC@0.1 | 0.975 | 0.979 | 0.986 | 0.987 | 0.990 | 0.991 | 0.991 | **0.992** | 0.992 |

**Is 0.983 real?** It is far above baseline 1 (0.757), so it was checked for confounds before the
decision. Per-region val predictions come from `scripts/predict_split.py` (`pred_val.parquet`):

| On val | Baseline 1 | Context model: baseline 1's features + group, variant, lead, acquisition (LightGBM, train split) | Member 0 |
|---|---|---|---|
| Spearman, all regions | 0.757 | 0.863 | **0.983** |
| Mean Spearman within one page | 0.681 | 0.767 | **0.948** |
| Spearman after removing each (group, variant, lead)'s train mean | 0.557 | 0.723 | **0.970** |
| Lowest of the 14 page variants | 0.610 | 0.673 | **0.952** |

- **Page type does not explain the score.** A lookup of the train mean by (group, variant, lead) reaches
  0.69, and even the true mean error of each page reaches only 0.70.
- **Amplitude does not explain it either.** The std, peak-to-peak or slope of the digitized signal reach
  0.50–0.54 overall and 0.61–0.65 within a page.
- **The model ranks regions within a page, and within every variant**, far better than all of these.

That is what the design asks of it. The dataset's pages are printed from the true signal, so the ink *is*
the reference, and the inspector compares the redrawn digitized trace with it at sub-millimetre precision.
Baseline 2 asks only whether the trace is within 2 px of ink, which median errors of 0.05 mV (0.5 mm)
never fail.

**Caveat.** Validation pages come from the same generator and the same 14 variants as train (different
records). How far this carries to pages from other sources is not measured by any stage yet.

### Stage 5 decision: **GO**

Member 0's validation Spearman (0.983) is above both baselines' (0.757 and −0.078), and above the context
model's (0.863). Training continues: members 1–4 in the next sessions, then the ablations (Stage 6).

### Member 1 (session 1, 07:33–08:38)

With the hour left in session 1, member 1 (seed 1) trained all 12 epochs in 65 min (5.4 min an epoch:
the other jobs left more of the GPU free than during member 0). Best epoch 11, val Spearman 0.983,
AUROC@0.1 0.991, the same as member 0. Members 2–4 remain:
`scripts/gpu_session.sh --until HH:MM --steps "train:2 train:3 train:4"`.

## Stage 6: Ensemble and ablations (session 2, 2026-12-10 04:08–08:35)

Three chained `scripts/gpu_session.sh --until 08:45` runs in one tmux session (commit c433587): members
2–4, then the image-only ablation, then the no-grid ablation. The GPU was nearly free (the other users'
two demo apps held 3.6 GB), so training ran at about 490 regions/s, 5.3 min an epoch with validation,
the fastest so far. Everything finished at 08:35, ten minutes before the deadline, with no error.

**Ensemble members** (12 epochs each, stopped at max_epochs):

| Member (seed) | Trained | Best epoch | Val Spearman | Val AUROC@0.1 |
|---|---|---|---|---|
| 0 | session 1, 05:30–07:12 | 10 | 0.9831 | 0.992 |
| 1 | session 1, 07:33–08:38 | 11 | 0.9830 | 0.991 |
| 2 | 04:08–05:17 | 10 | 0.9840 | 0.992 |
| 3 | 05:17–06:22 | 11 | 0.9841 | 0.992 |
| 4 | 06:23–07:28 | 11 | 0.9832 | 0.991 |

The five seeds agree to within 0.001: training is stable from seed to seed. The ensemble's own
score (the mean of the members, with their spread) comes from the C2 scorer, which is not built yet.

**Ablations** (one member, seed 0, the design's short 6-epoch schedule, section 6.12):

| Run | Input channels | Val Spearman | Val AUROC@0.1 | Change vs member 0 (0.983) |
|---|---|---|---|---|
| Image only (`abl_image_only`) | RGB 0–2 | 0.9697 | 0.985 | −0.013 |
| No grid (`abl_no_grid`) | 0–3, 5 | 0.9821 | 0.991 | −0.001 |

- **The redrawn digitizer interpretation matters.** Without it the model ranks errors noticeably worse,
  although the image alone still reaches 0.970, far above baseline 1 (0.757). Yield at a fixed
  false-accept rate, the number that counts, will show the size of the gap once C3 and E2 exist.
- **The redrawn grid adds almost nothing to the overall ranking.** The design evaluates this ablation
  in particular on regions whose best-fit gain is off by more than 5 %, where grid errors live. That
  breakdown is E2's job.
- **The schedules differ.** The ablations train 6 epochs with the learning rate decayed over 6, and the
  members train 12, so part of each gap may be schedule. The members' own epoch-5 scores (0.978–0.979)
  are a lower bound for a 6-epoch full model.

The third ablation, a single member against the ensemble, needs no training; it comes from scoring.

### Stage 6 result: **training complete**

All five members and both trained ablations exist (`runs/ens_v1/seed0–4`, `runs/abl_image_only`,
`runs/abl_no_grid`; copies on the Mac in `data/rtx/runs/`). What remains for Stages 6–7 is scoring
calibration and test with C2 on this machine (minutes), then C3, E2, C4 and plane D, which run on the
CPU and are built on the Mac.

## Stage 7: Scoring and handover (2026-12-11)

**What ran.** The C2 scorer (`ecgqg score`, ADR-040, commit a955c7d) in one session started at 12:17,
with a 13:12 deadline: `scripts/gpu_session.sh --jobs 8 --steps "score:ens_v1:calib score:ens_v1:test
score:abl_image_only:calib score:abl_image_only:test score:abl_no_grid:calib score:abl_no_grid:test"`,
at lowered CPU priority (nice 10). The GPU was shared with another user's training job the whole time.
The scorer held 5.7–6.2 GB of GPU memory, with the card's total at most 14.7 of 32.6 GB. All six
steps finished at 12:28 (11 min, exit 0). The ensemble took about 3.5 min a split and each
ablation about 45 s. Log: `logs/sessions/20261211T121714.log`.

**Settings.** CUDA, bf16 autocast (as in validation), batch 64, cuDNN autotuning and torch.compile
off, deterministic cuDNN kernels. Device class `cuda` on the RTX 5090, torch 2.15.0+cu132. This is the
device class the calibration and the product bundle belong to.

**Output.** `data/build/predictions/<split>_<model>.parquet`, each with its scorer report and stamp.
Mac copies are in `data/rtx/data/build/predictions/`.

| Split | Scorer | Rows = labelled leads | Spearman | AUROC@0.1 |
|---|---|---|---|---|
| calib | ensemble `ens_v1` (5 members) | 30,912 | **0.9855** | **0.991** |
| calib | image only | 30,912 | 0.9694 | 0.983 |
| calib | no grid | 30,912 | 0.9819 | 0.990 |
| calib | baseline 1 (LightGBM) | 30,912 | 0.7610 | 0.867 |
| calib | baseline 2 (render-and-compare) | 30,912 | −0.1052 | 0.494 |
| test | ensemble `ens_v1` (5 members) | 30,864 | **0.9872** | **0.995** |
| test | image only | 30,864 | 0.9714 | 0.987 |
| test | no grid | 30,864 | 0.9836 | 0.994 |
| test | baseline 1 (LightGBM) | 30,864 | 0.7610 | 0.864 |
| test | baseline 2 (render-and-compare) | 30,864 | −0.0986 | 0.507 |

Ensemble on test, further: AUROC 0.993 / 0.996 at 0.05 / 0.2 mV, 98.6 % of bad leads (> 0.1 mV)
have their worst predicted slice on a truly bad slice, mean member spread σ 0.034 (log scale).
Single members on test: Spearman 0.9852–0.9859, so the ensemble adds about 0.002. That is the
design's third ablation (one member vs the ensemble), which needed no training.

**Checks.**
- Every table has exactly one row per labelled calib or test lead, keyed by (image, region). Every
  row passes the PredictionRow contract, carries the split hash of `splits.json`, and has a finite score.
- On calib, higher scores go with higher true errors for the ensemble and both ablations.
- The scores agree with the members' validation scores (0.983–0.984). Calib and test are slightly
  higher, consistent with validation having been used only for epoch selection, not tuning.
- On the Mac, a 512-lead calib sample scored on MPS gave 0.990 for the ensemble, in line with these.

### Stage 7 result: **PASSED**

Every prediction table needed for calibration and evaluation exists, for the model, both ablations and
both baselines. The handover copy is on the Mac in `data/rtx/` (checksums verified):
- the trained runs;
- the prediction tables and baseline scores;
- the label table and split file;
- the calib and test shards;
- the calib and test digitizer outputs with the ledger;
- the preflight results, Stage 4 files and session logs.

Calibration (C3), the bundle (C4) and evaluation (E2) now run on the CPU from these files. The GPU is
needed again only for the product demo run: the bundle is calibrated on CUDA, so the demo must run on
this machine's CUDA device class.
