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
