# Compute plan: Mac M5 Pro, RTX 5090, RTX 5070 and DGX Spark

Status: **planning estimate, 2026-12-07.** Nothing here was benchmarked except the digitizer's
per-page time on the Mac, which plane A measured. Every other figure comes from published
hardware specs and FLOP counts, and Stage 0 on the 5090 replaces it with measured numbers
(see "What Stage 0 must measure" below).

## 1. The two machines

| | This Mac | RTX 5090 workstation |
|---|---|---|
| Accelerator | Apple M5 Pro, 20-core GPU, Metal 4, PyTorch `mps` backend | RTX 5090 (Blackwell, sm_120), 21,760 CUDA cores, 5th-gen tensor cores, PyTorch `cuda` |
| Accelerator memory | 24 GB unified, shared with macOS and the CPU (about 16 GB usable by MPS in practice) | 32 GB GDDR7, 1.79 TB/s, dedicated |
| Dense bf16 matmul (spec) | not published; Metal 4 tensor units are not fully used by PyTorch MPS today | about 105–210 TFLOPS (accumulator-dependent) |
| CPU | 18 cores (6 performance + 12 efficiency) | host-dependent; assumed 16+ desktop cores |
| float64 on the accelerator | **not supported by MPS** (hence the plane A hybrid, ADR-008) | supported, but at 1/64 of fp32 rate on GeForce |
| Mixed precision | fp16 autocast; bf16 on macOS 14+, smaller gain | bf16 autocast, the design's default (section 6.6) |
| `torch.compile`, TF32, cuDNN | not available or experimental | available |
| Signal-based timeout (ADR-011) | yes (SIGALRM) | yes on Linux; **no on native Windows** |

## 2. The workload, re-sized to the real dataset

The design assumed 35,595 images and a 398,000-region train split (section 6.9). The Kaggle
v2 release we validated holds **15,366 raster images over 2,243 records**: D0 PTB-XL 977 × 10,
D1 Emory 1,000 × 4 and D2 AHUS 266 × 6. That is about 2.3 times less. Assume D2 is
train-only (open decision, ADR-018) and the 70/15/15 split is applied to the 1,977 D0+D1 records:

| Split | Records | Images | Lead regions (≈16 per image) |
|---|---|---|---|
| Test | ≈ 297 | ≈ 2,070 | ≈ 33,000 |
| Calibration | ≈ 297 | ≈ 2,070 | ≈ 33,000 |
| Train (incl. D2) | ≈ 1,650 | ≈ 11,200 | ≈ 170,000 (val slice ≈ 17,000) |
| **Total to digitize** | 2,243 | **15,366** | ≈ 240,000 |

Consequences: `digitize-all` is 2.3 times shorter than budgeted. A 150,000-region "epoch" is now
nearly one full pass over train, and over-fitting by epoch 12 is more likely than the design
assumed. Early stopping (3 epochs without a ρ gain) will likely end members around epoch 6–9.

## 3. Time estimates

### 3.1 Inputs to the estimates

- **Digitizer, Mac (measured, plane A).** MPS U-Nets with CPU geometry: median 1.5 s per scan
  page and 5.1 s per photo page. Fully on CPU: 61–81 s per page. Weighted for the dataset's mix
  of scans and photos: **≈ 3.5 s per image per process**.
- **Digitizer, 5090 (estimate).** U-Net inference drops to tenths of a second, so the per-image
  time is dominated by the digitizer's CPU-side geometry (Hough lines, dewarping, line
  extraction, layout matching): **≈ 1–2.5 s per image per worker**. K workers share the GPU,
  and K is limited by CPU cores, not VRAM (each worker holds ~1–2 GB of weights and buffers).
- **Training FLOPs.** ConvNeXt-Tiny is 4.5 GFLOPs at 224². At 384 × 768 (5.9 times the pixels)
  that is about 26 GFLOPs forward and **≈ 79 GFLOPs per training sample** (forward + backward).
  ConvNeXt's depthwise 7×7 convolutions and LayerNorms keep utilisation low (≈ 30–40 % of peak).
  - 5090: ≈ 40–75 effective TFLOPS, so **≈ 500–900 regions/s**. The design requires ≥ 300.
  - Mac MPS: ≈ 3–6 effective TFLOPS, so **≈ 40–80 regions/s**.

### 3.2 Full design plan (section 6, 384 × 768, 5 members + 3 ablations)

| Step | RTX 5090 | Mac M5 Pro |
|---|---|---|
| Download 35.5 GB archive (`fetch-dataset all`) | 10–60 min, bandwidth-bound | same |
| `digitize-all`, 15,366 images | **≈ 1–3 h** (K = 4–8 workers) | **≈ 15 h** at K = 1, **≈ 9–11 h** at K = 2 |
| `labels` + `shards` (CPU) | ≈ 1–2 h | ≈ 2–4 h |
| One epoch (150k regions) + validation | ≈ 3–6 min | ≈ 35–65 min |
| One member (≤ 12 epochs) | ≈ 0.7–1.2 h (often less with early stop) | ≈ 6–12 h |
| 5 members | ≈ 3.5–6 h | ≈ 30–60 h |
| 3 ablations × 6 epochs | ≈ 1–2 h | ≈ 9–18 h |
| `score` calib + test, ensemble + ablations | ≈ 5–10 min | ≈ 30–60 min |
| **Total accelerator time** | **≈ 7–13 h: fits in one of the two budgeted GPU days** | **≈ 2.5–4 days of continuous running** |

The full plan is **not viable on the Mac**. The time is the problem, and so is 24 GB of shared
memory under multi-day load with a laptop's thermal envelope and sleep behaviour. On the 5090
the shrunken dataset leaves the second GPU day as slack: re-runs after label or overlay fixes
(Stage 2 exit criterion), and the full-size ablations instead of cutting any.

### 3.3 Mac-sized plan (the design's compressed path, adapted)

If the 5090 is unavailable, this is what fits on the Mac in about one night plus one day:

| Change from the design | Why |
|---|---|
| Digitize test + calibration in full, then **5,000 train images** (≈ 9,140 images) | The design's minimum viable train set; calibration and test are never cut |
| Model input **320 × 640** (downsampled in the data loader) | Section 6.9's sanctioned first cut; ≈ 1.45 times faster |
| Epoch = **60,000 regions**, ≤ 8 epochs | Matches the smaller train set |
| **3 members**, image-only ablation only (6 epochs) | Section 9 cut order |
| Micro-batch 16 × 4 accumulation = effective 64 | Memory; keeps the LR schedule comparable |

| Step | Mac time |
|---|---|
| `digitize-all` (≈ 9,140 images, K = 2) | ≈ 5–7 h |
| Epoch (60k regions at ≈ 60–115 regions/s) | ≈ 9–17 min |
| 3 members × ≤ 8 epochs | ≈ 3.6–7 h |
| Image-only ablation | ≈ 1–1.7 h |
| **Total** | **≈ 10–16 h** |

The coverage guarantee is unaffected, because the calibrator uses the untouched calibration
split whatever model it is given. What drops is *yield*: a weaker ranker accepts fewer regions
at the same τ and α. The result is a different model config and must be reported as such.

## 4. How the code changes per machine

The rule is one codebase. The machine is chosen by **config files**, never by code branches
or ad-hoc flags. The design already says command-line flags choose files and seeds and never
override model settings (section 10).

### 4.1 Configuration split

```
configs/
  model.yaml            # 5090: 384×768, epoch 150k, ≤12 epochs, 5 members (design defaults)
  model_mac.yaml        # Mac-sized: input_size [320, 640], epoch 60k, ≤8 epochs, 3 members
  machine/
    cuda.yaml           # device, micro_batch 64 (or 32×2), loader workers 10, compile: true, ...
    mps.yaml            # device mps, micro_batch 16, accumulate 4, loader workers 5, compile: false
```

`model*.yaml` holds what changes results: input size, epochs, members and the effective batch.
`machine/*.yaml` holds what changes only speed: device, micro-batch / accumulation split (the
effective batch stays fixed), worker counts and compile. The trainer copies both into the run
directory, and the bundle records the device class.

### 4.2 Per-service differences

| Service | RTX 5090 (CUDA) | Mac (MPS) | Status |
|---|---|---|---|
| **A2 adapter** | `DigitizerAdapter(device="cuda")` runs the **whole** digitizer on the GPU (no shim). FP64 geometry on GeForce is slow, so if Stage 0 shows it dominating, reuse `_DeviceShim` with `"cuda"` (U-Nets on GPU, geometry on CPU) | Hybrid: pipeline on CPU, the two U-Nets on MPS through `_DeviceShim`, `torch.mps.empty_cache()` after every image (ADR-008) | Built. **CUDA path not yet run**: Stage 0 must run `make check-plane-a` with `--device cuda` |
| **A3 renderer** | unchanged (NumPy/OpenCV, CPU) | unchanged | Built; contract fixes 384 × 768, so 320 × 640 is done in the loader, not the renderer (renderer stays 1.0) |
| **B3 digitize-all** | K = 4–8 worker processes (`spawn`), weights loaded once per worker, K swept in Stage 0 | K ≤ 2: each MPS worker holds its own heap in the 24 GB shared memory | Not built |
| | Supervisor hard-kills a worker that overruns the timeout (ADR-011). On **native Windows** SIGALRM does not exist, so in-process timeouts don't fire and only the supervisor cuts hangs: run on **Linux or WSL2** | SIGALRM works | |
| **C1 trainer** | `autocast(bfloat16)`, `channels_last`, `torch.backends.cuda.matmul.allow_tf32 = True`, optional `torch.compile` (measure), `pin_memory=True` + `non_blocking`, fused AdamW, 8–12 persistent loader workers | `autocast(float16)` (or bf16, measure), no compile, no TF32, no pin_memory; `channels_last` measured (can be slower on MPS); 4–6 loader workers (performance cores); `empty_cache()` after validation | Built (ADR-028). Measured on the Mac: bf16 = fp16, channels_last no gain, 13 regions/s at 384 × 768 and 21 at 320 × 640, far below the estimate here (ADR-031) |
| | Batch 64 at 384 × 768 may exceed 32 GB (ConvNeXt activations ≈ 0.4–0.7 GB per sample in bf16): fall back to 32 × 2 accumulation or activation checkpointing on stages 2–3. Two members at once (section 6.8) is then not possible | 16 × 4 accumulation; watch `PYTORCH_MPS_HIGH_WATERMARK_RATIO` | |
| | Determinism: `cudnn.benchmark` on for training, off for scoring; `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `use_deterministic_algorithms(True)` in the scorer | No deterministic-algorithms switch; scorer determinism is checked by re-running | |
| | Checkpoint every 30 min (section 6) | Same, plus `caffeinate -dims` and mains power so the Mac doesn't sleep or throttle | |
| **C2 scorer / D runtime** | Scores must be produced on the **same device class** the bundle was calibrated with. Conv kernels differ numerically across CUDA, MPS and CPU, and the threshold is fit to one of them. A bundle moved to another device class needs a calibration re-score check (E2) | Same rule | Not built |
| **Environment** | Linux, PyTorch built for **CUDA 12.8+** (sm_120): `pyproject.toml` gets a `cu128` index for `sys_platform == 'linux'` via `[tool.uv.sources]` | Current pins (MPS build) | Change needed before the 5090 run |
| **Data on disk** | Archive 35.5 GB + extracted 36.4 GB + cache ≈ 30–50 GB + shards (see below) ≈ **200 GB free NVMe** | Same if run here | |

### 4.3 Shard size and decode throughput

One raw `LeadInput` is 6 × 384 × 768 bytes = 1.77 MB, so about 240,000 regions would be about
425 GB uncompressed. Shards (B5) must store RGB as JPEG and the overlay channels compressed
(they are sparse lines: zstd or PNG), giving an estimated **40–80 GB**. At 500–900 regions/s the
5090 loader must decode at that rate, which needs about 8–12 CPU decode workers. Below that,
the GPU starves and the CPU becomes the bottleneck. On the Mac the needed rate is about 10 times
lower, so decoding is never the limit there.

## 5. Recommendation

- **The Mac is for development and the CPU stages.** Use it for Stage 0 code, B1/B2/B4/B5
  development on the 3-record sample (and a few hundred more records if needed), short
  smoke-training runs (a few hundred steps at micro-batch 16 to prove the loop), and Stages 4–5
  (calibrate, evaluate, figures), which need only a CPU.
- **The 5090 is for B3 and C1–C2.** With the smaller dataset the whole accelerator workload is
  about 7–13 h, one GPU day, leaving the second day for re-runs.
- **Mac fallback:** the Mac-sized plan (§3.3), in about 10–16 h, with the guarantee intact and
  lower yield.

## 6. What Stage 0 must measure on the 5090 (replacing these estimates)

1. Environment: `torch.cuda.get_device_capability() == (12, 0)` and a CUDA 12.8+ build.
2. Digitizer seconds per image, full-CUDA versus the hybrid shim on CUDA, on 20 mixed images.
   Golden geometry checks (`make check-plane-a`) must pass on CUDA.
3. `digitize-all` images/hour for K = 1, 2, 4, 6, 8; pick the knee.
4. Training regions/s and peak memory on a dummy batch: batch 32 and 64, with and without
   `torch.compile`, bf16 and channels-last.
5. Shard loader regions/s with N decode workers, which must exceed (4).

## 7. DGX Spark versus RTX 5090 versus RTX 5070

Same caveat as above: spec-sheet figures and FLOP arithmetic, nothing benchmarked.

### 7.1 Hardware that matters for this job

| | RTX 5090 | RTX 5070 | DGX Spark (GB10) |
|---|---|---|---|
| CUDA cores / arch | 21,760, Blackwell sm_120 | 6,144, Blackwell sm_120 | 6,144, Blackwell sm_121 |
| AI TOPS (FP4, sparse, marketing) | ≈ 3,350 | ≈ 990 | ≈ 1,000 |
| Memory | 32 GB GDDR7, dedicated | **12 GB** GDDR7, dedicated | **128 GB** LPDDR5x, unified with the CPU |
| Memory bandwidth | 1,792 GB/s | 672 GB/s | **273 GB/s** (shared with the CPU) |
| CPU | the host's (x86) | the host's (x86) | 20 Arm cores (10 × Cortex-X925 + 10 × A725) |
| OS / software | Linux x86-64, PyTorch cu128+ | same as 5090 | DGX OS (Ubuntu) on **aarch64**; PyTorch for aarch64 + CUDA 12.9/13 (NGC container) |

Two properties decide this workload:
- **Tensor compute.** The 5070 and the Spark have about the same, and the 5090 has about 3.4 times more.
- **Memory bandwidth.** ConvNeXt's depthwise 7×7 convolutions, LayerNorms and GELUs are memory-bound, so bandwidth weighs heavily. The Spark has about 40 % of the 5070's bandwidth. The Spark's 128 GB only helps with batch size, which this job does not need.

### 7.2 Throughput estimates

| | RTX 5090 | RTX 5070 | DGX Spark | (Mac M5 Pro) |
|---|---|---|---|---|
| Training, ConvNeXt-T 384 × 768 bf16 | ≈ 500–900 regions/s | ≈ 130–250 regions/s | ≈ 100–200 regions/s | ≈ 40–80 |
| Meets the design's ≥ 300 regions/s? | yes | **no** | **no** | no |
| Micro-batch that fits (effective batch stays 64) | 32–64 | 8–16, with 4–8 accumulation steps or gradient checkpointing | 64 directly | 16 |
| Digitizer workers K | 4–8 (host-CPU-bound) | 3–5 (12 GB VRAM-bound) | 6–10 (fast Arm cores, plenty of memory) | 2 |
| `digitize-all`, 15,366 images | ≈ 1–3 h | ≈ 1–4 h | ≈ 1–3.5 h | ≈ 9–15 h |

Digitizing is close on all three NVIDIA machines, because it is dominated by the digitizer's
CPU-side geometry. Training is where they separate.

### 7.3 Wall-clock per plan

Training totals use ≈ 8.7–11.7 M trained regions for the full plan: 5 members × 8–12 epochs
× 150k regions, plus 3 ablations × 6 epochs. The full-resolution reduced plan uses ≈ 4.5 M:
3 members × 8 epochs plus the image-only ablation. Both include ×1.3 for validation,
checkpointing and loader stalls, plus digitizing, labels and shards (≈ 1–2.5 h of CPU) and
scoring.

| Plan | RTX 5090 | RTX 5070 | DGX Spark | (Mac) |
|---|---|---|---|---|
| **Full design plan** (5 members + 3 ablations, 384 × 768) | **≈ 6–14 h** | ≈ 15–40 h | ≈ 19–48 h | ≈ 2.5–4 days |
| **Reduced, full resolution** (3 members + image-only ablation) | ≈ 4–9 h | **≈ 9–19 h** | **≈ 10–22 h** | ≈ 31–60 h |
| **Mac-sized plan** (§3.3: 320 × 640, 5k train images, 60k epochs) | ≈ 2–3 h | ≈ 4–6 h | ≈ 4–7 h | ≈ 10–16 h |

Measured against the design's budget of two GPU days:
- **The 5090** fits the full plan in one day.
- **The 5070 and the Spark** fit the full plan in two days only at the optimistic end. Plan on the reduced full-resolution plan, which fits in one day on either, and add members 4–5 and the other ablations only if time remains (the section 9 cut order, reversed).

### 7.4 Code and setup differences

| | RTX 5090 | RTX 5070 | DGX Spark |
|---|---|---|---|
| Environment | Linux x86-64, cu128 wheels | **identical to the 5090** | **aarch64**: use NVIDIA's NGC PyTorch container, or aarch64 CUDA wheels. Every dependency needs an aarch64 wheel (OpenCV, pyarrow, LightGBM and the vendored digitizer's requirements), checked in Stage 0. `uv` sources need a `platform_machine == 'aarch64'` marker |
| Machine profile | `configs/machine/cuda.yaml` | `configs/machine/cuda_12gb.yaml`: micro-batch 8–16, accumulation 4–8, `set_grad_checkpointing()` if needed (≈ +25–30 % compute), K ≤ 4 | `configs/machine/spark.yaml`: micro-batch 64, no accumulation, `pin_memory=False` (unified memory, no host-to-device copy), K 6–10 |
| Accumulation exactness | n/a | Exact: ConvNeXt uses LayerNorm, not BatchNorm, so 8 × 8 equals 64 | n/a |
| Bottleneck to watch | shard decoding (needs 8–12 loader workers) | GPU memory: out-of-memory errors, K | memory bandwidth shared by the loader's decode and the GPU; sustained clocks in a small chassis |
| `torch.compile` | yes (measure) | yes (measure) | Triton on aarch64: verify, else off |
| Digitizer device | `cuda`, whole pipeline | `cuda`, whole pipeline; fall back to the U-Net-only shim if VRAM is tight with K workers | `cuda`, whole pipeline |
| Runtime plane (D) | comfortable | comfortable (one image's 16 regions per batch uses ≈ 1–2 GB) | comfortable |

**Device class for calibration.** The 5090 and the 5070 share an architecture, but cuDNN picks
kernels per GPU, so scores can differ in the last bits. The bundle should record the GPU model
as well as the class. Moving a bundle between them needs the E2 calibration re-score check, as
for any other device change. The Spark (sm_121, aarch64) is its own device class.

### 7.5 Recommendation

1. **RTX 5090.** Run the full design plan in one day, with a spare day for re-runs.
2. **RTX 5070.** This is the next best for this job. It has the same software stack as the 5090
   with one profile change, and 2.5 times the Spark's bandwidth, which is what ConvNeXt training
   needs. Run the reduced full-resolution plan. It needs a host with ≥ 12 CPU cores for digitizing
   and shard decoding.
3. **DGX Spark.** It trains at roughly the 5070's speed or a little slower, and costs extra setup
   for aarch64. Its 128 GB removes the memory juggling, but this job doesn't need the space. It
   is a reasonable choice if it is the machine at hand. Run the reduced full-resolution plan.
4. **Mac.** Use it for development and the CPU stages, or the Mac-sized plan as a last resort.

## 8. Update from the real-data plane A run (2026-12-07)

Measured on 20 real ECG-Image-Database images (results.md, "Plane A on real ECG-Image-Database images"):

- **Per-image digitizer time on the Mac** (after the ADR-008 amendment): scans 1.8–2.4 s and 12 MP phone photos 6–15 s. Photos are about 43 % of D0+D1 images, so the mean is **≈ 5–6 s per image**, not the 3.5 s assumed in §3.1. `digitize-all` on the Mac is therefore **≈ 21–26 h at K = 1**. K = 2 is no longer safe, because one photo's lead-name U-Net alone peaks at about 17 GB.
- **Lead-name U-Net memory, on every GPU.** About 17 GB of fp32 activations for a 1983 × 3000 straightened photo:
  - **RTX 5090 (32 GB):** B3 needs a GPU semaphore so at most 1–2 workers run U-Nets at once, while the rest do the CPU geometry. That geometry is most of the per-image time, so the 1–3 h estimate holds if K workers overlap on the CPU side. Stage 0 must confirm it.
  - **RTX 5070 (12 GB):** fp32 does not fit. It needs fp16 U-Net inference or a capped straightened size. Either changes numerics, so the 5070 becomes its own device class with its own calibration.
  - **DGX Spark (128 GB):** fits comfortably. Several workers can run U-Nets at once, which narrows the digitizing gap to the 5090.
