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
