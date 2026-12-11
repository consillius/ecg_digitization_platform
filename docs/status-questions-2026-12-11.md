# Status questions and answers (2026-12-11)

Answers to three questions: where the project stands, what training produced and what blocks
completion, and what calibration means for a demo on the Mac. Overview: `docs/project-status.md`.
Per-stage results: `docs/gpu-stage-reports.md`.

## 1. Where exactly have we stopped: which plane and which components?

All GPU stages are done, through Stage 7, scoring. In the design's build plan (section 9), the
project is at the start of **Stage 4: calibration, bundle and runtime**.

| Plane | Component | State |
|---|---|---|
| **A, shared core** | A1 contracts, A2 digitizer adapter, A3 overlay renderer, A4 lead algebra (includes the limb-lead repair math) | ✅ Built |
| **B, build** | B1 index, B2 split, B3 digitize-all, B4 labels, B5 shards | ✅ Built and run on the full dataset |
| **C, learning** | C1 trainer | ✅ Built; 7 models trained |
| | C2 scorer | ✅ Built 2026-12-11; calib and test scored |
| | **C3 calibrator** | ⏳ **Next.** Not started |
| | C4 bundle packager | 🟡 Draft written, untested, uncommitted (paused on request) |
| **D, runtime** | D1 runner, D2 intake, D3 digitize, D4 inspector, D5 gate and repairer, D6 package writer and reporter | ⏳ Not started |
| **E, evaluation** | E1 baselines | ✅ Built and run |
| | E2 evaluator | ⏳ Not started |

## 2. What did training produce, and what keeps us from finishing the system?

### Training result

Test split: 30,864 leads that no model saw during training.

| Scorer | Spearman | AUROC (error > 0.1 mV) |
|---|---|---|
| **Ensemble (5 models)** | **0.987** | **0.995** |
| No-grid ablation | 0.984 | 0.994 |
| Image-only ablation | 0.971 | 0.987 |
| Single model | 0.985–0.986 | – |
| Baseline 1 (LightGBM on digitizer internals) | 0.761 | 0.864 |
| Baseline 2 (render-and-compare) | −0.099 | 0.507 |

- For 98.6 % of bad leads, the model's worst predicted slice really is bad. It tells *where* a lead
  went wrong, not just *whether*.
- **Without the digitizer's redrawn signal** (image only), the score drops to 0.971. Comparing the
  ink with the digitizer's interpretation matters.
- **The redrawn grid adds little overall** (no-grid scores 0.984). Its value on leads with gain errors
  is for E2 to measure.
- **The ensemble adds about 0.002** over a single model.

### What is missing

Only code we have not written yet. Nothing external blocks us.

1. **No calibrator (C3).** The model outputs an error estimate, but no threshold has been fitted
   yet, so nothing can be accepted or flagged.
2. **No bundle (C4).** Nothing packages the models, the threshold and the versions together for
   the runtime yet.
3. **No runtime (plane D).** The model cannot take a photo yet. Today it only runs on lead crops
   prepared by the build steps. The runtime is the path from photo to report: digitize, prepare
   crops, score, decide, repair, write the outputs.
4. **No evaluator (E2).** There are no final numbers yet: yield (the share of leads accepted) at the
   guaranteed false-accept rate, whether the guarantee holds on test, the ablation breakdowns, and the
   accuracy of repaired leads.

## 3. What is the problem with calibration, given the system must run on both Mac and CUDA and the MVP demo will likely be on the Mac?

### Why the device matters

The guarantee is: among accepted leads, at most α are bad, with confidence 1 − δ. It is proven
only for scores produced the same way as the calibration scores. The calibration scores came
from the RTX: the digitizer ran on CUDA with its geometry on the GPU, and the scorer ran on CUDA in
bf16. On the Mac, the digitizer's U-Nets run on MPS with its geometry on the CPU, and the model runs
on MPS in bf16. The floating-point results come out slightly different. A threshold fitted on RTX
scores therefore says nothing, formally, about Mac scores.

### How large the difference is in practice

We measured it earlier:
- **The digitizer:** over 2,752 leads digitized on both machines, the mean error difference was
  0.0007 mV. 704 leads came out identical, and only 5 moved across the 0.1 mV line.
- **The scorer:** MPS bf16 against CPU differed by at most 0.016 in log-error, with a rank
  correlation of 0.9998.

The difference is tiny, but strictly the guarantee does not carry over from one device to the other.

### The fix: one calibration per device class

The code stays identical and only the bundle differs:

- `bundles/v1-cuda`, for the RTX or any CUDA machine. Its calibration scores already exist.
- `bundles/v1-mps`, for the Mac. It needs the calibration pages processed again on the Mac.

The runtime loads the bundle that matches the machine it runs on. It refuses a bundle made for
another device class, so a wrong guarantee can never be reported.

Making the Mac bundle means redoing the calibration split on the Mac:

| Step | Cost |
|---|---|
| Copy the 2,070 calib page images and their ground truth from the remote | 4.6 GB, read-only on the remote, low priority |
| Digitize them on the Mac | about 2.5–3 h (815 pages/h) |
| Labels and shards for calib | about 15–30 min on the CPU |
| Score with the 5 models on MPS | about 1 h (47 lead-scores/s) |
| Calibrate | seconds |

That is about **4–5 hours of unattended Mac time**, which can run overnight. Doing the same for the
test split (another 4–5 h) is optional. It is needed only to show on Mac scores that the
guarantee holds, not for the demo to work.

### The shortcut, not recommended for the MVP

Use the CUDA bundle on the Mac in an "uncalibrated device" mode, with a warning in every report.
It would run, and its decisions would be almost identical. But the demo could not claim the
guarantee, which is the system's main point.

### An upside

If the MVP demo runs on the Mac with a Mac bundle, the remote RTX is not needed at all for the
MVP. The CUDA bundle stays ready for running on CUDA machines.

### Updated plan to the finish line

1. **C3 calibrator.** Written once, used for both device classes.
2. **Mac calibration run** in the background: copy the calib pages, then digitize, label, shard and
   score them on MPS.
3. **C4 bundle** for both device classes (`v1-cuda`, `v1-mps`).
4. **Plane D runtime.** The runner refuses a bundle whose device class does not match the machine.
5. **E2 evaluator.**
6. **Consistency check, then the MVP demo on the Mac.** About 6–8 s per page there: digitizer
   4–6 s, plus scoring 16 leads with 5 models.
