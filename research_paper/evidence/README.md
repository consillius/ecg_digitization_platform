# Evidence for the paper

Every number below comes from stored artifacts in this repository. Nothing was retrained or re-run. Two scripts produce everything in this folder and in `../figures/`:

`analysis/compute_evidence.py` computes what E2 does not report: seed mean ± SD, record-level bootstrap intervals, per-member calibration, Mac-against-RTX agreement and the digitizer stress profile. `analysis/make_figures.py` draws the result figures from E2's tables and this folder. Run both from the repository root (needs pandas, pyarrow, scipy, matplotlib, pyyaml).

Two checks pass inside `compute_evidence.py`: the ensemble score equals the mean of its five members exactly, and re-running the calibrator's algorithm on the stored calibration scores reproduces all nine stored thresholds exactly.

## Statistical treatment

Model-quality metrics (Spearman, AUROC) are reported as mean ± SD over the five independently trained seeds (n = 5), and the ensemble's value with a 90 % record-level bootstrap interval. Gate metrics (yield, false-accept rate, bound coverage, repair shares) come from one calibrated ensemble and one test set, so their uncertainty is a 90 % record-level bootstrap interval: the 297 test records are resampled with replacement 2,000 times and the metric recomputed. Records, not regions, are resampled because regions of one page share its image quality and are not independent. E2's intervals use the same record-level bootstrap. Each single member was also calibrated on its own, which gives the gate metrics an n = 5 spread as well.

## Data

| Item | Value | Source |
|---|---|---|
| Pages indexed (ECG-Image-Database, AHUS subset excluded) | 13,770 | `data/rtx/data/build/index.parquet` |
| Pages digitized / failed | 13,591 / 179 (1.3 %), all `NO_LAYOUT` | ledger |
| Lead regions / labelled | 215,484 / 206,512 | `docs/gpu-stage-reports.md`, Stage 4 |
| Test split | 30,864 labelled regions, 1,929 pages, 297 records; 23.3 % above 0.1 mV; median error 0.048 mV | `data/eval/results/metrics.json` |
| Calibration split | 30,912 regions, 297 records | `data/calibration/cuda/calibration.json` |
| Validation split | 14,448 regions | Stage 4 |

## RQ1: error prediction (test split)

| Scorer | Spearman ρ [90 % CI] | AUROC at 0.1 mV [90 % CI] |
|---|---|---|
| Inspector, 5-member ensemble | 0.987 [0.985, 0.989] | 0.995 [0.994, 0.996] |
| Single member, mean ± SD (n = 5) | 0.9856 ± 0.0003 | 0.9943 ± 0.0002 |
| B1, digitizer internals (LightGBM) | 0.761 [0.750, 0.772] | 0.864 [0.856, 0.873] |
| B2, render-and-compare | −0.099 [−0.128, −0.071] | 0.507 [0.490, 0.523] |

Validation, best epoch per seed: Spearman 0.9835 ± 0.0005, AUROC at 0.1 mV 0.9916 ± 0.0003, best epoch 10.6 ± 0.5 of 12 (n = 5). Ensemble AUROC at 0.05 / 0.2 mV: 0.993 / 0.996. Files: `rq1_ranking_test.csv`, `rq1_members_validation.csv`. Figures: `fig_rq1_ranking`, `fig_rq1_pred_vs_true`, `fig_rq1_rq3_learning_curves`.

## RQ2: certified acceptance

At the headline point (τ = 0.1 mV, α = 0.10, δ = 0.10) the calibrated threshold is u ≤ −1.991.

| Scorer | Test yield [90 % CI] | Test false-accept rate [90 % CI] |
|---|---|---|
| Inspector, ensemble | 0.834 [0.821, 0.848] | 0.082 [0.077, 0.087] |
| Single members, each calibrated (n = 5) | 0.836 ± 0.001 | 0.084 ± 0.001 |
| B1 | 0.696 [0.676, 0.716] | 0.095 [0.087, 0.103] |
| B2 | 0 (no threshold passes: accept none) | — |

The realised false-accept rate stays at or below α at all nine operating points for the ensemble and for every single member. The error bound (q̂ = 1.113) covers the true error for 90.8 % of test regions (target 90 %); median bound 0.054 mV against median error 0.048 mV. After gating, median SNR of accepted leads is 9.98 dB against 1.20 dB for flagged ones (8.48 dB before gating). Files: E2 `operating_points.csv`, `bound_coverage.csv`, `quality.csv`; `rq2_gate_members_and_ensemble.csv`. Figures: `fig_rq2_yield_sweep`, `fig_rq2_far_validity`.

## RQ3: what the inspector relies on (diagnostic experiment)

| Scorer | Spearman ρ [90 % CI] | AUROC 0.1 | Headline yield | Yield at τ 0.05, α 0.05 |
|---|---|---|---|---|
| Full ensemble (6 channels) | 0.987 [0.985, 0.989] | 0.995 | 0.834 | 0.525 |
| No grid channels | 0.984 [0.981, 0.985] | 0.994 | 0.836 | 0.517 |
| Image only (RGB) | 0.971 [0.968, 0.975] | 0.987 | 0.834 | 0.493 |
| Single member (seed 0) | 0.985 | 0.994 | 0.835 | 0.520 |

The ablations trained 6 epochs, the members 12, so part of each gap is schedule. The ranking gaps barely move the headline yield; they show at the strict point. Localisation hit rate at 0.1 mV: ensemble 0.986, image only 0.979. Figure: `fig_rq1_ranking`, `fig_rq1_rq3_learning_curves`.

## RQ4: lead recovery (test split, headline point)

623 flagged limb-lead regions; 262 could be rebuilt; the bound rule applied 35.

| Group | n | Within τ [90 % CI] | Bound holds [90 % CI] | Improved | Median error, digitizer → rebuilt (mV) |
|---|---|---|---|---|---|
| Applied (bound ≤ τ) | 35 | 0.71 [0.55, 0.84] | 0.57 [0.41, 0.70] | 0.77 | 0.164 → 0.061 |
| Not applied | 227 | 0.14 [0.10, 0.19] | 0.95 [0.92, 0.97] | 0.67 | 0.147 → 0.139 |
| All rebuildable | 262 | 0.22 [0.16, 0.28] | 0.90 [0.86, 0.93] | 0.68 | 0.148 → 0.136 |

Reference: 8.2 % of directly accepted leads are bad, against 29 % of applied rebuilds. Figure: `fig_rq4_repair`.

## RQ5: deployment and robustness

Device transfer. The Mac calibration (MPS digitizer and scorer, 8,848 regions, 591 pages, 284 records) gives a headline threshold of −1.967 against −1.991 on the RTX, and q̂ 1.1129 against 1.1132. On the 8,848 regions both machines digitized: score Spearman 0.998, the same headline decision for 98.9 % (94 differ: 86 accepted only on the Mac, 8 only on the RTX), false-accept rate 9.1 % (Mac) against 8.2 % (RTX). Runtime against evaluator: 156 of 156 lead decisions identical for both bundles. Files: `rq5_mac_vs_rtx_calibration.csv`, `rq5_mac_vs_rtx_scores.csv`. Figure: `fig_rq5_device_transfer`.

Throughput. Digitizer on the RTX 5090: median 1.68 s per page (p90 3.31 s), 2 workers, 3,173 pages per hour over the full build. Inspector, batched on the RTX: 0.022 s per page. Whole page on the Mac with `ecgqg run`: median 3.64 s (p90 9.76 s). Source: E2 `runtime.csv`.

Degradation. The guarantee is marginal over the test population, not per subgroup. At the headline point, false-accept rate and yield by subgroup range from 1.0 % and 0.97 (generated pages) to 12.7 % [11.8, 13.8] and 0.76 (rotated photos); rotation, mould, grayscale and scans exceed α individually. Figure: `fig_rq5_breakdown`.

Breaking point. All 179 digitizer failures are photos of a screen taken at an angle (179 of 1,977, 9.1 %); every other acquisition type failed on 0 pages. 737 pages were turned 180° and digitized again (25 of them still failed). Intake rejects files it cannot decode and images under 1,000 px on the short side. Files: `rq5_digitizer_by_acquisition.csv`, `rq5_digitizer_by_artifact.csv`. Figure: `fig_rq5_digitizer_stress`.

Recovery (from `results.md` and `docs/gpu-stage-reports.md`). The data engine killed with SIGKILL mid-run restarted with zero rework (40 skipped, 2 recovered, 140 done, none digitized twice). A training run killed with SIGKILL resumed bit-identical to an uninterrupted run; on CUDA, an interrupted run resumed with final weights within 6.4e-5 relative. GPU out-of-memory in the digitizer is retried, never recorded as a page failure (ADR-038). One bad image never stops `ecgqg run`; a disk error aborts it with nothing half-written.

## Experimental setup

| | Build (GPU) | Calibration, evaluation, runtime (Mac) |
|---|---|---|
| Machine | NVIDIA RTX 5090 (33.6 GB), 24 CPU cores, 32 GB RAM, shared with other users | MacBook Pro, Apple silicon, 18 CPU cores, 26 GB RAM |
| Software | Ubuntu Linux x86_64, Python 3.12.3, PyTorch 2.15.0 + CUDA 13.2, bf16 | macOS (Darwin 25.4) arm64, Python 3.12, PyTorch 2.15.0 (MPS, bf16) |
| Model | ConvNeXt-Tiny (ImageNet-22k pretrained), 6 input channels, 384 × 768, two heads (score and 24-cell error map); Huber loss (δ 0.5) + 0.5 × map loss; AdamW, lr 2e-4 backbone / 1e-3 heads, 500 warm-up steps, cosine to 1 %; batch 64; 150,000 regions per epoch, 12 epochs, patience 3; 30 % of each batch above 0.1 mV | |
| Repetitions | 5 seeds (0–4); ablations 1 seed, 6 epochs | |
