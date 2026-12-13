# Runtime examples: real `ecgqg run` outputs checked against ground truth

Three held-out test pages and one rejected input, taken from the end-to-end run on the MacBook Pro with the calibrated bundle `v1-mps` at the headline point (τ = 0.1 mV, α = δ = 0.1). Source run: `data/runtime_demo/out_mps` (report: `run_report.md`). Ground truth: `data/eval_test/labels.parquet`. None of these records was used for training or calibration.

| Example | Input | Product's decision | Against ground truth |
|---|---|---|---|
| `scans__D1_000861_04` | Clean scan | 16 regions accepted, 0 flagged | All 16 within 0.1 mV (largest 0.063); every bound covers its error |
| `scans__D1_000121_05` | Scan | Leads I and III flagged, 14 regions accepted | Both flags correct (0.288 and 0.279 mV); one false accept, V2 at 0.150 mV, whose bound (0.121) misses it |
| `photos__D1_000121_06` | Phone photo, upside down | Page turned 180° automatically; V1–V6 flagged, 10 regions accepted | All 6 flags correct (0.158–0.421 mV); five limb leads accepted just above τ (0.112–0.124 mV), every bound covers its error |
| `thumbnail_small` | 900 px image | Rejected: `LOW_RESOLUTION` | Not digitized, as designed |

Each example folder holds the input image, the product's overlay, `summary.json` and `inspection.json` as written by `ecgqg run`, the digitized `signals.csv`, and `regions.csv` (status, score u, bound and true error per region). `summary.csv` totals the three pages. The paper figure is `research_paper/figures/paper/fig7_runtime_examples.pdf`, built by `research_paper/analysis/make_runtime_examples.py`.
