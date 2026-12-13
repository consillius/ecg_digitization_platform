# Demo: confirm your setup matches ours

Five inputs, and the result our release bundle gives for each. Run the product on them. If your
statuses, decisions and scores match the recorded ones, your code, digitizer, weights and device
setup reproduce ours.

```
make setup                         # exact package versions, plus the digitizer at its pinned commit
# put the release bundle in data/bundles/v1.1-mps (Apple silicon) or data/bundles/v1.1-cuda (NVIDIA)
make demo                          # or: make demo BUNDLE=data/bundles/v1.1-cuda
```

`make demo` runs `ecgqg run --input demo/inputs` and then `scripts/demo_check.py check`, which
compares the run with `expected/<bundle version>.json`. It prints `MATCH` and exits 0 when they
agree.

## The inputs and what they should give

Expected results are for bundle `v1.1-mps` on Apple silicon (operating point `headline`: τ = 0.1 mV,
α = 0.1, accept when u ≤ −1.967). On an M5 Pro the run takes about a minute.

| Input | Expected |
|---|---|
| `photos/D1_000121_06.jpeg` | Processed. The photo is upside down and is turned 180°. 7 leads accepted, 6 flagged (V1–V6) |
| `photos/D1_000800_06.jpeg` | Processed. Upside down. 9 accepted, 4 flagged (V2, V3, V4, II-rhythm) |
| `scans/D1_000861_04.jpeg` | Processed. All 13 leads accepted |
| `D1_000121_01.pdf` | Rejected: `UNREADABLE` (PDF is not an accepted format) |
| `thumbnail_small.jpg` | Rejected: `LOW_RESOLUTION` (800 × 620 px; the short side must be at least 1000 px) |

`expected/v1.1-mps.json` also holds every lead's score u.

## How strict the check is

- Every image's status and rejection reason must match exactly.
- Every lead's u must be within 0.05 of the recorded value. That is about three bf16 rounding
  steps, and leaves room for another Apple chip.
- Every lead's decision must match. The exception is a lead whose recorded u lies within 0.05 of
  the threshold: another machine of the same kind may land on the other side, so the check reports
  it as *borderline* instead of failing.

The scores depend on the device class (Apple MPS, CUDA, CPU) because their arithmetic differs
slightly. Each bundle is calibrated for one device class. Running a bundle on another device class
works only with `--allow-uncalibrated`, and its scores will not match. The check then lists the
differences but does not fail.

`expected/v1.1-cuda.json` (NVIDIA) is not recorded yet. To record one, run the demo with a
calibrated bundle on a machine of that class, then run
`scripts/demo_check.py record data/demo_out/<bundle>`.

The images come from the ECG-Image-Database. The larger run they were taken from is in
`evidence/runtime/`.
