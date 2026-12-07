"""Figures for the plane A real-data check: what the shared core produced, region by region.

    .venv/bin/python scripts/plane_a_figures.py --run data/plane_a_real --dataset data/ecg-image-database

For each chosen image, one row per region: the rendered LeadInput (A3) shown as the RGB
crop with channel 3 (redrawn trace, green) and channel 4 (redrawn grid, blue) on top, and
the digitized signal (A2) against the WFDB ground truth over the region's window.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from checks import region_error  # noqa: E402

from ecgqg.build.dataset import load_truth  # noqa: E402
from ecgqg.contracts import load_digitizer_result  # noqa: E402
from ecgqg.contracts.versions import region_lead, region_signal_key  # noqa: E402
from ecgqg.core.renderer import render  # noqa: E402

DEFAULT = [("D0_018718_02", ["II", "V2"], "clean print (variant 02)"),
           ("D0_018718_06", ["II", "V2"], "phone photo, 12 MP (variant 06)"),
           ("D0_018718_11", ["II", "V2"], "stained photo (variant 11)"),
           ("D1_000339_06", ["II", "V2"], "Emory photo (variant 06)")]


def overlay(tensor: np.ndarray) -> np.ndarray:
    rgb = tensor[:3].transpose(1, 2, 0).astype(np.float32) / 255
    out = rgb * 0.75
    grid = tensor[4] > 0
    out[grid] = out[grid] * 0.6 + np.array([0.1, 0.3, 1.0]) * 0.4
    trace = tensor[3] >= 128
    out[trace] = [0.0, 0.85, 0.2]
    return np.clip(out, 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "data" / "plane_a_real"))
    ap.add_argument("--dataset", default=str(ROOT / "data" / "ecg-image-database"))
    args = ap.parse_args()
    run, ds = Path(args.run), Path(args.dataset)
    (run / "figures").mkdir(exist_ok=True)
    for name, regions, label in DEFAULT:
        cache = run / "cache" / name
        if not cache.exists():
            continue
        res = load_digitizer_result(cache)
        group, rid = name[:2], "_".join(name.split("_")[:2])
        truth = load_truth(ds / group / rid / f"{rid}.hea").signals
        fig, axes = plt.subplots(len(regions), 2, figsize=(16, 3.3 * len(regions)),
                                 gridspec_kw={"width_ratios": [1.15, 1]})
        for row, region_id in zip(np.atleast_2d(axes), regions, strict=True):
            li = render(res, region_id)
            r = next(x for x in res.regions if x.region_id == region_id)
            sl = r.sample_slice(res.fs)
            xhat = res.signals[region_signal_key(region_id)].astype(float)[sl]
            x = truth[region_lead(region_id)][sl]
            err, d = region_error(xhat, x)
            t = np.arange(sl.start, sl.stop) / res.fs
            m = np.isfinite(xhat)
            shift = np.nanmean(xhat[m] - x[m]) if m.any() else 0.0
            row[0].imshow(overlay(li.tensor), aspect="auto")
            row[0].set_title(f"{name} {region_id}: rendered LeadInput (green = redrawn trace, blue = redrawn grid)",
                             fontsize=9)
            row[0].axis("off")
            row[1].plot(t, x, color="0.2", lw=1.2, label="ground truth (WFDB)")
            row[1].plot(t, xhat - shift, color="tab:green", lw=1, alpha=0.9, label="digitized (A2)")
            row[1].set_title(f"error {err:.3f} mV (shift-tolerant RMSE, section 6.2)", fontsize=9)
            row[1].set_xlabel("s")
            row[1].set_ylabel("mV")
            row[1].legend(fontsize=8, loc="upper right")
        fig.suptitle(f"{name}: {label}; layout {res.layout_id}, {res.mm_per_s:.2f} mm/s, "
                     f"{res.mm_per_mv:.2f} mm/mV", fontsize=11)
        fig.tight_layout()
        out = run / "figures" / f"{name}.png"
        fig.savefig(out, dpi=80)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
