"""Qualitative evidence: real `ecgqg run` outputs on held-out pages, checked against ground truth.

Run from the repository root:

    python research_paper/analysis/make_runtime_examples.py [--root .]

Reads the end-to-end run with the calibrated Mac bundle (data/runtime_demo/out_mps, bundle v1-mps,
headline point tau = 0.1 mV) and the ground-truth labels of the same pages (data/eval_test).
Writes research_paper/runtime_examples/<example>/regions.csv and
research_paper/figures/paper/fig7_runtime_examples.pdf. The three pages come from test records,
which the inspector never saw in training or calibration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
TAU = 0.10
EXAMPLES = [
    ("scans__D1_000861_04", "scans/D1_000861_04.jpeg", "(a) Scan"),
    ("scans__D1_000121_05", "scans/D1_000121_05.jpeg", "(b) Scan"),
    ("photos__D1_000121_06", "photos/D1_000121_06.jpeg", "(c) Phone photo"),
]
LAYOUT = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"],
          ["II-rhythm#0", "II-rhythm#1", "II-rhythm#2", "II-rhythm#3"]]
GOOD_FILL, GOOD_EDGE = "#e2f2e6", "#1e7b3a"
BAD_FILL, BAD_EDGE = "#fbe3e2", "#b3261e"
INK, INK2 = "#191919", "#5f5f5f"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def regions_table(root: Path, key: str) -> tuple[pd.DataFrame, dict]:
    out = root / "data/runtime_demo/out_mps" / key
    summ = json.loads((out / "summary.json").read_text())
    insp = json.loads((out / "inspection.json").read_text())
    lab = pd.read_parquet(root / "data/eval_test/labels.parquet",
                          columns=["image_id", "region_id", "error_mv", "label_status"])
    lab = lab[(lab.image_id == summ["image_id"]) & (lab.label_status == "ok")]
    rows = []
    for rid, r in insp["regions"].items():
        e = lab.loc[lab.region_id == rid, "error_mv"]
        e = float(e.iloc[0]) if len(e) else float("nan")
        status = "accepted" if r["accepted"] else "flagged"
        rows.append({"region": rid, "status": status, "u": r["u"], "bound_mv": r["error_bound_mv"],
                     "true_error_mv": e, "bad": e > TAU, "bound_covers": e <= r["error_bound_mv"]})
    t = pd.DataFrame(rows)
    return t, {"orientation_deg": insp["digitizer"]["orientation_deg"],
               "total_s": insp["timings"]["total_s"], "image_id": summ["image_id"]}


def thumb(path: Path, max_px: int, crop_marks: bool = False) -> np.ndarray:
    """Downscaled RGB image. With crop_marks, crop to the product's green and red region boxes."""
    im = Image.open(path).convert("RGB")
    if crop_marks:
        a = np.asarray(im).astype(int)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        marks = ((g > 120) & (g - r > 60) & (g - b > 60)) | ((r > 150) & (r - g > 90) & (r - b > 90))
        ys, xs = np.nonzero(marks)
        pad = int(0.015 * max(a.shape[:2]))
        im = im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0),
                      min(xs.max() + pad, a.shape[1]), min(ys.max() + pad, a.shape[0])))
    im.thumbnail((max_px, max_px), Image.LANCZOS)
    return np.asarray(im)


def grid(ax, t: pd.DataFrame) -> None:
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.invert_yaxis()
    ax.axis("off")
    by = t.set_index("region")
    for r, row in enumerate(LAYOUT):
        for c, rid in enumerate(row):
            if rid not in by.index:
                continue
            x = by.loc[rid]
            acc = x.status == "accepted"
            false_accept = acc and x.bad
            ax.add_patch(FancyBboxPatch((c + 0.05, r + 0.06), 0.9, 0.88, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=GOOD_FILL if acc else BAD_FILL, ec=GOOD_EDGE if acc else BAD_EDGE,
                                        lw=1.6 if false_accept else 0.7, ls="--" if false_accept else "-"))
            name = rid.replace("II-rhythm#", "II r")
            ax.text(c + 0.5, r + 0.27, f"{name} {'A' if acc else 'F'}", ha="center", va="center",
                    fontsize=5.2, fontweight="bold", color=GOOD_EDGE if acc else BAD_EDGE)
            ax.text(c + 0.5, r + 0.54, f"e {x.true_error_mv:.3f}", ha="center", va="center", fontsize=4.8,
                    color=BAD_EDGE if x.bad else INK, fontweight="bold" if x.bad else "normal")
            ax.text(c + 0.5, r + 0.77, f"b {x.bound_mv:.3f}", ha="center", va="center", fontsize=4.6, color=INK2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root)
    ex_dir = root / "research_paper/runtime_examples"
    fig_dir = root / "research_paper/figures/paper"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.16, 5.6))
    gs = fig.add_gridspec(len(EXAMPLES), 3, width_ratios=[0.8, 1.8, 1.05], wspace=0.05, hspace=0.34)
    summary = []
    for i, (key, src, title) in enumerate(EXAMPLES):
        t, meta = regions_table(root, key)
        (ex_dir / key).mkdir(parents=True, exist_ok=True)
        t.to_csv(ex_dir / key / "regions.csv", index=False)
        n_acc = int((t.status == "accepted").sum())
        fa = int(((t.status == "accepted") & t.bad).sum())
        cf = int(((t.status == "flagged") & t.bad).sum())
        summary.append({"example": key, "regions": len(t), "accepted": n_acc, "flagged": len(t) - n_acc,
                        "accepted_but_bad": fa, "flagged_and_bad": cf,
                        "bound_covers": int(t.bound_covers.sum()), "orientation_deg": meta["orientation_deg"],
                        "seconds_on_mac": round(meta["total_s"], 2)})
        ax0 = fig.add_subplot(gs[i, 0])
        ax0.imshow(thumb(root / "data/runtime_demo/in" / src, 600))
        ax0.set_axis_off()
        ax0.set_title(f"{title}: input", loc="left", fontsize=6.8, fontweight="bold")
        ax1 = fig.add_subplot(gs[i, 1])
        ax1.imshow(thumb(root / "data/runtime_demo/out_mps" / key / "overlay.png", 1600, crop_marks=True))
        ax1.set_axis_off()
        turned = ", turned 180°" if meta["orientation_deg"] else ""
        ax1.set_title(f"Output{turned}: {n_acc} accepted, {len(t) - n_acc} flagged",
                      loc="left", fontsize=6.8)
        ax2 = fig.add_subplot(gs[i, 2])
        grid(ax2, t)
        ax2.set_title(f"Ground truth: {cf}/{len(t) - n_acc} flags bad, {fa} accepted > τ",
                      loc="left", fontsize=6.8)
    fig.text(0.01, 0.075, "A / F: accepted / flagged by the gate (v1-mps, τ = 0.1 mV, α = δ = 0.1).  "
             "e: true error from ground truth (mV), bold red if > τ.  b: the product's error bound (mV).  "
             "Dashed outline: accepted although e > τ.", fontsize=5.8, color=INK2)
    fig.savefig(fig_dir / "fig7_runtime_examples.pdf", dpi=300)
    fig.savefig(ex_dir / "fig7_runtime_examples_preview.png", dpi=110)
    pd.DataFrame(summary).to_csv(ex_dir / "summary.csv", index=False)
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
