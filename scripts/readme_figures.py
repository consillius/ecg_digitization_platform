"""Make the README's example images from one demo run.

    make demo                                        # writes data/demo_out/v1.1-mps
    .venv/bin/python scripts/readme_figures.py [--run data/demo_out/v1.1-mps] [--out docs/images]

Writes, for the photo and the scan the README shows:
  example_<name>_input.jpg     the input as given (resized to 1400 px)
  example_<name>_overlay.jpg   the runner's overlay.png (resized to 1600 px)
  example_photo_signals_{light,dark}.png   extracted signals of four leads and the rhythm strip,
                                           with each lead's decision, score and error bound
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
from PIL import Image, ImageOps  # noqa: E402

EXAMPLES = {"photo": ("photos/D1_000121_06.jpeg", "photos__D1_000121_06"),
            "scan": ("scans/D1_000861_04.jpeg", "scans__D1_000861_04")}
# signals figure: (lead, row, column); row 0 is the full-width rhythm strip
PANELS = [("II-rhythm", 0, slice(0, 2)), ("II", 1, 0), ("I", 1, 1), ("V2", 2, 0), ("V1", 2, 1)]
FS = 500

# Reference palette (dataviz skill, references/palette.md): status steps, text inks, hairlines.
THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "text2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "span": "#ececec", "good": "#0aac23", "critical": "#dc3c3d"},
    "dark": {"surface": "#191919", "text": "#efefef", "text2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
             "span": "#2c2c2c", "good": "#0aac23", "critical": "#dc3c3d"},
}
STATUS = {"accepted": ("good", "✓", "accepted"), "flagged": ("critical", "✕", "flagged"),
          "repaired": ("good", "↻", "repaired")}


def resize(src: Path, dst: Path, side: int) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")      # show the photo as a viewer would
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        im.save(dst, quality=82, optimize=True)


def signals_figure(pkg: Path, dst: Path, theme: str) -> None:
    t = THEMES[theme]
    sig = pd.read_csv(pkg / "signals.csv")
    leads = json.loads((pkg / "summary.json").read_text())["leads"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(11, 7.2), dpi=150, facecolor=t["surface"])
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.12, left=0.06, right=0.99, top=0.85, bottom=0.08)
    fig.text(0.06, 0.965, "Extracted signals with the inspector's verdict per lead", color=t["text"],
             fontsize=13, fontweight="bold")
    fig.text(0.06, 0.935, "photos/D1_000121_06.jpeg  ·  bundle v1.1-mps  ·  accept when u ≤ −1.967  ·  "
             "grey bands: spans the model marks as suspect", color=t["text2"], fontsize=9.5)
    for lead, row, col in PANELS:
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor(t["surface"])
        y = sig[lead].to_numpy()
        idx = np.where(~np.isnan(y))[0]
        x = np.arange(len(y)) / FS
        lo, hi = idx.min() / FS, (idx.max() + 1) / FS
        info = leads[lead]
        for a, b in info["suspect_spans_s"]:
            ax.axvspan(a, b, color=t["span"], lw=0, zorder=0)
        ax.plot(x, y, color=t["text"], lw=1.2, zorder=2)
        ax.set_xlim(np.floor(lo * 2) / 2, np.ceil(hi * 2) / 2)
        pad = 0.15 * (np.nanmax(y) - np.nanmin(y))
        ax.set_ylim(np.nanmin(y) - pad, np.nanmax(y) + pad)
        ax.grid(True, color=t["grid"], lw=0.6, zorder=1)
        ax.tick_params(colors=t["text2"], labelsize=8.5, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["axis"])
        role, icon, word = STATUS[info["status"]]
        # lead name, then the status icon in its status colour, then the word in text ink
        head = ax.annotate(lead, (0, 1.04), xycoords="axes fraction", color=t["text"], fontsize=11,
                           fontweight="bold", va="bottom")
        mark = ax.annotate(icon, (1, 0), xycoords=head, xytext=(8, 0), textcoords="offset points",
                           color=t[role], fontsize=11, fontweight="bold", va="bottom")
        ax.annotate(word, (1, 0), xycoords=mark, xytext=(3, 0), textcoords="offset points", color=t["text"],
                    fontsize=10, va="bottom")
        ax.text(1.0, 1.04, f"u = {info['u']:.2f}   error bound {info['error_bound_mv']:.2f} mV".replace("-", "−"),
                transform=ax.transAxes, color=t["text2"], fontsize=9.5, ha="right", va="bottom")
        if col == 0 or row == 0:
            ax.set_ylabel("mV", color=t["text2"], fontsize=9)
        if row == 2:
            ax.set_xlabel("time on the page (s)", color=t["text2"], fontsize=9)
    fig.savefig(dst, facecolor=t["surface"])
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="data/demo_out/v1.1-mps")
    ap.add_argument("--inputs", default="demo/inputs")
    ap.add_argument("--out", default="docs/images")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (inp, pkg) in EXAMPLES.items():
        resize(Path(a.inputs) / inp, out / f"example_{name}_input.jpg", 1400)
        resize(run / pkg / "overlay.png", out / f"example_{name}_overlay.jpg", 1600)
    for theme in THEMES:
        signals_figure(run / EXAMPLES["photo"][1], out / f"example_photo_signals_{theme}.png", theme)
    for f in sorted(out.glob("example_*")):
        print(f"{f}  {f.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
