"""A miniature ECG-Image-Database on disk for build-plane tests: WFDB ground truth from the
fixture signals, small raster images (or fixture-result cache entries), PDFs and odd files."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fixtures import true_signals

from ecgqg.contracts.versions import LEADS

WFDB_NAMES = {"aVR": "AVR", "aVL": "AVL", "aVF": "AVF"}       # D0 headers use upper case


def write_truth(rec_dir: Path, rid: str, signals: dict[str, np.ndarray], fs: int = 500) -> None:
    import wfdb

    rec_dir.mkdir(parents=True, exist_ok=True)
    sig = np.stack([signals[ld] for ld in LEADS], 1).astype(np.float64)
    wfdb.wrsamp(rid, fs=fs, units=["mV"] * 12, sig_name=[WFDB_NAMES.get(ld, ld) for ld in LEADS], p_signal=sig,
                fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12, write_dir=str(rec_dir))


def write_image(path: Path, seed: int, size: tuple[int, int] = (1100, 1000)) -> None:
    rng = np.random.default_rng(seed)
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    img[: 20, : 20] = rng.integers(0, 255, (20, 20, 3), dtype=np.uint8)       # unique bytes per image
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def make_dataset(root: Path, n_d0: int = 6, n_d1: int = 6, n_d2: int = 1,
                 d0_variants: tuple[str, ...] = ("02", "04", "06"),
                 d1_variants: tuple[str, ...] = ("04", "05")) -> None:
    seed = 0
    for group, n, variants, ext in (("D0", n_d0, d0_variants, "png"), ("D1", n_d1, d1_variants, "jpeg"),
                                    ("D2", n_d2, ("l00", "p00"), "jpg")):
        for i in range(n):
            rid = f"{group}_{i + 1:06d}"
            d = root / group / rid
            write_truth(d, rid, true_signals(seed))
            for v in variants:
                seed += 1
                write_image(d / f"{rid}_{v}.{ext}", seed)
            (d / f"{rid}_01.pdf").write_bytes(b"%PDF-1.4 fake")
            seed += 1
