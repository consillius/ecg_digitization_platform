"""Reader for the on-disk ECG-Image-Database layout (as published on Kaggle, version 2).

    <root>/D0/D0_018718/D0_018718.hea|.dat      ground truth (WFDB)
    <root>/D0/D0_018718/D0_018718_04.jpeg       image variant 04 of that record

D0 = PTB-XL, D1 = Emory Healthcare, D2 = Akershus University Hospital (AHUS). This module
only discovers and reads files; the index (B1) and its rejects file are built on top of it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ecgqg.contracts.versions import FS, LEADS

SOURCES = {"D0": "ptbxl", "D1": "emory", "D2": "ahus"}
RASTER_EXT = {".png", ".jpg", ".jpeg"}
_LEAD_ALIASES = {ld.upper(): ld for ld in LEADS}
_IMG_RE = re.compile(r"^(?P<record>D\d+_\d+)_(?P<variant>[a-z]?\d+)\.(?P<ext>\w+)$")


@dataclass
class ImageFile:
    path: Path
    variant: str            # "04", "l01", "p00", ...
    ext: str


@dataclass
class RecordFiles:
    record_id: str          # "D0_018718"
    group: str              # "D0"
    source: str             # ptbxl | emory | ahus
    header: Path
    images: list[ImageFile] = field(default_factory=list)
    pdfs: list[Path] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def discover(root: str | Path) -> list[RecordFiles]:
    """Every record folder under root, with its header, raster images and PDFs."""
    root = Path(root)
    out = []
    for group_dir in sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"D\d+", p.name)):
        for rec_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
            rid = rec_dir.name
            rec = RecordFiles(rid, group_dir.name, SOURCES.get(group_dir.name, "unknown"), rec_dir / f"{rid}.hea")
            if not rec.header.exists() or not (rec_dir / f"{rid}.dat").exists():
                rec.problems.append("missing .hea or .dat")
            for f in sorted(rec_dir.iterdir()):
                if f.name.endswith(".part") or f.suffix in (".hea", ".dat"):
                    continue
                m = _IMG_RE.match(f.name)
                if f.suffix.lower() == ".pdf":
                    rec.pdfs.append(f)
                elif m and m["record"] == rid and f.suffix.lower() in RASTER_EXT:
                    rec.images.append(ImageFile(f, m["variant"], m["ext"].lower()))
                else:
                    rec.problems.append(f"unexpected file {f.name}")
            out.append(rec)
    return out


@dataclass
class Truth:
    signals: dict[str, np.ndarray]   # 12 leads, mV, at FS (500 Hz)
    fs_original: int
    seconds: float
    comments: list[str]


def load_truth(header: str | Path) -> Truth:
    """Read a record's WFDB signals, normalise lead names and resample to 500 Hz."""
    import wfdb
    from scipy.signal import resample_poly

    rec = wfdb.rdrecord(str(Path(header).with_suffix("")))
    names = [_LEAD_ALIASES.get(n.upper(), n) for n in rec.sig_name]
    missing = [ld for ld in LEADS if ld not in names]
    if missing:
        raise ValueError(f"{Path(header).name}: missing leads {missing}")
    fs = int(round(rec.fs))
    sig = rec.p_signal.astype(np.float64)
    if fs != FS:
        g = np.gcd(fs, FS)
        sig = resample_poly(sig, FS // g, fs // g, axis=0)
    return Truth({ld: sig[:, names.index(ld)] for ld in LEADS}, fs, rec.sig_len / rec.fs, list(rec.comments))
