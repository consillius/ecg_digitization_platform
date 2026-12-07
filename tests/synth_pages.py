"""Deterministic synthetic ECG pages with known ground truth, for plane A tests.

Prints a PTB-XL record in the standard layout (3 rows of 4 leads at 25 mm/s and
10 mm/mV, plus a 10 s lead II rhythm strip) on red ECG paper, the way ECG-Image-Kit
prints the pages of ECG-Image-Database, then optionally degrades it:

* "scan":  slight rotation, paper tint, sensor noise, JPEG.
* "photo": perspective warp, uneven lighting, blur, noise, JPEG.

The truth recorded per page: signals per lead, page px/mm, and the layout geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ecgqg.core.lead_algebra import STANDARD_ROWS

LEAD_NAMES_WFDB = {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}
PAGE_MM = (279.4, 215.9)          # US letter, landscape
DPI = 200
PX_PER_MM = DPI / 25.4            # 7.874
LEFT_MM = 15.0                    # first sample of each row
BASELINES_MM = (80.0, 112.0, 144.0, 180.0)
GRID_ORIGIN_MM = (4.7, 3.9)       # a 5 mm grid crossing


@dataclass
class Page:
    image: np.ndarray             # H x W x 3 uint8 RGB
    truth: dict[str, np.ndarray]  # 12 leads, mV, 5000 samples at 500 Hz
    variant: str
    record: str


def read_ptbxl(path: str | Path) -> dict[str, np.ndarray]:
    import wfdb

    rec = wfdb.rdrecord(str(path))
    return {LEAD_NAMES_WFDB.get(n.upper(), n.upper()): rec.p_signal[:, i] for i, n in enumerate(rec.sig_name)}


def _mm(v: float) -> float:
    return v * PX_PER_MM


def _clean_page(truth: dict[str, np.ndarray]) -> np.ndarray:
    w, h = int(round(_mm(PAGE_MM[0]))), int(round(_mm(PAGE_MM[1])))
    img = np.full((h, w, 3), 255, np.uint8)
    gx, gy = GRID_ORIGIN_MM
    for axis, n_px, g0 in ((0, w, gx), (1, h, gy)):
        k0 = int(np.floor(-g0))
        k1 = int(np.ceil((n_px / PX_PER_MM) - g0))
        for k in range(k0, k1 + 1):
            pos = int(round(_mm(g0 + k)))
            if not 0 <= pos < n_px:
                continue
            major = k % 5 == 0
            color = (235, 120, 120) if major else (250, 205, 205)
            thick = 2 if major else 1
            if axis == 0:
                cv2.line(img, (pos, 0), (pos, h - 1), color, thick)
            else:
                cv2.line(img, (0, pos), (w - 1, pos), color, thick)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "25mm/s  10mm/mV  synthetic", (int(_mm(15)), int(_mm(12))), font, 0.9, (0, 0, 0), 2,
                cv2.LINE_AA)
    t = np.arange(5000) / 500.0
    px_s = 25.0 * PX_PER_MM
    px_mv = 10.0 * PX_PER_MM

    def draw(sig: np.ndarray, t0: float, t1: float, base_mm: float) -> None:
        s = slice(int(t0 * 500), int(t1 * 500))
        xs = _mm(LEFT_MM) + t[s] * px_s
        ys = _mm(base_mm) - sig[s] * px_mv
        pts = np.stack([xs, ys], 1) * 16
        cv2.polylines(img, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)], False, (20, 20, 20), 2,
                      cv2.LINE_AA, 4)

    for r, row in enumerate(STANDARD_ROWS):
        for c, lead in enumerate(row):
            draw(truth[lead], 2.5 * c, 2.5 * (c + 1), BASELINES_MM[r])
            x = int(_mm(LEFT_MM + 62.5 * c + 1.5))
            y = int(_mm(BASELINES_MM[r] - 9))
            cv2.putText(img, lead, (x, y), font, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    draw(truth["II"], 0.0, 10.0, BASELINES_MM[3])
    cv2.putText(img, "II", (int(_mm(LEFT_MM + 1.5)), int(_mm(BASELINES_MM[3] - 9))), font, 1.0, (0, 0, 0), 2,
                cv2.LINE_AA)
    # calibration pulses at the left of each row
    for b in BASELINES_MM:
        x0, y0 = _mm(LEFT_MM - 8), _mm(b)
        pts = np.array([[x0, y0], [x0 + _mm(1), y0], [x0 + _mm(1), y0 - _mm(10)], [x0 + _mm(6), y0 - _mm(10)],
                        [x0 + _mm(6), y0], [x0 + _mm(7), y0]])
        cv2.polylines(img, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)], False, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def _jpeg(img: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def degrade(img: np.ndarray, variant: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    if variant == "clean":
        return img
    if variant == "scan":
        ang = rng.uniform(-1.0, 1.0)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), borderValue=(255, 255, 255))
        out *= np.array([1.0, 0.98, 0.95], np.float32)                     # paper tint
        out += rng.normal(0, 4, out.shape).astype(np.float32)
        return _jpeg(np.clip(out, 0, 255).astype(np.uint8), 90)
    if variant == "photo":
        pad = 0.06
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        jit = rng.uniform(-pad, pad, (4, 2)) * [w, h]
        canvas_w, canvas_h = int(w * 1.15), int(h * 1.15)
        off = np.float32([(canvas_w - w) / 2, (canvas_h - h) / 2])
        dst = (src + off + jit).astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        bg = np.array([90, 80, 70], np.float32)
        out = cv2.warpPerspective(out, M, (canvas_w, canvas_h), borderValue=tuple(float(v) for v in bg))
        yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
        gx, gy = rng.uniform(-0.25, 0.25, 2)
        light = 1.0 + gx * (xx / canvas_w - 0.5) + gy * (yy / canvas_h - 0.5)
        out *= light[..., None] * rng.uniform(0.85, 1.0)
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.6, 1.2))
        out += rng.normal(0, 6, out.shape).astype(np.float32)
        return _jpeg(np.clip(out, 0, 255).astype(np.uint8), 85)
    raise ValueError(variant)


def make_page(record_path: str | Path, variant: str, seed: int = 0) -> Page:
    truth = read_ptbxl(record_path)
    clean = _clean_page(truth)
    return Page(degrade(clean, variant, seed), truth, variant, Path(record_path).name)


def write_page(page: Page, path: str | Path) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(page.image, cv2.COLOR_RGB2BGR))
