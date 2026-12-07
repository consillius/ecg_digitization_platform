"""A hand-built DigitizerResult with exactly known geometry, drawn so the digitizer's
claims are correct: traces are printed where the contract mapping says they are, and the
grid is printed at grid_origin + k mm. Used by contract, renderer and lead-algebra tests."""

from __future__ import annotations

import cv2
import numpy as np

from ecgqg.contracts import DigitizerResult, Region
from ecgqg.contracts.versions import FS, LEADS, N_SAMPLES, RHYTHM_KEY, STANDARD_LAYOUT_ID
from ecgqg.core.lead_algebra import STANDARD_POSITION, limb_from_basis

PPM = 8.0                       # px per mm
LEFT = 120.0                    # column of t = 0
BASE = (300.0, 560.0, 820.0, 1080.0)
GRID0 = (20.0, 12.0)
H, W = 1300, int(LEFT + 250 * PPM + 120)


def true_signals(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(N_SAMPLES) / FS
    hr = rng.uniform(55, 95) / 60
    def beat(phase: float, amp: float) -> np.ndarray:
        x = (t * hr + phase) % 1.0
        return amp * np.exp(-((x - 0.3) / 0.012) ** 2) + 0.2 * amp * np.exp(-((x - 0.6) / 0.05) ** 2)
    lead_i = beat(0.0, rng.uniform(0.4, 1.0)) - 0.05
    lead_ii = beat(0.0, rng.uniform(0.6, 1.4)) + 0.03
    sig = limb_from_basis(lead_i, lead_ii)
    for k, ld in enumerate(("V1", "V2", "V3", "V4", "V5", "V6")):
        sig[ld] = beat(0.0, rng.uniform(-1.0, 1.5)) + 0.01 * k
    return sig


def make_result(seed: int = 0, with_prob: bool = True) -> tuple[DigitizerResult, dict[str, np.ndarray]]:
    truth = true_signals(seed)
    img = np.full((H, W, 3), 255, np.uint8)
    for axis, n in ((0, W), (1, H)):
        g0 = GRID0[axis]
        for k in range(-5, int(n / PPM) + 5):
            pos = int(round(g0 + k * PPM))
            if 0 <= pos < n:
                color = (230, 110, 110) if k % 5 == 0 else (250, 200, 200)
                if axis == 0:
                    img[:, pos] = color
                else:
                    img[pos, :] = color
    regions, signals = [], {k: np.full(N_SAMPLES, np.nan, np.float32) for k in (*LEADS, RHYTHM_KEY)}
    prob = np.zeros((H, W), np.float32)
    for rid, (row, col) in STANDARD_POSITION.items():
        lead = "II" if rid.startswith(RHYTHM_KEY) else rid
        key = RHYTHM_KEY if rid.startswith(RHYTHM_KEY) else rid
        t0, t1 = 2.5 * col, 2.5 * (col + 1)
        s0, s1 = int(t0 * FS), int(t1 * FS)
        signals[key][s0:s1] = truth[lead][s0:s1].astype(np.float32)
        x_at_t0 = LEFT + t0 * 25 * PPM
        x1 = LEFT + t1 * 25 * PPM
        b = BASE[row]
        regions.append(Region(region_id=rid, lead=lead,
                              box=(int(np.floor(x_at_t0)), int(b - 130), int(np.ceil(x1)), int(b + 130)),
                              t0=t0, t1=t1, x_at_t0=x_at_t0, baseline_row=b))
        tt = np.arange(s0, s1) / FS
        xs = x_at_t0 + (tt - t0) * 25 * PPM
        ys = b - truth[lead][s0:s1] * 10 * PPM
        pts = np.rint(np.stack([xs, ys], 1) * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, (25, 25, 25), 2, cv2.LINE_AA, 4)
        cv2.polylines(prob, [pts], False, 1.0, 3, cv2.LINE_AA, 4)
    res = DigitizerResult(
        schema_version="1.0", image_id=f"{seed:016x}", digitizer_commit="0" * 40,
        layout_id=STANDARD_LAYOUT_ID, straightened=img, px_per_mm=(PPM, PPM), mm_per_s=25.0,
        mm_per_mv=10.0, grid_origin=GRID0, regions=regions,
        trace_prob=np.clip(prob, 0, 1).astype(np.float16) if with_prob else None,
        signals=signals, fs=FS, derived_fields=[])
    return res, truth
