"""Measurements used to verify plane A on pages with known truth.

`region_error` implements the section 6.2 error (shift-tolerant RMSE with a free
offset) only as a test oracle; the production label builder is B4 (plane B).
"""

from __future__ import annotations

import cv2
import numpy as np

from ecgqg.contracts import DigitizerResult, LeadInput
from ecgqg.contracts.versions import region_lead, region_signal_key


def region_error(xhat: np.ndarray, x: np.ndarray, max_shift: int = 20) -> tuple[float, int]:
    """min over |d| <= max_shift and c of RMS(xhat_t - x_{t+d} - c). Returns (error mV, best d)."""
    best, best_d = np.inf, 0
    n = len(xhat)
    for d in range(-max_shift, max_shift + 1):
        t0, t1 = max(0, -d), min(n, n - d)         # t and t + d both inside [0, n)
        a, b = xhat[t0:t1], x[t0 + d:t1 + d]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10:
            continue
        diff = a[m] - b[m]
        e = float(np.sqrt(np.mean((diff - diff.mean()) ** 2)))
        if e < best:
            best, best_d = e, d
    return best, best_d


def result_errors(result: DigitizerResult, truth: dict[str, np.ndarray]) -> dict[str, float]:
    """Error of each region against the true signal over the region's own window."""
    out = {}
    for r in result.regions:
        sl = r.sample_slice(result.fs)
        xhat = result.signals[region_signal_key(r.region_id)].astype(np.float64)
        x = truth[region_lead(r.region_id)]
        # pad the window by the shift range so shifted truth is available at the edges
        lo, hi = max(0, sl.start - 20), min(len(x), sl.stop + 20)
        xh = np.full(hi - lo, np.nan)
        xh[sl.start - lo: sl.stop - lo] = xhat[sl]
        out[r.region_id] = region_error(xh, x[lo:hi])[0]
    return out


def ink_mask(rgb: np.ndarray) -> np.ndarray:
    """Dark, unsaturated pixels: trace ink with the red/pink grid suppressed."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v = hsv[..., 2].astype(np.int32)
    s = hsv[..., 1].astype(np.int32)
    return (v < 110) & (s < 120)


def trace_on_ink(li: LeadInput, tol_px: int = 2) -> float:
    """Share of redrawn-trace pixels (channel 3) within tol_px of ink in the RGB channels."""
    rgb = li.tensor[:3].transpose(1, 2, 0)
    ink = ink_mask(np.ascontiguousarray(rgb)).astype(np.uint8)
    near = cv2.dilate(ink, np.ones((2 * tol_px + 1, 2 * tol_px + 1), np.uint8)) > 0
    line = li.tensor[3] >= 128
    if line.sum() == 0:
        return float("nan")
    return float((near & line).sum() / line.sum())


def grid_alignment(li: LeadInput) -> tuple[float, float]:
    """(minor ratio, major ratio) on the RGB crop's grid redness R - (G+B)/2.

    minor: mean redness on drawn 1 mm lines / mean redness half a pitch away (> 1 = aligned).
    major: mean redness on drawn 5 mm lines / on drawn 1 mm-only lines (> 1 = major phase right).
    """
    rgb = li.tensor[:3].astype(np.float32)
    red = np.clip(rgb[0] - (rgb[1] + rgb[2]) / 2, 0, None)
    red[ink_mask(np.ascontiguousarray(li.tensor[:3].transpose(1, 2, 0)))] = np.nan
    g = li.tensor[4]
    lit = (g > 0).mean(axis=0) > 0.9                      # vertical lines span the full height
    cols_major = np.flatnonzero(lit & ((g == 255).mean(axis=0) > 0.9))
    cols_minor = np.flatnonzero(lit & ~np.isin(np.arange(g.shape[1]), cols_major))
    if len(cols_minor) < 2:
        return float("nan"), float("nan")
    pitch = np.median(np.diff(np.sort(np.concatenate([cols_major, cols_minor]))))
    half = np.clip((cols_minor + pitch / 2).round().astype(int), 0, red.shape[1] - 1)
    colmean = np.nanmean(red, axis=0)
    on_minor = np.nanmean(colmean[cols_minor])
    off = np.nanmean(colmean[half])
    on_major = np.nanmean(colmean[cols_major]) if len(cols_major) else np.nan
    return float(on_minor / max(off, 1e-6)), float(on_major / max(on_minor, 1e-6))
