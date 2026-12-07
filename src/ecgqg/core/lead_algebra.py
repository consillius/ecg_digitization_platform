"""A4 Lead algebra: the standard layout table and the exact limb-lead relations used by
the label builder, the repairer and the evaluator (design contract, sections 3 A4 and 7.5).

Every limb lead is a fixed linear combination of leads I and II:
    III = II - I,  aVR = -(I + II)/2,  aVL = I - II/2,  aVF = II - I/2
so any two limb leads measured over the same interval determine the other four.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np

from ecgqg.contracts.versions import (
    FS,
    LIMB_LEADS,
    N_SAMPLES,
    RHYTHM_KEY,
    RHYTHM_TILE_IDS,
    STANDARD_LAYOUT_ID,
    region_lead,
)

# ---------------------------------------------------------------- layout table
STANDARD_ROWS: Final[tuple[tuple[str, ...], ...]] = (
    ("I", "aVR", "V1", "V4"),
    ("II", "aVL", "V2", "V5"),
    ("III", "aVF", "V3", "V6"),
)
N_COLS: Final[int] = 4
COLUMN_SECONDS: Final[float] = 2.5
RHYTHM_ROW: Final[int] = 3          # the rhythm strip is the fourth printed row

# (row, column) of each of the 16 standard regions; rhythm tile k sits in column k of row 3.
STANDARD_POSITION: Final[dict[str, tuple[int, int]]] = {
    **{lead: (r, c) for r, row in enumerate(STANDARD_ROWS) for c, lead in enumerate(row)},
    **{tile: (RHYTHM_ROW, k) for k, tile in enumerate(RHYTHM_TILE_IDS)},
}

# ---------------------------------------------------------------- relations
# Coefficients of each limb lead in the basis (I, II).
LIMB_COEFFS: Final[dict[str, tuple[float, float]]] = {
    "I": (1.0, 0.0),
    "II": (0.0, 1.0),
    "III": (-1.0, 1.0),
    "aVR": (-0.5, -0.5),
    "aVL": (1.0, -0.5),
    "aVF": (-0.5, 1.0),
}
COEFF_MATRIX: Final[np.ndarray] = np.array([LIMB_COEFFS[ld] for ld in LIMB_LEADS])   # 6 x 2


def window(region_id: str, result=None) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """A region's time window in seconds.

    Standard layout: column c covers [2.5c, 2.5(c+1)); rhythm tile k covers [2.5k, 2.5(k+1)).
    For a non-standard layout (`result.layout_id != standard`) the digitizer-reported
    window of that region is returned.
    """
    if result is not None and result.layout_id != STANDARD_LAYOUT_ID:
        r = result.region(region_id)
        return (r.t0, r.t1)
    if region_id not in STANDARD_POSITION:
        raise KeyError(f"'{region_id}' is not a standard region")
    c = STANDARD_POSITION[region_id][1]
    return (c * COLUMN_SECONDS, (c + 1) * COLUMN_SECONDS)


def window_slice(region_id: str, result=None, fs: int = FS) -> slice:  # type: ignore[no-untyped-def]
    t0, t1 = window(region_id, result)
    return slice(int(round(t0 * fs)), int(round(t1 * fs)))


def limb_from_basis(lead_i: np.ndarray, lead_ii: np.ndarray) -> dict[str, np.ndarray]:
    """All six limb leads from leads I and II."""
    return {ld: a * lead_i + b * lead_ii for ld, (a, b) in LIMB_COEFFS.items()}


# ---------------------------------------------------------------- repair
@dataclass
class Repair:
    lead: str
    signal: np.ndarray                 # N_SAMPLES, NaN outside the window
    window: tuple[float, float]
    sources: list[str]                 # accepted region ids used
    weights: dict[str, float]          # rebuild coefficient of each source
    bound_mv: float | None             # sum |coef| * source bound; None when bounds unknown


@dataclass
class _Measurement:
    region_id: str
    coeffs: tuple[float, float]
    values: np.ndarray
    bound: float | None = None


def _window_regions(column: int) -> tuple[list[str], str]:
    leads = [STANDARD_ROWS[r][column] for r in range(3) if STANDARD_ROWS[r][column] in LIMB_COEFFS]
    return leads, RHYTHM_TILE_IDS[column]


def repair(
    signals: Mapping[str, np.ndarray],
    accepted: set[str] | frozenset[str],
    bounds: Mapping[str, float] | None = None,
    layout_id: str = STANDARD_LAYOUT_ID,
    fs: int = FS,
) -> dict[str, Repair]:
    """Rebuild flagged limb leads from accepted ones in the same time window (section 7.5).

    signals:  the 13 digitizer signals (key 'II-rhythm' for the strip), mV, length 5000.
    accepted: accepted region ids (rhythm tiles as 'II-rhythm#k').
    bounds:   error bound (mV) per accepted region id. With bounds, measurements are
              weighted by 1/bound^2 and each rebuild gets the triangle-inequality bound
              sum_j |g_j| * b_j. Without bounds, weights are equal and bound_mv is None.

    Returns one Repair per rebuildable flagged limb lead. Nothing for a non-standard
    layout, and nothing in a window without two accepted measurements in independent
    directions. Whether to apply a repair (bound <= tau) is the gate's decision (D5).
    """
    if layout_id != STANDARD_LAYOUT_ID:
        return {}
    out: dict[str, Repair] = {}
    for column in range(N_COLS):
        limb_leads, tile = _window_regions(column)
        if not limb_leads:
            continue
        sl = window_slice(limb_leads[0], fs=fs)
        meas: list[_Measurement] = []
        for rid in (*limb_leads, tile):
            if rid not in accepted:
                continue
            key = RHYTHM_KEY if rid == tile else rid
            vals = np.asarray(signals[key], dtype=np.float64)[sl]
            if not np.isfinite(vals).any():
                continue
            b = None if bounds is None else float(bounds[rid])
            meas.append(_Measurement(rid, LIMB_COEFFS[region_lead(rid)], vals, b))
        flagged = [ld for ld in limb_leads if ld not in accepted]
        if not flagged or len(meas) < 2:
            continue
        C = np.array([m.coeffs for m in meas])                        # k x 2
        if np.linalg.matrix_rank(C) < 2:
            continue                                                   # e.g. II and its rhythm tile only
        if bounds is not None:
            b = np.array([max(m.bound, 1e-6) for m in meas])           # type: ignore[type-var]
            w = 1.0 / b**2
        else:
            w = np.ones(len(meas))
        W = np.diag(w)
        K = np.linalg.solve(C.T @ W @ C, C.T @ W)                      # 2 x k: (I, II) = K m
        M = np.stack([m.values for m in meas])                         # k x T
        # Samples where a source is NaN (digitizer gaps) leave the rebuild NaN there.
        basis = K @ M                                                  # 2 x T
        for ld in flagged:
            g = np.asarray(LIMB_COEFFS[ld]) @ K                        # rebuild coefficient per source
            sig = np.full(N_SAMPLES, np.nan)
            sig[sl] = np.asarray(LIMB_COEFFS[ld]) @ basis
            bound = None
            if bounds is not None:
                bound = float(sum(abs(gj) * m.bound for gj, m in zip(g, meas, strict=True)))  # type: ignore[operator]
            used = {m.region_id: float(gj) for gj, m in zip(g, meas, strict=True) if abs(gj) > 1e-12}
            out[ld] = Repair(ld, sig, window(ld), list(used), used, bound)
    return out
