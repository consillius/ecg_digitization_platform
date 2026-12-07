"""Data contracts for the Paper ECG Digitization Platform (section 4 of the design contract).

These classes are the cross-service formats owned by the Contracts module (A1).
Every format carries a schema version; changing a field means bumping the version
and updating every producer and consumer together.
"""

from __future__ import annotations

from dataclasses import dataclass

from numpy import ndarray


# ---------------------------------------------------------------------------
# 4.1 Digitizer result
# Produced by the adapter (A2), cached by the data engine (B3) as result.npz
# plus meta.json, consumed by the renderer, label builder and runtime.
# ---------------------------------------------------------------------------

@dataclass
class Region:
    region_id: str                    # "V2", "II-rhythm#0" .. "II-rhythm#3"
    lead: str                         # "V2", "II"
    box: tuple[int, int, int, int]    # x0, y0, x1, y1 in straightened pixels
    t0: float                         # seconds within the 10 s record
    t1: float
    x_at_t0: float                    # straightened column where t0 is drawn
    baseline_row: float               # straightened row of 0 mV


@dataclass
class DigitizerResult:
    schema_version: str               # "1.0"
    image_id: str                     # first 16 hex of sha256(image bytes)
    digitizer_commit: str
    layout_id: str                    # "standard_3x4_rhythmII" or "other"
    straightened: ndarray             # H x W x 3, uint8
    px_per_mm: tuple[float, float]    # (x, y)
    mm_per_s: float                   # paper speed, 25.0 unless detected otherwise
    mm_per_mv: float                  # gain, 10.0 unless detected otherwise
    grid_origin: tuple[float, float]  # (column, row) of one 5 mm grid crossing (ADR-005)
    regions: list[Region]             # 16 for the standard layout
    trace_prob: ndarray | None        # H x W, float16 in [0, 1]
    signals: dict[str, ndarray]       # 13 keys, mV, NaN outside the lead's window
    fs: int                           # 500
    derived_fields: list[str]         # fields the adapter derived rather than read


@dataclass
class ImageFailure:
    image_id: str
    reason: str                       # UNREADABLE, LOW_RESOLUTION, DIGITIZER_ERROR,
                                      # NO_GRID, NO_LAYOUT, TIMEOUT
    message: str


# ---------------------------------------------------------------------------
# 4.2 Lead input
# Produced by the renderer (A3), consumed by the shard writer and the inspector.
# ---------------------------------------------------------------------------

@dataclass
class LeadInput:
    tensor: ndarray   # uint8, shape (6, 384, 768)
                      # ch 0-2  RGB crop of the straightened image
                      # ch 3    digitized trace redrawn, anti-aliased, 2 px, 255 = line
                      # ch 4    digitizer's grid redrawn: 5 mm lines = 255, 1 mm lines = 96
                      # ch 5    trace probability x 255 (all zero when unavailable)
    region_id: str
    crop_box: tuple[int, int, int, int]
    scale: tuple[float, float]        # crop pixels -> input pixels, (x, y)
    pad_fraction: float
    has_trace_prob: bool
    renderer_version: str


# ---------------------------------------------------------------------------
# 4.3 Label row
# Produced by the label builder (B4) into labels.parquet, one row per lead region.
# ---------------------------------------------------------------------------

@dataclass
class LabelRow:
    image_id: str
    record_id: str
    split: str                # train | val | calib | test
    region_id: str
    lead: str
    source: str               # ptbxl | emory
    acquisition: str          # scan | photo | other, from dataset metadata
    artifact_tags: list[str]  # e.g. wrinkle, stain, perspective, mould
    error_mv: float           # shift-tolerant RMSE, section 6
    log_error: float          # log(error_mv + 0.01)
    error_map: list[float]    # 24 values, log scale
    best_shift_ms: float      # diagnostics only
    gain: float
    offset_mv: float
    label_status: str         # ok | unlabelable
    reason: str | None


# ---------------------------------------------------------------------------
# 4.5 Prediction table
# Produced by the scorer (C2) and the baseline scorer (E1) in one shared format,
# consumed by the calibrator and evaluator.
# ---------------------------------------------------------------------------

@dataclass
class PredictionRow:
    image_id: str
    region_id: str
    split: str
    model_id: str                # ensemble name or baseline name
    u: float                     # difficulty score = predicted log error
    sigma: float                 # ensemble spread (0 for baselines)
    error_map_pred: list[float]  # 24 values (empty for baselines)
    members: list[float]         # each member's u