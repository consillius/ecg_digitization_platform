"""Schema version registry and the names every format shares.

Changing a field of any format means bumping its version here, and every producer
and consumer together (design contract, section 4).
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "SCHEMA_VERSIONS", "LEADS", "LIMB_LEADS", "CHEST_LEADS", "RHYTHM_KEY", "SIGNAL_KEYS", "RHYTHM_TILE_IDS",
    "STANDARD_REGION_IDS", "STANDARD_LAYOUT_ID", "OTHER_LAYOUT_ID", "LAYOUT_IDS", "FS", "RECORD_SECONDS",
    "N_SAMPLES", "LEAD_INPUT_SHAPE", "ERROR_MAP_LEN", "FAILURE_REASONS", "SPLITS", "LEAD_STATUSES",
    "LABEL_SOURCES", "ACQUISITIONS", "INDEX_REJECT_REASONS",
    "region_lead", "region_signal_key",
]

SCHEMA_VERSIONS: Final[dict[str, str]] = {
    "digitizer_result": "1.0",
    "lead_input": "1.0",
    "label_row": "1.0",
    "split_file": "1.0",
    "prediction_row": "1.0",
    "calibration": "1.0",
    "bundle_manifest": "1.0",
    "image_summary": "1.0",
    "run_report": "1.0",
    # build-plane formats added with plane B (ADR-022)
    "index_row": "1.0",
    "index_reject": "1.0",
    "label_diag": "1.0",
    "shard_manifest": "1.0",
}

# Lead names, in the digitizer's canonical channel order.
LEADS: Final[tuple[str, ...]] = (
    "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6",
)
LIMB_LEADS: Final[tuple[str, ...]] = ("I", "II", "III", "aVR", "aVL", "aVF")
CHEST_LEADS: Final[tuple[str, ...]] = ("V1", "V2", "V3", "V4", "V5", "V6")
RHYTHM_KEY: Final[str] = "II-rhythm"
SIGNAL_KEYS: Final[tuple[str, ...]] = LEADS + (RHYTHM_KEY,)   # the 13 signal keys
RHYTHM_TILE_IDS: Final[tuple[str, ...]] = tuple(f"{RHYTHM_KEY}#{k}" for k in range(4))
STANDARD_REGION_IDS: Final[tuple[str, ...]] = LEADS + RHYTHM_TILE_IDS  # 16 regions

STANDARD_LAYOUT_ID: Final[str] = "standard_3x4_rhythmII"
OTHER_LAYOUT_ID: Final[str] = "other"
LAYOUT_IDS: Final[tuple[str, ...]] = (STANDARD_LAYOUT_ID, OTHER_LAYOUT_ID)

FS: Final[int] = 500
RECORD_SECONDS: Final[float] = 10.0
N_SAMPLES: Final[int] = int(FS * RECORD_SECONDS)   # 5000

LEAD_INPUT_SHAPE: Final[tuple[int, int, int]] = (6, 384, 768)
ERROR_MAP_LEN: Final[int] = 24

FAILURE_REASONS: Final[tuple[str, ...]] = (
    "UNREADABLE", "LOW_RESOLUTION", "DIGITIZER_ERROR", "NO_GRID", "NO_LAYOUT", "TIMEOUT",
)
SPLITS: Final[tuple[str, ...]] = ("train", "val", "calib", "test")
LEAD_STATUSES: Final[tuple[str, ...]] = ("accepted", "repaired", "flagged")

LABEL_SOURCES: Final[tuple[str, ...]] = ("ptbxl", "emory")          # LabelRow.source (section 4.3)
ACQUISITIONS: Final[tuple[str, ...]] = ("scan", "photo", "other")   # LabelRow.acquisition
# Why B1 leaves a dataset file out of the index (index_rejects.parquet).
INDEX_REJECT_REASONS: Final[tuple[str, ...]] = (
    "EXCLUDED_SOURCE", "NOT_RASTER", "UNKNOWN_VARIANT", "UNEXPECTED_FILE", "UNREADABLE_IMAGE",
    "LOW_RESOLUTION", "DUPLICATE_IMAGE", "NO_GROUND_TRUTH", "TRUTH_UNREADABLE", "TRUTH_INVALID",
)


def region_lead(region_id: str) -> str:
    """'II-rhythm#2' -> 'II'; 'V2' -> 'V2'."""
    return "II" if region_id.startswith(RHYTHM_KEY) else region_id


def region_signal_key(region_id: str) -> str:
    """The signals key a region reads from: 'II-rhythm#2' -> 'II-rhythm'; 'V2' -> 'V2'."""
    return RHYTHM_KEY if region_id.startswith(RHYTHM_KEY) else region_id
