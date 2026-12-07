"""4.1 Digitizer result: produced by the adapter (A2), cached by the data engine (B3)
as result.npz + straightened.jpg + meta.json, consumed by the renderer, label builder
and runtime.

Column and row of a sample at time t, voltage v (mV), in region r:
    x = r.x_at_t0 + (t - r.t0) * mm_per_s * px_per_mm[0]
    y = r.baseline_row - v * mm_per_mv * px_per_mm[1]
`grid_origin` (ADR-005) is the straightened (column, row) of one 5 mm grid crossing,
so grid lines sit at grid_origin + k * 5 mm * px_per_mm.
"""

from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import PrivateAttr, field_validator, model_validator

from ._base import ContractModel, atomic_write_bytes, check_schema_version, read_json, write_json
from .errors import ContractError
from .versions import (
    FAILURE_REASONS,
    FS,
    LAYOUT_IDS,
    N_SAMPLES,
    RECORD_SECONDS,
    SCHEMA_VERSIONS,
    SIGNAL_KEYS,
    STANDARD_LAYOUT_ID,
    STANDARD_REGION_IDS,
    region_lead,
    region_signal_key,
)

SCHEMA = SCHEMA_VERSIONS["digitizer_result"]
_HEX16 = re.compile(r"^[0-9a-f]{16}$")
JPEG_QUALITY = 95   # ADR-004: the straightened image is canonicalised through JPEG once

DERIVABLE_FIELDS = (
    "straightened", "px_per_mm", "mm_per_s", "mm_per_mv", "regions", "trace_prob",
    "signals", "layout_id", "grid_origin",
    "regions.box", "regions.t0", "regions.t1", "regions.x_at_t0", "regions.baseline_row",
)


def _finite_pos(v: float, name: str) -> float:
    if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be a finite positive number, got {v!r}")
    return float(v)


class Region(ContractModel):
    region_id: str
    lead: str
    box: tuple[int, int, int, int]     # x0, y0, x1, y1 in straightened pixels
    t0: float                          # seconds within the 10 s record
    t1: float
    x_at_t0: float                     # straightened column where t0 is drawn
    baseline_row: float                # straightened row of 0 mV

    @model_validator(mode="after")
    def _check(self) -> Region:
        if self.region_id not in STANDARD_REGION_IDS:
            raise ValueError(f"region_id '{self.region_id}' is not one of {list(STANDARD_REGION_IDS)}")
        if region_lead(self.region_id) != self.lead:
            raise ValueError(f"region '{self.region_id}' must have lead '{region_lead(self.region_id)}'")
        x0, y0, x1, y1 = self.box
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"box {self.box} is empty")
        if not (0.0 <= self.t0 < self.t1 <= RECORD_SECONDS + 1e-9):
            raise ValueError(f"window [{self.t0}, {self.t1}) outside [0, {RECORD_SECONDS}]")
        for name in ("x_at_t0", "baseline_row"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} is not finite")
        return self

    def sample_slice(self, fs: int = FS) -> slice:
        return slice(int(round(self.t0 * fs)), int(round(self.t1 * fs)))


class DigitizerResult(ContractModel):
    schema_version: Literal["1.0"]
    image_id: str
    digitizer_commit: str
    layout_id: str
    straightened: np.ndarray             # H x W x 3, uint8, RGB
    px_per_mm: tuple[float, float]       # (x, y)
    mm_per_s: float
    mm_per_mv: float
    grid_origin: tuple[float, float]     # (column, row) of a 5 mm grid crossing (ADR-005)
    regions: list[Region]
    trace_prob: np.ndarray | None        # H x W, float16 in [0, 1]
    signals: dict[str, np.ndarray]       # 13 keys, mV, NaN outside the lead's window
    fs: int
    derived_fields: list[str]

    # Exact JPEG bytes behind `straightened`, so a cache round trip is lossless (ADR-004).
    _jpeg: bytes | None = PrivateAttr(default=None)

    @field_validator("image_id")
    @classmethod
    def _image_id(cls, v: str) -> str:
        if not _HEX16.match(v):
            raise ValueError("must be the first 16 lowercase hex digits of sha256(image bytes)")
        return v

    @field_validator("digitizer_commit")
    @classmethod
    def _commit(cls, v: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{40}", v):
            raise ValueError("must be a full 40-hex git commit")
        return v

    @field_validator("layout_id")
    @classmethod
    def _layout(cls, v: str) -> str:
        if v not in LAYOUT_IDS:
            raise ValueError(f"must be one of {LAYOUT_IDS}")
        return v

    @field_validator("straightened")
    @classmethod
    def _straightened(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray) or v.dtype != np.uint8 or v.ndim != 3 or v.shape[2] != 3:
            raise ValueError("must be an H x W x 3 uint8 array")
        if v.shape[0] < 16 or v.shape[1] < 16:
            raise ValueError(f"implausibly small image {v.shape}")
        return v

    @field_validator("px_per_mm", "grid_origin")
    @classmethod
    def _pair(cls, v: tuple[float, float], info) -> tuple[float, float]:  # type: ignore[no-untyped-def]
        if info.field_name == "px_per_mm":
            return (_finite_pos(v[0], "px_per_mm[0]"), _finite_pos(v[1], "px_per_mm[1]"))
        if not all(math.isfinite(c) for c in v):
            raise ValueError("must be finite")
        return (float(v[0]), float(v[1]))

    @field_validator("mm_per_s", "mm_per_mv")
    @classmethod
    def _pos(cls, v: float, info) -> float:  # type: ignore[no-untyped-def]
        return _finite_pos(v, info.field_name)

    @field_validator("fs")
    @classmethod
    def _fs(cls, v: int) -> int:
        if v != FS:
            raise ValueError(f"must be {FS}")
        return v

    @field_validator("derived_fields")
    @classmethod
    def _derived(cls, v: list[str]) -> list[str]:
        unknown = [f for f in v if f not in DERIVABLE_FIELDS]
        if unknown:
            raise ValueError(f"unknown derived fields {unknown}")
        return v

    @model_validator(mode="after")
    def _cross(self) -> DigitizerResult:
        h, w = self.straightened.shape[:2]
        ids = [r.region_id for r in self.regions]
        if len(set(ids)) != len(ids):
            raise ValueError("regions: duplicate region_id")
        if self.layout_id == STANDARD_LAYOUT_ID and sorted(ids) != sorted(STANDARD_REGION_IDS):
            raise ValueError(f"regions: standard layout needs exactly {list(STANDARD_REGION_IDS)}, got {ids}")
        for r in self.regions:
            x0, y0, x1, y1 = r.box
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                raise ValueError(f"regions: box of {r.region_id} {r.box} exceeds image {w}x{h}")

        if self.trace_prob is not None:
            tp = self.trace_prob
            if not isinstance(tp, np.ndarray) or tp.dtype != np.float16 or tp.shape != (h, w):
                raise ValueError(f"trace_prob: must be float16 of shape {(h, w)}")
            if not np.isfinite(tp).all() or tp.min() < 0 or tp.max() > 1:
                raise ValueError("trace_prob: values must lie in [0, 1]")

        if sorted(self.signals) != sorted(SIGNAL_KEYS):
            raise ValueError(f"signals: keys must be exactly {list(SIGNAL_KEYS)}")
        for key, sig in self.signals.items():
            if not isinstance(sig, np.ndarray) or sig.shape != (N_SAMPLES,) or sig.dtype.kind != "f":
                raise ValueError(f"signals: '{key}' must be a float array of shape ({N_SAMPLES},)")
            allowed = np.zeros(N_SAMPLES, bool)
            for r in self.regions:
                if region_signal_key(r.region_id) == key:
                    allowed[r.sample_slice(self.fs)] = True
            stray = np.isfinite(sig) & ~allowed
            if stray.any():
                raise ValueError(f"signals: '{key}' has {int(stray.sum())} finite samples outside its window")
            if np.isinf(sig).any():
                raise ValueError(f"signals: '{key}' contains inf")
        return self

    # -- helpers ---------------------------------------------------------
    def region(self, region_id: str) -> Region:
        for r in self.regions:
            if r.region_id == region_id:
                return r
        raise KeyError(region_id)

    def jpeg_bytes(self) -> bytes:
        if self._jpeg is None:
            self._jpeg = encode_jpeg(self.straightened)
        return self._jpeg


class ImageFailure(ContractModel):
    image_id: str
    reason: str
    message: str

    @field_validator("reason")
    @classmethod
    def _reason(cls, v: str) -> str:
        if v not in FAILURE_REASONS:
            raise ValueError(f"must be one of {FAILURE_REASONS}")
        return v


# -- JPEG canonicalisation (ADR-004) ---------------------------------------
def encode_jpeg(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("JPEG decode failed")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def canonical_straightened(rgb: np.ndarray) -> tuple[np.ndarray, bytes]:
    """Pass an image through JPEG once; returns (decoded array, the exact bytes)."""
    data = encode_jpeg(rgb)
    return decode_jpeg(data), data


# -- persistence -------------------------------------------------------------
def save_digitizer_result(result: DigitizerResult, cache_dir: str | Path) -> None:
    """Write result.npz, straightened.jpg and meta.json into `cache_dir`."""
    cache_dir = Path(cache_dir)
    checked = result.revalidate(cache_dir)
    checked._jpeg = result.jpeg_bytes()
    arrays = {f"signal/{k}": v for k, v in checked.signals.items()}
    if checked.trace_prob is not None:
        arrays["trace_prob"] = checked.trace_prob
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    meta = {
        "schema_version": checked.schema_version,
        "image_id": checked.image_id,
        "digitizer_commit": checked.digitizer_commit,
        "layout_id": checked.layout_id,
        "straightened_shape": list(checked.straightened.shape),
        "px_per_mm": list(checked.px_per_mm),
        "mm_per_s": checked.mm_per_s,
        "mm_per_mv": checked.mm_per_mv,
        "grid_origin": list(checked.grid_origin),
        "regions": [r.model_dump() for r in checked.regions],
        "has_trace_prob": checked.trace_prob is not None,
        "fs": checked.fs,
        "derived_fields": checked.derived_fields,
    }
    atomic_write_bytes(cache_dir / "straightened.jpg", checked._jpeg)
    atomic_write_bytes(cache_dir / "result.npz", buf.getvalue())
    write_json(cache_dir / "meta.json", meta)


def load_digitizer_result(cache_dir: str | Path) -> DigitizerResult:
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / "meta.json"
    meta = read_json(meta_path)
    check_schema_version(meta.get("schema_version"), SCHEMA, meta_path)
    try:
        jpeg = (cache_dir / "straightened.jpg").read_bytes()
        img = decode_jpeg(jpeg)
    except (FileNotFoundError, ValueError) as exc:
        raise ContractError("straightened", str(exc), cache_dir / "straightened.jpg") from None
    if list(img.shape) != meta.get("straightened_shape"):
        raise ContractError("straightened", f"shape {img.shape} != meta {meta.get('straightened_shape')}",
                            cache_dir / "straightened.jpg")
    npz_path = cache_dir / "result.npz"
    try:
        with np.load(npz_path) as npz:
            signals = {k.split("/", 1)[1]: npz[k] for k in npz.files if k.startswith("signal/")}
            trace_prob = npz["trace_prob"] if "trace_prob" in npz.files else None
    except FileNotFoundError:
        raise ContractError("<file>", "file not found", npz_path) from None
    if meta.get("has_trace_prob") != (trace_prob is not None):
        raise ContractError("trace_prob", "presence disagrees with meta.json", npz_path)
    data = {k: v for k, v in meta.items() if k not in ("straightened_shape", "has_trace_prob")}
    data.update(straightened=img, trace_prob=trace_prob, signals=signals,
                px_per_mm=tuple(meta["px_per_mm"]), grid_origin=tuple(meta["grid_origin"]),
                regions=[Region.checked({**r, "box": tuple(r["box"])}, meta_path) for r in meta["regions"]])
    result = DigitizerResult.checked(data, cache_dir)
    result._jpeg = jpeg
    return result


def save_image_failure(failure: ImageFailure, path: str | Path) -> None:
    write_json(path, failure.revalidate(path).model_dump())


def load_image_failure(path: str | Path) -> ImageFailure:
    return ImageFailure.checked(read_json(path), path)
