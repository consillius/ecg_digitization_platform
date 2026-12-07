"""4.3 Label row and 4.5 Prediction row, stored as parquet tables.

Every table carries its schema version and provenance in the parquet key-value
metadata; loaders validate each row and refuse a schema or provenance mismatch.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import field_validator, model_validator

from ._base import ContractModel, check_schema_version
from .errors import ContractError
from .provenance import Provenance, check_provenance
from .versions import (
    ACQUISITIONS,
    ERROR_MAP_LEN,
    INDEX_REJECT_REASONS,
    LABEL_SOURCES,
    LEADS,
    SCHEMA_VERSIONS,
    SPLITS,
    STANDARD_REGION_IDS,
    region_lead,
)

LABEL_FLOOR_MV = 0.01   # y = log(e + 0.01), section 6.2


def _finite_list(v: list[float], n: int | None, name: str) -> list[float]:
    if n is not None and len(v) != n:
        raise ValueError(f"{name} must have {n} values, got {len(v)}")
    if not all(math.isfinite(x) for x in v):
        raise ValueError(f"{name} contains a non-finite value")
    return v


class LabelRow(ContractModel):
    image_id: str
    record_id: str
    split: str
    region_id: str
    lead: str
    source: str
    acquisition: str
    artifact_tags: list[str]
    error_mv: float
    log_error: float
    error_map: list[float]
    best_shift_ms: float
    gain: float
    offset_mv: float
    label_status: Literal["ok", "unlabelable"]
    reason: str | None

    @field_validator("split")
    @classmethod
    def _split(cls, v: str) -> str:
        if v not in SPLITS:
            raise ValueError(f"must be one of {SPLITS}")
        return v

    @field_validator("source")
    @classmethod
    def _source(cls, v: str) -> str:
        if v not in LABEL_SOURCES:
            raise ValueError("must be 'ptbxl' or 'emory'")
        return v

    @field_validator("acquisition")
    @classmethod
    def _acq(cls, v: str) -> str:
        if v not in ACQUISITIONS:
            raise ValueError("must be 'scan', 'photo' or 'other'")
        return v

    @model_validator(mode="after")
    def _cross(self) -> LabelRow:
        if self.region_id not in STANDARD_REGION_IDS or self.lead != region_lead(self.region_id):
            raise ValueError(f"region_id/lead '{self.region_id}'/'{self.lead}' inconsistent")
        if self.label_status == "ok":
            if not (math.isfinite(self.error_mv) and self.error_mv >= 0):
                raise ValueError("error_mv must be finite and >= 0 for an ok label")
            if abs(self.log_error - math.log(self.error_mv + LABEL_FLOOR_MV)) > 1e-6:
                raise ValueError("log_error must equal log(error_mv + 0.01)")
            _finite_list(self.error_map, ERROR_MAP_LEN, "error_map")
            if self.reason is not None:
                raise ValueError("reason must be null for an ok label")
        else:
            if not self.reason:
                raise ValueError("an unlabelable row needs a reason")
        return self


class PredictionRow(ContractModel):
    image_id: str
    region_id: str
    split: str
    model_id: str
    u: float
    sigma: float
    error_map_pred: list[float]
    members: list[float]

    @model_validator(mode="after")
    def _cross(self) -> PredictionRow:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if self.region_id not in STANDARD_REGION_IDS:
            raise ValueError(f"unknown region_id '{self.region_id}'")
        if math.isnan(self.u):          # +inf is legal: a region that failed to render (D4)
            raise ValueError("u is NaN")
        if not (math.isfinite(self.sigma) and self.sigma >= 0):
            raise ValueError("sigma must be finite and >= 0")
        if self.error_map_pred:
            _finite_list(self.error_map_pred, ERROR_MAP_LEN, "error_map_pred")
        if not self.members:
            raise ValueError("members must hold at least one member's u")
        return self


_HEX16 = re.compile(r"^[0-9a-f]{16}$")
_RECORD = re.compile(r"^D\d+_\d+$")


class IndexRow(ContractModel):
    """One dataset image in index.parquet (B1). Paths are relative to the dataset root."""
    image_id: str                 # first 16 hex of sha256(image bytes), as the adapter computes it
    record_id: str                # "D0_018718"
    group: str                    # "D0"
    source: str                   # ptbxl | emory
    variant: str                  # "04", ...
    path: str                     # "D0/D0_018718/D0_018718_04.jpeg"
    truth_path: str               # "D0/D0_018718/D0_018718.hea"
    acquisition: str              # scan | photo | other (configs/variants.yaml)
    artifact_tags: list[str]
    layout: str                   # expected printed layout, from the variant table
    width: int
    height: int
    n_bytes: int
    truth_fs: int                 # sampling rate of the stored ground truth, before resampling
    truth_seconds: float
    truth_limb_dev_mv: float      # largest deviation of the truth from the exact limb relations

    @model_validator(mode="after")
    def _check(self) -> IndexRow:
        if not _HEX16.match(self.image_id):
            raise ValueError("image_id must be 16 lowercase hex digits")
        if not _RECORD.match(self.record_id) or not self.record_id.startswith(self.group + "_"):
            raise ValueError(f"record_id '{self.record_id}' does not match group '{self.group}'")
        if self.source not in LABEL_SOURCES:
            raise ValueError(f"source must be one of {LABEL_SOURCES}")
        if self.acquisition not in ACQUISITIONS:
            raise ValueError(f"acquisition must be one of {ACQUISITIONS}")
        if self.width <= 0 or self.height <= 0 or self.n_bytes <= 0:
            raise ValueError("width, height and n_bytes must be positive")
        if not (math.isfinite(self.truth_limb_dev_mv) and self.truth_limb_dev_mv >= 0):
            raise ValueError("truth_limb_dev_mv must be finite and >= 0")
        return self


class IndexReject(ContractModel):
    """One dataset file left out of the index, and why (index_rejects.parquet)."""
    path: str
    record_id: str | None
    group: str | None
    variant: str | None
    reason: str
    message: str

    @field_validator("reason")
    @classmethod
    def _reason(cls, v: str) -> str:
        if v not in INDEX_REJECT_REASONS:
            raise ValueError(f"must be one of {INDEX_REJECT_REASONS}")
        return v


class LabelDiagRow(ContractModel):
    """Per-region diagnostics written beside labels.parquet (B4). Never a training target."""
    image_id: str
    region_id: str
    split: str
    variant: str
    gap_fraction: float           # share of window samples the digitizer left NaN
    flat_mv: float                # error a flat line scores: the truth's own spread over the window
    pearson_r: float              # at the best shift; NaN when undefined
    n_pairs: int                  # samples compared at the best shift
    truth_limb_dev_mv: float

    @model_validator(mode="after")
    def _check(self) -> LabelDiagRow:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if self.region_id not in STANDARD_REGION_IDS:
            raise ValueError(f"unknown region_id '{self.region_id}'")
        if not (0.0 <= self.gap_fraction <= 1.0):
            raise ValueError("gap_fraction must lie in [0, 1]")
        return self


_TABLES: dict[str, tuple[type[ContractModel], str]] = {
    "label_row": (LabelRow, SCHEMA_VERSIONS["label_row"]),
    "prediction_row": (PredictionRow, SCHEMA_VERSIONS["prediction_row"]),
    "index_row": (IndexRow, SCHEMA_VERSIONS["index_row"]),
    "index_reject": (IndexReject, SCHEMA_VERSIONS["index_reject"]),
    "label_diag": (LabelDiagRow, SCHEMA_VERSIONS["label_diag"]),
}


def _save(kind: str, rows: Iterable[ContractModel], path: str | Path, provenance: Provenance) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ._base import atomic_write_bytes

    model, version = _TABLES[kind]
    records: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, model):
            raise ContractError(f"row[{i}]", f"expected {model.__name__}", path)
        records.append(row.revalidate(path).model_dump())
    table = pa.Table.from_pylist(records, schema=_arrow_schema(model) if not records else None)
    meta = {b"schema_kind": kind.encode(), b"schema_version": version.encode(),
            b"provenance": provenance.model_dump_json().encode()}
    table = table.replace_schema_metadata(meta)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    atomic_write_bytes(path, sink.getvalue().to_pybytes())


def _arrow_schema(model: type[ContractModel]):  # type: ignore[no-untyped-def]
    """Schema for an empty table, so that a table with no rows still round-trips."""
    import pyarrow as pa

    kinds = {str: pa.string(), float: pa.float64(), int: pa.int64(), bool: pa.bool_(),
             list[str]: pa.list_(pa.string()), list[float]: pa.list_(pa.float64()),
             str | None: pa.string()}
    return pa.schema([(n, kinds.get(f.annotation, pa.string())) for n, f in model.model_fields.items()])


def read_provenance(path: str | Path) -> Provenance:
    """The provenance stored in a table's metadata, without reading its rows."""
    import pyarrow.parquet as pq

    try:
        meta = pq.read_schema(path).metadata or {}
    except FileNotFoundError:
        raise ContractError("<file>", "file not found", path) from None
    return Provenance.checked(json.loads(meta.get(b"provenance", b"{}")), path)


def _load(kind: str, path: str | Path, expect: Provenance | None) -> tuple[list[Any], Provenance]:
    import pyarrow.parquet as pq

    model, version = _TABLES[kind]
    try:
        table = pq.read_table(path)
    except FileNotFoundError:
        raise ContractError("<file>", "file not found", path) from None
    meta = table.schema.metadata or {}
    if meta.get(b"schema_kind", b"").decode() != kind:
        raise ContractError("schema_kind", f"not a {kind} table", path)
    check_schema_version(meta.get(b"schema_version", b"").decode(), version, path)
    prov = Provenance.checked(json.loads(meta.get(b"provenance", b"{}")), path)
    if expect is not None:
        check_provenance(prov, expect, path)
    rows = [model.checked(r, path) for r in table.to_pylist()]
    return rows, prov


def save_labels(rows: Iterable[LabelRow], path: str | Path, provenance: Provenance) -> None:
    _save("label_row", rows, path, provenance)


def load_labels(path: str | Path, expect: Provenance | None = None) -> list[LabelRow]:
    return _load("label_row", path, expect)[0]


def save_predictions(rows: Iterable[PredictionRow], path: str | Path, provenance: Provenance) -> None:
    _save("prediction_row", rows, path, provenance)


def load_predictions(path: str | Path, expect: Provenance | None = None) -> list[PredictionRow]:
    return _load("prediction_row", path, expect)[0]


def save_index(rows: Iterable[IndexRow], path: str | Path, provenance: Provenance) -> None:
    _save("index_row", rows, path, provenance)


def load_index(path: str | Path, expect: Provenance | None = None) -> list[IndexRow]:
    return _load("index_row", path, expect)[0]


def save_index_rejects(rows: Iterable[IndexReject], path: str | Path, provenance: Provenance) -> None:
    _save("index_reject", rows, path, provenance)


def load_index_rejects(path: str | Path, expect: Provenance | None = None) -> list[IndexReject]:
    return _load("index_reject", path, expect)[0]


def save_label_diag(rows: Iterable[LabelDiagRow], path: str | Path, provenance: Provenance) -> None:
    _save("label_diag", rows, path, provenance)


def load_label_diag(path: str | Path, expect: Provenance | None = None) -> list[LabelDiagRow]:
    return _load("label_diag", path, expect)[0]


__all__ = ["LabelRow", "PredictionRow", "IndexRow", "IndexReject", "LabelDiagRow", "save_labels", "load_labels",
           "save_predictions", "load_predictions", "save_index", "load_index", "save_index_rejects",
           "load_index_rejects", "save_label_diag", "load_label_diag", "read_provenance", "LEADS"]
