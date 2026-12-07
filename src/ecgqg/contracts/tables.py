"""4.3 Label row and 4.5 Prediction row, stored as parquet tables.

Every table carries its schema version and provenance in the parquet key-value
metadata; loaders validate each row and refuse a schema or provenance mismatch.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import field_validator, model_validator

from ._base import ContractModel, check_schema_version
from .errors import ContractError
from .provenance import Provenance, check_provenance
from .versions import ERROR_MAP_LEN, LEADS, SCHEMA_VERSIONS, SPLITS, STANDARD_REGION_IDS, region_lead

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
        if v not in ("ptbxl", "emory"):
            raise ValueError("must be 'ptbxl' or 'emory'")
        return v

    @field_validator("acquisition")
    @classmethod
    def _acq(cls, v: str) -> str:
        if v not in ("scan", "photo", "other"):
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


_TABLES: dict[str, tuple[type[ContractModel], str]] = {
    "label_row": (LabelRow, SCHEMA_VERSIONS["label_row"]),
    "prediction_row": (PredictionRow, SCHEMA_VERSIONS["prediction_row"]),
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
    table = pa.Table.from_pylist(records)
    meta = {b"schema_kind": kind.encode(), b"schema_version": version.encode(),
            b"provenance": provenance.model_dump_json().encode()}
    table = table.replace_schema_metadata(meta)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    atomic_write_bytes(path, sink.getvalue().to_pybytes())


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


__all__ = ["LabelRow", "PredictionRow", "save_labels", "load_labels", "save_predictions",
           "load_predictions", "LEADS"]
