"""4.6 Calibration file and release-bundle manifest."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from ._base import ContractModel, check_schema_version, read_json, write_json
from .errors import ContractError
from .versions import SCHEMA_VERSIONS

CAL_SCHEMA = SCHEMA_VERSIONS["calibration"]
MANIFEST_SCHEMA = SCHEMA_VERSIONS["bundle_manifest"]


class OperatingPoint(ContractModel):
    name: str
    tau_mv: float
    alpha: float
    delta: float
    threshold_u: float
    q_hat: float
    accept_none: bool
    calib_yield: float
    calib_far: float

    @model_validator(mode="after")
    def _check(self) -> OperatingPoint:
        if not (self.tau_mv > 0 and math.isfinite(self.tau_mv)):
            raise ValueError("tau_mv must be finite and > 0")
        for f in ("alpha", "delta"):
            if not (0 < getattr(self, f) < 1):
                raise ValueError(f"{f} must lie in (0, 1)")
        for f in ("calib_yield", "calib_far"):
            if not (0 <= getattr(self, f) <= 1):
                raise ValueError(f"{f} must lie in [0, 1]")
        if not self.accept_none and not math.isfinite(self.threshold_u):
            raise ValueError("threshold_u must be finite unless accept_none")
        if not (math.isfinite(self.q_hat) and self.q_hat >= 0):
            raise ValueError("q_hat must be finite and >= 0")
        return self


class CalibrationFile(ContractModel):
    schema_version: Literal["1.0"]
    model_id: str
    digitizer_commit: str
    renderer_version: str
    split_hash: str
    n_calib_regions: int
    operating_points: list[OperatingPoint]

    @model_validator(mode="after")
    def _check(self) -> CalibrationFile:
        names = [op.name for op in self.operating_points]
        if len(set(names)) != len(names):
            raise ValueError("operating_points: duplicate name")
        if not names:
            raise ValueError("operating_points: empty")
        if self.n_calib_regions < 0:
            raise ValueError("n_calib_regions must be >= 0")
        return self

    def point(self, name: str) -> OperatingPoint:
        for op in self.operating_points:
            if op.name == name:
                return op
        raise ContractError("operating_points", f"no operating point named '{name}'")


class BundleManifest(ContractModel):
    schema_version: Literal["1.0"]
    bundle_version: str
    digitizer_commit: str
    digitizer_weights_sha256: dict[str, str]
    renderer_version: str
    split_hash: str
    created_at: str
    files: dict[str, str]          # relative path -> sha256


def save_calibration(cal: CalibrationFile, path: str | Path) -> None:
    write_json(path, cal.revalidate(path).model_dump())


def load_calibration(path: str | Path) -> CalibrationFile:
    data = read_json(path)
    check_schema_version(data.get("schema_version"), CAL_SCHEMA, path)
    return CalibrationFile.checked(data, path)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_manifest(manifest: BundleManifest, path: str | Path) -> None:
    write_json(path, manifest.revalidate(path).model_dump())


def load_manifest(path: str | Path, verify_files: bool = True) -> BundleManifest:
    """Load a bundle manifest; with verify_files, every listed file must match its hash."""
    path = Path(path)
    data = read_json(path)
    check_schema_version(data.get("schema_version"), MANIFEST_SCHEMA, path)
    manifest = BundleManifest.checked(data, path)
    if verify_files:
        for rel, digest in manifest.files.items():
            f = path.parent / rel
            if not f.exists():
                raise ContractError(f"files.{rel}", "listed file is missing", path)
            if sha256_file(f) != digest:
                raise ContractError(f"files.{rel}", "sha256 mismatch", path)
    return manifest
