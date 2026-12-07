"""4.7 Output folder: per-image summary.json and the run report."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from ._base import ContractModel, read_json, write_json
from .versions import FAILURE_REASONS, LEAD_STATUSES, SIGNAL_KEYS


class LeadSummary(ContractModel):
    status: str
    u: float | None
    error_bound_mv: float | None
    suspect_spans_s: list[tuple[float, float]]
    repaired_from: list[str] | None

    @model_validator(mode="after")
    def _check(self) -> LeadSummary:
        if self.status not in LEAD_STATUSES:
            raise ValueError(f"status must be one of {LEAD_STATUSES}")
        if (self.status == "repaired") != bool(self.repaired_from):
            raise ValueError("repaired_from is set exactly when status is 'repaired'")
        for a, b in self.suspect_spans_s:
            if not (0 <= a < b <= 10.0 + 1e-9):
                raise ValueError(f"bad suspect span [{a}, {b}]")
        if self.u is not None and math.isnan(self.u):
            raise ValueError("u is NaN")
        return self


class ImageSummary(ContractModel):
    image_id: str
    source_path: str
    bundle_version: str
    operating_point: str
    status: Literal["processed", "rejected"]
    reason: str | None = None
    leads: dict[str, LeadSummary]
    counts: dict[str, int]

    @model_validator(mode="after")
    def _check(self) -> ImageSummary:
        unknown = set(self.leads) - set(SIGNAL_KEYS)
        if unknown:
            raise ValueError(f"leads: unknown keys {sorted(unknown)}")
        if self.status == "rejected" and self.reason not in FAILURE_REASONS:
            raise ValueError("a rejected image needs a reason code")
        expect = {s: sum(1 for ld in self.leads.values() if ld.status == s) for s in LEAD_STATUSES}
        if {s: self.counts.get(s, 0) for s in LEAD_STATUSES} != expect:
            raise ValueError(f"counts {self.counts} disagree with lead statuses {expect}")
        return self


class RunReport(ContractModel):
    schema_version: Literal["1.0"]
    bundle_version: str
    operating_point: str
    n_images: int
    counts_by_status: dict[str, int]
    images: list[dict[str, str]]           # image_id, source_path, status, package
    flagged_leads: list[dict[str, str]]    # image_id, lead


def save_summary(summary: ImageSummary, path: str | Path) -> None:
    write_json(path, summary.revalidate(path).model_dump())


def load_summary(path: str | Path) -> ImageSummary:
    return ImageSummary.checked(read_json(path), path)


def save_run_report(report: RunReport, path: str | Path) -> None:
    write_json(path, report.revalidate(path).model_dump())


def load_run_report(path: str | Path) -> RunReport:
    return RunReport.checked(read_json(path), path)
