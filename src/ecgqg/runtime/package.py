"""D6 Package writer and run reporter (design contract, sections 3 D6 and 4.7).

    write_package(job, out_root, overwrite) -> package directory
    write_report(entries, out_root, info)

One directory per image, written into a hidden temporary directory and renamed into place, so a
package is complete or absent:

    summary.json           per-lead status, score, bound, suspect spans, repair sources (ImageSummary)
    signals.csv            final signals: 5000 rows x 13 lead columns, mV (empty cell = no sample)
    signals.hea, .dat      the same in WFDB format (16 bit, 1 µV per unit; missing samples as WFDB NaN)
    signals_digitizer.csv  the digitizer's signals exactly as produced
    overlay.png            the straightened page, each region outlined in its status colour,
                           suspect spans shaded
    inspection.json        not in section 4.7 (additive): per-region scores, members, bounds and
                           notes, the digitizer's timing and orientation, and the calibration
                           conditions of the run

A rejected image's package holds only summary.json (all leads flagged) and inspection.json.
After the last image: run_report.json (RunReport), run_report.md (the same, readable) and
run_info.json (bundle, devices, calibration match, timings).
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ecgqg.contracts import ImageSummary, LeadSummary, RunReport, save_run_report, save_summary
from ecgqg.contracts.versions import FS, LEAD_STATUSES, N_SAMPLES, SIGNAL_KEYS

STATUS_RGB = {"accepted": (30, 160, 60), "repaired": (40, 110, 220), "flagged": (220, 40, 40)}
WFDB_GAIN = 1000.0          # adc units per mV: 1 µV resolution
WFDB_NAN = -32768


class PackageError(RuntimeError):
    """A disk error while writing the output: aborts the run (section 3 D6)."""


@dataclass
class ImageJob:
    """Everything D6 needs about one image; the runner fills it stage by stage."""
    source_path: str                  # as given, relative to the input folder
    stem: str                         # package directory name
    image_id: str
    status: str = "processed"         # processed | rejected
    reason: str | None = None
    message: str | None = None
    result: Any = None                # DigitizerResult
    scores: Any = None                # inspector.RegionScores
    decisions: Any = None             # gate.LeadDecisions
    info: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ summary
def summary_of(job: ImageJob, bundle_version: str, point_name: str) -> ImageSummary:
    if job.status == "rejected":
        leads = {k: LeadSummary(status="flagged", u=None, error_bound_mv=None, suspect_spans_s=[], repaired_from=None)
                 for k in SIGNAL_KEYS}
    else:
        leads = {k: LeadSummary(status=d.status, u=d.u, error_bound_mv=d.error_bound_mv,
                                suspect_spans_s=[tuple(s) for s in d.suspect_spans_s], repaired_from=d.repaired_from)
                 for k, d in job.decisions.leads.items()}
    counts = {s: sum(1 for ld in leads.values() if ld.status == s) for s in LEAD_STATUSES}
    return ImageSummary(image_id=job.image_id, source_path=job.source_path, bundle_version=bundle_version,
                        operating_point=point_name, status=job.status, reason=job.reason, leads=leads, counts=counts)


# ------------------------------------------------------------------ signals
def _matrix(signals: dict[str, np.ndarray]) -> np.ndarray:
    m = np.full((N_SAMPLES, len(SIGNAL_KEYS)), np.nan)
    for j, k in enumerate(SIGNAL_KEYS):
        if k in signals:
            v = np.asarray(signals[k], dtype=np.float64)[:N_SAMPLES]
            m[: len(v), j] = v
    return m


def write_csv(signals: dict[str, np.ndarray], path: Path) -> None:
    m = _matrix(signals)
    lines = [",".join(SIGNAL_KEYS)]
    lines += [",".join("" if math.isnan(v) else f"{v:.5f}" for v in row) for row in m]
    path.write_text("\n".join(lines) + "\n")


def write_wfdb(signals: dict[str, np.ndarray], directory: Path, name: str = "signals") -> None:
    import wfdb

    m = _matrix(signals)
    d = np.where(np.isnan(m), WFDB_NAN, np.clip(np.rint(np.nan_to_num(m) * WFDB_GAIN), -32767, 32767))
    wfdb.wrsamp(name, fs=FS, units=["mV"] * len(SIGNAL_KEYS), sig_name=list(SIGNAL_KEYS),
                d_signal=d.astype(np.int64), fmt=["16"] * len(SIGNAL_KEYS), adc_gain=[WFDB_GAIN] * len(SIGNAL_KEYS),
                baseline=[0] * len(SIGNAL_KEYS), write_dir=str(directory))


# ------------------------------------------------------------------ overlay
def draw_overlay(result: Any, decisions: Any, path: Path) -> None:
    """The straightened page; each region's box in its status colour (rhythm tiles by their own
    gate decision, a repaired lead in the repaired colour), suspect spans shaded, a label per box."""
    import cv2

    from ecgqg.contracts.versions import region_signal_key

    img = np.ascontiguousarray(result.straightened[..., ::-1]).copy()      # RGB -> BGR for OpenCV
    shade = img.copy()
    thick = max(2, round(min(img.shape[:2]) / 600))
    for r in result.regions:
        lead = decisions.leads[region_signal_key(r.region_id)]
        reg = decisions.regions.get(r.region_id, {})
        status = "repaired" if lead.status == "repaired" else ("accepted" if reg.get("accepted") else "flagged")
        bgr = STATUS_RGB[status][::-1]
        x0, y0, x1, y1 = r.box
        if status != "repaired":
            for a, b in reg.get("spans", []):
                xa = r.x_at_t0 + (a - r.t0) * result.mm_per_s * result.px_per_mm[0]
                xb = r.x_at_t0 + (b - r.t0) * result.mm_per_s * result.px_per_mm[0]
                cv2.rectangle(shade, (int(max(xa, x0)), y0), (int(min(xb, x1)), y1), STATUS_RGB["flagged"][::-1], -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), bgr, thick)
        u = reg.get("u", math.inf)
        label = f"{r.region_id} {status[0].upper()}" + (f" u={u:.2f}" if math.isfinite(u) else "")
        scale = max(0.5, thick / 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick // 2))
        cv2.rectangle(img, (x0, y0), (x0 + tw + 6, y0 + th + 8), bgr, -1)
        cv2.putText(img, label, (x0 + 3, y0 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    max(1, thick // 2), cv2.LINE_AA)
    img = cv2.addWeighted(shade, 0.25, img, 0.75, 0) if (shade != img).any() else img
    if not cv2.imwrite(str(path), img):
        raise OSError(f"could not write {path}")


# ------------------------------------------------------------------ inspection details
def inspection_of(job: ImageJob) -> dict[str, Any]:
    out: dict[str, Any] = {"image_id": job.image_id, "source_path": job.source_path, "status": job.status,
                           "reason": job.reason, "message": job.message, **job.info}
    if job.decisions is not None:
        out["leads"] = {k: {"status": d.status, "note": d.note} for k, d in job.decisions.leads.items()}
        out["regions"] = {
            rid: {"u": _num(r["u"]), "accepted": r["accepted"], "error_bound_mv": _num(r["bound"]),
                  "suspect_spans_s": r["spans"], "render_error": r["render_error"],
                  "sigma": job.scores.regions[rid].sigma if rid in job.scores.regions else None,
                  "members": job.scores.regions[rid].members if rid in job.scores.regions else None}
            for rid, r in job.decisions.regions.items()}
    if job.result is not None:
        res = job.result
        out["digitizer"] = {**out.get("digitizer", {}), "layout_id": res.layout_id, "px_per_mm": list(res.px_per_mm),
                            "mm_per_s": res.mm_per_s, "mm_per_mv": res.mm_per_mv,
                            "derived_fields": res.derived_fields}
    return out


def _num(v: float) -> float | None:
    return v if v is not None and math.isfinite(v) else None


# ------------------------------------------------------------------ package
def write_package(job: ImageJob, out_root: Path, bundle_version: str, point_name: str,
                  overwrite: bool = False) -> Path:
    final = out_root / job.stem
    tmp = out_root / f".{job.stem}.tmp"
    try:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        save_summary(summary_of(job, bundle_version, point_name), tmp / "summary.json")
        (tmp / "inspection.json").write_text(json.dumps(inspection_of(job), indent=1, default=str) + "\n")
        if job.status == "processed":
            write_csv(job.decisions.signals, tmp / "signals.csv")
            write_wfdb(job.decisions.signals, tmp)
            write_csv(job.result.signals, tmp / "signals_digitizer.csv")
            draw_overlay(job.result, job.decisions, tmp / "overlay.png")
        if final.exists():
            if not overwrite:
                raise PackageError(f"{final} exists")
            old = out_root / f".{job.stem}.old"
            shutil.rmtree(old, ignore_errors=True)
            final.rename(old)
            tmp.rename(final)
            shutil.rmtree(old, ignore_errors=True)
        else:
            tmp.rename(final)
    except OSError as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise PackageError(f"writing the package for {job.source_path}: {exc}") from exc
    return final


# ------------------------------------------------------------------ run report
def write_report(entries: list[dict[str, Any]], out_root: Path, bundle_version: str, point_name: str,
                 info: dict[str, Any]) -> RunReport:
    """entries: per image {image_id, source_path, status, package, summary (ImageSummary), skipped}."""
    counts = {"processed": 0, "rejected": 0}
    flagged = []
    for e in entries:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
        s = e["summary"]
        if e["status"] == "processed":
            flagged += [{"image_id": e["image_id"], "lead": k} for k, ld in s.leads.items() if ld.status == "flagged"]
    report = RunReport(schema_version="1.0", bundle_version=bundle_version, operating_point=point_name,
                       n_images=len(entries), counts_by_status=counts,
                       images=[{k: str(e[k]) for k in ("image_id", "source_path", "status", "package")}
                               for e in entries],
                       flagged_leads=flagged)
    try:
        save_run_report(report, out_root / "run_report.json")
        (out_root / "run_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
        (out_root / "run_report.md").write_text(_markdown(entries, report, info))
    except OSError as exc:
        raise PackageError(f"writing the run report: {exc}") from exc
    return report


def _markdown(entries: list[dict[str, Any]], report: RunReport, info: dict[str, Any]) -> str:
    lines = [f"# Run report: bundle {report.bundle_version}, operating point `{report.operating_point}`", ""]
    cal = info.get("calibration", {})
    if cal.get("mismatch"):
        lines += ["> **Uncalibrated run.** This machine differs from the one the bundle was calibrated on:",
                  *[f"> - {m}" for m in cal["mismatch"]],
                  "> Accept decisions use the bundle's thresholds, but their false-accept guarantee is not",
                  "> established for this device class.", ""]
    pt = info.get("operating_point", {})
    if pt:
        lines += [f"Operating point: τ = {pt.get('tau_mv')} mV, α = {pt.get('alpha')}, δ = {pt.get('delta')}; "
                  f"accept u ≤ {pt.get('threshold_u')}; bound = {pt.get('q_hat'):.3f} × exp(u) − 0.01 mV.", ""]
    totals = {s: 0 for s in LEAD_STATUSES}
    for e in entries:
        if e["status"] == "processed":
            for s in LEAD_STATUSES:
                totals[s] += e["summary"].counts.get(s, 0)
    lines += [f"Images: {report.n_images} ({report.counts_by_status.get('processed', 0)} processed, "
              f"{report.counts_by_status.get('rejected', 0)} rejected). Leads of processed images: "
              f"{totals['accepted']} accepted, {totals['repaired']} repaired, {totals['flagged']} flagged.", "",
              "| Image | Status | Accepted | Repaired | Flagged | Flagged leads | Package |",
              "|---|---|---|---|---|---|---|"]
    for e in entries:
        s = e["summary"]
        if e["status"] == "rejected":
            lines.append(f"| {e['source_path']} | rejected: {s.reason} | | | | | {e['package']} |")
            continue
        fl = ", ".join(k for k, ld in s.leads.items() if ld.status == "flagged") or "—"
        lines.append(f"| {e['source_path']} | processed{' (earlier run)' if e.get('skipped') else ''} | "
                     f"{s.counts.get('accepted', 0)} | {s.counts.get('repaired', 0)} | {s.counts.get('flagged', 0)} | "
                     f"{fl} | {e['package']} |")
    return "\n".join(lines) + "\n"
