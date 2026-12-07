"""B1 Dataset indexer: one index row per dataset image, or one reject row saying why not.

    ecgqg index --dataset <dir> --out index.parquet [--variants configs/variants.yaml]

Writes index.parquet (IndexRow), index_rejects.parquet (IndexReject) and index_report.json
beside it. Every file under a record folder ends up in exactly one of the two tables; nothing
is dropped silently. The report also compares the files on disk with the Kaggle listing
(_fetch/files.json, ADR-017), so an incomplete download is visible rather than silent.

The image_id is computed exactly as the adapter computes it (first 16 hex of the sha256 of
the file bytes), and the image is decoded with the adapter's own loader, so an image the
index accepts is one the data engine can read.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ecgqg.contracts import IndexReject, IndexRow, save_index, save_index_rejects
from ecgqg.contracts._base import write_json
from ecgqg.contracts.versions import LIMB_LEADS, N_SAMPLES

from .common import ServiceLog, is_fresh, provenance, sha256_file, sha256_json, write_stamp
from .dataset import RecordFiles, discover, load_truth

MIN_SHORT_SIDE = 1000          # the runtime intake rule (D2): build and run accept the same images
DEFAULT_VARIANTS = Path(__file__).resolve().parents[3] / "configs" / "variants.yaml"


# ------------------------------------------------------------------ variant table
@dataclass(frozen=True)
class Variant:
    raster: bool
    acquisition: str
    tags: tuple[str, ...]
    layout: str


@dataclass(frozen=True)
class VariantTable:
    groups: dict[str, dict[str, Any]]
    variants: dict[str, dict[str, Variant]]
    sha256: str

    @classmethod
    def load(cls, path: str | Path = DEFAULT_VARIANTS) -> VariantTable:
        raw = yaml.safe_load(Path(path).read_text())
        variants = {g: {str(k): Variant(bool(v.get("raster", True)), v["acquisition"], tuple(v.get("tags", [])),
                                        v["layout"]) for k, v in table.items()}
                    for g, table in raw["variants"].items()}
        return cls(raw["groups"], variants, sha256_file(path))


# ------------------------------------------------------------------ ground truth checks
def limb_deviation(signals: dict[str, np.ndarray]) -> float:
    """Largest |recorded - derived| over III, aVR, aVL, aVF, with the derivation from I and II."""
    from ecgqg.core.lead_algebra import limb_from_basis

    derived = limb_from_basis(signals["I"], signals["II"])
    return float(max(np.nanmax(np.abs(signals[ld] - derived[ld])) for ld in LIMB_LEADS))


def check_truth(header: Path) -> tuple[dict[str, Any] | None, tuple[str, str] | None]:
    """(truth facts, None) or (None, (reason, message))."""
    try:
        truth = load_truth(header)
    except ValueError as exc:
        return None, ("TRUTH_INVALID", str(exc))
    except Exception as exc:  # noqa: BLE001 - any WFDB read error
        return None, ("TRUTH_UNREADABLE", f"{type(exc).__name__}: {exc}")
    lengths = {len(v) for v in truth.signals.values()}
    if min(lengths) < N_SAMPLES:
        return None, ("TRUTH_INVALID", f"{truth.seconds:.2f} s of ground truth, need 10 s")
    if any(not np.isfinite(v[:N_SAMPLES]).all() for v in truth.signals.values()):
        return None, ("TRUTH_INVALID", "non-finite ground-truth samples")
    return {"fs": truth.fs_original, "seconds": float(truth.seconds),
            "limb_dev": limb_deviation({k: v[:N_SAMPLES] for k, v in truth.signals.items()})}, None


def _check_image(path: str) -> dict[str, Any]:
    from ecgqg.core.adapter import load_image

    img = load_image(path)
    if not hasattr(img, "rgb"):
        return {"ok": False, "message": img.message}
    h, w = img.rgb.shape[:2]
    return {"ok": True, "image_id": img.image_id, "width": int(w), "height": int(h),
            "n_bytes": Path(path).stat().st_size}


def _check_record(job: tuple[str, list[str]]) -> tuple[dict[str, Any] | None, tuple[str, str] | None, list[dict]]:
    header, images = job
    truth, problem = check_truth(Path(header)) if Path(header).exists() else (None, None)
    return truth, problem, [_check_image(p) for p in images]


# ------------------------------------------------------------------ the index
def build_index(dataset: str | Path, variants: VariantTable, workers: int = 4,
                log: ServiceLog | None = None) -> tuple[list[IndexRow], list[IndexReject], dict[str, Any]]:
    root = Path(dataset)
    records = discover(root)
    rows: list[IndexRow] = []
    rejects: list[IndexReject] = []

    def rel(p: Path) -> str:
        return p.relative_to(root).as_posix()

    def reject(path: Path, rec: RecordFiles | None, variant: str | None, reason: str, message: str) -> None:
        rejects.append(IndexReject(path=rel(path), record_id=rec.record_id if rec else None,
                                   group=rec.group if rec else None, variant=variant, reason=reason, message=message))

    jobs: list[tuple[RecordFiles, list]] = []
    for rec in records:
        group_cfg = variants.groups.get(rec.group)
        files = [(im.path, im.variant) for im in rec.images] + [(p, p.stem.rsplit("_", 1)[-1]) for p in rec.pdfs]
        for msg in rec.problems:
            if msg.startswith("unexpected file "):
                reject(rec.header.parent / msg.removeprefix("unexpected file "), rec, None, "UNEXPECTED_FILE",
                       "file name does not follow <record>_<variant>.<ext>")
        if group_cfg is None or not group_cfg.get("include", False):
            why = (group_cfg or {}).get("reason", f"group {rec.group} is not in the variant table")
            for p, v in files:
                reject(p, rec, v, "EXCLUDED_SOURCE", why)
            continue
        table = variants.variants.get(rec.group, {})
        todo = []
        for p, v in files:
            spec = table.get(v)
            if spec is None:
                reject(p, rec, v, "UNKNOWN_VARIANT", f"variant '{v}' is not in the variant table")
            elif not spec.raster or p.suffix.lower() == ".pdf":
                reject(p, rec, v, "NOT_RASTER", "PDF; the digitizer takes raster images only")
            else:
                todo.append((p, v, spec))
        jobs.append((rec, todo))

    work = [(str(rec.header), [str(p) for p, _, _ in todo]) for rec, todo in jobs]
    if workers > 1 and len(work) > 1:
        with ProcessPoolExecutor(workers) as pool:
            checked = list(pool.map(_check_record, work, chunksize=4))
    else:
        checked = [_check_record(w) for w in work]

    seen: dict[str, str] = {}
    for (rec, todo), (truth, problem, imgs) in zip(jobs, checked, strict=True):
        if not rec.header.exists() or not rec.header.with_suffix(".dat").exists():
            for p, v, _ in todo:
                reject(p, rec, v, "NO_GROUND_TRUTH", "record has no .hea/.dat ground truth")
            continue
        if problem is not None:
            for p, v, _ in todo:
                reject(p, rec, v, *problem)
            continue
        for (p, v, spec), info in zip(todo, imgs, strict=True):
            if not info["ok"]:
                reject(p, rec, v, "UNREADABLE_IMAGE", info["message"])
                continue
            if min(info["width"], info["height"]) < MIN_SHORT_SIDE:
                reject(p, rec, v, "LOW_RESOLUTION", f"{info['width']}x{info['height']} < {MIN_SHORT_SIDE} px")
                continue
            if info["image_id"] in seen:
                reject(p, rec, v, "DUPLICATE_IMAGE", f"same bytes as {seen[info['image_id']]}")
                continue
            seen[info["image_id"]] = rel(p)
            rows.append(IndexRow(
                image_id=info["image_id"], record_id=rec.record_id, group=rec.group,
                source=variants.groups[rec.group]["source"], variant=v, path=rel(p), truth_path=rel(rec.header),
                acquisition=spec.acquisition, artifact_tags=list(spec.tags), layout=spec.layout,
                width=info["width"], height=info["height"], n_bytes=info["n_bytes"], truth_fs=truth["fs"],
                truth_seconds=truth["seconds"], truth_limb_dev_mv=truth["limb_dev"]))
        if log is not None:
            log.event("record", record_id=rec.record_id, images=len(todo))

    rows.sort(key=lambda r: (r.record_id, r.variant))
    rejects.sort(key=lambda r: r.path)
    report = _report(root, records, rows, rejects)
    return rows, rejects, report


def _report(root: Path, records: list[RecordFiles], rows: list[IndexRow], rejects: list[IndexReject]) -> dict:
    on_disk = {p.relative_to(root).as_posix() for rec in records for p in rec.header.parent.iterdir()
               if p.is_file() and not p.name.endswith(".part")}
    accounted = {r.path for r in rows} | {r.path for r in rejects}
    truth_files = {p for p in on_disk if p.endswith((".hea", ".dat"))}
    unaccounted = sorted(on_disk - accounted - truth_files)
    report: dict[str, Any] = {
        "records_on_disk": len(records),
        "records_indexed": len({r.record_id for r in rows}),
        "images_indexed": len(rows),
        "rejects": len(rejects),
        "rejects_by_reason": dict(Counter(r.reason for r in rejects)),
        "indexed_by_group_variant": dict(sorted(Counter(f"{r.group}/{r.variant}" for r in rows).items())),
        "indexed_by_acquisition": dict(Counter(r.acquisition for r in rows)),
        "unaccounted_files": unaccounted,       # must be empty: every file is indexed or rejected
    }
    listing = root / "_fetch" / "files.json"
    if listing.exists():
        files = json.loads(listing.read_text())["files"]
        listed = {name for name, _ in files}
        listed_records = {"/".join(n.split("/")[:2]) for n in listed if n.count("/") >= 2}
        disk_records = {f"{r.group}/{r.record_id}" for r in records}
        missing = sorted(listed - on_disk)
        report["listing"] = {
            "files_listed": len(listed), "files_on_disk": len(on_disk & listed),
            "files_missing": len(missing), "records_listed": len(listed_records),
            "records_on_disk": len(disk_records & listed_records),
            "records_partially_downloaded": sorted({"/".join(m.split("/")[:2]) for m in missing} & disk_records),
            "files_not_in_listing": sorted(on_disk - listed),
        }
    return report


def run(dataset: str, out: str, variants_path: str | None = None, workers: int = 4, force: bool = False) -> int:
    log = ServiceLog("index")
    variants = VariantTable.load(variants_path or DEFAULT_VARIANTS)
    root = Path(dataset)
    listing = sorted((p.relative_to(root).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                     for p in root.glob("D*/*/*") if p.is_file())
    inputs = {"dataset_root": str(root.resolve()), "dataset_files": sha256_json(listing),
              "variants_sha256": variants.sha256, "service": "index/1"}
    out_p = Path(out)
    if not force and is_fresh(out_p, inputs):
        log.info(f"{out} is up to date with its inputs; skipped (use --force to rebuild)")
        return 0
    log.info(f"indexing {dataset} ({len(listing)} files) with {workers} workers")
    rows, rejects, report = build_index(root, variants, workers, log)
    prov = provenance()
    save_index(rows, out_p, prov)
    save_index_rejects(rejects, out_p.parent / "index_rejects.parquet", prov)
    report["variants_sha256"] = variants.sha256
    report["dataset_root"] = str(root.resolve())
    write_json(out_p.parent / "index_report.json", report)
    write_stamp(out_p, inputs)
    log.event("done", echo=f"{len(rows)} images indexed from {report['records_indexed']} records, "
                           f"{len(rejects)} rejects {report['rejects_by_reason']}", **{k: v for k, v in report.items()
                                                                                       if k != "listing"})
    if report["unaccounted_files"]:
        log.info(f"ERROR: {len(report['unaccounted_files'])} files neither indexed nor rejected")
        return 1
    return 0
