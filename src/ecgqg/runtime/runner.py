"""D1 Runner, with D3 (the digitize stage): one process turns an input folder into an output folder
(design contract, sections 3 D1/D3 and 5.2).

    ecgqg run --input <folder> --output <folder> --bundle bundles/<version>
              [--operating-point headline] [--overwrite] [--allow-uncalibrated]
              [--machine <yaml>] [--digitizer-device <dev>] [--digitizer-placement auto|gpu|hybrid]

Start-up: the bundle is loaded once and verified (`load_bundle`). The machine is compared with the
one the bundle was calibrated on: scorer device class and precision, digitizer device class.
A mismatch refuses the run (exit 2) unless --allow-uncalibrated is given; the run then goes ahead
with the bundle's thresholds, and run_report.md and every inspection.json say the guarantee does
not cover this device class. The digitizer and the ensemble stay loaded for the whole run.

Per image, in order: intake (D2) -> digitize (D3, the adapter with the bundle's time limit) ->
inspect (D4, the 16 regions in one batch) -> gate and repair (D5) -> package (D6). A failure at
intake or digitization writes a `rejected` package. An unexpected error after digitization flags
the image's leads and is recorded; one image failing never stops the run. A disk error does.

Re-running on the same output folder skips an image whose package (matched by content hash)
already exists, unless --overwrite. After the last image: the run report (D6).

Input files: every non-hidden regular file under --input, sorted; intake rejects what is not an
image, so a stray file shows up in the report instead of disappearing.
"""

from __future__ import annotations

import math
import time
import traceback
from pathlib import Path
from typing import Any

from ecgqg.contracts import ImageFailure, load_summary

from .package import ImageJob, PackageError, write_package, write_report


class RunError(RuntimeError):
    pass


def walk(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*")
                  if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts))


def existing_packages(out: Path) -> dict[str, Path]:
    """image_id -> package directory, for the packages already in the output folder."""
    found = {}
    for s in out.glob("*/summary.json"):
        if s.parent.name.startswith("."):
            continue
        try:
            found[load_summary(s).image_id] = s.parent
        except (OSError, ValueError):
            continue
    return found


def package_name(rel: Path, taken: set[str], image_id: str) -> str:
    """The file's stem; with its parent folders when nested; with the image id when still taken."""
    name = "__".join((*rel.parent.parts, rel.stem)) if rel.parent.parts else rel.stem
    if name in taken:
        name = f"{name}_{image_id[:8]}"
    return name


class Runner:
    def __init__(self, bundle_dir: str | Path, point: str | None = None, machine: str | None = None,
                 digitizer_device: str | None = None, digitizer_placement: str = "auto",
                 allow_uncalibrated: bool = False, adapter: Any = None) -> None:
        from ecgqg.core.adapter import device_class, resolve_placement
        from ecgqg.learn.bundle import device_mismatch, load_bundle
        from ecgqg.learn.config import default_machine_file, load_machine_config
        from ecgqg.learn.device import DeviceProfile

        from .inspector import LeadInspector

        t0 = time.monotonic()
        self.bundle = load_bundle(bundle_dir)
        self.point = self.bundle.point(point)
        mcfg = load_machine_config(machine or default_machine_file())
        self.prof = DeviceProfile.from_config(mcfg.model_copy(update={"compile": False, "cudnn_benchmark": False}))
        self.prof.deterministic()
        dig_dev = digitizer_device or self.prof.device.type
        placement = resolve_placement(dig_dev, digitizer_placement)
        self.mismatch = device_mismatch(self.bundle, self.prof.device_class, mcfg.amp_dtype,
                                        device_class(dig_dev, placement))
        if self.mismatch and not allow_uncalibrated:
            raise RunError("the bundle was calibrated on another machine (" + "; ".join(self.mismatch) +
                           "). Use a bundle calibrated for this machine, or --allow-uncalibrated to run with "
                           "its thresholds anyway, without the false-accept guarantee")
        if adapter is None:
            from ecgqg.core.adapter import DigitizerAdapter

            adapter = DigitizerAdapter(device=dig_dev, placement=placement,
                                       timeout_s=self.bundle.runtime["digitizer"]["timeout_s"])
        self.adapter = adapter
        self.inspector = LeadInspector(self.bundle, self.prof)
        p = self.point
        self.info: dict[str, Any] = {
            "bundle": {"dir": str(self.bundle.dir), "version": self.bundle.version,
                       "model_id": self.bundle.calibration.model_id, "members": len(self.bundle.members),
                       "calibrated_on": {"scorer": self.bundle.runtime["scorer"],
                                         "digitizer": self.bundle.runtime["digitizer"]}},
            "operating_point": {"name": p.name, "tau_mv": p.tau_mv, "alpha": p.alpha, "delta": p.delta,
                                "threshold_u": p.threshold_u, "accept_none": p.accept_none, "q_hat": p.q_hat},
            "machine": {"scorer": self.prof.describe(), "digitizer": {
                "device": dig_dev, "placement": placement, "device_class": device_class(dig_dev, placement)}},
            "calibration": {"mismatch": self.mismatch, "calibrated": not self.mismatch,
                            "allow_uncalibrated": allow_uncalibrated},
            "startup_s": round(time.monotonic() - t0, 2)}

    # -- one image ------------------------------------------------------------
    def process(self, path: Path, rel: str, stem: str) -> ImageJob:
        from .gate import decide
        from .intake import intake

        timings: dict[str, float] = {}
        t = time.monotonic()
        img = intake(path)
        timings["intake_s"] = time.monotonic() - t
        cal = {"calibrated": not self.mismatch, "mismatch": self.mismatch}
        if isinstance(img, ImageFailure):
            return ImageJob(rel, stem, img.image_id, "rejected", img.reason, img.message,
                            info={"stage": "intake", "timings": timings, "calibration": cal})
        t = time.monotonic()
        res = self.adapter.digitize(img)
        timings["digitize_s"] = time.monotonic() - t
        dig = dict(getattr(self.adapter, "last_info", {}) or {})
        if isinstance(res, ImageFailure):
            return ImageJob(rel, stem, img.image_id, "rejected", res.reason, res.message,
                            info={"stage": "digitize", "digitizer": dig, "timings": timings, "calibration": cal})
        job = ImageJob(rel, stem, img.image_id, result=res, info={"digitizer": dig, "calibration": cal})
        try:
            t = time.monotonic()
            job.scores = self.inspector.inspect(res)
            timings["inspect_s"] = time.monotonic() - t
        except Exception as exc:  # noqa: BLE001 - a failure after digitization flags the image's leads
            from .inspector import RegionScore, RegionScores

            job.scores = RegionScores(res.image_id, {r.region_id: RegionScore(math.inf, 0.0, [], [],
                                                     render_error=f"inspector: {type(exc).__name__}: {exc}")
                                                     for r in res.regions})
            job.info["inspect_error"] = traceback.format_exc(limit=3)
        t = time.monotonic()
        job.decisions = decide(job.scores, res, self.point)
        timings["gate_s"] = time.monotonic() - t
        job.info["timings"] = timings
        return job

    # -- the folder -------------------------------------------------------------
    def run(self, input_dir: str | Path, output_dir: str | Path, overwrite: bool = False,
            log: Any = print) -> dict[str, Any]:
        inp, out = Path(input_dir), Path(output_dir)
        if not inp.is_dir():
            raise RunError(f"{inp} is not a folder")
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise PackageError(f"cannot create {out}: {exc}") from exc
        done = existing_packages(out)
        taken = {p.name for p in out.iterdir() if p.is_dir() and not p.name.startswith(".")}
        files = walk(inp)
        entries: list[dict[str, Any]] = []
        t_run = time.monotonic()
        for i, path in enumerate(files, 1):
            rel = path.relative_to(inp)
            t0 = time.monotonic()
            iid = _content_id(path)
            if iid in done and not overwrite:
                s = load_summary(done[iid] / "summary.json")
                entries.append({"image_id": iid, "source_path": str(rel), "status": s.status,
                                "package": done[iid].name, "summary": s, "skipped": True})
                log(f"[{i}/{len(files)}] {rel}: already processed -> {done[iid].name} (skipped)")
                continue
            stem = done[iid].name if iid in done else package_name(rel, taken, iid)
            taken.add(stem)
            try:
                job = self.process(path, str(rel), stem)
            except Exception as exc:  # noqa: BLE001 - one image never stops the run
                job = ImageJob(str(rel), stem, iid, "rejected", "DIGITIZER_ERROR",
                               f"unexpected {type(exc).__name__}: {exc}", info={"traceback": traceback.format_exc()})
            job.info.setdefault("timings", {})["total_s"] = time.monotonic() - t0
            pkg = write_package(job, out, self.bundle.version, self.point.name, overwrite=iid in done)
            s = load_summary(pkg / "summary.json")
            done[iid] = pkg
            entries.append({"image_id": iid, "source_path": str(rel), "status": s.status, "package": pkg.name,
                            "summary": s, "skipped": False})
            c = s.counts
            what = (f"rejected ({job.reason}: {job.message})" if s.status == "rejected" else
                    f"{c.get('accepted', 0)} accepted, {c.get('repaired', 0)} repaired, {c.get('flagged', 0)} flagged")
            log(f"[{i}/{len(files)}] {rel}: {what} in {time.monotonic() - t0:.1f} s -> {pkg.name}")
        self.info["run_s"] = round(time.monotonic() - t_run, 1)
        self.info["n_files"] = len(files)
        report = write_report(entries, out, self.bundle.version, self.point.name, self.info)
        return {"report": report, "entries": entries}


def _content_id(path: Path) -> str:
    from ecgqg.core.adapter import image_id_of

    try:
        return image_id_of(path.read_bytes())
    except OSError:
        return "0" * 16


def run(input_dir: str, output_dir: str, bundle: str, point: str | None = None, overwrite: bool = False,
        allow_uncalibrated: bool = False, machine: str | None = None, digitizer_device: str | None = None,
        digitizer_placement: str = "auto") -> int:
    from ecgqg.build.common import ServiceLog
    from ecgqg.learn.bundle import BundleError

    log = ServiceLog("run")
    try:
        runner = Runner(bundle, point, machine, digitizer_device, digitizer_placement, allow_uncalibrated)
    except (RunError, BundleError, ValueError, FileNotFoundError) as exc:
        log.info(f"ERROR: {exc}")
        return 2
    if runner.mismatch:
        log.info("WARNING: uncalibrated run: " + "; ".join(runner.mismatch))
    log.info(f"bundle {runner.bundle.version} ({runner.bundle.calibration.model_id}, {len(runner.bundle.members)} "
             f"members), point {runner.point.name}, scorer {runner.prof.device} {runner.prof.cfg.amp_dtype}, "
             f"digitizer {runner.info['machine']['digitizer']['device_class']}")
    try:
        res = runner.run(input_dir, output_dir, overwrite, log=log.info)
    except RunError as exc:
        log.info(f"ERROR: {exc}")
        return 2
    except PackageError as exc:
        log.info(f"ERROR (disk): {exc}")
        return 3
    r = res["report"]
    log.info(f"{r.n_images} image(s): {r.counts_by_status}; {len(r.flagged_leads)} flagged lead(s) -> {output_dir}")
    return 0
