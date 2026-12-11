"""C4 Bundle packager: assemble the release bundle the runtime plane loads (design contract,
sections 3 C4 and 4.6).

    ecgqg bundle --runs runs/ens_v1/seed0 ... runs/ens_v1/seed4 --calibration calibration.json \
                 --digitizer-device <device> [--digitizer-placement auto|gpu|hybrid] --out bundles/v1-<class>

    bundles/<version>/
      manifest.json             bundle_version, digitizer commit and weight hashes, renderer version,
                                split hash, created_at, sha256 of every other file
      model/member_k.pt         the members' model.pt, in the order given
      calibration.json          C3's output
      calibration.report.json   C3's report: how each threshold was found, and from which scores
      runtime.yaml              default operating point, and the device classes and precision the
                                calibration scores came from

A bundle is self-sufficient: the runtime needs nothing else. Refused (exit 2, nothing written):
  - the runs, the calibration and this code disagree on the digitizer commit, renderer version
    or split hash;
  - the calibration's report is missing or belongs to another calibration file;
  - the calibration was made from scores of other weights than the runs' (the scorer report's
    member checksums, carried in the calibration report), of another model, or of another split;
  - the members disagree on their input definition;
  - the output already exists (a bundle is never overwritten).

The calibrated thresholds hold only for the device class and precision that produced the
calibration scores (section 7; the per-device-class plan of 2026-12-11). runtime.yaml records the
scorer's device class and precision, from the scorer report, and the digitizer's device class,
which is given on the command line because the scores do not record how their pages were
digitized. `device_mismatch()` lists what differs from a machine, so the runner can refuse to
gate on a mismatched machine unless told to run uncalibrated.
"""

from __future__ import annotations

import datetime as _dt
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ecgqg.contracts import (
    BundleManifest,
    CalibrationFile,
    load_calibration,
    load_manifest,
    save_manifest,
    sha256_file,
)

from .config import InputSection, ModelConfig

BUNDLE_SCHEMA = "1.0"           # runtime.yaml layout
_PROV = ("digitizer_commit", "renderer_version", "split_hash")


class BundleError(RuntimeError):
    pass


@dataclass
class Bundle:
    dir: Path
    manifest: BundleManifest
    calibration: CalibrationFile
    runtime: dict[str, Any]
    members: list[dict[str, Any]]          # {"config": ModelConfig, "state": state dict, "file": path}

    @property
    def version(self) -> str:
        return self.manifest.bundle_version

    @property
    def input(self) -> InputSection:
        return self.members[0]["config"].input

    def point(self, name: str | None = None):  # type: ignore[no-untyped-def]
        return self.calibration.point(name or self.runtime["default_operating_point"])


def calibration_report(calibration: str | Path) -> dict[str, Any]:
    """C3's report beside a calibration file, checked to belong to it."""
    cal = Path(calibration)
    rep = cal.parent / f"{cal.name}.report.json"
    if not rep.exists():
        raise BundleError(f"{rep}: no calibration report beside {cal.name} (run ecgqg calibrate)")
    report = json.loads(rep.read_text())
    if report.get("calibration_sha256") != sha256_file(cal):
        raise BundleError(f"{rep} was written for another {cal.name} (sha256 differs)")
    return report


def make_bundle(runs: list[str], calibration: str | Path, out: str | Path, digitizer_device: str,
                digitizer_placement: str = "auto", version: str | None = None, timeout_s: float = 60.0,
                default_point: str = "headline") -> Path:
    from ecgqg.core.adapter import (
        DIGITIZER_COMMIT,
        DIGITIZER_WEIGHTS_SHA256,
        device_class,
        resolve_placement,
    )
    from ecgqg.core.renderer import RENDERER_VERSION

    from .score import ScoreError, load_member

    out = Path(out)
    version = version or out.name
    if out.exists():
        raise BundleError(f"{out} exists; a bundle is never overwritten (choose a new --out)")
    cal = load_calibration(calibration)
    try:
        cal.point(default_point)
    except ValueError as exc:
        raise BundleError(f"default operating point: {exc}") from None
    for name, want in (("digitizer_commit", DIGITIZER_COMMIT), ("renderer_version", RENDERER_VERSION)):
        if getattr(cal, name) != want:
            raise BundleError(f"the calibration has {name} {getattr(cal, name)!r}, this code {want!r}")
    report = calibration_report(calibration)
    scorer = report.get("scorer")
    if not scorer:
        raise BundleError("the calibration report names no scorer report: the scores' device and weights "
                          "are unknown, so the calibration cannot be tied to the runs")
    if scorer.get("split") != "calib" or scorer.get("model_id") != cal.model_id:
        raise BundleError(f"the calibration scores are {scorer.get('model_id')!r} on {scorer.get('split')!r}, "
                          f"expected {cal.model_id!r} on 'calib'")

    try:
        members = [load_member(r) for r in runs]
    except ScoreError as exc:
        raise BundleError(str(exc)) from None
    if not members:
        raise BundleError("no runs")
    for m in members:
        for k in _PROV:
            if m["provenance"].get(k) != getattr(cal, k):
                raise BundleError(f"{m['path']}: {k} {m['provenance'].get(k)!r} differs from the "
                                  f"calibration's {getattr(cal, k)!r}")
        if m["config"].input != members[0]["config"].input:
            raise BundleError(f"{m['path']}: input definition differs from {members[0]['path']}")
    if sorted(m["sha256"] for m in members) != sorted(scorer.get("members", [])):
        raise BundleError(f"the runs ({len(members)}) are not the weights that produced the calibration "
                          f"scores ({len(scorer.get('members', []))} member(s); checksums differ)")

    placement = resolve_placement(digitizer_device, digitizer_placement)
    dev = scorer.get("device") or {}
    tmp = out.parent / f".{out.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "model").mkdir(parents=True)
    try:
        listed = []
        for k, m in enumerate(members):
            dst = tmp / "model" / f"member_{k}.pt"
            shutil.copyfile(m["path"], dst)
            if sha256_file(dst) != m["sha256"]:
                raise BundleError(f"{m['path']} changed while it was copied")
            listed.append({"file": f"model/member_{k}.pt", "seed": m["seed"], "sha256": m["sha256"],
                           "source": m["path"]})
        shutil.copyfile(calibration, tmp / "calibration.json")
        cal_path = Path(calibration)
        shutil.copyfile(cal_path.parent / f"{cal_path.name}.report.json", tmp / "calibration.report.json")
        runtime = {"schema_version": BUNDLE_SCHEMA, "bundle_version": version, "model_id": cal.model_id,
                   "default_operating_point": default_point, "calibration_units": report.get("units"),
                   "scorer": {"device_class": dev.get("device_class"), "amp_dtype": dev.get("amp_dtype"),
                              "gpu": dev.get("gpu"), "torch": dev.get("torch"), "batch": scorer.get("batch")},
                   "digitizer": {"device_class": device_class(digitizer_device, placement),
                                 "placement": placement, "timeout_s": timeout_s},
                   "members": listed}
        (tmp / "runtime.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False))
        hashed = {f.relative_to(tmp).as_posix(): sha256_file(f) for f in sorted(tmp.rglob("*")) if f.is_file()}
        save_manifest(BundleManifest(
            schema_version="1.0", bundle_version=version, digitizer_commit=cal.digitizer_commit,
            digitizer_weights_sha256=dict(DIGITIZER_WEIGHTS_SHA256), renderer_version=cal.renderer_version,
            split_hash=cal.split_hash, created_at=_dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            files=hashed), tmp / "manifest.json")
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def load_bundle(path: str | Path) -> Bundle:
    """Load and verify a bundle: every file's hash, and that it was made for this code's renderer
    and digitizer. Raises BundleError on any mismatch."""
    import torch

    from ecgqg.core.adapter import DIGITIZER_COMMIT, DIGITIZER_WEIGHTS_SHA256
    from ecgqg.core.renderer import RENDERER_VERSION

    d = Path(path)
    try:
        man = load_manifest(d / "manifest.json", verify_files=True)
        cal = load_calibration(d / "calibration.json")
    except (OSError, ValueError) as exc:
        raise BundleError(f"{d}: {exc}") from exc
    for need in ("calibration.json", "runtime.yaml"):
        if need not in man.files:
            raise BundleError(f"{d}: {need} is not in the manifest")
    checks = [("renderer_version", man.renderer_version, RENDERER_VERSION),
              ("digitizer_commit", man.digitizer_commit, DIGITIZER_COMMIT),
              ("digitizer weights", man.digitizer_weights_sha256, dict(DIGITIZER_WEIGHTS_SHA256)),
              ("calibration digitizer_commit", cal.digitizer_commit, man.digitizer_commit),
              ("calibration renderer_version", cal.renderer_version, man.renderer_version),
              ("calibration split_hash", cal.split_hash, man.split_hash)]
    for name, got, want in checks:
        if got != want:
            raise BundleError(f"{d}: {name} is {got!r}, this code needs {want!r}")
    runtime = yaml.safe_load((d / "runtime.yaml").read_text())
    if runtime.get("schema_version") != BUNDLE_SCHEMA:
        raise BundleError(f"{d}: runtime.yaml schema {runtime.get('schema_version')!r}, expected {BUNDLE_SCHEMA!r}")
    cal.point(runtime["default_operating_point"])
    members = []
    for m in runtime["members"]:
        if m["file"] not in man.files:
            raise BundleError(f"{d}: {m['file']} is not in the manifest")
        ck = torch.load(d / m["file"], map_location="cpu", weights_only=True)
        members.append({"config": ModelConfig.model_validate(ck["config"]), "state": ck["model"],
                        "file": str(d / m["file"]), "seed": m.get("seed")})
    if not members:
        raise BundleError(f"{d}: no members")
    if any(m["config"].input != members[0]["config"].input for m in members):
        raise BundleError(f"{d}: members disagree on the input definition")
    return Bundle(d, man, cal, runtime, members)


def device_mismatch(bundle: Bundle, scorer_device_class: str, amp_dtype: str,
                    digitizer_device_class: str) -> list[str]:
    """What differs between the machine and the one the bundle was calibrated on; empty when the
    calibration applies."""
    rt = bundle.runtime
    want = (("scorer device class", rt["scorer"]["device_class"], scorer_device_class),
            ("scorer precision", rt["scorer"]["amp_dtype"], amp_dtype),
            ("digitizer device class", rt["digitizer"]["device_class"], digitizer_device_class))
    return [f"{name}: bundle {b!r}, this machine {m!r}" for name, b, m in want if b != m]


def run(runs: list[str], calibration: str, out: str, digitizer_device: str, digitizer_placement: str = "auto",
        version: str | None = None, timeout_s: float = 60.0, default_point: str = "headline") -> int:
    from ecgqg.build.common import ServiceLog

    log = ServiceLog("bundle")
    try:
        path = make_bundle(runs, calibration, out, digitizer_device, digitizer_placement, version, timeout_s,
                           default_point)
        b = load_bundle(path)
    except (BundleError, ValueError, OSError) as exc:
        log.info(f"ERROR: {exc}")
        return 2
    rt = b.runtime
    log.info(f"bundle {b.version}: {len(b.members)} member(s), {b.calibration.model_id}, scorer "
             f"{rt['scorer']['device_class']}/{rt['scorer']['amp_dtype']}, digitizer "
             f"{rt['digitizer']['device_class']} ({rt['digitizer']['placement']}) -> {path}")
    return 0
