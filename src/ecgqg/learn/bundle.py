"""C4 Bundle packager: assemble the release bundle the runtime plane loads (design contract,
sections 3 C4 and 4.6).

    ecgqg bundle --runs runs/ens_v1/seed0 ... runs/ens_v1/seed4 --calibration calibration.json \
                 --digitizer-device <device> [--digitizer-placement auto|gpu|hybrid] --out bundles/v1-<class>

    bundles/<version>/
      manifest.json             bundle_version, digitizer commit and weight hashes, renderer version,
                                split hash, created_at, sha256 of every other file
      model/member_k.safetensors  the members' weights (tensors only), in the order given
      calibration.json          C3's output
      calibration.report.json   C3's report: how each threshold was found, and from which scores
      runtime.yaml              default operating point, the device classes and precision the
                                calibration scores came from, and the `model` section: architecture,
                                input, normalisation, output meaning and the ensemble rule

A bundle is self-sufficient: the runtime needs nothing else, not the training config. Members are
safetensors files, which hold tensors only, so loading a bundle from someone else cannot run code
(a pickled .pt can). Schema 1.0 bundles (pickled .pt members, no model section) are not loaded;
`ecgqg bundle-convert` rewrites one as 1.1 with tensor-identical weights and the calibration
unchanged (ADR-046).

Refused (exit 2, nothing written):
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

from .config import InputSection, ModelConfig, ModelSection

BUNDLE_SCHEMA = "1.1"           # runtime.yaml layout; 1.1: safetensors members and the model section
MEMBER_FORMAT = "safetensors"
_PROV = ("digitizer_commit", "renderer_version", "split_hash")

# What the runtime computes from the members' outputs (runtime/inspector.py, learn/score.py). The
# bundle states it so a reader can reproduce the scores; load_bundle refuses any other rule.
ENSEMBLE_RULE = {
    "u": "mean of the members' scalar outputs",
    "sigma": "population standard deviation of the members' scalar outputs",
    "error_map": "position-wise mean of the members' maps",
    "II-rhythm": "largest u over the rhythm strip's tiles",
}
OUTPUTS = {
    "scalar": "y = ln(e + 0.01), e = the region's digitization error in mV (RMS after the best shift "
              "within ±40 ms and the best constant offset)",
    "map": "the same y for each 1/24 of the region's time window",
}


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


def model_section(cfg: ModelConfig, state: dict[str, Any]) -> dict[str, Any]:
    """runtime.yaml's `model`: everything needed to rebuild and feed a member without the training
    config. The normalisation is read from the weights' own buffers, so it is what the model applies."""
    import timm

    m, i = cfg.model, cfg.input
    return {
        "format": MEMBER_FORMAT,
        "architecture": {"class": "ecgqg.learn.model.Inspector", "backbone": m.backbone,
                         "head_hidden": m.head_hidden, "dropout": m.dropout, "map_len": m.map_len},
        "input": {"channels": list(i.channels), "size": list(i.size), "dtype": "uint8", "value_range": [0, 255],
                  "from": "the renderer's 6 x 384 x 768 lead input (manifest renderer_version): these channels, "
                          "area-resized to size if it differs"},
        "normalization": {"applied": "inside the model, per channel: x = (x - mean) / std",
                          "mean": [float(v) for v in state["in_mean"].flatten()],
                          "std": [float(v) for v in state["in_std"].flatten()]},
        "outputs": dict(OUTPUTS),
        "ensemble": dict(ENSEMBLE_RULE),
        "timm": timm.__version__,
    }


def config_from_model_section(model_id: str, sec: dict[str, Any]) -> ModelConfig:
    """The member architecture and input definition, rebuilt from runtime.yaml alone."""
    a, i = sec["architecture"], sec["input"]
    return ModelConfig(name=model_id,
                       model=ModelSection(backbone=a["backbone"], pretrained=False, head_hidden=a["head_hidden"],
                                          dropout=a["dropout"], map_len=a["map_len"]),
                       input=InputSection(channels=i["channels"], size=tuple(i["size"])))


def _write_member(state: dict[str, Any], tmp: Path, k: int, seed: int | None, source: str | None,
                  source_sha256: str) -> dict[str, Any]:
    from safetensors.torch import save_file

    rel = f"model/member_{k}.{MEMBER_FORMAT}"
    save_file({n: t.detach().cpu().contiguous() for n, t in state.items()}, str(tmp / rel))
    return {"file": rel, "seed": seed, "sha256": sha256_file(tmp / rel), "source": source,
            "source_sha256": source_sha256}


def _seal(tmp: Path, out: Path, version: str, provenance: dict[str, Any]) -> None:
    """Hash every file into manifest.json and move the finished bundle into place."""
    hashed = {f.relative_to(tmp).as_posix(): sha256_file(f) for f in sorted(tmp.rglob("*")) if f.is_file()}
    save_manifest(BundleManifest(schema_version="1.0", bundle_version=version, files=hashed,
                                 created_at=_dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 **provenance), tmp / "manifest.json")
    tmp.rename(out)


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
        if (m["config"].model, m["config"].input) != (members[0]["config"].model, members[0]["config"].input):
            raise BundleError(f"{m['path']}: architecture or input definition differs from {members[0]['path']}")
    if sorted(m["sha256"] for m in members) != sorted(scorer.get("members", [])):
        raise BundleError(f"the runs ({len(members)}) are not the weights that produced the calibration "
                          f"scores ({len(scorer.get('members', []))} member(s); checksums differ)")

    placement = resolve_placement(digitizer_device, digitizer_placement)
    dev = scorer.get("device") or {}
    tmp = out.parent / f".{out.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "model").mkdir(parents=True)
    try:
        listed = [_write_member(m["state"], tmp, k, m["seed"], m["path"], m["sha256"]) for k, m in enumerate(members)]
        shutil.copyfile(calibration, tmp / "calibration.json")
        cal_path = Path(calibration)
        shutil.copyfile(cal_path.parent / f"{cal_path.name}.report.json", tmp / "calibration.report.json")
        runtime = {"schema_version": BUNDLE_SCHEMA, "bundle_version": version, "model_id": cal.model_id,
                   "default_operating_point": default_point, "calibration_units": report.get("units"),
                   "scorer": {"device_class": dev.get("device_class"), "amp_dtype": dev.get("amp_dtype"),
                              "gpu": dev.get("gpu"), "torch": dev.get("torch"), "batch": scorer.get("batch")},
                   "digitizer": {"device_class": device_class(digitizer_device, placement),
                                 "placement": placement, "timeout_s": timeout_s},
                   "model": model_section(members[0]["config"], members[0]["state"]),
                   "members": listed}
        (tmp / "runtime.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False, allow_unicode=True))
        _seal(tmp, out, version, {"digitizer_commit": cal.digitizer_commit,
                                  "digitizer_weights_sha256": dict(DIGITIZER_WEIGHTS_SHA256),
                                  "renderer_version": cal.renderer_version, "split_hash": cal.split_hash})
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
    schema = runtime.get("schema_version")
    if schema == "1.0":
        raise BundleError(f"{d}: a schema 1.0 bundle (pickled .pt members); convert it with "
                          f"`ecgqg bundle-convert --src {d} --out <new directory>`")
    if schema != BUNDLE_SCHEMA:
        raise BundleError(f"{d}: runtime.yaml schema {schema!r}, expected {BUNDLE_SCHEMA!r}")
    cal.point(runtime["default_operating_point"])
    sec = runtime.get("model") or {}
    if sec.get("format") != MEMBER_FORMAT:
        raise BundleError(f"{d}: member format {sec.get('format')!r}, expected {MEMBER_FORMAT!r}")
    if sec.get("ensemble") != ENSEMBLE_RULE:
        raise BundleError(f"{d}: runtime.yaml's ensemble rule is not the one this code implements")
    try:
        cfg = config_from_model_section(runtime["model_id"], sec)
        norm = {"in_mean": torch.tensor(sec["normalization"]["mean"], dtype=torch.float64),
                "in_std": torch.tensor(sec["normalization"]["std"], dtype=torch.float64)}
    except (KeyError, TypeError, ValueError) as exc:
        raise BundleError(f"{d}: runtime.yaml model section: {exc}") from None
    members = []
    for m in runtime["members"]:
        if m["file"] not in man.files:
            raise BundleError(f"{d}: {m['file']} is not in the manifest")
        state = _read_member(d / m["file"])
        for name, want in norm.items():
            got = state.get(name)
            if got is None or got.numel() != want.numel() or not torch.allclose(got.flatten().double(), want):
                raise BundleError(f"{d}: {m['file']}: {name} differs from runtime.yaml's normalization")
        members.append({"config": cfg, "state": state, "file": str(d / m["file"]), "seed": m.get("seed")})
    if not members:
        raise BundleError(f"{d}: no members")
    return Bundle(d, man, cal, runtime, members)


def _read_member(path: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    return load_file(str(path), device="cpu")


def convert_bundle(src: str | Path, out: str | Path, version: str | None = None) -> Path:
    """Rewrite a schema 1.0 bundle (pickled .pt members) as schema 1.1 (ADR-046).

    The calibration and its report are copied byte for byte. Each member's state dict is written
    as safetensors and read back: every tensor must equal the original exactly, so the bundle
    computes the same scores and the calibration still applies. runtime.yaml keeps every 1.0 key
    and gains the model section; each member records the .pt it came from (`source_sha256`, the
    checksum the calibration report names). The manifest's provenance is carried over."""
    import torch

    src, out = Path(src), Path(out)
    version = version or out.name
    if out.exists():
        raise BundleError(f"{out} exists; a bundle is never overwritten (choose a new --out)")
    try:
        man = load_manifest(src / "manifest.json", verify_files=True)
    except (OSError, ValueError) as exc:
        raise BundleError(f"{src}: {exc}") from exc
    old = yaml.safe_load((src / "runtime.yaml").read_text())
    if old.get("schema_version") != "1.0":
        raise BundleError(f"{src}: schema {old.get('schema_version')!r}; only schema 1.0 bundles are converted")
    cks = [torch.load(src / m["file"], map_location="cpu", weights_only=True) for m in old["members"]]
    cfgs = [ModelConfig.model_validate(ck["config"]) for ck in cks]
    if any((c.model, c.input) != (cfgs[0].model, cfgs[0].input) for c in cfgs):
        raise BundleError(f"{src}: members disagree on architecture or input definition")

    tmp = out.parent / f".{out.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "model").mkdir(parents=True)
    try:
        listed = [_write_member(ck["model"], tmp, k, m.get("seed"), m.get("source"), m["sha256"])
                  for k, (m, ck) in enumerate(zip(old["members"], cks, strict=True))]
        for e, ck in zip(listed, cks, strict=True):
            new, orig = _read_member(tmp / e["file"]), ck["model"]
            if new.keys() != orig.keys() or any(not torch.equal(new[n], orig[n]) for n in orig):
                raise BundleError(f"{e['file']}: the converted tensors differ from the original")
        for name in ("calibration.json", "calibration.report.json"):
            shutil.copyfile(src / name, tmp / name)
        runtime = {**{k: v for k, v in old.items() if k != "members"}, "schema_version": BUNDLE_SCHEMA,
                   "bundle_version": version, "model": model_section(cfgs[0], cks[0]["model"]), "members": listed}
        (tmp / "runtime.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False, allow_unicode=True))
        _seal(tmp, out, version, {"digitizer_commit": man.digitizer_commit,
                                  "digitizer_weights_sha256": dict(man.digitizer_weights_sha256),
                                  "renderer_version": man.renderer_version, "split_hash": man.split_hash})
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def device_mismatch(bundle: Bundle, scorer_device_class: str, amp_dtype: str,
                    digitizer_device_class: str) -> list[str]:
    """What differs between the machine and the one the bundle was calibrated on; empty when the
    calibration applies."""
    rt = bundle.runtime
    want = (("scorer device class", rt["scorer"]["device_class"], scorer_device_class),
            ("scorer precision", rt["scorer"]["amp_dtype"], amp_dtype),
            ("digitizer device class", rt["digitizer"]["device_class"], digitizer_device_class))
    return [f"{name}: bundle {b!r}, this machine {m!r}" for name, b, m in want if b != m]


def _built(log, make) -> int:  # type: ignore[no-untyped-def]
    """Make a bundle, load it back as the runner will, and log what it holds."""
    try:
        path = make()
        b = load_bundle(path)
    except (BundleError, ValueError, OSError) as exc:
        log.info(f"ERROR: {exc}")
        return 2
    rt = b.runtime
    log.info(f"bundle {b.version}: {len(b.members)} member(s), {b.calibration.model_id}, scorer "
             f"{rt['scorer']['device_class']}/{rt['scorer']['amp_dtype']}, digitizer "
             f"{rt['digitizer']['device_class']} ({rt['digitizer']['placement']}) -> {path}")
    return 0


def run(runs: list[str], calibration: str, out: str, digitizer_device: str, digitizer_placement: str = "auto",
        version: str | None = None, timeout_s: float = 60.0, default_point: str = "headline") -> int:
    from ecgqg.build.common import ServiceLog

    return _built(ServiceLog("bundle"), lambda: make_bundle(runs, calibration, out, digitizer_device,
                                                            digitizer_placement, version, timeout_s, default_point))


def convert(src: str, out: str, version: str | None = None) -> int:
    from ecgqg.build.common import ServiceLog

    return _built(ServiceLog("bundle"), lambda: convert_bundle(src, out, version))
