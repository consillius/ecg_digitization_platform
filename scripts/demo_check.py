"""Compare an `ecgqg run` over demo/inputs with the expected result for its bundle.

    make demo                                       # run + check with data/bundles/v1.1-mps
    .venv/bin/python scripts/demo_check.py check  <run output> [--expected demo/expected/<bundle>.json]
    .venv/bin/python scripts/demo_check.py record <run output>  # write demo/expected/<bundle>.json

The expected file holds, per input, the status (processed or rejected, with the reason) and, per
lead, the decision and the ensemble score u. A run on a machine set up like ours reproduces them:

  - every image's status and reason must match;
  - every lead's u must be within --tol (default 0.05, about three bf16 steps at u = -2) of the
    expected u;
  - a lead's decision must match, unless the expected u lies within --tol of the accept
    threshold: there a different machine of the same device class may land on the other side,
    and the lead is reported as borderline, not as a failure.

The run's device classes are compared with those the expected file was recorded on. Another
device class (a CUDA bundle on a Mac, or a CPU run) gives different numbers by design (ADR-042),
so differences are then listed, but the check does not fail on them.
Exit 0: match. Exit 1: differences on the same device class. Exit 2: unusable input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_run(out: Path) -> dict:
    """A run output folder -> its bundle, point, device classes and per-image results."""
    info = json.loads((out / "run_info.json").read_text())
    images = {}
    for summary in sorted(out.glob("*/summary.json")):
        s = json.loads(summary.read_text())
        insp = json.loads((summary.parent / "inspection.json").read_text())
        images[s["source_path"]] = {
            "status": s["status"], "reason": s["reason"],
            "orientation_deg": (insp.get("digitizer") or {}).get("orientation_deg"),
            "leads": {k: {"status": v["status"], "u": v["u"]} for k, v in (s.get("leads") or {}).items()},
        }
    m = info["machine"]
    return {"bundle_version": info["bundle"]["version"], "operating_point": info["operating_point"]["name"],
            "threshold_u": info["operating_point"]["threshold_u"], "calibrated": info["calibration"]["calibrated"],
            "device_class": {"scorer": m["scorer"]["device_class"], "digitizer": m["digitizer"]["device_class"]},
            "images": images}


def compare(exp: dict, got: dict, tol: float) -> tuple[list[str], list[str]]:
    """(differences, borderline notes)."""
    diffs, border = [], []
    if (exp["bundle_version"], exp["operating_point"]) != (got["bundle_version"], got["operating_point"]):
        diffs.append(f"run used bundle {got['bundle_version']} point {got['operating_point']}, expected "
                     f"{exp['bundle_version']} point {exp['operating_point']}")
    thr = exp["threshold_u"]
    for name, e in exp["images"].items():
        g = got["images"].get(name)
        if g is None:
            diffs.append(f"{name}: no package in the run")
            continue
        if (g["status"], g["reason"]) != (e["status"], e["reason"]):
            diffs.append(f"{name}: {g['status']} ({g['reason']}), expected {e['status']} ({e['reason']})")
            continue
        for lead, el in e["leads"].items():
            gl = g["leads"].get(lead)
            if gl is None:
                diffs.append(f"{name} {lead}: missing")
                continue
            du = abs(gl["u"] - el["u"]) if None not in (gl["u"], el["u"]) else 0.0
            if du > tol:
                diffs.append(f"{name} {lead}: u {gl['u']:.4f}, expected {el['u']:.4f} (|Δ| {du:.4f} > {tol})")
            if gl["status"] != el["status"]:
                msg = f"{name} {lead}: {gl['status']}, expected {el['status']} (u {gl['u']:.4f}, threshold {thr:.4f})"
                (border if el["u"] is not None and abs(el["u"] - thr) <= tol else diffs).append(msg)
    return diffs, border


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["check", "record"])
    ap.add_argument("run", help="the run's --output folder")
    ap.add_argument("--expected", help="expected file (default demo/expected/<bundle version>.json)")
    ap.add_argument("--tol", type=float, default=0.05, help="allowed |Δu| per lead")
    a = ap.parse_args()
    try:
        got = read_run(Path(a.run))
    except (OSError, KeyError, ValueError) as exc:
        print(f"cannot read the run in {a.run}: {exc}", file=sys.stderr)
        return 2
    path = Path(a.expected) if a.expected else ROOT / "demo" / "expected" / f"{got['bundle_version']}.json"

    if a.action == "record":
        if not got["calibrated"]:
            print("refusing to record an uncalibrated run as the expected result", file=sys.stderr)
            return 2
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n")
        print(f"recorded {len(got['images'])} images -> {path}")
        return 0

    if not path.exists():
        print(f"no expected result {path} (record one with a calibrated run on this bundle's device class)",
              file=sys.stderr)
        return 2
    exp = json.loads(path.read_text())
    diffs, border = compare(exp, got, a.tol)
    same_class = exp["device_class"] == got["device_class"]
    n_leads = sum(len(i["leads"]) for i in exp["images"].values())
    print(f"demo check: {len(exp['images'])} images, {n_leads} leads, bundle {exp['bundle_version']}, "
          f"expected on {exp['device_class']}, this run on {got['device_class']}")
    for line in border:
        print(f"  borderline (not a failure): {line}")
    for line in diffs:
        print(f"  DIFFERENT: {line}")
    if not diffs:
        print("  MATCH: every status, decision and score agrees" + (" (borderline leads above)" if border else ""))
        return 0
    if not same_class:
        print("  another device class than the expected file's: differences are expected, not a failure")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
