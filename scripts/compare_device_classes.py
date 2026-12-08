"""GPU stage 2: does the digitizer on this machine behave like the Mac's, statistically?

Two device classes (MPS on the Mac, CUDA here) give different numbers by design (ADR-008, 024,
033), so pages are not compared value by value. Each side is reduced to a small digest, and only
the digests move between machines (never a cache):

    python scripts/compare_device_classes.py digest --cache data/plane_b_real/cache_v11 \
        --labels data/plane_b_real/labels_v11.parquet --ids configs/pilot/mac182.txt --out mac.json
    python scripts/compare_device_classes.py compare --a mac.json --b rtx.json --out report.json

The comparison checks what the stage document asks: the same failure rate and reasons, a
similar median error and share of regions above 0.1 mV, the same pages turned 180 degrees, and
no systematic shift between the two (paired over regions labelled on both sides). Pages whose
outcome changed are listed for a look.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

TAUS = (0.05, 0.1, 0.2)


def _ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    return {ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def digest(a: argparse.Namespace) -> int:
    from ecgqg.contracts import load_labels

    keep = _ids(a.ids)
    runs, images = [], {}
    for ln in (Path(a.cache) / "ledger.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r["kind"] == "run":
            runs.append({k: r.get(k) for k in ("device_class", "placement", "adapter_version", "digitizer_commit",
                                               "workers", "code_commit")})
        elif r["kind"] == "image" and (keep is None or r["image_id"] in keep):
            images[r["image_id"]] = {"status": r["status"], "reason": r.get("reason"),
                                     "orientation_deg": r.get("orientation_deg", 0), "seconds": r.get("seconds")}
    regions = [[r.image_id, r.region_id, r.label_status, None if r.error_mv is None or
                not math.isfinite(r.error_mv) else round(float(r.error_mv), 6)]
               for r in load_labels(a.labels) if keep is None or r.image_id in keep]
    out = {"runs": runs, "images": images, "regions": regions}
    Path(a.out).write_text(json.dumps(out))
    print(f"{len(images)} images, {len(regions)} regions -> {a.out}")
    return 0


def _summary(d: dict) -> dict:
    imgs = d["images"]
    failed = {k: v for k, v in imgs.items() if v["status"] != "done"}
    ok = np.array([e for _, _, s, e in d["regions"] if s == "ok" and e is not None])
    return {"images": len(imgs), "failed": len(failed), "failure_rate": len(failed) / max(len(imgs), 1),
            "reasons": dict(Counter(v["reason"] or v["status"] for v in failed.values())),
            "turned_180": sorted(k for k, v in imgs.items() if v.get("orientation_deg") == 180),
            "regions_ok": int(len(ok)),
            "regions_unlabelable": sum(s != "ok" for _, _, s, _ in d["regions"]),
            "median_mv": float(np.median(ok)) if len(ok) else None,
            "p90_mv": float(np.percentile(ok, 90)) if len(ok) else None,
            **{f"share_above_{t}": float(np.mean(ok > t)) if len(ok) else None for t in TAUS},
            "median_seconds": float(np.median([v["seconds"] for v in imgs.values() if v.get("seconds")]))
            if any(v.get("seconds") for v in imgs.values()) else None}


def compare(a: argparse.Namespace) -> int:
    A, B = json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text())
    common = set(A["images"]) & set(B["images"])
    A["images"] = {k: v for k, v in A["images"].items() if k in common}
    B["images"] = {k: v for k, v in B["images"].items() if k in common}
    A["regions"] = [r for r in A["regions"] if r[0] in common]
    B["regions"] = [r for r in B["regions"] if r[0] in common]
    sa, sb = _summary(A), _summary(B)

    changed = []
    for iid in sorted(common):
        x, y = A["images"][iid], B["images"][iid]
        if (x["status"], x["reason"], x.get("orientation_deg")) != (y["status"], y["reason"], y.get("orientation_deg")):
            changed.append({"image_id": iid, a.name_a: x["reason"] or x["status"], a.name_b: y["reason"] or y["status"],
                            f"{a.name_a}_deg": x.get("orientation_deg"), f"{a.name_b}_deg": y.get("orientation_deg")})

    ea = {(i, r): e for i, r, s, e in A["regions"] if s == "ok" and e is not None}
    eb = {(i, r): e for i, r, s, e in B["regions"] if s == "ok" and e is not None}
    both = sorted(set(ea) & set(eb))
    d = np.array([eb[k] - ea[k] for k in both])
    nz = d[d != 0]
    frac_b_worse = float(np.mean(nz > 0)) if len(nz) else 0.5
    # two-sided sign test, normal approximation (n is in the thousands)
    z = (abs(frac_b_worse - 0.5) * 2 * math.sqrt(len(nz))) if len(nz) else 0.0
    paired = {"regions": len(both), "identical": int(np.sum(d == 0)), "median_diff_mv": float(np.median(d))
              if len(d) else None, "mean_abs_diff_mv": float(np.mean(np.abs(d))) if len(d) else None,
              "share_b_worse": frac_b_worse, "sign_test_z": z,
              "label_flips_at_0.1": int(sum((ea[k] > 0.1) != (eb[k] > 0.1) for k in both))}

    checks = []

    def check(name: str, ok: bool, detail: object, level: str = "FAIL") -> None:
        checks.append({"level": "PASS" if ok else level, "check": name, "detail": detail})

    n = max(sa["images"], 1)
    check("same failure rate (difference <= max(2 images, 2 %))", abs(sa["failed"] - sb["failed"]) <= max(2, 0.02 * n),
          {a.name_a: sa["failed"], a.name_b: sb["failed"], "of": n})
    check("same failure reasons", set(sa["reasons"]) >= set(sb["reasons"]) or not sb["reasons"],
          {a.name_a: sa["reasons"], a.name_b: sb["reasons"]}, level="WARN")
    ratio = (sb["median_mv"] / sa["median_mv"]) if sa["median_mv"] and sb["median_mv"] else None
    check("similar median error (ratio within 0.85-1.18)", ratio is not None and 0.85 <= ratio <= 1.18,
          {a.name_a: sa["median_mv"], a.name_b: sb["median_mv"], "ratio": ratio})
    dsh = abs((sb["share_above_0.1"] or 0) - (sa["share_above_0.1"] or 0))
    check("similar share of regions above 0.1 mV (within 3 points)", dsh <= 0.03,
          {a.name_a: sa["share_above_0.1"], a.name_b: sb["share_above_0.1"]})
    ta, tb = set(sa["turned_180"]), set(sb["turned_180"])
    check("same pages turned 180 degrees", ta == tb, {"both": len(ta & tb), f"only_{a.name_a}": sorted(ta - tb),
                                                      f"only_{a.name_b}": sorted(tb - ta)},
          level="WARN" if len(ta ^ tb) <= 2 else "FAIL")
    check("no systematic shift (paired regions: share worse on b within 40-60 %, or |median diff| < 0.002 mV)",
          0.4 <= frac_b_worse <= 0.6 or abs(paired["median_diff_mv"] or 0) < 0.002, paired)
    check("pages whose outcome changed (each to be looked at)", len(changed) <= max(3, 0.02 * n),
          {"count": len(changed)}, level="WARN")

    report = {"a": a.name_a, "b": a.name_b, "common_images": len(common), "summary": {a.name_a: sa, a.name_b: sb},
              "paired_regions": paired, "changed_pages": changed, "checks": checks,
              "runs": {a.name_a: A["runs"][-1:], a.name_b: B["runs"][-1:]}}
    for c in checks:
        print(f"[{c['level']:4}] {c['check']}  {json.dumps(c['detail'], default=str)[:300]}")
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1, default=str))
    return 1 if any(c["level"] == "FAIL" for c in checks) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("digest")
    g.add_argument("--cache", required=True)
    g.add_argument("--labels", required=True)
    g.add_argument("--ids")
    g.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--name-a", default="mac")
    c.add_argument("--name-b", default="rtx")
    c.add_argument("--out")
    a = ap.parse_args()
    return digest(a) if a.cmd == "digest" else compare(a)


if __name__ == "__main__":
    raise SystemExit(main())
