"""Plane A end-to-end check: run the shared core on pages with known truth and write the
measurements to a JSON report.

    .venv/bin/python scripts/plane_a_check.py --device mps --out data/plane_a_check
    .venv/bin/python scripts/plane_a_check.py --dataset data/ecg-image-database --out data/plane_a_real

Default: synthetic pages printed from PTB-XL plus the digitizer's real test scans.
With --dataset: every raster image of the downloaded ECG-Image-Database records, against
the record's WFDB ground truth.

For every page: adapter result or failure, contract round trip (save/load identical),
renderer determinism, trace-on-ink rate and grid alignment for every region, and for
synthetic pages the per-region error against the true PTB-XL signal.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from checks import (  # noqa: E402
    grid_alignment,
    region_error,  # noqa: E402
    result_errors,
    trace_on_ink,
)
from synth_pages import make_page, write_page  # noqa: E402

from ecgqg.build.dataset import discover, load_truth  # noqa: E402
from ecgqg.contracts import load_digitizer_result, save_digitizer_result  # noqa: E402
from ecgqg.contracts.versions import region_lead, region_signal_key  # noqa: E402
from ecgqg.core.adapter import DigitizerAdapter, load_image  # noqa: E402
from ecgqg.core.renderer import render  # noqa: E402

RECORDS = ["00001", "00002", "00003", "00004", "00005", "00006", "00007", "00008", "00009", "00010"]
REAL = ["10_1", "11_1", "12_1"]


def summarize(vals: list[float]) -> dict[str, float]:
    a = np.asarray([v for v in vals if np.isfinite(v)])
    if len(a) == 0:
        return {}
    return {"n": int(len(a)), "median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)), "min": float(a.min()), "max": float(a.max())}


def region_stats(result, truth: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Per region: shift-tolerant error (mV), the same error for a flat line (the truth's own
    spread, i.e. what predicting nothing scores), and Pearson r at the best shift."""
    out = {}
    for r in result.regions:
        sl = r.sample_slice(result.fs)
        x = truth[region_lead(r.region_id)]
        lo, hi = max(0, sl.start - 20), min(len(x), sl.stop + 20)
        if sl.start >= len(x):
            continue
        xh = np.full(hi - lo, np.nan)
        seg = result.signals[region_signal_key(r.region_id)].astype(np.float64)[sl][: hi - lo - (sl.start - lo)]
        xh[sl.start - lo: sl.start - lo + len(seg)] = seg
        err, d = region_error(xh, x[lo:hi])
        t0, t1 = max(0, -d), min(len(xh), len(xh) - d)
        a, b = xh[t0:t1], x[lo:hi][t0 + d:t1 + d]
        m = np.isfinite(a) & np.isfinite(b)
        flat = float(np.std(x[sl.start:min(sl.stop, len(x))]))
        rr = float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 and np.std(a[m]) > 0 else float("nan")
        out[r.region_id] = {"err_mv": err, "flat_mv": flat, "r": rr, "shift": d,
                            "finite": float(np.isfinite(seg).mean()) if len(seg) else 0.0}
    return out


def dataset_jobs(root: Path) -> list[tuple[str, Path, dict | None, str]]:
    jobs = []
    for rec in discover(root):
        truth = load_truth(rec.header)
        for im in rec.images:
            jobs.append((f"{rec.record_id}_{im.variant}", im.path,
                         {"signals": truth.signals, "seconds": truth.seconds}, f"{rec.source}:{im.variant}"))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--placement", default="auto", choices=["auto", "gpu", "hybrid"])
    ap.add_argument("--out", default=str(ROOT / "data" / "plane_a_check"))
    ap.add_argument("--dataset", help="run on the downloaded ECG-Image-Database records under this root")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Path, dict | None, str]] = []
    if args.dataset:
        run(dataset_jobs(Path(args.dataset)), args.device, out, real=True, placement=args.placement)
        return
    for i, rec in enumerate(RECORDS):
        variant = "scan" if i % 2 == 0 else "photo"
        page = make_page(ROOT / "data" / "ptbxl" / f"{rec}_hr", variant, seed=i)
        p = out / "images" / f"{rec}_{variant}.jpg"
        write_page(page, p)
        jobs.append((p.stem, p, page.truth, variant))
        page2 = make_page(ROOT / "data" / "ptbxl" / f"{rec}_hr", "photo" if variant == "scan" else "scan",
                          seed=100 + i)
        p2 = out / "images" / f"{rec}_{page2.variant}.jpg"
        write_page(page2, p2)
        jobs.append((p2.stem, p2, page2.truth, page2.variant))
    for name in REAL:
        jobs.append((f"real_{name}", ROOT / "vendor/open_ecg_digitizer/test/test_data/data/ecg_data" / f"{name}.png",
                     None, "real_scan"))
    run(jobs, args.device, out, real=False, placement=args.placement)


def run(jobs: list, device: str, out: Path, real: bool, placement: str = "auto") -> None:
    t = time.time()
    adapter = DigitizerAdapter(device=device, placement=placement)
    load_s = time.time() - t
    pages = []
    for name, path, truth, variant in jobs:
        img = load_image(path)
        t = time.time()
        res = adapter.digitize(img)
        dt = time.time() - t
        rec: dict = {"name": name, "variant": variant, "seconds": dt}
        if not hasattr(res, "regions"):
            rec.update(status="failure", reason=res.reason, message=res.message)
            pages.append(rec)
            print(f"{name:16s} {variant:9s} {dt:5.1f}s FAILURE {res.reason}: {res.message}")
            continue
        cache = out / "cache" / name
        save_digitizer_result(res, cache)
        back = load_digitizer_result(cache)
        roundtrip = (np.array_equal(back.straightened, res.straightened)
                     and all(np.array_equal(back.signals[k], res.signals[k], equal_nan=True) for k in res.signals)
                     and back.regions == res.regions and np.array_equal(back.trace_prob, res.trace_prob))
        tools, grids_minor, grids_major, deterministic = {}, [], [], True
        for r in res.regions:
            a = render(res, r.region_id)
            b = render(back, r.region_id)
            deterministic &= np.array_equal(a.tensor, b.tensor)
            tools[r.region_id] = trace_on_ink(a)
            gmin, gmaj = grid_alignment(a)
            grids_minor.append(gmin)
            grids_major.append(gmaj)
        if real:
            stats = region_stats(res, truth["signals"])
            errs = {k: v["err_mv"] for k, v in stats.items()}
            rec["region_stats"] = stats
        else:
            errs = result_errors(res, truth) if truth is not None and res.layout_id == "standard_3x4_rhythmII" else {}
        rec.update(status="ok", layout_id=res.layout_id, n_regions=len(res.regions),
                   px_per_mm=list(res.px_per_mm), mm_per_s=res.mm_per_s, mm_per_mv=res.mm_per_mv,
                   derived_fields=res.derived_fields, roundtrip_identical=bool(roundtrip),
                   render_deterministic=bool(deterministic), trace_on_ink=tools,
                   grid_minor_ratio=summarize(grids_minor), grid_major_ratio=summarize(grids_major),
                   errors_mv=errs)
        pages.append(rec)
        e = f"median err {np.median(list(errs.values())):.3f} mV" if errs else ""
        print(f"{name:16s} {variant:9s} {dt:5.1f}s {res.layout_id:22s} mm/s {res.mm_per_s:5.2f} "
              f"mm/mV {res.mm_per_mv:5.2f} on-ink {np.nanmedian(list(tools.values())):.3f} "
              f"grid {np.nanmedian(grids_minor):.2f}/{np.nanmedian(grids_major):.2f} rt={roundtrip} {e}")

    # determinism: the first successful image again, through a fresh load
    first = next((p for p in pages if p["status"] == "ok"), None)
    repeat = None
    if first is not None:
        path = next(j[1] for j in jobs if j[0] == first["name"])
        again = adapter.digitize(load_image(path))
        ref = load_digitizer_result(out / "cache" / first["name"])
        repeat = {"name": first["name"], "identical": bool(
            hasattr(again, "regions") and again.regions == ref.regions
            and all(np.array_equal(again.signals[k], ref.signals[k], equal_nan=True) for k in ref.signals))}
        print("repeat run identical:", repeat)
    report = {"device": device, "adapter_load_seconds": load_s, "repeat": repeat, "pages": pages}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("wrote", out / "report.json")


if __name__ == "__main__":
    main()
