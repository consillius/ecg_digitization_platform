"""Plane B end-to-end check: verify every build-plane guarantee on the artifacts of a real run
and write the measurements to <work>/plane_b_report.json.

    .venv/bin/python scripts/plane_b_check.py --work data/plane_b_real

Expects the outputs of: ecgqg index, split, digitize-all, labels, shards (all splits) in --work.
Also writes <work>/label_examples.jpg: real regions at increasing label error, with the
digitizer's trace (blue) and the true signal (green, at the label's best shift and offset)
drawn on the crop, to check that label values match what the page shows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from checks import region_error as oracle  # noqa: E402

from ecgqg.build import split as B2  # noqa: E402
from ecgqg.build.dataset import load_truth  # noqa: E402
from ecgqg.build.engine import PRIORITY  # noqa: E402
from ecgqg.build.shards import iter_shard, read_sample  # noqa: E402
from ecgqg.contracts import (  # noqa: E402
    load_digitizer_result,
    load_image_failure,
    load_index,
    load_index_rejects,
    load_label_diag,
    load_labels,
    load_shard_manifest,
    load_splits,
    read_provenance,
)
from ecgqg.contracts.versions import region_lead, region_signal_key  # noqa: E402
from ecgqg.core import codec  # noqa: E402
from ecgqg.core.adapter import image_id_of  # noqa: E402
from ecgqg.core.lead_algebra import window_slice  # noqa: E402
from ecgqg.core.renderer import RENDERER_VERSION, render  # noqa: E402


def check(cond: bool, name: str, out: dict, **detail) -> None:  # type: ignore[no-untyped-def]
    out[name] = {"pass": bool(cond), **detail}
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {json.dumps(detail, default=str)[:200]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "data" / "plane_b_real"))
    ap.add_argument("--plane-a-cache", default=str(ROOT / "data" / "plane_a_real" / "cache"))
    a = ap.parse_args()
    w = Path(a.work)
    rep: dict = {}
    res: dict = {}

    # ------------------------------------------------------------ B1
    idx = load_index(w / "index.parquet")
    rej = load_index_rejects(w / "index_rejects.parquet")
    ir = json.loads((w / "index_report.json").read_text())
    root = Path(ir["dataset_root"])
    rehash = sum(image_id_of((root / r.path).read_bytes()) != r.image_id for r in idx)
    on_disk = {p.relative_to(root).as_posix() for p in root.glob("D*/*/*") if p.is_file()
               and p.suffix not in (".hea", ".dat")}
    accounted = [r.path for r in idx] + [r.path for r in rej]
    check(not ir["unaccounted_files"] and set(accounted) == on_disk and len(accounted) == len(set(accounted)),
          "B1 every file indexed or rejected, exactly once", res, files=len(on_disk), indexed=len(idx),
          rejected=len(rej), reasons=dict(Counter(r.reason for r in rej)))
    check(rehash == 0, "B1 image_id = adapter id of the file bytes", res, mismatches=rehash)

    # ------------------------------------------------------------ B2
    sp = load_splits(w / "splits.json")
    rec_src = {r.record_id: r.source for r in idx}
    check(set(sp.records) == set(rec_src), "B2 every indexed record assigned exactly once", res,
          records=len(sp.records))
    check(B2.assign(rec_src, sp.seed) == sp.records, "B2 deterministic from seed and records", res)
    listing = json.loads((root / "_fetch" / "files.json").read_text())["files"]
    full = {n.split("/")[1]: {"D0": "ptbxl", "D1": "emory"}[n[:2]] for n, _ in listing if n[:2] in ("D0", "D1")}
    fa = B2.assign(full, 17)
    counts = {src: dict(Counter(s for r, s in fa.items() if full[r] == src)) for src in ("ptbxl", "emory")}
    ok_full = all(abs(c["test"] / sum(c.values()) - 0.15) < 0.001 and abs(c["calib"] / sum(c.values()) - 0.15) < 0.001
                  for c in counts.values())
    check(ok_full, "B2 70/15/15 by source on the full 1,977-record listing", res, counts=counts)
    rep["split_counts_sample"] = {f"{a}/{b}": n for (a, b), n in Counter((rec_src[r], s) for r, s in
                                                                          sp.records.items()).items()}

    # ------------------------------------------------------------ B3
    cache = w / "cache"
    led = [json.loads(x) for x in (cache / "ledger.jsonl").read_text().splitlines() if x.strip()]
    imgs = [x for x in led if x["kind"] == "image"]
    runs = [x for x in led if x["kind"] == "run"]
    worker_done = Counter(x["image_id"] for x in imgs if x["by"] == "worker")
    twice = {k: v for k, v in worker_done.items() if v > 1}
    states = {}
    for r in idx:
        d = cache / r.image_id
        if (d / "meta.json").exists():
            states[r.image_id] = "done"
        elif (d / "failure.json").exists():
            states[r.image_id] = "failed:" + load_image_failure(d / "failure.json").reason
    check(len(states) == len(idx), "B3 every indexed image has a complete cache entry", res,
          states=dict(Counter(v.split(":")[0] for v in states.values())),
          failures=dict(Counter(v for v in states.values() if v != "done")))
    check(not twice, "B3 zero rework: no image digitized twice by a worker", res, runs=len(runs),
          twice=twice, recovered=sum(x["by"] == "recovery" for x in imgs))
    first_run = [x for x in imgs if x["run"] == runs[0]["run_id"] and x["seconds"] is not None]
    starts = sorted((x["t"] - x["seconds"], PRIORITY.index(x["split"])) for x in first_run)
    inversions = sum(1 for i in range(1, len(starts)) if starts[i][1] < starts[i - 1][1] - 0)
    check(inversions == 0, "B3 priority order test, calib, val, train", res, inversions=inversions)
    secs = [x["seconds"] for x in imgs if x["by"] == "worker" and x["seconds"]]
    by_run = {}
    for rn in runs:
        xs = [x for x in imgs if x["run"] == rn["run_id"] and x["by"] == "worker"]
        if len(xs) > 1:
            span = max(x["t"] for x in xs) - min(x["t"] - x["seconds"] for x in xs)
            by_run[rn["run_id"]] = {"workers": rn["workers"], "images": len(xs), "span_s": round(span, 1),
                                    "images_per_hour": round(len(xs) / span * 3600)}
    rep["throughput"] = {"per_image_s": {"median": float(np.median(secs)), "p90": float(np.percentile(secs, 90)),
                                         "max": float(max(secs))}, "runs": by_run}
    acq = {r.image_id: r.acquisition for r in idx}
    rep["seconds_by_acquisition"] = {k: float(np.median([x["seconds"] for x in imgs if x["by"] == "worker"
                                                         and acq.get(x["image_id"]) == k and x["seconds"]]))
                                     for k in ("scan", "photo", "other")}
    # same digitizer output as plane A on the images both ran
    same, compared = 0, 0
    pa = Path(a.plane_a_cache)
    for r in idx:
        name = Path(r.path).stem
        if (pa / name / "meta.json").exists() and states.get(r.image_id) == "done":
            A, B = load_digitizer_result(pa / name), load_digitizer_result(cache / r.image_id)
            compared += 1
            same += (A.jpeg_bytes() == B.jpeg_bytes() and A.regions == B.regions and all(
                np.array_equal(A.signals[k], B.signals[k], equal_nan=True) for k in A.signals))
    check(same == compared, "B3 engine output identical to plane A's direct adapter run", res, compared=compared,
          identical=same)
    # same output whatever the worker count: a second cache made with --workers 1, if present
    k1 = w / "cache_k1"
    if k1.exists():
        same, compared = 0, 0
        for d in sorted(k1.glob("*/meta.json")):
            A, B = load_digitizer_result(d.parent), load_digitizer_result(cache / d.parent.name)
            compared += 1
            same += (A.jpeg_bytes() == B.jpeg_bytes() and A.regions == B.regions and all(
                np.array_equal(A.signals[k], B.signals[k], equal_nan=True) for k in A.signals))
        check(same == compared > 0, "B3 output identical with 1 worker and with 2 workers", res, compared=compared,
              identical=same)

    # ------------------------------------------------------------ B4
    labels = load_labels(w / "labels.parquet")
    diags = {(d.image_id, d.region_id): d for d in load_label_diag(w / "label_diagnostics.parquet")}
    per_img = Counter(r.image_id for r in labels)
    want = {i: (len(load_digitizer_result(cache / i).regions) if s == "done" else 16) for i, s in states.items()}
    partial = {by_path: n for i, n in want.items() if n != 16 for by_path in [next(r.path for r in idx
                                                                                  if r.image_id == i)]}
    check(per_img == Counter(want), "B4 one row per region of every digitized image (16 per failed image)", res,
          rows=len(labels), partial_layouts=partial)
    std_rows = [r for r in labels if not (r.reason or "").startswith(("image_failed", "non_standard"))]
    share = sum(r.label_status == "ok" for r in std_rows) / max(len(std_rows), 1)
    check(share >= 0.95, "B4 >= 95 % of standard-layout regions labelled", res, share=share,
          reasons=dict(Counter(r.reason for r in labels if r.reason)))
    prov = read_provenance(w / "labels.parquet")
    check(prov.split_hash == sp.hash, "B4 label table carries the split hash", res)
    # against the independent plane A oracle (regions without gaps: the oracle skips NaN samples)
    truth_cache: dict = {}
    diffs = []
    by_id = {r.image_id: r for r in idx}
    for r in labels:
        if r.label_status != "ok" or diags[(r.image_id, r.region_id)].gap_fraction > 0:
            continue
        if len(diffs) >= 600:
            break
        ir_ = by_id[r.image_id]
        if ir_.record_id not in truth_cache:
            truth_cache[ir_.record_id] = load_truth(root / ir_.truth_path).signals
        res_ = load_digitizer_result(cache / r.image_id)
        sl = window_slice(r.region_id)
        x = truth_cache[ir_.record_id][region_lead(r.region_id)]
        lo, hi = max(0, sl.start - 20), min(len(x), sl.stop + 20)
        xh = np.full(hi - lo, np.nan)
        xh[sl.start - lo:sl.stop - lo] = res_.signals[region_signal_key(r.region_id)][sl]
        e, d = oracle(xh, x[lo:hi])
        diffs.append(abs(e - r.error_mv))
    check(max(diffs) < 1e-9, "B4 labels equal the independent oracle (gap-free regions)", res, compared=len(diffs),
          max_abs_diff=max(diffs))
    summ = json.loads((w / "labels_summary.json").read_text())
    rep["label_summary"] = summ

    # ------------------------------------------------------------ B5
    ok_by_split = Counter(r.split for r in labels if r.label_status == "ok")
    rng = np.random.default_rng(0)
    shard_rep = {}
    all_ok = True
    exact = 0
    tested = 0
    for s in ("test", "calib", "val", "train"):
        d = w / "shards" / s
        man = load_shard_manifest(d / "manifest.json", verify_files=True)
        rows = pq.read_table(d / "samples.parquet").to_pylist()
        all_ok &= man.n_samples == ok_by_split[s] == len(rows)
        all_ok &= man.provenance.split_hash == sp.hash and man.provenance.renderer_version == RENDERER_VERSION
        for row in [rows[i] for i in rng.choice(len(rows), min(15, len(rows)), replace=False)] if rows else []:
            want = codec.canonical(render(load_digitizer_result(cache / row["image_id"]), row["region_id"]).tensor)
            exact += np.array_equal(read_sample(d, row), want)
            tested += 1
        t = time.perf_counter()
        n = 0
        for sh in man.shards:
            for _ in iter_shard(d / sh.name):
                n += 1
        dt = time.perf_counter() - t
        nbytes = sum(x.n_bytes for x in man.shards)
        shard_rep[s] = {"samples": man.n_samples, "shards": len(man.shards), "MB": round(nbytes / 1e6, 1),
                        "kB_per_sample": round(nbytes / max(man.n_samples, 1) / 1e3, 1),
                        "stream_decode_per_s_1core": round(n / dt, 1) if dt else None, "skipped": len(man.skipped)}
    check(all_ok, "B5 manifests valid, hashes verified, one sample per ok label", res, shards=shard_rep)
    check(exact == tested, "B5 stored samples decode to the canonical render exactly", res, tested=tested,
          exact=exact)
    rep["shards"] = shard_rep

    rep["checks"] = res
    rep["all_pass"] = all(v["pass"] for v in res.values())
    (w / "plane_b_report.json").write_text(json.dumps(rep, indent=1, default=str))
    examples(labels, diags, by_id, root, cache, w / "label_examples.jpg")
    print("ALL PASS" if rep["all_pass"] else "SOME CHECKS FAILED", "->", w / "plane_b_report.json")


def _pts(res, reg, li, t, v):  # type: ignore[no-untyped-def]
    """Input-pixel polyline of signal v through the result's own time/voltage mapping."""
    xs = (reg.x_at_t0 + (t - reg.t0) * res.mm_per_s * res.px_per_mm[0] - li.crop_box[0]) * li.scale[0]
    ys = (reg.baseline_row - v * res.mm_per_mv * res.px_per_mm[1] - li.crop_box[1]) * li.scale[1]
    m = np.isfinite(ys)
    return np.stack([xs[m], ys[m]], 1).astype(np.int32).reshape(-1, 1, 2)


def examples(labels, diags, by_id, root, cache, out, n=12):  # type: ignore[no-untyped-def]
    """Regions at evenly spaced error quantiles: crop with digitized trace (blue) and truth (green)."""
    ok = sorted((r for r in labels if r.label_status == "ok"), key=lambda r: r.error_mv)
    pick = [ok[int(q * (len(ok) - 1))] for q in np.linspace(0.02, 1.0, n)]
    tiles = []
    truth_cache: dict = {}
    for r in pick:
        res = load_digitizer_result(cache / r.image_id)
        reg = res.region(r.region_id)
        li = render(res, r.region_id)
        img = np.ascontiguousarray(li.tensor[:3].transpose(1, 2, 0)[..., ::-1])
        img = (0.6 * img + 0.4 * 255).astype(np.uint8)
        ir = by_id[r.image_id]
        if ir.record_id not in truth_cache:
            truth_cache[ir.record_id] = load_truth(root / ir.truth_path).signals
        x = truth_cache[ir.record_id][r.lead]
        sl = window_slice(r.region_id)
        d = int(round(r.best_shift_ms / 2))
        t = np.arange(sl.start, sl.stop) / res.fs
        tv = x[np.clip(np.arange(sl.start, sl.stop) + d, 0, len(x) - 1)] + r.offset_mv
        cv2.polylines(img, [_pts(res, reg, li, t, tv)], False, (40, 170, 40), 2, cv2.LINE_AA)
        cv2.polylines(img, [_pts(res, reg, li, t, res.signals[region_signal_key(r.region_id)][sl])], False,
                      (200, 60, 20), 1, cv2.LINE_AA)
        img = cv2.resize(img, (512, 256), interpolation=cv2.INTER_AREA)
        cv2.putText(img, f"{ir.group}/{ir.variant} {r.region_id} e={r.error_mv:.3f} mV "
                         f"shift={r.best_shift_ms:.0f}ms gain={r.gain:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 220), 1)
        tiles.append(img)
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("label examples ->", out)


if __name__ == "__main__":
    main()
