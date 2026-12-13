"""`ecgqg` command line. One subcommand per service (design contract, section 10).

Plane A (shared core) is a library with no subcommand of its own; `digitize-one` is a
diagnostic that runs the adapter and renderer on one image. Plane B (build plane) has
index, split, digitize-all, labels and shards. The other subcommands belong to later
planes and say so until they are built.
"""

from __future__ import annotations

import argparse
import json
import sys

PLANNED: dict[str, str] = {}


def _digitize_one(args: argparse.Namespace) -> int:
    from ecgqg.contracts import save_digitizer_result, save_image_failure
    from ecgqg.core.adapter import DigitizerAdapter, load_image
    from ecgqg.core.renderer import render_all

    img = load_image(args.image)
    if not hasattr(img, "rgb"):
        print(json.dumps(img.model_dump()))
        return 1
    adapter = DigitizerAdapter(device=args.device, placement=args.placement)
    res = adapter.digitize(img)
    if not hasattr(res, "regions"):
        if args.out:
            save_image_failure(res, f"{args.out}/failure.json")
        print(json.dumps(res.model_dump()))
        return 1
    inputs = render_all(res)
    if args.out:
        save_digitizer_result(res, args.out)
    print(json.dumps({"image_id": res.image_id, "layout_id": res.layout_id, "regions": len(res.regions),
                      "px_per_mm": res.px_per_mm, "mm_per_s": round(res.mm_per_s, 3),
                      "mm_per_mv": round(res.mm_per_mv, 3), "lead_inputs": len(inputs),
                      "derived_fields": res.derived_fields, **adapter.last_info}))
    return 0


def _fetch_dataset(args: argparse.Namespace) -> int:
    from pathlib import Path

    from ecgqg.build import fetch as F

    client = F.KaggleClient.from_env()
    out = Path(args.out)
    meta, files = F.load_or_list(client, out, refresh=args.refresh)
    total = sum(s for _, s in files)
    print(f"{meta['ref']} v{meta['currentVersionNumber']}: {len(files)} files, {total / 1e9:.2f} GB")
    if args.mode == "list":
        return 0
    if args.mode == "probe":
        info = F.KaggleClient.download(client, None, out / "_fetch" / "probe.zip", max_bytes=1 << 16)
        print(json.dumps({k: (v.hex() if isinstance(v, bytes) else v) for k, v in info.items()}))
        return 0
    if args.mode == "sample":
        plan = F.plan_sample(files, args.records, seed=args.seed)
    elif args.per_file:
        plan = files
    else:
        print("downloading the dataset archive (resumable) ...")
        F.fetch_archive(client, out)
        return 0
    print(f"downloading {len(plan)} files, {sum(s for _, s in plan) / 1e6:.1f} MB")
    F.fetch_files(client, out, plan)
    return 0


# ------------------------------------------------------------------ plane B
def _index(a: argparse.Namespace) -> int:
    from ecgqg.build import index

    return index.run(a.dataset, a.out, a.variants, a.workers, a.force)


def _split(a: argparse.Namespace) -> int:
    from ecgqg.build import split

    return split.run(a.index, a.out, a.seed, a.train_only, a.force)


def _digitize_all(a: argparse.Namespace) -> int:
    from ecgqg.build import engine

    return engine.run(a.index, a.splits, a.cache, a.workers, a.device, a.dataset, a.timeout, a.grace, a.gpu_slots,
                      a.only, a.max_train_images, a.limit, a.retry_failed, a.force, a.adapter, a.placement)


def _labels(a: argparse.Namespace) -> int:
    from ecgqg.build import labels

    return labels.run(a.cache, a.index, a.splits, a.out, a.workers, a.force)


def _shards(a: argparse.Namespace) -> int:
    from ecgqg.build import shards

    return shards.run(a.split, a.labels, a.splits, a.cache, a.out, a.shard_mb, a.workers, a.force)


def _train(a: argparse.Namespace) -> int:
    from ecgqg.learn import train

    return train.run(a.config, a.seed, a.out, a.machine, a.shards)


def _baselines(a: argparse.Namespace) -> int:
    from ecgqg.eval import baselines

    return baselines.run(a.labels, a.cache, a.out, tuple(a.splits.split(",")), a.workers, a.force)


def _score(a: argparse.Namespace) -> int:
    from ecgqg.learn import score

    return score.run(a.runs, a.split, a.out, a.shards, a.machine, a.model_id, a.batch, a.workers, a.force)


def _calibrate(a: argparse.Namespace) -> int:
    from ecgqg.learn import calibrate

    return calibrate.run(a.pred, a.labels, a.splits, a.out, a.grid, a.units)


def _bundle(a: argparse.Namespace) -> int:
    from ecgqg.learn import bundle

    return bundle.run(a.runs, a.calibration, a.out, a.digitizer_device, a.digitizer_placement, a.version,
                      a.timeout, a.operating_point)


def _bundle_convert(a: argparse.Namespace) -> int:
    from ecgqg.learn import bundle

    return bundle.convert(a.src, a.out, a.version)


def _run(a: argparse.Namespace) -> int:
    from ecgqg.runtime import runner

    return runner.run(a.input, a.output, a.bundle, a.operating_point, a.overwrite, a.allow_uncalibrated, a.machine,
                      a.digitizer_device, a.digitizer_placement)


def _evaluate(a: argparse.Namespace) -> int:
    from ecgqg.eval import evaluate

    return evaluate.run(a.pred, a.labels, a.calibration, a.out, model=a.model, diagnostics=a.diagnostics,
                        cache=a.cache, index=a.index, runtime_out=a.runtime_out, ledger=a.ledger)


BUILD = {"index": _index, "split": _split, "digitize-all": _digitize_all, "labels": _labels, "shards": _shards,
         "train": _train, "score": _score, "calibrate": _calibrate, "bundle": _bundle,
         "bundle-convert": _bundle_convert, "baselines": _baselines,
         "run": _run, "evaluate": _evaluate}


def _build_parsers(sub) -> None:  # type: ignore[no-untyped-def]
    p = sub.add_parser("index", help="B1: index every dataset image, or reject it with a reason")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True, help="index.parquet; rejects and report are written beside it")
    p.add_argument("--variants", help="variant table (default configs/variants.yaml)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("split", help="B2: assign records to train/val/calib/test")
    p.add_argument("--index", required=True)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", required=True)
    p.add_argument("--train-only", help="file of record ids that may only go to train")
    p.add_argument("--force", action="store_true", help="replace an existing, different split")

    p = sub.add_parser("digitize-all", help="B3: digitize every indexed image into the cache")
    p.add_argument("--index", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    p.add_argument("--placement", default="auto", choices=["auto", "gpu", "hybrid"],
                   help="gpu: whole digitizer on the device; hybrid: U-Nets on the device, geometry on the CPU; "
                        "auto: hybrid on mps, gpu on cuda (ADR-033)")
    p.add_argument("--dataset", help="dataset root (default: the one recorded by ecgqg index)")
    p.add_argument("--timeout", type=float, default=60.0, help="adapter timeout per image, seconds")
    p.add_argument("--grace", type=float, default=30.0, help="supervisor hard kill after timeout + grace")
    p.add_argument("--gpu-slots", type=int, help="workers allowed in the U-Nets at once (default 1 on a GPU)")
    p.add_argument("--only", help="comma-separated splits to process (default all, in priority order)")
    p.add_argument("--max-train-images", type=int)
    p.add_argument("--limit", type=int, help="digitize at most this many images in this run")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--force", action="store_true", help="allow a cache made on another device class")
    p.add_argument("--adapter", default="ecgqg.core.adapter:DigitizerAdapter", help=argparse.SUPPRESS)

    p = sub.add_parser("labels", help="B4: training targets for every lead region")
    p.add_argument("--cache", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("shards", help="B5: render and pack labelled regions into shards")
    p.add_argument("--split", required=True, choices=["train", "val", "calib", "test", "all"])
    p.add_argument("--labels", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shard-mb", type=float, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true")

    # C1: flags choose files and a seed only; every setting is in the two config files (section 10)
    p = sub.add_parser("train", help="C1: train one ensemble member (resumes an interrupted run)")
    p.add_argument("--config", required=True, help="model config (results), e.g. configs/model.yaml")
    p.add_argument("--machine", help="machine config (speed only); default configs/machine/{cuda,mps,cpu}.yaml "
                                     "by what this computer has")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True, help="run directory, e.g. runs/ens_v1/seed0")
    p.add_argument("--shards", help="shard root (default: data.shards in the model config)")

    p = sub.add_parser("score", help="C2: an ensemble's (or ablation's) prediction table for one split")
    p.add_argument("--runs", nargs="+", required=True, help="run directories (or model.pt files), one per member")
    p.add_argument("--split", required=True, choices=["train", "val", "calib", "test"])
    p.add_argument("--out", required=True, help="prediction table, e.g. predictions/calib_ens_v1.parquet")
    p.add_argument("--shards", help="shard root (default: data.shards in the first member's config)")
    p.add_argument("--machine", help="machine config (precision, batch, workers); default by what this computer has")
    p.add_argument("--model-id", help="name in the table (default: the runs' parent directory, e.g. ens_v1)")
    p.add_argument("--batch", type=int, help="batch size (default: eval_batch in the machine config)")
    p.add_argument("--workers", type=int, help="loader workers (default: loader_workers in the machine config)")
    p.add_argument("--force", action="store_true", help="recompute even if the table is up to date")

    p = sub.add_parser("calibrate", help="C3: accept thresholds and the error-bound factor per operating point")
    p.add_argument("--pred", required=True, help="the calibration split's prediction table (from ecgqg score)")
    p.add_argument("--labels", required=True)
    p.add_argument("--splits", required=True, help="split file; the predictions and labels must carry its hash")
    p.add_argument("--grid", help="operating points (default configs/operating_points.yaml)")
    p.add_argument("--out", required=True, help="calibration.json; its report is written beside it")
    p.add_argument("--units", default="regions", choices=["regions", "strict"],
                   help="regions: every labelled region; strict: one region per record (section 7.1)")

    p = sub.add_parser("bundle", help="C4: package members, calibration and runtime settings for the runner")
    p.add_argument("--runs", nargs="+", required=True, help="the members' run directories (or model.pt files)")
    p.add_argument("--calibration", required=True, help="calibration.json, with its report beside it")
    p.add_argument("--out", required=True, help="new bundle directory, e.g. bundles/v1-cuda (never overwritten)")
    p.add_argument("--digitizer-device", required=True, choices=["cpu", "mps", "cuda"],
                   help="the device that digitized the calibration pages")
    p.add_argument("--digitizer-placement", default="auto", choices=["auto", "gpu", "hybrid"],
                   help="the placement used for them (auto: hybrid on mps, gpu on cuda)")
    p.add_argument("--version", help="bundle version (default: the --out directory's name)")
    p.add_argument("--timeout", type=float, default=60.0, help="digitizer time limit per image for the runner, s")
    p.add_argument("--operating-point", default="headline", help="the runner's default operating point")

    p = sub.add_parser("bundle-convert", help="C4: rewrite a schema 1.0 bundle (.pt members) as 1.1 (safetensors)")
    p.add_argument("--src", required=True, help="the schema 1.0 bundle")
    p.add_argument("--out", required=True, help="new bundle directory (never overwritten)")
    p.add_argument("--version", help="bundle version (default: the --out directory's name)")


def _runtime_parsers(sub) -> None:  # type: ignore[no-untyped-def]
    p = sub.add_parser("run", help="D1: digitize, inspect, gate and repair every image of a folder")
    p.add_argument("--input", required=True, help="folder of ECG images (JPEG, PNG, TIFF), searched recursively")
    p.add_argument("--output", required=True, help="output folder: one package per image and the run report")
    p.add_argument("--bundle", required=True, help="release bundle, e.g. bundles/v1-cuda")
    p.add_argument("--operating-point", help="operating point (default: the bundle's, normally headline)")
    p.add_argument("--overwrite", action="store_true", help="reprocess images that already have a package")
    p.add_argument("--allow-uncalibrated", action="store_true",
                   help="run on a machine the bundle was not calibrated for (no false-accept guarantee)")
    p.add_argument("--machine", help="machine config for the inspector; default by what this computer has")
    p.add_argument("--digitizer-device", choices=["cpu", "mps", "cuda"],
                   help="digitizer device (default: the inspector's)")
    p.add_argument("--digitizer-placement", default="auto", choices=["auto", "gpu", "hybrid"])


def _eval_parsers(sub) -> None:  # type: ignore[no-untyped-def]
    p = sub.add_parser("baselines", help="E1: both baselines' scores in the prediction format")
    p.add_argument("--labels", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True, help="predictions directory")
    p.add_argument("--splits", default="val,calib,test", help="comma-separated splits to score")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true", help="recompute the features even if up to date")

    p = sub.add_parser("evaluate", help="E2: every metric, table and figure from the test split")
    p.add_argument("--pred", nargs="+", required=True, help="directories; every test_*.parquet in them is read")
    p.add_argument("--labels", required=True, help="label table; only its test rows are used")
    p.add_argument("--calibration", nargs="+", required=True, help="calibration.json per calibrated scorer")
    p.add_argument("--out", required=True, help="results directory")
    p.add_argument("--model", help="the scorer the guarantee is about (default: the first calibration's)")
    p.add_argument("--diagnostics", help="label_diagnostics.parquet (default: beside --labels, if present)")
    p.add_argument("--cache", help="digitizer cache: repair, example overlays, consistency (needs --index)")
    p.add_argument("--index", help="index whose stamp names the dataset root holding the test truth")
    p.add_argument("--runtime-out", nargs="*", default=[], help="ecgqg run output folders of test pages")
    p.add_argument("--ledger", help="digitizer ledger for timings (default: <cache>/ledger.jsonl)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecgqg")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("digitize-one", help="diagnostic: run the adapter and renderer on one image")
    d.add_argument("image")
    d.add_argument("--device", default="cpu")
    d.add_argument("--placement", default="auto", choices=["auto", "gpu", "hybrid"])
    d.add_argument("--out", help="write the digitizer result (cache format) to this directory")
    f = sub.add_parser("fetch-dataset", help="download ECG-Image-Database from Kaggle (runs before B1)")
    f.add_argument("mode", choices=["list", "probe", "sample", "all"])
    f.add_argument("--out", default="data/ecg-image-database")
    f.add_argument("--records", type=int, default=6, help="sample mode: number of records")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--per-file", action="store_true", help="all mode: per-file downloads instead of the archive")
    f.add_argument("--refresh", action="store_true", help="re-list the files even if an index is stored")
    _build_parsers(sub)
    _runtime_parsers(sub)
    _eval_parsers(sub)
    for name, sid in PLANNED.items():
        sub.add_parser(name, help=f"service {sid} (not built yet)")
    args = ap.parse_args(argv)
    if args.cmd == "digitize-one":
        return _digitize_one(args)
    if args.cmd == "fetch-dataset":
        return _fetch_dataset(args)
    if args.cmd in BUILD:
        return BUILD[args.cmd](args)
    print(f"ecgqg {args.cmd}: service {PLANNED[args.cmd]} is not built yet (planes A to D and E1 only).",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
