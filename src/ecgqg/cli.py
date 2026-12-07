"""`ecgqg` command line. One subcommand per service (design contract, section 10).

Plane A (shared core) is a library with no subcommand of its own. One diagnostic
subcommand, `digitize-one`, runs the adapter and renderer on one image. The other
subcommands belong to later planes and say so until they are built.
"""

from __future__ import annotations

import argparse
import json
import sys

PLANNED = {
    "index": "B1", "split": "B2", "digitize-all": "B3", "labels": "B4", "shards": "B5",
    "train": "C1", "score": "C2", "calibrate": "C3", "bundle": "C4",
    "run": "D1", "baselines": "E1", "evaluate": "E2",
}


def _digitize_one(args: argparse.Namespace) -> int:
    from ecgqg.contracts import save_digitizer_result, save_image_failure
    from ecgqg.core.adapter import DigitizerAdapter, load_image
    from ecgqg.core.renderer import render_all

    img = load_image(args.image)
    if not hasattr(img, "rgb"):
        print(json.dumps(img.model_dump()))
        return 1
    res = DigitizerAdapter(device=args.device).digitize(img)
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
                      "derived_fields": res.derived_fields}))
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ecgqg")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("digitize-one", help="diagnostic: run the adapter and renderer on one image")
    d.add_argument("image")
    d.add_argument("--device", default="cpu")
    d.add_argument("--out", help="write the digitizer result (cache format) to this directory")
    f = sub.add_parser("fetch-dataset", help="download ECG-Image-Database from Kaggle (runs before B1)")
    f.add_argument("mode", choices=["list", "probe", "sample", "all"])
    f.add_argument("--out", default="data/ecg-image-database")
    f.add_argument("--records", type=int, default=6, help="sample mode: number of records")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--per-file", action="store_true", help="all mode: per-file downloads instead of the archive")
    f.add_argument("--refresh", action="store_true", help="re-list the files even if an index is stored")
    for name, sid in PLANNED.items():
        sub.add_parser(name, help=f"service {sid} (not built yet)")
    args = ap.parse_args(argv)
    if args.cmd == "digitize-one":
        return _digitize_one(args)
    if args.cmd == "fetch-dataset":
        return _fetch_dataset(args)
    print(f"ecgqg {args.cmd}: service {PLANNED[args.cmd]} is not built yet (plane A only).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
