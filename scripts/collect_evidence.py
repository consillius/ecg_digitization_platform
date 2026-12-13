"""Copy the run evidence that git should carry from data/ and logs/ into evidence/.

Everything under data/ and logs/ is ignored by git: datasets, caches, shards and model weights
are too large or can be rebuilt. What a reader of the repository needs to see is smaller:
example inputs and outputs of a run, the run reports, the evaluation, the training curves and
provenance, the bundle metadata (without weights) and the telemetry logs. This script selects
those files, removes machine-specific paths, shrinks the big overlay images to JPEG, and writes
evidence/SHA256SUMS. Re-running it rebuilds evidence/ from scratch.

    .venv/bin/python scripts/collect_evidence.py [--root .] [--out evidence]
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from pathlib import Path

from PIL import Image

# Machine-specific prefixes are replaced so the files read the same on any checkout. Host names
# and other private words are listed, one per line, in the git-ignored file .evidence-scrub; each
# becomes "build-host".
SCRUB = [
    (re.compile(r"/Users/[^/\s\"']+/Documents/[^/\s\"']+/?"), ""),
    (re.compile(r"/srv/[^/\s\"']+/?"), ""),
    (re.compile(r"/Users/[^/\s\"']+"), "~"),
    (re.compile(r"/home/[^/\s\"']+"), "~"),
]
PRIVATE_WORDS = Path(__file__).resolve().parents[1] / ".evidence-scrub"
if PRIVATE_WORDS.exists():
    SCRUB += [(re.compile(rf"\b{re.escape(w.strip())}\b"), "build-host")
              for w in PRIVATE_WORDS.read_text().splitlines() if w.strip() and not w.startswith("#")]
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".yaml", ".yml", ".csv", ".log", ".txt", ".hea"}
MAX_IMAGE_SIDE = 2000  # px; overlays and example figures above this are resized to JPEG

# Runtime example (inputs in demo/inputs): three processed pages (one with flags on a rotated photo, one clean scan,
# one photo with flags) and the two rejected inputs.
RUNTIME_PAGES = {
    "photos__D1_000121_06": "photos/D1_000121_06.jpeg",
    "photos__D1_000800_06": "photos/D1_000800_06.jpeg",
    "scans__D1_000861_04": "scans/D1_000861_04.jpeg",
}
RUNTIME_REJECTED = ["D1_000121_01.pdf", "thumbnail_small.jpg"]
TRAIN_FILES = ["config.yaml", "provenance.json", "status.json", "metrics_epochs.csv", "metrics_steps.csv"]
BUNDLE_FILES = ["manifest.json", "runtime.yaml", "calibration.json", "calibration.report.json"]


def scrub(text: str) -> str:
    for pattern, repl in SCRUB:
        text = pattern.sub(repl, text)
    return text


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in TEXT_SUFFIXES:
        dst.write_text(scrub(src.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    else:
        shutil.copyfile(src, dst)


def copy_image(src: Path, dst_dir: Path) -> None:
    """Copy an image; one larger than MAX_IMAGE_SIDE becomes a resized JPEG of the same stem."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        if max(im.size) <= MAX_IMAGE_SIDE:
            shutil.copyfile(src, dst_dir / src.name)
            return
        im = im.convert("RGB")
        im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        im.save(dst_dir / f"{src.stem}.jpg", quality=85, optimize=True)


def copy_tree(src: Path, dst: Path, pattern: str = "*") -> None:
    for f in sorted(src.glob(pattern)):
        if f.is_file():
            copy(f, dst / f.name)


def need(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"missing source: {path}")
    return path


def collect_runtime(root: Path, out: Path) -> None:
    demo = need(root / "data/runtime_demo")
    rt = out / "runtime"
    for name in [*RUNTIME_PAGES.values(), *RUNTIME_REJECTED]:    # the inputs themselves are in demo/inputs
        need(root / "demo" / "inputs" / name)
    copy(need(demo / "e2e_check.json"), rt / "e2e_check.json")
    demo_run = root / "data" / "demo_out" / "v1.1-mps"            # `make demo` with the converted bundle
    for name in ["run_report.md", "run_report.json", "run_info.json"]:
        copy(need(demo_run / name), rt / "demo_v1.1-mps" / name)
    for run_dir, label in [("out_mps", "calibrated_v1-mps"), ("out", "uncalibrated_v1-cuda_on_mac")]:
        src = need(demo / run_dir)
        for name in ["run_report.md", "run_report.json", "run_info.json"]:
            copy(need(src / name), rt / label / name)
        if label.startswith("calibrated"):
            for pkg in [*RUNTIME_PAGES, *(Path(n).stem for n in RUNTIME_REJECTED)]:
                for f in sorted(need(src / pkg).iterdir()):
                    if f.suffix == ".png":
                        copy_image(f, rt / label / pkg)
                    else:
                        copy(f, rt / label / pkg / f.name)


def collect_evaluation(root: Path, out: Path) -> None:
    res = need(root / "data/eval/results")
    ev = out / "evaluation"
    for name in ["report.md", "metrics.json", "digest.txt"]:
        copy(need(res / name), ev / name)
    copy_tree(need(res / "tables"), ev / "tables", "*.csv")
    for f in sorted(need(res / "figures").glob("*.png")):
        copy_image(f, ev / "figures")
    copy_tree(need(root / "data/eval/calibration"), ev / "calibration", "*.json")


def collect_training(root: Path, out: Path) -> None:
    runs = need(root / "data/rtx/runs")
    for run in sorted(p for p in runs.glob("*/seed*") if p.is_dir()):
        for name in TRAIN_FILES:
            if (run / name).exists():
                copy(run / name, out / "training" / run.parent.name / run.name / name)


def collect_bundles(root: Path, out: Path) -> None:
    for b in sorted(need(root / "data/bundles").iterdir()):
        if b.is_dir():
            for name in BUNDLE_FILES:
                copy(need(b / name), out / "bundles" / b.name / name)


def collect_telemetry(root: Path, out: Path) -> None:
    tel = out / "telemetry"
    copy_tree(need(root / "data/rtx/logs/sessions"), tel / "rtx5090/sessions", "*.log")
    for svc in ["calibrate", "bundle"]:
        copy_tree(need(root / f"data/rtx/logs/{svc}"), tel / f"rtx5090/{svc}", "*.jsonl")
    copy_tree(need(root / "logs/sessions"), tel / "mac/sessions", "*.log")
    for svc in ["run", "score", "bundle", "evaluate"]:
        copy_tree(need(root / f"logs/{svc}"), tel / f"mac/{svc}", "*.jsonl")


def write_sums(out: Path) -> None:
    lines = []
    for f in sorted(p for p in out.rglob("*") if p.is_file() and p.name not in {"SHA256SUMS", ".DS_Store"}):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out).as_posix()}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="repository root")
    ap.add_argument("--out", default="evidence", help="output folder (README.md files in it are kept)")
    a = ap.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    keep = {p: p.read_text() for p in out.rglob("README.md")} if out.exists() else {}
    for child in out.iterdir() if out.exists() else []:
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    out.mkdir(parents=True, exist_ok=True)
    collect_runtime(root, out)
    collect_evaluation(root, out)
    collect_training(root, out)
    collect_bundles(root, out)
    collect_telemetry(root, out)
    for p, text in keep.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    write_sums(out)
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"evidence: {sum(1 for p in out.rglob('*') if p.is_file())} files, {total / 1e6:.1f} MB in {out}")


if __name__ == "__main__":
    main()
