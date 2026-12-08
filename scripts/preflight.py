"""Preflight for the build-and-train machine (RTX 5090, Linux): everything that can only be
confirmed on that machine, measured before any long job starts. See docs/runbook-rtx5090.md.

    python scripts/preflight.py env                       # minutes; no dataset needed
    python scripts/preflight.py digitizer --index data/build/index.parquet --splits data/build/splits.json
    python scripts/preflight.py train [--shards data/build/shards]

Each stage prints PASS / WARN / FAIL lines, writes data/preflight/<stage>.json, and exits 1 if
anything FAILs. WARN means "works, but read the note". The digitizer and train stages end with
the settings to use (placement, workers, micro-batch), measured rather than guessed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FULL_DATASET_IMAGES = 13770          # D0 + D1 raster images in the Kaggle listing (v2)
NEED_DISK_GB, WARN_DISK_GB = 150, 200
MIN_DRIVER = 580                     # PyTorch's CUDA 13 wheels
PLAN_REGIONS_PER_S = 300             # section 6: minimum training throughput at 384 x 768, bf16


class Report:
    def __init__(self, stage: str) -> None:
        self.stage, self.rows, self.data = stage, [], {}

    def add(self, level: str, check: str, detail: Any = "") -> None:
        self.rows.append({"level": level, "check": check, "detail": detail})
        text = detail if isinstance(detail, str) else json.dumps(detail, default=str)
        print(f"[{level:4}] {check}" + (f"  {text}" if text else ""), flush=True)

    def ok(self, cond: bool, check: str, detail: Any = "", fail: str = "FAIL") -> bool:
        self.add("PASS" if cond else fail, check, detail)
        return cond

    def finish(self) -> int:
        out = ROOT / "data" / "preflight" / f"{self.stage}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        counts = {k: sum(r["level"] == k for r in self.rows) for k in ("PASS", "WARN", "FAIL")}
        out.write_text(json.dumps({"stage": self.stage, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   "host": platform.node(), "counts": counts, "checks": self.rows,
                                   "data": self.data}, indent=2, default=str))
        print(f"\n{self.stage}: {counts['PASS']} pass, {counts['WARN']} warn, {counts['FAIL']} fail -> {out}")
        return 1 if counts["FAIL"] else 0


# ------------------------------------------------------------------ stage: env
def _lock_file() -> Path:
    return ROOT / "requirements" / ("linux-cuda.txt" if sys.platform.startswith("linux") else "macos.txt")


def _pins(path: Path) -> dict[str, str]:
    pins = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", path.read_text(), re.M))
    return {k.lower().replace("_", "-"): v for k, v in pins.items()}


def _ram_gb() -> float | None:
    try:
        if sys.platform.startswith("linux"):
            kb = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1))  # type: ignore[union-attr]
            return kb / 1e6
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1e9
    except Exception:  # noqa: BLE001
        return None


def stage_env(a: argparse.Namespace) -> int:
    r = Report("env")
    linux = sys.platform.startswith("linux")
    r.ok(linux, "operating system is Linux", f"{platform.system()} {platform.release()} {platform.machine()}",
         fail="WARN" if a.allow_non_linux else "FAIL")
    r.ok(platform.machine() in ("x86_64", "AMD64") or not linux, "x86_64 (the Linux lock is for x86_64)",
         platform.machine())
    r.ok(sys.version_info[:2] == (3, 12), "Python 3.12", platform.python_version())
    r.ok(hasattr(signal, "SIGALRM"), "SIGALRM available (per-image digitizer timeout)")
    cores, ram = os.cpu_count() or 0, _ram_gb()
    r.ok(cores >= 8, "CPU cores >= 8 (digitizer geometry, label and shard workers, loader workers)", cores,
         fail="WARN")
    r.ok(ram is None or ram >= 24, "RAM >= 24 GB", f"{ram:.0f} GB" if ram else "unknown", fail="WARN")
    r.data.update(cpu_count=cores, ram_gb=ram)

    # packages: exactly the lock
    lock = _lock_file()
    want = _pins(lock)
    have = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in metadata.distributions()}
    wrong = {k: (v, have.get(k)) for k, v in want.items() if have.get(k) != v}
    r.ok(not wrong, f"installed packages match {lock.relative_to(ROOT)}", wrong or f"{len(want)} pinned")
    for mod, needed in (("torch", True), ("torchvision", True), ("timm", True), ("cv2", True), ("pyarrow", True),
                        ("tensorboard", False), ("lightgbm", False)):
        try:
            __import__(mod)
            r.add("PASS", f"import {mod}")
        except Exception as exc:  # noqa: BLE001
            note = "" if needed else " (needed later for E1/C3, not for build or training)"
            r.add("FAIL" if needed else "WARN", f"import {mod}{note}", f"{type(exc).__name__}: {str(exc)[:160]}")

    # GPU
    import torch

    r.data["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda}
    if not r.ok(torch.cuda.is_available(), "CUDA available to PyTorch", f"torch {torch.__version__}, "
                f"built for CUDA {torch.version.cuda}", fail="WARN" if a.allow_non_linux else "FAIL"):
        return _env_rest(r, a)
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    cap = torch.cuda.get_device_capability(dev)
    arch = f"sm_{cap[0]}{cap[1]}"
    r.data["gpu"] = {"name": props.name, "memory_gb": props.total_memory / 1e9, "capability": arch,
                     "arch_list": torch.cuda.get_arch_list(), "count": torch.cuda.device_count()}
    r.ok("5090" in props.name, "GPU is an RTX 5090", props.name, fail="WARN")
    r.ok(props.total_memory / 1e9 >= 30, "GPU memory >= 30 GB", f"{props.total_memory / 1e9:.1f} GB", fail="WARN")
    r.ok(arch in torch.cuda.get_arch_list(), f"this PyTorch build has kernels for the GPU ({arch})",
         torch.cuda.get_arch_list())
    try:
        drv = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                      text=True).strip().splitlines()[0]
        r.ok(int(drv.split(".")[0]) >= MIN_DRIVER, f"NVIDIA driver >= {MIN_DRIVER} (CUDA 13 wheels)", drv)
    except Exception as exc:  # noqa: BLE001
        r.add("WARN", "nvidia-smi driver query", f"{type(exc).__name__}: {exc}")
    # the machine may be shared: other jobs on the GPU slow both and can exhaust its memory
    try:
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                        "--format=csv,noheader"], text=True).strip().splitlines()
        used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                        "--format=csv,noheader"], text=True).strip().splitlines()[0]
        others = [a for a in apps if a.split(",")[0].strip() != str(os.getpid())]
        r.data["gpu_other_processes"] = others
        r.ok(not others, "no other process is using the GPU (shared machine)",
             {"processes": others, "memory_used, utilisation": used}, fail="WARN")
    except Exception as exc:  # noqa: BLE001
        r.add("WARN", "other GPU processes", f"{type(exc).__name__}: {exc}")
    r.ok(torch.cuda.is_bf16_supported(), "bf16 supported")
    try:
        x = torch.randn(8, 6, 128, 256, device=dev)
        conv = torch.nn.Conv2d(6, 32, 3, padding=1).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = conv(x).float().square().mean()
        y.backward()
        torch.cuda.synchronize()
        r.ok(bool(torch.isfinite(y)), "bf16 convolution forward and backward on the GPU")
    except Exception as exc:  # noqa: BLE001
        r.add("FAIL", "bf16 convolution forward and backward on the GPU", f"{type(exc).__name__}: {exc}")
    # float64 vs float32 matmul rate: the digitizer's geometry is float64 (placement, ADR-033)
    rates = {}
    for dt in (torch.float32, torch.float64):
        m = torch.randn(2048, 2048, device=dev, dtype=dt)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            m @ m
        torch.cuda.synchronize()
        rates[str(dt).split(".")[1]] = 10 * 2 * 2048 ** 3 / (time.perf_counter() - t) / 1e12
    r.data["matmul_tflops"] = rates
    r.add("PASS", "matmul TFLOPS (float64 is what the digitizer geometry uses on the GPU)",
          {k: round(v, 2) for k, v in rates.items()})
    return _env_rest(r, a)


def _env_rest(r: Report, a: argparse.Namespace) -> int:
    # digitizer vendored at the pinned commit, weights verified
    try:
        from ecgqg.core.adapter import ADAPTER_VERSION, DIGITIZER_COMMIT, DigitizerAdapter

        DigitizerAdapter._verify_vendor()
        r.add("PASS", "digitizer vendored at the pinned commit, weights sha256 verified",
              f"{DIGITIZER_COMMIT[:12]}, adapter {ADAPTER_VERSION}")
    except Exception as exc:  # noqa: BLE001
        r.add("FAIL", "digitizer vendored and weights verified (run scripts/fetch_digitizer.sh)", str(exc))

    # configs: every model config with the CUDA machine file
    try:
        from ecgqg.learn.config import load_train_config

        names = []
        for mf in sorted((ROOT / "configs").glob("*.yaml")):
            if mf.name == "variants.yaml":
                continue
            c = load_train_config(mf, ROOT / "configs" / "machine" / "cuda.yaml")
            names.append(f"{mf.stem}: {c.micro_batch}x{c.accum_steps}")
        r.add("PASS", "model configs validate with configs/machine/cuda.yaml", names)
    except Exception as exc:  # noqa: BLE001
        r.add("FAIL", "model configs validate with configs/machine/cuda.yaml", str(exc))

    # disk
    work = Path(a.work)
    probe = work if work.exists() else next(p for p in [work, *work.parents] if p.exists())
    free = shutil.disk_usage(probe).free / 1e9
    lvl = "PASS" if free >= WARN_DISK_GB else "WARN" if free >= NEED_DISK_GB else "FAIL"
    r.add(lvl, f"free disk at {probe} >= {WARN_DISK_GB} GB ({NEED_DISK_GB} GB suffice if the dataset archive is "
          f"deleted after extraction: dataset 36, cache 28, shards 41, runs)", f"{free:.0f} GB")

    # pretrained backbone weights (Hugging Face)
    try:
        import timm

        timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=0)
        r.add("PASS", "pretrained ConvNeXt-Tiny weights available (downloaded or cached)")
    except Exception as exc:  # noqa: BLE001
        r.add("FAIL", "pretrained ConvNeXt-Tiny weights available", f"{type(exc).__name__}: {str(exc)[:200]}")

    # dataset access and presence
    try:
        from ecgqg.build.fetch import KaggleClient

        KaggleClient.from_env()                    # reads the environment and .env; no network, nothing printed
        has_token = True
    except Exception:  # noqa: BLE001
        has_token = False
    ds = Path(a.dataset)
    n = sum(1 for p in ds.glob("D[01]/*/*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")) if ds.exists() else 0
    r.data["dataset_images"] = n
    if n >= FULL_DATASET_IMAGES:
        r.add("PASS", "full dataset present (D0 + D1 raster images)", f"{n} at {ds}")
    else:
        r.add("WARN", "full dataset present (D0 + D1 raster images)",
              f"{n} of {FULL_DATASET_IMAGES} at {ds}; run `make fetch-all`" +
              ("" if has_token else " (needs the Kaggle token in .env, which is not in .env yet)"))
    r.ok(has_token or n >= FULL_DATASET_IMAGES, "Kaggle token in .env (needed only to download)", fail="WARN")

    try:
        dirty = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                        text=True).strip()
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        r.ok(not dirty, "code is a clean commit (runs record it as provenance)", head + (" +dirty" if dirty else ""),
             fail="WARN")
    except Exception:  # noqa: BLE001
        r.add("WARN", "git commit of the code", "not a git checkout")
    return r.finish()


# ------------------------------------------------------------------ stage: digitizer
def _sample_jobs(index: Path, splits: Path, dataset: Path | None, n: int) -> list[tuple[str, Path, str]]:
    """n images spread over the variants (scans, prints, photos, monitor photos), test split first."""
    from ecgqg.build.engine import _dataset_root
    from ecgqg.contracts import load_index, load_splits

    rows = load_index(index)
    recs = load_splits(splits).records
    root = dataset or _dataset_root(str(index))
    by_variant: dict[str, list] = {}
    for row in sorted(rows, key=lambda x: (recs.get(x.record_id) != "test", x.image_id)):
        by_variant.setdefault(f"{row.group}/{row.variant}", []).append(row)
    out: list[tuple[str, Path, str]] = []
    while len(out) < n and any(by_variant.values()):
        for key in sorted(by_variant):
            if by_variant[key] and len(out) < n:
                row = by_variant[key].pop(0)
                out.append((row.image_id, root / row.path, key))
    return out


def stage_digitizer(a: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from ecgqg.core.adapter import DigitizerAdapter, load_image

    r = Report("digitizer")
    jobs = _sample_jobs(Path(a.index), Path(a.splits), Path(a.dataset) if a.dataset else None, a.images)
    r.ok(len(jobs) > 0, "sample images found in the index", f"{len(jobs)} images over "
         f"{len({k for _, _, k in jobs})} variants")
    placements = ["gpu", "hybrid"] if a.device.startswith("cuda") else ["auto"]
    results: dict[str, dict[str, Any]] = {}
    for pl in placements:
        t = time.perf_counter()
        ad = DigitizerAdapter(device=a.device, placement=pl, timeout_s=a.timeout)
        load_s = time.perf_counter() - t
        secs, fails, flips, sig, peak = [], {}, 0, {}, 0.0
        for iid, path, _ in jobs:
            img = load_image(path)
            if not hasattr(img, "rgb"):
                fails[iid] = "UNREADABLE"
                continue
            if a.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            res = ad.digitize(img)
            secs.append(time.perf_counter() - t)
            if a.device.startswith("cuda"):
                peak = max(peak, torch.cuda.max_memory_allocated() / 1e9)
            flips += ad.last_info.get("orientation_deg") == 180
            if hasattr(res, "regions"):
                sig[iid] = {k: v for k, v in res.signals.items()}
            else:
                fails[iid] = res.reason
        results[pl] = {"load_s": load_s, "median_s": statistics.median(secs) if secs else None,
                       "p90_s": float(np.percentile(secs, 90)) if secs else None, "failures": fails,
                       "turned_180": flips, "peak_gpu_gb": peak, "signals": sig}
        r.add("PASS" if secs else "FAIL", f"placement {ad.placement} ({ad.device_class})",
              {"median_s": round(results[pl]["median_s"] or 0, 2), "p90_s": round(results[pl]["p90_s"] or 0, 2),
               "failed": len(fails), "of": len(jobs), "turned_180": flips, "peak_gpu_gb": round(peak, 1),
               "load_s": round(load_s, 1)})
    if len(placements) == 2:
        g, h = results["gpu"], results["hybrid"]
        both = set(g["signals"]) & set(h["signals"])
        diffs = []
        for iid in both:
            for k, v in g["signals"][iid].items():
                w = h["signals"][iid][k]
                m = np.isfinite(v) & np.isfinite(w)
                if m.any():
                    diffs.append(float(np.abs(v[m] - w[m]).max()))
        agree = set(g["failures"]) == set(h["failures"])
        r.add("PASS" if agree else "WARN", "both placements fail on the same images",
              {"gpu_only": sorted(set(g["failures"]) - set(h["failures"])),
               "hybrid_only": sorted(set(h["failures"]) - set(g["failures"]))})
        if diffs:
            r.add("PASS", "signal difference between placements, mV (a different device class, not an error)",
                  {"median": round(statistics.median(diffs), 5), "max": round(max(diffs), 5)})
        faster = min(placements, key=lambda p: results[p]["median_s"] or 1e9)
        r.data["recommended_placement"] = faster
        r.add("PASS", "recommended placement (faster; use it for the whole cache)", faster)
    else:
        faster = placements[0]
    for res in results.values():
        res.pop("signals")
    r.data["placements"] = results

    # worker sweep: the real engine, on a throwaway cache
    sweep = {}
    if a.workers:
        from ecgqg.build import engine

        (ROOT / "data" / "preflight").mkdir(parents=True, exist_ok=True)
        for k in [int(v) for v in a.workers.split(",")]:
            tmp = Path(tempfile.mkdtemp(prefix=f"preflight_k{k}_", dir=ROOT / "data" / "preflight"))
            t = time.perf_counter()
            code = engine.run(a.index, a.splits, str(tmp), workers=k, device=a.device, dataset=a.dataset,
                              timeout_s=a.timeout, limit=a.sweep_images, placement=faster, only="test")
            wall = time.perf_counter() - t
            led = [json.loads(ln) for ln in (tmp / "ledger.jsonl").read_text().splitlines()]
            imgs = [x for x in led if x["kind"] == "image" and x.get("by") == "worker"]
            starts = [x for x in led if x["kind"] == "run"]
            per_h = len(imgs) / wall * 3600 if wall > 0 else 0
            sweep[k] = {"exit": code, "images": len(imgs), "wall_s": wall, "images_per_hour": per_h,
                        "failed": sum(x["status"] == "failed" for x in imgs), "runs": len(starts)}
            r.add("PASS" if code == 0 else "FAIL", f"digitize-all with {k} worker(s) on {a.sweep_images} test images",
                  {"images_per_hour": round(per_h), "failed": sweep[k]["failed"],
                   "full_dataset_hours": round(FULL_DATASET_IMAGES / per_h, 1) if per_h else None})
            if not a.keep:
                shutil.rmtree(tmp, ignore_errors=True)
        best = max(sweep, key=lambda k: sweep[k]["images_per_hour"])
        r.data.update(worker_sweep=sweep, recommended_workers=best)
        r.add("PASS", "recommended worker count (includes model loading, so slightly pessimistic)",
              {"workers": best, "full_dataset_hours": round(FULL_DATASET_IMAGES / sweep[best]["images_per_hour"], 1)})
    return r.finish()


# ------------------------------------------------------------------ stage: train
def stage_train(a: argparse.Namespace) -> int:
    from ecgqg.learn.bench import loader_rate, train_step_rate

    r = Report("train")
    _cap_gpu_memory(r, a.headroom_gb)
    model = ROOT / "configs" / a.model
    machine = ROOT / "configs" / "machine" / a.machine
    rows = []
    for micro in [int(v) for v in a.micro.split(",")]:
        for cl in (True, False):
            row = train_step_rate(model, machine, micro=micro, channels_last=cl, steps=a.steps)
            rows.append(row)
            r.add("PASS" if row["oom"] or row.get("finite") else "FAIL",
                  f"training step, micro-batch {micro}, channels_last {cl}",
                  "out of memory" if row["oom"] else {"regions_per_s": round(row["regions_per_s"], 1),
                                                     "peak_gb": round(row["peak_mem_gb"] or 0, 1)})
    ok = [x for x in rows if not x["oom"] and x.get("finite")]
    if ok:
        best = max(ok, key=lambda x: x["regions_per_s"])
        r.data["recommended"] = {"micro_batch": best["micro_batch"], "channels_last": best["channels_last"],
                                 "regions_per_s": best["regions_per_s"]}
        rate = best["regions_per_s"]
        r.ok(rate >= PLAN_REGIONS_PER_S, f"best rate >= the plan's {PLAN_REGIONS_PER_S} regions/s",
             {**r.data["recommended"], "epoch_min": round(150000 / rate / 60, 1),
              "member_h_12_epochs": round(12 * 150000 / rate / 3600, 1)}, fail="WARN")
    r.data["steps"] = rows
    if a.shards:
        lr = loader_rate(model, machine, Path(a.shards), a.loader_regions)
        r.data["loader"] = lr
        need = r.data.get("recommended", {}).get("regions_per_s", PLAN_REGIONS_PER_S)
        r.ok(lr["regions_per_s"] >= 1.2 * need, "shard loader outpaces the GPU by 20 %",
             {"loader_regions_per_s": round(lr["regions_per_s"]), "workers": lr["workers"],
              "gpu_regions_per_s": round(need)}, fail="WARN")
    else:
        r.add("WARN", "shard loader rate", "not measured: pass --shards once shards exist")
    return r.finish()


# ------------------------------------------------------------------ stage: machine (GPU stage 1)
def _gpu_load() -> dict[str, Any]:
    """What else is on the GPU right now: the machine is shared, and other jobs bias every timing."""
    import torch

    out: dict[str, Any] = {}
    try:
        free, total = torch.cuda.mem_get_info()
        out.update(free_gb=round(free / 1e9, 1), total_gb=round(total / 1e9, 1))
        out["smi"] = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                              "--format=csv,noheader"], text=True).strip()
        out["other_processes"] = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True).strip().splitlines()
        out["other_processes"] = [p for p in out["other_processes"] if p.split(",")[0].strip() != str(os.getpid())]
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _golden_inputs(n: int, spec: Any) -> Any:
    """n real model inputs: the renders of the golden pages in tests/golden (repeated if needed)."""
    import numpy as np

    from ecgqg.contracts import load_digitizer_result
    from ecgqg.core.renderer import render_all
    from ecgqg.learn.data import model_input

    xs = [model_input(li.tensor, spec) for p in sorted((ROOT / "tests" / "golden" / "pages").glob("*"))
          for li in render_all(load_digitizer_result(p))]
    return np.stack([xs[i % len(xs)] for i in range(n)])


def _cap_gpu_memory(r: Report, headroom_gb: float) -> dict[str, Any]:
    """On a shared GPU, cap this process below the memory free now, leaving `headroom_gb` for the
    other jobs (an OOM of theirs would be our doing). Returns the GPU load seen."""
    import torch

    if not torch.cuda.is_available():
        return {}
    load = _gpu_load()
    r.data["gpu_load_at_start"] = load
    if headroom_gb >= 0 and load.get("free_gb"):
        cap_gb = max(load["free_gb"] - headroom_gb, 1.0)
        torch.cuda.set_per_process_memory_fraction(min(cap_gb / load["total_gb"], 1.0))
        r.add("PASS", "this process is capped below the free GPU memory", {"cap_gb": round(cap_gb, 1),
              "free_gb": load["free_gb"], "headroom_gb": headroom_gb, "others": load.get("other_processes")})
    return load


def _bf16_vs_fp32(model_cfg: Path, machine_cfg: Path, micro: int, steps: int) -> dict[str, list[float]]:
    """The same training steps (same initial weights, same batch) in fp32 and in bf16 autocast.
    TF32 is off in both, so the difference measured is bf16's alone. Dropout and drop-path are
    switched off: CUDA draws different dropout masks for bf16 and fp32 tensors (3 % loss
    difference on the RTX from the masks alone). The batch is real lead inputs (the golden
    pages' renders) through the configured (pretrained) backbone, as in training."""
    import torch

    from ecgqg.learn.bench import _config
    from ecgqg.learn.device import DeviceProfile
    from ecgqg.learn.model import Inspector, inspector_loss, param_groups

    gen = torch.Generator().manual_seed(0)
    losses: dict[str, list[float]] = {}
    for amp in ("fp32", "bf16"):
        cfg = _config(model_cfg, machine_cfg, {}, {"amp_dtype": amp, "micro_batch": micro, "tf32": False})
        prof = DeviceProfile.from_config(cfg.machine)
        torch.manual_seed(0)
        model = Inspector(cfg.model).to(prof.device, memory_format=prof.memory_format).train()
        for mod in model.modules():
            if "Dropout" in type(mod).__name__ or "DropPath" in type(mod).__name__:
                mod.eval()
        o = cfg.model.optim
        opt = torch.optim.AdamW(param_groups(model, o.lr_backbone, o.lr_heads, o.weight_decay, False))
        gen.manual_seed(0)
        x = torch.from_numpy(_golden_inputs(micro, cfg.model.input))
        y, ym = torch.randn(micro, generator=gen), torch.randn(micro, cfg.model.model.map_len, generator=gen)
        x = prof.to_device(x).contiguous(memory_format=prof.memory_format)
        y, ym = prof.to_device(y), prof.to_device(ym)
        scaler = prof.grad_scaler()
        seq = []
        for _ in range(steps):
            with prof.autocast():
                s, mp = model(x)
            loss, _, _ = inspector_loss(s, mp, y, ym, cfg.model.loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), o.grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            seq.append(float(loss.detach()))
        losses[amp] = seq
        del model, opt, x
        prof.release_memory()
    return losses


def _resume_check(machine_cfg: Path, tmp: Path) -> dict[str, Any]:
    """The C1 crash-and-resume test (tests/test_learn_train.py) with this machine's settings: kill
    after global step 5 of 8, resume, compare with an uninterrupted run. cuDNN's tuned kernels are
    not deterministic, so the comparison has a tolerance here (bit-exact holds on CPU and MPS)."""
    import csv

    import torch

    sys.path.insert(0, str(ROOT / "tests"))
    from test_build_labels import _write_case

    from ecgqg.build import labels as B4
    from ecgqg.build import shards as B5
    from ecgqg.contracts import load_shard_manifest, save_shard_manifest
    from ecgqg.learn import train as T
    from ecgqg.learn.config import TrainConfig, _merge, _read_yaml

    os.environ["ECGQG_LOGS"] = str(tmp / "logs")
    idx, spl, cache, _ = _write_case(tmp)
    B4.run(str(cache), str(idx), str(spl), str(tmp / "labels.parquet"), workers=1)
    shards = tmp / "shards"
    if B5.run("calib", str(tmp / "labels.parquet"), str(spl), str(cache), str(shards), workers=1) != 0:
        raise RuntimeError("synthetic shards failed")
    for split in ("train", "val"):
        shutil.copytree(shards / "calib", shards / split)
        man = load_shard_manifest(shards / split / "manifest.json")
        save_shard_manifest(man.model_copy(update={"split": split}), shards / split / "manifest.json")

    m = _merge(_read_yaml(ROOT / "configs" / "smoke.yaml"), {
        "input": {"size": [64, 128]}, "optim": {"batch": 8, "warmup_steps": 2},
        "schedule": {"epoch_regions": 32, "max_epochs": 2, "patience": 3}})
    mc = _merge(_read_yaml(machine_cfg), {"micro_batch": 4, "eval_batch": 8, "loader_workers": 0,
                                          "log_every_steps": 1, "checkpoint_every_min": 0})
    cfg = TrainConfig.model_validate({"model": m, "machine": mc})

    ref, out = tmp / "ref", tmp / "crashed"
    if T.Trainer(cfg, 0, ref, shards).run() != T.EXIT_OK:
        raise RuntimeError("uninterrupted run failed")
    real_loss, calls = T.inspector_loss, {"n": 0}

    def crashing_loss(*a: Any, **k: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 15:          # 8 train + 4 val loss calls in epoch 0, then global step 5 = calls 13-14
            raise KeyboardInterrupt
        return real_loss(*a, **k)

    T.inspector_loss = crashing_loss
    try:
        T.Trainer(cfg, 0, out, shards).run()
        raise RuntimeError("the injected interruption did not happen")
    except KeyboardInterrupt:
        pass
    finally:
        T.inspector_loss = real_loss
    ck = torch.load(out / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
    at_crash = {k: ck["state"][k] for k in ("global_step", "epoch", "step_in_epoch")}
    rng_keys = sorted(ck["rng"])
    code = T.Trainer(cfg, 0, out, shards).run()

    def steps(d: Path) -> dict[int, float]:
        with open(d / "metrics_steps.csv") as fh:
            return {int(r["global_step"]): float(r["loss"]) for r in csv.DictReader(fh)}

    sa, sb = steps(ref), steps(out)
    step_rel = {g: abs(sa[g] - sb[g]) / max(abs(sa[g]), 1e-8) for g in sa if g in sb}
    wa = torch.load(ref / "model.pt", map_location="cpu", weights_only=True)["model"]
    wb = torch.load(out / "model.pt", map_location="cpu", weights_only=True)["model"]
    w_rel = max(float((wa[k].float() - wb[k].float()).norm() / (wa[k].float().norm() + 1e-12))
                for k in wa if wa[k].is_floating_point())
    st = json.loads((out / "status.json").read_text())
    return {"exit": code, "at_crash": at_crash, "rng_saved": rng_keys, "final_state": st.get("state"),
            "final_global_step": st.get("global_step"), "steps_compared": sorted(step_rel),
            "max_step_loss_rel_diff": max(step_rel.values()) if step_rel else None,
            "max_weight_rel_diff": w_rel, "device": cfg.machine.device, "amp": cfg.machine.amp_dtype}


def stage_machine(a: argparse.Namespace) -> int:
    import torch

    r = Report("machine")
    cuda = torch.cuda.is_available()
    if not r.ok(cuda, "CUDA available", torch.__version__, fail="WARN" if a.allow_non_cuda else "FAIL"):
        if not a.allow_non_cuda:
            return r.finish()
    else:
        cap = torch.cuda.get_device_capability()
        arch = f"sm_{cap[0]}{cap[1]}"
        r.ok(arch in torch.cuda.get_arch_list(), f"PyTorch {torch.__version__} has kernels for {arch}",
             {"gpu": torch.cuda.get_device_name(), "arch_list": torch.cuda.get_arch_list(),
              "cuda": torch.version.cuda})
    load = _cap_gpu_memory(r, a.headroom_gb) if cuda else {}
    r.ok(not load.get("other_processes"), "GPU not shared during this check (timings and memory are biased if it is)",
         load, fail="WARN")
    model = ROOT / "configs" / a.model
    machine = ROOT / "configs" / "machine" / a.machine

    # 1. bf16 vs fp32
    try:
        ls = _bf16_vs_fp32(model, machine, a.bf16_micro, a.bf16_steps)
        rel = [abs(b - f) / max(abs(f), 1e-8) for f, b in zip(ls["fp32"], ls["bf16"], strict=True)]
        r.data["bf16_vs_fp32"] = {**ls, "rel_diff": rel}
        finite = all(map(lambda v: v == v and abs(v) != float("inf"), ls["fp32"] + ls["bf16"]))
        r.ok(finite and rel[0] <= a.bf16_tol, f"bf16 training step loss within {a.bf16_tol:.0%} of fp32 (same "
             f"weights, same real batch, {a.bf16_micro} x 384 x 768, dropout off)", {"fp32": round(ls["fp32"][0], 5),
             "bf16": round(ls["bf16"][0], 5), "rel_diff_step1": round(rel[0], 5),
             "rel_diff_max_over_steps": round(max(rel), 5)})
    except Exception as exc:  # noqa: BLE001
        r.add("FAIL", "bf16 vs fp32 training step", f"{type(exc).__name__}: {str(exc)[:300]}")

    # 2. largest micro-batch at full size in bf16
    from ecgqg.learn.bench import train_step_rate

    ladder, fits = [int(v) for v in a.micro.split(",")], []
    for micro in ladder:
        row = train_step_rate(model, machine, micro=micro, steps=3, warmup=2)
        r.data.setdefault("micro_batch_ladder", []).append(row)
        if row["oom"]:
            r.add("PASS", f"micro-batch {micro}: out of memory (the search stops here)")
            break
        fits.append(row)
        r.add("PASS" if row.get("finite") else "FAIL", f"micro-batch {micro} fits",
              {"peak_gb": round(row["peak_mem_gb"] or 0, 1), "regions_per_s": round(row["regions_per_s"], 1)})
    usable = [x for x in fits if 64 % x["micro_batch"] == 0]
    if r.ok(bool(usable), "a micro-batch that divides the effective batch 64 fits"):
        best = usable[-1]
        r.data["largest_micro_batch"] = {"any": fits[-1]["micro_batch"], "usable": best["micro_batch"],
                                         "peak_gb": best["peak_mem_gb"], "accum_steps": 64 // best["micro_batch"],
                                         "free_gb_at_start": load.get("free_gb")}
        r.add("PASS", "largest usable micro-batch (bounded by the memory free at the time)",
              r.data["largest_micro_batch"])

    # 3. interrupt and resume on synthetic shards
    (ROOT / "data" / "preflight").mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="stage1_resume_", dir=ROOT / "data" / "preflight"))
    try:
        res = _resume_check(machine, tmp)
        r.data["resume"] = res
        same_pos = res["at_crash"] == {"global_step": 5, "epoch": 1, "step_in_epoch": 1}
        r.ok(same_pos and res["device"] in res["rng_saved"], "interrupted run checkpointed its step, data "
             f"position and CPU + {res['device']} random state", {"at_crash": res["at_crash"], "rng": res["rng_saved"]})
        r.ok(res["exit"] == 0 and res["final_state"] == "finished" and res["final_global_step"] == 8,
             "resumed run finished at the same final step", {"exit": res["exit"], "state": res["final_state"],
                                                              "global_step": res["final_global_step"]})
        r.ok(res["max_step_loss_rel_diff"] is not None and res["max_step_loss_rel_diff"] <= a.resume_tol,
             f"resumed step losses within {a.resume_tol:.0%} of the uninterrupted run (not bit-exact on CUDA)",
             {"max_rel_diff": res["max_step_loss_rel_diff"], "steps": res["steps_compared"],
              "max_weight_rel_diff": res["max_weight_rel_diff"]})
    except Exception as exc:  # noqa: BLE001
        r.add("FAIL", "interrupt and resume on synthetic shards", f"{type(exc).__name__}: {str(exc)[:300]}")
    finally:
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)

    # 4. pretrained backbone from the local cache, network off
    from ecgqg.learn.config import load_train_config

    tag = load_train_config(model, machine).model.model.backbone
    probe = (f"import timm; m = timm.create_model({tag!r}, pretrained=True, num_classes=0); "
             "print(sum(p.numel() for p in m.parameters()))")
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    off = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    if off.returncode != 0:                       # not cached yet: download once, then try offline again
        subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
        off = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    r.ok(off.returncode == 0, f"pretrained {tag} loads with the network off (HF_HUB_OFFLINE=1)",
         {"params": off.stdout.strip(), "hf_home": os.environ.get("HF_HOME", "~/.cache/huggingface")}
         if off.returncode == 0 else off.stderr.strip()[-300:])
    r.data["gpu_load_at_end"] = _gpu_load()
    return r.finish()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    e = sub.add_parser("env")
    e.add_argument("--work", default=str(ROOT / "data" / "build"))
    e.add_argument("--dataset", default=str(ROOT / "data" / "ecg-image-database"))
    e.add_argument("--allow-non-linux", action="store_true", help="report a non-Linux, non-CUDA machine as WARN")
    d = sub.add_parser("digitizer")
    d.add_argument("--index", required=True)
    d.add_argument("--splits", required=True)
    d.add_argument("--dataset")
    d.add_argument("--device", default="cuda")
    d.add_argument("--images", type=int, default=24, help="images timed per placement")
    d.add_argument("--timeout", type=float, default=120.0)
    d.add_argument("--workers", default="1,2,3,4", help="worker counts to sweep with digitize-all ('' to skip)")
    d.add_argument("--sweep-images", type=int, default=40)
    d.add_argument("--keep", action="store_true", help="keep the sweep caches")
    t = sub.add_parser("train")
    t.add_argument("--model", default="model.yaml")
    t.add_argument("--machine", default="cuda.yaml")
    t.add_argument("--micro", default="16,32,64")
    t.add_argument("--steps", type=int, default=10)
    t.add_argument("--shards", help="shard root, to measure the loader too")
    t.add_argument("--headroom-gb", type=float, default=3.0,
                   help="GPU memory left free for other jobs on a shared card (-1: no cap)")
    t.add_argument("--loader-regions", type=int, default=40000, help="sampler length (enough for warm-up + 20 s)")
    mm = sub.add_parser("machine", help="GPU stage 1: bf16 vs fp32, largest micro-batch, resume, offline weights")
    mm.add_argument("--model", default="model.yaml")
    mm.add_argument("--machine", default="cuda.yaml")
    mm.add_argument("--micro", default="8,16,32,64",
                    help="micro-batch ladder, ascending (each must divide the effective batch 64)")
    mm.add_argument("--bf16-micro", type=int, default=8)
    mm.add_argument("--bf16-steps", type=int, default=5)
    mm.add_argument("--bf16-tol", type=float, default=0.01, help="relative loss difference allowed at step 1")
    mm.add_argument("--resume-tol", type=float, default=0.02, help="relative step-loss difference allowed")
    mm.add_argument("--keep", action="store_true", help="keep the resume check's run directories")
    mm.add_argument("--headroom-gb", type=float, default=3.0,
                    help="GPU memory left free for other jobs on a shared card (-1: no cap)")
    mm.add_argument("--allow-non-cuda", action="store_true", help="run on MPS/CPU too (to test this script)")
    a = ap.parse_args()
    return {"env": stage_env, "digitizer": stage_digitizer, "train": stage_train,
            "machine": stage_machine}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
