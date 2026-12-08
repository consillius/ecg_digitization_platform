"""B3 Data engine: run the digitizer adapter over every indexed image and cache the results.

    ecgqg digitize-all --index index.parquet --splits splits.json --cache <dir> --workers K
                       [--device mps|cuda|cpu] [--gpu-slots S] [--timeout 60] [--only test,calib]
                       [--max-train-images N] [--limit N] [--retry-failed] [--force]

Order: test, then calib, then val, then train; within a split, by image_id (a hash, so the
order is a fixed pseudo-random one and a partly done train split covers many records).

Cache (one directory per image, complete or absent):
    <cache>/<image_id>/result.npz, straightened.jpg, meta.json     a DigitizerResult
    <cache>/<image_id>/failure.json                                an ImageFailure
Each entry is written into <cache>/.tmp/ and renamed into place in one step.

Ledger: <cache>/ledger.jsonl, append-only. A "run" line per invocation (digitizer commit,
device class, split hash, settings) and an "image" line per finished image (done or failed,
reason, seconds). On restart, done and failed images are skipped; an entry found in the cache
but missing from the ledger (a crash between rename and ledger write) is recovered, not redone.

Supervision (ADR-011, ADR-024): K worker processes, each loading the digitizer once. The
parent talks to each over its own pipe, so killing one worker cannot corrupt another's
channel. A worker that overruns the adapter timeout plus a grace period is hard-killed and
its image recorded as TIMEOUT; a worker that dies is recorded as DIGITIZER_ERROR; either
way a fresh worker replaces it and the run continues. An optional semaphore (--gpu-slots)
lets at most S workers run the U-Nets at once (ADR-008 amendment: ~17 GB peak per photo).
"""

from __future__ import annotations

import importlib
import json
import multiprocessing as mp
import os
import shutil
import signal
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any

from ecgqg.contracts import (
    ContractError,
    ImageFailure,
    current_code_commit,
    load_index,
    load_splits,
    save_digitizer_result,
    save_image_failure,
)
from ecgqg.contracts._base import read_json

from .common import ServiceLog, sha256_file

PRIORITY = ("test", "calib", "val", "train")
DEFAULT_ADAPTER = "ecgqg.core.adapter:DigitizerAdapter"
LEDGER = "ledger.jsonl"


# ------------------------------------------------------------------ jobs
@dataclass(frozen=True)
class Job:
    image_id: str
    path: str
    split: str
    record_id: str


def plan_jobs(index_rows: list, split_records: dict[str, str], dataset_root: str | Path,
              only: tuple[str, ...] = PRIORITY, max_train_images: int | None = None) -> list[Job]:
    root = Path(dataset_root)
    jobs: list[Job] = []
    for r in index_rows:
        if r.record_id not in split_records:
            raise ContractError("records", f"record {r.record_id} of image {r.image_id} is not in the split file")
        s = split_records[r.record_id]
        if s in only:
            jobs.append(Job(r.image_id, str(root / r.path), s, r.record_id))
    jobs.sort(key=lambda j: (PRIORITY.index(j.split), j.image_id))
    if max_train_images is not None:
        train = [j for j in jobs if j.split == "train"][:max_train_images]
        jobs = [j for j in jobs if j.split != "train"] + train
    return jobs


# ------------------------------------------------------------------ cache and ledger
def entry_state(cache: Path, image_id: str) -> str | None:
    """'done', 'failed' or None, from what is on disk."""
    d = cache / image_id
    if (d / "meta.json").exists():
        return "done"
    if (d / "failure.json").exists():
        return "failed"
    return None


def _commit_entry(cache: Path, image_id: str, write) -> None:  # type: ignore[no-untyped-def]
    """Write an entry into a temp directory, then rename it into place (complete or absent)."""
    tmp_root = cache / ".tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    tmp = tmp_root / f"{image_id}-{os.getpid()}-{time.monotonic_ns()}"
    tmp.mkdir()
    try:
        write(tmp)
        final = cache / image_id
        if final.exists():                       # a failed entry being retried
            shutil.rmtree(final)
        os.replace(tmp, final)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def write_result(cache: Path, image_id: str, res: Any) -> str:
    if hasattr(res, "regions"):
        _commit_entry(cache, image_id, lambda d: save_digitizer_result(res, d))
        return "done"
    _commit_entry(cache, image_id, lambda d: save_image_failure(res, d / "failure.json"))
    return "failed"


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.images: dict[str, dict[str, Any]] = {}
        self.runs: list[dict[str, Any]] = []
        if path.exists():
            with open(path) as fh:
                for n, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        # only the last line can be torn by a crash; anything else is corruption
                        if fh.readline():
                            raise ContractError("ledger", f"line {n} is not JSON", path) from None
                        continue
                    if rec.get("kind") == "run":
                        self.runs.append(rec)
                    elif rec.get("kind") == "image":
                        self.images[rec["image_id"]] = rec
        self._fh = open(path, "a")

    def append(self, rec: dict[str, Any]) -> None:
        self._fh.write(json.dumps(rec) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        if rec.get("kind") == "image":
            self.images[rec["image_id"]] = rec
        elif rec.get("kind") == "run":
            self.runs.append(rec)

    def close(self) -> None:
        self._fh.close()


# ------------------------------------------------------------------ worker process
def _load_factory(spec: str):  # type: ignore[no-untyped-def]
    mod, attr = spec.split(":")
    return getattr(importlib.import_module(mod), attr)


def _worker_main(wid: int, spec: str, kwargs: dict[str, Any], conn: Connection, cache: str, gpu_lock: Any) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # the parent decides when to stop
    from ecgqg.core.adapter import load_image

    t0 = time.monotonic()
    try:
        factory = _load_factory(spec)
        adapter = factory(**kwargs, **({"gpu_lock": gpu_lock} if gpu_lock is not None else {}))
    except Exception as exc:  # noqa: BLE001
        conn.send(("load_failed", wid, f"{type(exc).__name__}: {exc}"))
        return
    conn.send(("ready", wid, os.getpid(), time.monotonic() - t0))
    cache_p = Path(cache)
    while True:
        try:
            task = conn.recv()
        except EOFError:
            return
        if task is None:
            return
        image_id, path = task
        t = time.monotonic()
        img = load_image(path)
        if not hasattr(img, "rgb"):
            res = ImageFailure(image_id=image_id, reason="UNREADABLE", message=img.message)
        elif img.image_id != image_id:
            res = ImageFailure(image_id=image_id, reason="UNREADABLE",
                               message=f"image bytes changed since indexing (now {img.image_id})")
        else:
            res = adapter.digitize(img)
        info = dict(getattr(adapter, "last_info", None) or {}) if hasattr(img, "rgb") else {}
        try:
            status = write_result(cache_p, image_id, res)
        except Exception as exc:  # noqa: BLE001 - a disk problem is systemic: stop the run
            conn.send(("fatal", wid, image_id, f"cache write failed: {type(exc).__name__}: {exc}"))
            return
        reason = getattr(res, "reason", None)
        message = getattr(res, "message", None)
        conn.send(("done", wid, image_id, status, reason, message, time.monotonic() - t, info))


# ------------------------------------------------------------------ supervisor
@dataclass
class _Worker:
    wid: int
    proc: Any
    conn: Connection
    ready: bool = False
    job: Job | None = None
    started: float = 0.0
    pid: int = 0


@dataclass
class EngineConfig:
    cache: Path
    workers: int = 1
    device: str = "cpu"
    timeout_s: float = 60.0
    grace_s: float = 30.0
    gpu_slots: int = 0                 # 0: no semaphore
    adapter: str = DEFAULT_ADAPTER
    adapter_kwargs: dict[str, Any] = field(default_factory=dict)
    load_timeout_s: float = 600.0
    max_restarts: int = 50
    progress_every_s: float = 30.0


class Engine:
    def __init__(self, cfg: EngineConfig, ledger: Ledger, log: ServiceLog, run_id: str) -> None:
        self.cfg = cfg
        self.ledger = ledger
        self.log = log
        self.run_id = run_id
        self.ctx = mp.get_context("spawn")
        self.gpu_lock = self.ctx.Semaphore(cfg.gpu_slots) if cfg.gpu_slots > 0 else None
        self.workers: dict[int, _Worker] = {}
        self.next_wid = 0
        self.restarts = 0
        self.stop = False
        self.fatal: str | None = None
        self.stats: Counter[str] = Counter()
        self.seconds: list[float] = []

    def _spawn(self) -> None:
        parent, child = self.ctx.Pipe(duplex=True)
        kwargs = {"device": self.cfg.device, "timeout_s": self.cfg.timeout_s, **self.cfg.adapter_kwargs}
        wid = self.next_wid
        self.next_wid += 1
        p = self.ctx.Process(target=_worker_main, args=(wid, self.cfg.adapter, kwargs, child, str(self.cfg.cache),
                                                        self.gpu_lock), daemon=True, name=f"digitizer-{wid}")
        p.start()
        child.close()
        self.workers[wid] = _Worker(wid, p, parent, started=time.monotonic())

    def _kill(self, w: _Worker) -> None:
        if w.proc.is_alive():
            w.proc.kill()
        w.proc.join(5)
        w.conn.close()
        self.workers.pop(w.wid, None)

    def _record(self, job: Job, status: str, reason: str | None, message: str | None, seconds: float,
                w: _Worker | None, by: str = "worker", info: dict[str, Any] | None = None) -> None:
        rec = {"kind": "image", "run": self.run_id, "image_id": job.image_id, "split": job.split,
               "record_id": job.record_id, "status": status, "reason": reason, "message": message,
               "seconds": round(seconds, 3), "worker": w.wid if w else None, "pid": w.pid if w else None, "by": by,
               "t": time.time(), **(info or {})}
        self.ledger.append(rec)
        self.stats[f"{job.split}:{status}"] += 1
        self.stats[status] += 1
        if status == "done" or by == "worker":
            self.seconds.append(seconds)
        self.log.event("image", **{k: v for k, v in rec.items() if k != "kind"})

    def _supervisor_failure(self, w: _Worker, reason: str, message: str) -> None:
        job = w.job
        assert job is not None
        elapsed = time.monotonic() - w.started
        self._kill(w)
        if entry_state(self.cfg.cache, job.image_id) == "done":     # finished just before the kill
            self._record(job, "done", None, "recovered after worker exit", elapsed, w, by="supervisor")
            return
        write_result(self.cfg.cache, job.image_id, ImageFailure(image_id=job.image_id, reason=reason, message=message))
        self._record(job, "failed", reason, message, elapsed, w, by="supervisor")
        self.log.info(f"{job.image_id} ({job.split}): {reason} - {message}")

    def run(self, jobs: list[Job]) -> Counter[str]:
        pending = deque(jobs)
        total = len(jobs)
        old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

        def _stop(signum, frame):  # type: ignore[no-untyped-def]
            self.stop = True
            self.log.info(f"signal {signum}: finishing the images in progress, then stopping")

        for s in old:
            signal.signal(s, _stop)
        for _ in range(min(self.cfg.workers, max(total, 1))):
            self._spawn()
        t_start, t_last = time.monotonic(), 0.0
        try:
            while self.workers:
                busy = [w for w in self.workers.values() if w.job is not None]
                if (self.stop or self.fatal or not pending) and not busy:
                    break
                # hand out work
                for w in list(self.workers.values()):
                    if w.ready and w.job is None and pending and not self.stop and not self.fatal:
                        job = pending.popleft()
                        try:
                            w.conn.send((job.image_id, job.path))
                        except (BrokenPipeError, OSError):
                            pending.appendleft(job)
                            continue
                        w.job, w.started = job, time.monotonic()
                # wait for messages or deaths
                conns = {w.conn: w for w in self.workers.values()}
                sentinels = {w.proc.sentinel: w for w in self.workers.values()}
                for obj in wait(list(conns) + list(sentinels), timeout=0.5):
                    w = conns.get(obj) or sentinels.get(obj)  # type: ignore[arg-type]
                    if w is None or w.wid not in self.workers:
                        continue
                    if obj in conns:
                        try:
                            msg = w.conn.recv()
                        except (EOFError, OSError):
                            continue                         # handled as a death below
                        self._handle(w, msg)
                now = time.monotonic()
                for w in list(self.workers.values()):
                    if w.wid not in self.workers:
                        continue
                    if w.job is not None and now - w.started > self.cfg.timeout_s + self.cfg.grace_s:
                        msg = f"killed by the supervisor after {now - w.started:.0f} s"
                        self._supervisor_failure(w, "TIMEOUT", msg)
                        self._respawn(pending)
                    elif not w.proc.is_alive():
                        if w.job is not None:
                            code = w.proc.exitcode
                            self._supervisor_failure(w, "DIGITIZER_ERROR", f"worker process died (exit code {code})")
                        else:
                            self._kill(w)
                        self._respawn(pending)
                    elif not w.ready and now - w.started > self.cfg.load_timeout_s:
                        self._kill(w)
                        self.fatal = f"worker did not load the digitizer within {self.cfg.load_timeout_s:.0f} s"
                if now - t_last > self.cfg.progress_every_s or (not pending and not t_last):
                    t_last = now
                    self._progress(total, len(pending), now - t_start)
        finally:
            for w in list(self.workers.values()):
                try:
                    w.conn.send(None)
                except (BrokenPipeError, OSError):
                    pass
            for w in list(self.workers.values()):
                w.proc.join(10)
                self._kill(w)
            for s, h in old.items():
                signal.signal(s, h)
        self._progress(total, len(pending), time.monotonic() - t_start, final=True)
        self.stats["not_started"] = len(pending)
        return self.stats

    def _respawn(self, pending: deque) -> None:
        if self.stop or self.fatal or not pending:
            return
        self.restarts += 1
        if self.restarts > self.cfg.max_restarts:
            self.fatal = f"more than {self.cfg.max_restarts} worker restarts"
            return
        self._spawn()

    def _handle(self, w: _Worker, msg: tuple) -> None:
        kind = msg[0]
        if kind == "ready":
            w.ready, w.pid = True, msg[2]
            self.log.event("worker_ready", echo=f"worker {w.wid} (pid {w.pid}) loaded in {msg[3]:.1f} s",
                           worker=w.wid, pid=w.pid, load_seconds=msg[3])
        elif kind == "load_failed":
            self.fatal = f"worker {w.wid} could not load the adapter: {msg[2]}"
            self.log.info(self.fatal)
        elif kind == "fatal":
            self.fatal = msg[3]
            self.log.info(f"FATAL: {msg[3]}")
            w.job = None
        elif kind == "done":
            _, _, image_id, status, reason, message, seconds, info = msg
            job = w.job
            if job is None or job.image_id != image_id:
                return
            self._record(job, status, reason, message, seconds, w, info=info)
            w.job = None

    def _progress(self, total: int, pending: int, elapsed: float, final: bool = False) -> None:
        done_now = self.stats["done"] + self.stats["failed"]
        rate = done_now / elapsed * 3600 if elapsed > 0 else 0.0
        eta = pending / (rate / 3600) if rate > 0 else float("nan")
        per_split = {s: f"{self.stats[f'{s}:done']}+{self.stats[f'{s}:failed']}f" for s in PRIORITY
                     if self.stats[f"{s}:done"] + self.stats[f"{s}:failed"]}
        self.log.event("progress", echo=f"{'FINAL ' if final else ''}{done_now}/{total} this run "
                                        f"({self.stats['failed']} failed), {rate:.0f} img/h, "
                                        f"ETA {eta / 60:.1f} min, {per_split}",
                       done=done_now, total=total, pending=pending, failed=self.stats["failed"],
                       images_per_hour=rate, elapsed_s=elapsed, restarts=self.restarts)


# ------------------------------------------------------------------ entry point
def run(index: str, splits: str, cache: str, workers: int = 1, device: str = "cpu", dataset: str | None = None,
        timeout_s: float = 60.0, grace_s: float = 30.0, gpu_slots: int | None = None, only: str | None = None,
        max_train_images: int | None = None, limit: int | None = None, retry_failed: bool = False,
        force: bool = False, adapter: str = DEFAULT_ADAPTER, placement: str = "auto") -> int:
    log = ServiceLog("digitize-all")
    cache_p = Path(cache)
    cache_p.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(cache_p / ".tmp", ignore_errors=True)       # half-written entries of a crashed run
    split = load_splits(splits)
    rows = load_index(index)
    root = Path(dataset) if dataset else _dataset_root(index)
    wanted = tuple(s.strip() for s in only.split(",")) if only else PRIORITY
    jobs = plan_jobs(rows, split.records, root, wanted, max_train_images)

    ledger = Ledger(cache_p / LEDGER)
    from ecgqg.core.adapter import ADAPTER_VERSION, DIGITIZER_COMMIT, device_class

    dclass = device_class(device, placement)
    identity = (("digitizer_commit", DIGITIZER_COMMIT), ("adapter_version", ADAPTER_VERSION), ("device_class", dclass))
    for prev in ledger.runs:
        if prev.get("adapter") != adapter:
            continue
        clash = {k: (prev.get(k), v) for k, v in identity if prev.get(k) != v}
        if clash and not force:
            log.info(f"REFUSED: the cache at {cache} was made with {clash} (ADR-008, ADR-032: one device class, "
                     f"one digitizer and one adapter version per cache). Use another --cache, or --force.")
            ledger.close()
            return 3

    # what is already finished: ledger first, then entries on disk the ledger missed
    todo: list[Job] = []
    skipped: Counter[str] = Counter()
    run_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    for j in jobs:
        led = ledger.images.get(j.image_id)
        disk = entry_state(cache_p, j.image_id)
        if led is not None and led["status"] == "done" and disk == "done":
            skipped["done"] += 1
        elif (led is not None and led["status"] == "failed" and disk == "failed" and not retry_failed
              and not transient_failure(led)):
            skipped["failed"] += 1
        elif led is None and disk is not None:
            reason = message = None
            if disk == "failed":
                f = read_json(cache_p / j.image_id / "failure.json")
                reason, message = f.get("reason"), f.get("message")
            ledger.append({"kind": "image", "run": run_id, "image_id": j.image_id, "split": j.split,
                           "record_id": j.record_id, "status": disk, "reason": reason, "message": message,
                           "seconds": None, "worker": None, "pid": None, "by": "recovery", "t": time.time()})
            skipped[f"recovered_{disk}"] += 1
        else:
            if led is not None and led["status"] == "done":
                log.info(f"{j.image_id}: ledger says done but the cache entry is missing; digitizing again")
            todo.append(j)
    if limit is not None:
        todo = todo[:limit]

    slots = gpu_slots if gpu_slots is not None else (1 if dclass != "cpu" and workers > 1 else 0)
    ledger.append({"kind": "run", "run_id": run_id, "t": time.time(), "adapter": adapter,
                   "digitizer_commit": DIGITIZER_COMMIT, "adapter_version": ADAPTER_VERSION,
                   "device_class": dclass, "placement": placement, "device": device,
                   "workers": workers, "gpu_slots": slots, "timeout_s": timeout_s, "split_hash": split.hash,
                   "index_sha256": sha256_file(index), "code_commit": current_code_commit(), "only": list(wanted),
                   "jobs_planned": len(jobs), "jobs_todo": len(todo), "skipped": dict(skipped)})
    log.info(f"{len(jobs)} images planned ({dict(Counter(j.split for j in jobs))}); skipping {dict(skipped)}; "
             f"{len(todo)} to digitize with {workers} worker(s) on {device}, gpu_slots={slots}")
    if not todo:
        ledger.close()
        return 0
    eng = Engine(EngineConfig(cache_p, workers, device, timeout_s, grace_s, slots, adapter,
                              {"placement": placement}), ledger, log, run_id)
    stats = eng.run(todo)
    ledger.close()
    log.event("done", echo=f"run {run_id}: {dict(stats)}", stats=dict(stats), restarts=eng.restarts, fatal=eng.fatal)
    if eng.fatal:
        return 2
    return 130 if eng.stop else 0


def transient_failure(entry: dict) -> bool:
    """A failure caused by the machine, not the page (out of accelerator memory after the
    adapter's own retries): never final, digitized again on the next run."""
    from ecgqg.core.adapter import is_out_of_memory

    return entry.get("reason") == "DIGITIZER_ERROR" and is_out_of_memory(entry.get("message") or "")


def _dataset_root(index: str) -> Path:
    """The dataset root recorded in the index stamp, else the index's own directory."""
    from .common import stamp_path

    sp = stamp_path(index)
    if sp.exists():
        root = read_json(sp).get("inputs", {}).get("dataset_root")
        if root:
            return Path(root)
    return Path(index).parent
