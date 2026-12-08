"""B3 data engine: priority order, ledger, restart without rework, supervised failures.

The worker processes load tests/fake_adapter.py instead of the real digitizer, so these tests
exercise the engine itself; the real digitizer runs in scripts/plane_b_check.py.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest
from build_helpers import write_image

from ecgqg.build import engine as B3
from ecgqg.contracts import (
    IndexRow,
    Provenance,
    SplitFile,
    load_digitizer_result,
    load_image_failure,
    save_index,
    save_splits,
)
from ecgqg.core.adapter import image_id_of

TESTS = Path(__file__).parent
FAKE = "fake_adapter:FakeAdapter"


def _setup(tmp: Path, names: dict[str, list[str]]) -> tuple[Path, Path, dict[str, str]]:
    """names: split -> image stems. One record per image. Returns (index, splits, stem -> image_id)."""
    rows, records, ids = [], {}, {}
    k = 0
    for split, stems in names.items():
        for stem in stems:
            k += 1
            rid = f"D0_{k:06d}"
            p = tmp / "db" / "D0" / rid / f"{rid}_{stem}.png"
            write_image(p, k, size=(64, 64))
            iid = image_id_of(p.read_bytes())
            ids[stem] = iid
            rows.append(IndexRow(image_id=iid, record_id=rid, group="D0", source="ptbxl", variant="04",
                                 path=p.relative_to(tmp / "db").as_posix(), truth_path=f"D0/{rid}/{rid}.hea",
                                 acquisition="scan", artifact_tags=[], layout="standard", width=64, height=64,
                                 n_bytes=p.stat().st_size, truth_fs=500, truth_seconds=10.0, truth_limb_dev_mv=0.0))
            records[rid] = split
    save_index(rows, tmp / "index.parquet", Provenance())
    save_splits(SplitFile.build(records, 17), tmp / "splits.json")
    return tmp / "index.parquet", tmp / "splits.json", ids


def _ledger(cache: Path) -> list[dict]:
    return [json.loads(x) for x in (cache / "ledger.jsonl").read_text().splitlines() if x.strip()]


@pytest.fixture(autouse=True)
def _fake_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.syspath_prepend(str(TESTS))
    log = tmp_path / "fake_calls.txt"
    monkeypatch.setenv("FAKE_ADAPTER_LOG", str(log))
    return log


def test_priority_failures_and_supervision(tmp_path: Path) -> None:
    idx, spl, ids = _setup(tmp_path, {"train": ["t1", "t2_crash"], "calib": ["c1", "c2_fail"],
                                      "test": ["x1", "x2_hang"], "val": ["v1"]})
    cache = tmp_path / "cache"
    rc = B3.run(str(idx), str(spl), str(cache), workers=2, dataset=str(tmp_path / "db"), timeout_s=1.0,
                grace_s=1.0, gpu_slots=1, adapter=FAKE)
    assert rc == 0
    images = [r for r in _ledger(cache) if r["kind"] == "image"]
    status = {r["image_id"]: r for r in images}
    assert len(images) == 7 and set(status) == set(ids.values())
    # priority: images start in the order test, calib, val, train (the adapter logs each start)
    split_of = {r["image_id"]: r["split"] for r in images}
    started = [split_of[i] for i in (tmp_path / "fake_calls.txt").read_text().split()]
    ranks = [B3.PRIORITY.index(s) for s in started]
    assert ranks == sorted(ranks) and len(started) == 7
    assert status[ids["x2_hang"]]["reason"] == "TIMEOUT" and status[ids["x2_hang"]]["by"] == "supervisor"
    assert status[ids["t2_crash"]]["reason"] == "DIGITIZER_ERROR"
    assert "died" in status[ids["t2_crash"]]["message"]
    assert status[ids["c2_fail"]]["reason"] == "NO_GRID"
    # cache entries: complete results or typed failures, nothing half-written
    for stem, iid in ids.items():
        d = cache / iid
        if any(t in stem for t in ("hang", "crash", "fail")):
            assert load_image_failure(d / "failure.json").image_id == iid
            assert not (d / "meta.json").exists()
        else:
            assert load_digitizer_result(d).image_id == iid
    assert not any((cache / ".tmp").iterdir()) if (cache / ".tmp").exists() else True

    # a second run does nothing: every image is done or failed
    calls_before = (tmp_path / "fake_calls.txt").read_text().count("\n")
    assert B3.run(str(idx), str(spl), str(cache), workers=2, dataset=str(tmp_path / "db"), adapter=FAKE) == 0
    assert (tmp_path / "fake_calls.txt").read_text().count("\n") == calls_before
    run_lines = [r for r in _ledger(cache) if r["kind"] == "run"]
    assert run_lines[-1]["jobs_todo"] == 0 and run_lines[-1]["skipped"] == {"done": 4, "failed": 3}


def test_recovery_of_unledgered_entries_and_retry(tmp_path: Path) -> None:
    idx, spl, ids = _setup(tmp_path, {"test": ["a", "b", "c_fail"]})
    cache = tmp_path / "cache"
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE) == 0
    # simulate a crash between rename and ledger write: drop the ledger's image lines
    (cache / "ledger.jsonl").write_text("")
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE) == 0
    run = [r for r in _ledger(cache) if r["kind"] == "run"][-1]
    assert run["jobs_todo"] == 0 and run["skipped"] == {"recovered_done": 2, "recovered_failed": 1}
    # --retry-failed digitizes failed images again (and only those)
    n = (tmp_path / "fake_calls.txt").read_text().count("\n")
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE, retry_failed=True) == 0
    assert (tmp_path / "fake_calls.txt").read_text().splitlines()[n:] == [ids["c_fail"]]


def test_an_out_of_memory_failure_is_retried_on_the_next_run(tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Out of memory is the machine's state, not the page's: never final (shared GPU, stage 2)."""
    idx, spl, ids = _setup(tmp_path, {"test": ["a", "b_oom", "c_fail"]})
    cache = tmp_path / "cache"
    monkeypatch.setenv("FAKE_ADAPTER_OOM", "1")
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE) == 0
    first = {r["image_id"]: r for r in _ledger(cache) if r["kind"] == "image"}
    assert first[ids["b_oom"]]["status"] == "failed" and B3.transient_failure(first[ids["b_oom"]])
    assert not B3.transient_failure(first[ids["c_fail"]])
    monkeypatch.delenv("FAKE_ADAPTER_OOM")
    n = (tmp_path / "fake_calls.txt").read_text().count("\n")
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE) == 0
    assert (tmp_path / "fake_calls.txt").read_text().splitlines()[n:] == [ids["b_oom"]]     # not c_fail
    last = {r["image_id"]: r for r in _ledger(cache) if r["kind"] == "image"}
    assert last[ids["b_oom"]]["status"] == "done"


def test_device_class_mismatch_is_refused(tmp_path: Path) -> None:
    idx, spl, _ = _setup(tmp_path, {"test": ["a"]})
    cache = tmp_path / "cache"
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE, device="cpu") == 0
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE, device="mps") == 3
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE, device="mps",
                  force=True) == 0


def test_a_cache_from_another_adapter_version_is_refused(tmp_path: Path) -> None:
    """ADR-032: a cache digitized by the plane-A adapter (no flip retry) is never extended."""
    idx, spl, _ = _setup(tmp_path, {"test": ["a", "b"]})
    cache = tmp_path / "cache"
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE, limit=1) == 0
    lines = (cache / B3.LEDGER).read_text().splitlines()
    runs = [i for i, ln in enumerate(lines) if json.loads(ln)["kind"] == "run"]
    old = json.loads(lines[runs[0]])
    old.pop("adapter_version")                        # what a plane-B (adapter 1.0) ledger holds
    lines[runs[0]] = json.dumps(old)
    (cache / B3.LEDGER).write_text("\n".join(lines) + "\n")
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE) == 3


def test_cuda_placements_are_separate_device_classes(tmp_path: Path) -> None:
    from ecgqg.core.adapter import device_class, resolve_placement

    assert [device_class(d, p) for d, p in [("cuda", "auto"), ("cuda:0", "gpu"), ("cuda", "hybrid"),
                                            ("mps", "auto"), ("cpu", "hybrid")]] == \
        ["cuda", "cuda", "cuda-hybrid", "mps", "cpu"]
    assert resolve_placement("mps") == "hybrid" and resolve_placement("cuda") == "gpu"
    with pytest.raises(ValueError, match="float64"):
        resolve_placement("mps", "gpu")


def test_page_orientation_is_recorded_in_the_ledger(tmp_path: Path) -> None:
    idx, spl, ids = _setup(tmp_path, {"test": ["a", "b_upside"]})
    cache = tmp_path / "cache"
    assert B3.run(str(idx), str(spl), str(cache), dataset=str(tmp_path / "db"), adapter=FAKE) == 0
    rows = {r["image_id"]: r for r in _ledger(cache) if r["kind"] == "image"}
    assert rows[ids["b_upside"]]["orientation_deg"] == 180 and rows[ids["b_upside"]]["passes"] == 2
    assert rows[ids["a"]]["orientation_deg"] == 0
    run = [r for r in _ledger(cache) if r["kind"] == "run"][-1]
    assert run["adapter_version"] and run["placement"] == "auto" and run["device_class"] == "cpu"


def test_hard_kill_of_the_engine_loses_no_finished_work(tmp_path: Path) -> None:
    """SIGKILL the engine mid-run, restart it: finished images are never digitized again."""
    stems = [f"s{i:02d}" for i in range(24)]
    idx, spl, ids = _setup(tmp_path, {"test": stems[:8], "calib": stems[8:16], "train": stems[16:]})
    cache = tmp_path / "cache"
    calls = tmp_path / "fake_calls.txt"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(TESTS), *sys.path]), "FAKE_ADAPTER_DELAY": "0.15"}
    cmd = [sys.executable, "-m", "ecgqg.cli", "digitize-all", "--index", str(idx), "--splits", str(spl),
           "--cache", str(cache), "--dataset", str(tmp_path / "db"), "--workers", "2", "--adapter", FAKE]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 60
    while time.time() < deadline:
        done = sum(1 for d in cache.glob("*/meta.json")) if cache.exists() else 0
        if done >= 6:
            break
        time.sleep(0.05)
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait()
    finished_before = {p.parent.name for p in cache.glob("*/meta.json")}
    assert 6 <= len(finished_before) < 24
    time.sleep(0.5)                                          # orphaned workers see EOF and exit
    n_before = calls.read_text().count("\n")
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    redone = set(calls.read_text().splitlines()[n_before:])
    assert not (redone & finished_before)                    # zero rework
    assert {p.parent.name for p in cache.glob("*/meta.json")} == set(ids.values())
    led = Counter(r["image_id"] for r in _ledger(cache) if r["kind"] == "image" and r["status"] == "done")
    assert set(led) == set(ids.values())
