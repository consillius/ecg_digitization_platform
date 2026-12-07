"""B5 Shard writer: render every labelled lead region with the overlay renderer (A3), encode it
with the lead-input codec, and pack inputs and labels into tar shards, one shard set per split.

    ecgqg shards --split train|val|calib|test|all --labels labels.parquet --splits splits.json
                 --cache <dir> --out <shards dir> [--shard-mb 1000] [--workers N] [--force]

Per split, written into a temporary directory and renamed into place (complete or absent):
    <out>/<split>/shard-00000.tar ...  members <key>.rgb.jpg, <key>.ovl.png, <key>.json
    <out>/<split>/samples.parquet       key, image, region, label, shard and byte offsets
    <out>/<split>/manifest.json         ShardManifest: counts, hashes, split hash, versions

Only regions with label_status = ok are packed. A region that fails to render is logged
and listed in the manifest under `skipped`. Tar headers carry no times or owners, so the
same inputs give byte-identical shards. Train samples are mixed across images through a
seeded shuffle buffer, so a loader streaming the shards sequentially sees few regions of the
same page in a row; the other splits keep image order. samples.parquet lets a loader read
any sample directly (offset + size) for weighted sampling (section 6.6).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from ecgqg.contracts import (
    ShardEntry,
    ShardManifest,
    SkippedRegion,
    load_digitizer_result,
    load_labels,
    load_shard_manifest,
    load_splits,
    save_shard_manifest,
)
from ecgqg.contracts.versions import SPLITS, STANDARD_REGION_IDS
from ecgqg.core import codec
from ecgqg.core.renderer import RENDERER_VERSION, render

from .common import ServiceLog, provenance, sha256_file

SHUFFLE_BUFFER = 2048
SHUFFLE_SEED = 17
REGION_ORDER = {rid: i for i, rid in enumerate(STANDARD_REGION_IDS)}
LABEL_FIELDS = ("image_id", "record_id", "region_id", "lead", "source", "acquisition", "artifact_tags", "error_mv",
                "log_error", "error_map", "best_shift_ms", "gain", "offset_mv")


def sample_key(image_id: str, region_id: str) -> str:
    return f"{image_id}_{region_id.replace('#', '-')}"


# ------------------------------------------------------------------ rendering (worker side)
def _render_image(job: tuple[str, str, list[dict[str, Any]]]) -> tuple[list[tuple], list[tuple]]:
    cache, image_id, labels = job
    samples, skipped = [], []
    try:
        res = load_digitizer_result(Path(cache) / image_id)
    except Exception as exc:  # noqa: BLE001
        return [], [(image_id, lab["region_id"], f"cache unreadable: {type(exc).__name__}: {exc}") for lab in labels]
    for lab in labels:
        rid = lab["region_id"]
        try:
            li = render(res, rid)
            rgb, ovl = codec.encode(li.tensor)
        except Exception as exc:  # noqa: BLE001 - logged and skipped (contract B5)
            skipped.append((image_id, rid, f"render failed: {type(exc).__name__}: {exc}"))
            continue
        meta = {**{k: lab[k] for k in LABEL_FIELDS}, "crop_box": list(li.crop_box), "scale": list(li.scale),
                "pad_fraction": li.pad_fraction, "has_trace_prob": li.has_trace_prob,
                "renderer_version": li.renderer_version, "codec_version": codec.CODEC_VERSION}
        samples.append((sample_key(image_id, rid), rgb, ovl, meta))
    return samples, skipped


# ------------------------------------------------------------------ tar writing
class _ShardSet:
    def __init__(self, root: Path, shard_bytes: int) -> None:
        self.root = root
        self.shard_bytes = shard_bytes
        self.entries: list[ShardEntry] = []
        self.rows: list[dict[str, Any]] = []
        self._tar: tarfile.TarFile | None = None
        self._name = ""
        self._n = 0

    def _open(self) -> None:
        self._name = f"shard-{len(self.entries):05d}.tar"
        self._tar = tarfile.open(self.root / self._name, "w", format=tarfile.USTAR_FORMAT)
        self._n = 0

    def _close(self) -> None:
        if self._tar is None:
            return
        self._tar.close()
        p = self.root / self._name
        self.entries.append(ShardEntry(name=self._name, n_samples=self._n, n_bytes=p.stat().st_size,
                                       sha256=sha256_file(p)))
        self._tar = None

    def _member(self, name: str, data: bytes) -> tuple[int, int]:
        info = tarfile.TarInfo(name)
        info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0o644, 0, 0, "", ""
        tar = self._tar
        assert tar is not None
        header = info.tobuf(tar.format, tar.encoding, tar.errors)
        data_offset = tar.offset + len(header)          # where addfile puts the member's bytes
        tar.addfile(info, io.BytesIO(data))
        return data_offset, len(data)

    def add(self, key: str, rgb: bytes, ovl: bytes, meta: dict[str, Any]) -> None:
        if self._tar is None:
            self._open()
        o_rgb = self._member(f"{key}.rgb.jpg", rgb)
        o_ovl = self._member(f"{key}.ovl.png", ovl)
        self._member(f"{key}.json", json.dumps(meta, sort_keys=True).encode())
        self._n += 1
        self.rows.append({"key": key, "shard": self._name, "rgb_offset": o_rgb[0], "rgb_size": o_rgb[1],
                          "ovl_offset": o_ovl[0], "ovl_size": o_ovl[1],
                          **{k: meta[k] for k in LABEL_FIELDS}})
        assert self._tar is not None
        if self._tar.fileobj.tell() >= self.shard_bytes:  # type: ignore[union-attr]
            self._close()

    def finish(self) -> None:
        self._close()


# ------------------------------------------------------------------ reading
def read_sample(split_dir: str | Path, row: dict[str, Any]) -> np.ndarray:
    """Random access to one sample through its samples.parquet row."""
    with open(Path(split_dir) / row["shard"], "rb") as fh:
        fh.seek(row["rgb_offset"])
        rgb = fh.read(row["rgb_size"])
        fh.seek(row["ovl_offset"])
        ovl = fh.read(row["ovl_size"])
    return codec.decode(rgb, ovl)


def iter_shard(path: str | Path):  # type: ignore[no-untyped-def]
    """Stream one shard sequentially: yields (key, tensor, meta)."""
    parts: dict[str, dict[str, bytes]] = defaultdict(dict)
    with tarfile.open(path, "r") as tar:
        for m in tar:
            key, kind = m.name.split(".", 1)
            data = tar.extractfile(m).read()  # type: ignore[union-attr]
            parts[key][kind] = data
            if len(parts[key]) == 3:
                p = parts.pop(key)
                yield key, codec.decode(p["rgb.jpg"], p["ovl.png"]), json.loads(p["json"])


# ------------------------------------------------------------------ one split
def write_split(split_name: str, labels_path: str | Path, splits_path: str | Path, cache: str | Path,
                out: str | Path, shard_mb: float = 1000, workers: int = 4, force: bool = False,
                log: ServiceLog | None = None) -> str:
    log = log or ServiceLog("shards")
    split = load_splits(splits_path)
    from ecgqg.contracts import Provenance

    labels = load_labels(labels_path, expect=Provenance(split_hash=split.hash))
    labels_sha = sha256_file(labels_path)
    from ecgqg.contracts import read_provenance

    digitizer_commit = read_provenance(labels_path).digitizer_commit
    out_dir = Path(out) / split_name
    man_path = out_dir / "manifest.json"
    if man_path.exists() and not force:
        try:
            old = load_shard_manifest(man_path, verify_files=True)
            if (old.labels_sha256 == labels_sha and old.provenance.split_hash == split.hash
                    and old.provenance.renderer_version == RENDERER_VERSION
                    and old.codec_version == codec.CODEC_VERSION):
                log.info(f"{split_name}: shards are up to date with their inputs; skipped (use --force)")
                return "skipped"
        except Exception as exc:  # noqa: BLE001 - a broken old shard set is simply rebuilt
            log.info(f"{split_name}: existing shards invalid ({exc}); rebuilding")

    ok = [r for r in labels if r.split == split_name and r.label_status == "ok"]
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ok:
        by_image[r.image_id].append(r.model_dump())
    images = sorted(by_image)
    for iid in images:
        by_image[iid].sort(key=lambda d: REGION_ORDER[d["region_id"]])
    jobs = [(str(cache), iid, by_image[iid]) for iid in images]

    tmp = Path(out) / f".tmp-{split_name}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shard_set = _ShardSet(tmp, int(shard_mb * 1e6))
    skipped: list[SkippedRegion] = []
    rng = np.random.default_rng(SHUFFLE_SEED)
    buffer: list[tuple] = []
    shuffle = split_name == "train"
    log.info(f"{split_name}: rendering {len(ok)} regions from {len(images)} images with {workers} workers")

    def _emit(sample: tuple) -> None:
        if not shuffle:
            shard_set.add(*sample)
            return
        buffer.append(sample)
        if len(buffer) >= SHUFFLE_BUFFER:
            shard_set.add(*buffer.pop(int(rng.integers(len(buffer)))))

    try:
        if workers > 1 and len(jobs) > 1:
            with get_context("spawn").Pool(workers) as pool:
                for samples, skips in pool.imap(_render_image, jobs, chunksize=2):
                    for s in samples:
                        _emit(s)
                    skipped.extend(SkippedRegion(image_id=a, region_id=b, reason=c) for a, b, c in skips)
        else:
            for job in jobs:
                samples, skips = _render_image(job)
                for s in samples:
                    _emit(s)
                skipped.extend(SkippedRegion(image_id=a, region_id=b, reason=c) for a, b, c in skips)
        while buffer:
            shard_set.add(*buffer.pop(int(rng.integers(len(buffer)))))
        shard_set.finish()

        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pylist(shard_set.rows) if shard_set.rows else pa.table({"key": pa.array([], pa.string())})
        pq.write_table(table, tmp / "samples.parquet")
        man = ShardManifest(
            schema_version="1.0", split=split_name,
            provenance=provenance(split_hash=split.hash, renderer_version=RENDERER_VERSION,
                                  digitizer_commit=digitizer_commit or "unknown"),
            codec_version=codec.CODEC_VERSION, labels_sha256=labels_sha, n_samples=len(shard_set.rows),
            n_images=len({r["image_id"] for r in shard_set.rows}),
            n_records=len({r["record_id"] for r in shard_set.rows}), shards=shard_set.entries,
            samples_sha256=sha256_file(tmp / "samples.parquet"), skipped=skipped)
        save_shard_manifest(man, tmp / "manifest.json")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.replace(tmp, out_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    total = sum(e.n_bytes for e in man.shards)
    log.event("split_done", echo=f"{split_name}: {man.n_samples} samples, {len(man.shards)} shard(s), "
                                 f"{total / 1e6:.1f} MB ({total / max(man.n_samples, 1) / 1e3:.0f} kB/sample), "
                                 f"{len(skipped)} skipped",
              split=split_name, n_samples=man.n_samples, n_images=man.n_images, n_shards=len(man.shards),
              bytes=total, skipped=len(skipped))
    return "written"


def run(split: str, labels: str, splits: str, cache: str, out: str, shard_mb: float = 1000, workers: int = 4,
        force: bool = False) -> int:
    log = ServiceLog("shards")
    names = SPLITS if split == "all" else (split,)
    for name in names:
        write_split(name, labels, splits, cache, out, shard_mb, workers, force, log)
    return 0
