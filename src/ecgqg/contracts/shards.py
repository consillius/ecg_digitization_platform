"""Shard manifest: written by the shard writer (B5) next to one split's shards, read by the
trainer (C1) and the scorer (C2). It ties the shards to the label table, the split, the
renderer and the shard codec they were made with (ADR-022, ADR-026).

    <shards>/<split>/shard-00000.tar ...   tar members <key>.rgb.jpg, <key>.ovl.png, <key>.json
    <shards>/<split>/samples.parquet       one row per sample: shard, byte offsets, label
    <shards>/<split>/manifest.json         this format
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from ._base import ContractModel, check_schema_version, read_json, write_json
from .errors import ContractError
from .provenance import Provenance, check_provenance
from .versions import SCHEMA_VERSIONS, SPLITS

SCHEMA = SCHEMA_VERSIONS["shard_manifest"]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ShardEntry(ContractModel):
    name: str              # "shard-00000.tar"
    n_samples: int
    n_bytes: int
    sha256: str


class SkippedRegion(ContractModel):
    image_id: str
    region_id: str
    reason: str


class ShardManifest(ContractModel):
    schema_version: Literal["1.0"]
    split: str
    provenance: Provenance          # digitizer commit, renderer version, split hash, code commit
    codec_version: str
    labels_sha256: str              # the label table the shards were cut from
    n_samples: int
    n_images: int
    n_records: int
    shards: list[ShardEntry]
    samples_sha256: str             # samples.parquet
    skipped: list[SkippedRegion]

    @model_validator(mode="after")
    def _check(self) -> ShardManifest:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        for name in ("labels_sha256", "samples_sha256"):
            if not _SHA256.match(getattr(self, name)):
                raise ValueError(f"{name} must be a sha256 hex digest")
        if sum(s.n_samples for s in self.shards) != self.n_samples:
            raise ValueError("n_samples must equal the sum over shards")
        names = [s.name for s in self.shards]
        if len(set(names)) != len(names):
            raise ValueError("duplicate shard name")
        for s in self.shards:
            if not _SHA256.match(s.sha256):
                raise ValueError(f"shard {s.name}: sha256 must be a hex digest")
        for name in ("split_hash", "renderer_version", "digitizer_commit"):
            if getattr(self.provenance, name) is None:
                raise ValueError(f"provenance.{name} is required")
        return self


def save_shard_manifest(manifest: ShardManifest, path: str | Path) -> None:
    write_json(path, manifest.revalidate(path).model_dump())


def load_shard_manifest(path: str | Path, expect: Provenance | None = None,
                        verify_files: bool = False) -> ShardManifest:
    """Load and validate a manifest. With verify_files, every shard's size and sha256 and the
    samples table's sha256 are checked against the files beside it."""
    from .bundle import sha256_file

    data = read_json(path)
    check_schema_version(data.get("schema_version"), SCHEMA, path)
    m = ShardManifest.checked(data, path)
    if expect is not None:
        check_provenance(m.provenance, expect, path)
    if verify_files:
        root = Path(path).parent
        for s in m.shards:
            f = root / s.name
            if not f.exists() or f.stat().st_size != s.n_bytes or sha256_file(f) != s.sha256:
                raise ContractError("shards", f"{s.name} missing or does not match its size and hash", path)
        if sha256_file(root / "samples.parquet") != m.samples_sha256:
            raise ContractError("samples_sha256", "samples.parquet does not match", path)
    return m
