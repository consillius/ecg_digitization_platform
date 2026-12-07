"""B5 shard writer and the lead-input codec."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from fixtures import make_result
from test_build_labels import _write_case

from ecgqg.build import labels as B4
from ecgqg.build import shards as B5
from ecgqg.contracts import ContractError, Provenance, load_digitizer_result, load_shard_manifest
from ecgqg.core import codec
from ecgqg.core.renderer import RENDERER_VERSION, render


def test_codec_roundtrip_is_stable() -> None:
    res, _ = make_result(1)
    t = render(res, "V2").tensor
    c = codec.canonical(t)
    assert c.shape == t.shape and c.dtype == np.uint8
    assert np.array_equal(c[3:], t[3:])                           # overlays are lossless
    assert np.abs(c[:3].astype(int) - t[:3]).mean() < 2.0         # RGB is JPEG q95 4:4:4
    assert np.array_equal(codec.canonical(t), c)                  # deterministic
    assert np.array_equal(codec.decode(*codec.encode(t)), c)


@pytest.fixture()
def built(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    idx, spl, cache, _ = _write_case(tmp_path)
    labels = tmp_path / "labels.parquet"
    B4.run(str(cache), str(idx), str(spl), str(labels), workers=1)
    return labels, spl, cache, tmp_path / "shards"


def test_shards_hold_exactly_the_canonical_renders(built) -> None:  # type: ignore[no-untyped-def]
    labels, spl, cache, out = built
    assert B5.run("calib", str(labels), str(spl), str(cache), str(out), shard_mb=0.5, workers=1) == 0
    d = out / "calib"
    man = load_shard_manifest(d / "manifest.json", verify_files=True,
                              expect=Provenance(renderer_version=RENDERER_VERSION))
    assert man.n_samples == 32 and man.n_images == 2 and man.n_records == 1 and not man.skipped
    assert len(man.shards) > 1                                    # rolled over at 0.5 MB
    rows = pq.read_table(d / "samples.parquet").to_pylist()
    assert len(rows) == 32
    results = {iid: load_digitizer_result(cache / iid) for iid in ("a" * 16, "b" * 16)}
    for row in rows:                                              # random access by byte offset
        want = codec.canonical(render(results[row["image_id"]], row["region_id"]).tensor)
        assert np.array_equal(B5.read_sample(d, row), want)
    streamed = [(k, t, m) for s in man.shards for k, t, m in B5.iter_shard(d / s.name)]
    assert [k for k, _, _ in streamed] == [r["key"] for r in rows]
    k, t, m = streamed[0]
    assert m["renderer_version"] == RENDERER_VERSION and np.isfinite(m["log_error"])
    assert np.array_equal(t, B5.read_sample(d, rows[0]))


def test_shards_are_reproducible_and_skipped_when_fresh(built) -> None:  # type: ignore[no-untyped-def]
    labels, spl, cache, out = built
    B5.run("calib", str(labels), str(spl), str(cache), str(out), workers=2)
    first = load_shard_manifest(out / "calib" / "manifest.json")
    mtime = (out / "calib" / "manifest.json").stat().st_mtime_ns
    assert B5.write_split("calib", labels, spl, cache, out) == "skipped"
    assert (out / "calib" / "manifest.json").stat().st_mtime_ns == mtime
    assert B5.write_split("calib", labels, spl, cache, out, force=True) == "written"
    again = load_shard_manifest(out / "calib" / "manifest.json")
    assert [s.sha256 for s in again.shards] == [s.sha256 for s in first.shards]   # byte-identical
    # an empty split still gets a valid manifest
    assert B5.write_split("test", labels, spl, cache, out) == "written"
    assert load_shard_manifest(out / "test" / "manifest.json").n_samples == 0
    # tampering is caught
    shard = out / "calib" / first.shards[0].name
    data = bytearray(shard.read_bytes())
    data[1000] ^= 0xFF
    shard.write_bytes(bytes(data))
    with pytest.raises(ContractError):
        load_shard_manifest(out / "calib" / "manifest.json", verify_files=True)
