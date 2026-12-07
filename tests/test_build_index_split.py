"""B1 dataset indexer and B2 split manager."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from build_helpers import make_dataset, write_image

from ecgqg.build import index as B1
from ecgqg.build import split as B2
from ecgqg.contracts import ContractError, load_index, load_index_rejects, load_splits
from ecgqg.core.adapter import image_id_of


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "db"
    make_dataset(root)
    return root


def _index(root: Path, tmp: Path) -> tuple[list, list, dict]:
    out = tmp / "work" / "index.parquet"
    assert B1.run(str(root), str(out), workers=1) == 0
    report = json.loads((out.parent / "index_report.json").read_text())
    return load_index(out), load_index_rejects(out.parent / "index_rejects.parquet"), report


def test_index_accounts_for_every_file(dataset: Path, tmp_path: Path) -> None:
    # defects: an unreadable image, a low-resolution one, a duplicate, an unknown variant, a stray
    # file and a record without ground truth
    (dataset / "D0/D0_000001/D0_000001_05.png").write_bytes(b"not an image")
    write_image(dataset / "D0/D0_000002/D0_000002_05.png", 999, size=(900, 700))
    shutil.copy(dataset / "D0/D0_000003/D0_000003_04.png", dataset / "D0/D0_000003/D0_000003_10.png")
    write_image(dataset / "D1/D1_000001/D1_000001_99.jpeg", 1000)
    (dataset / "D1/D1_000002/notes.txt").write_text("x")
    (dataset / "D1/D1_000003/D1_000003.dat").unlink()
    rows, rejects, report = _index(dataset, tmp_path)

    reasons = Counter(r.reason for r in rejects)
    assert reasons["NOT_RASTER"] == 12                      # one PDF per D0/D1 record
    assert reasons["EXCLUDED_SOURCE"] == 3                  # D2: 2 images + 1 PDF
    assert reasons["UNREADABLE_IMAGE"] == 1 and reasons["LOW_RESOLUTION"] == 1
    assert reasons["DUPLICATE_IMAGE"] == 1 and reasons["UNKNOWN_VARIANT"] == 1
    assert reasons["UNEXPECTED_FILE"] == 1
    assert reasons["NO_GROUND_TRUTH"] == 2                  # both images of D1_000003
    assert report["unaccounted_files"] == []
    # every raster file of an included record is in exactly one table
    paths = [r.path for r in rows] + [r.path for r in rejects]
    assert len(paths) == len(set(paths))
    assert len(rows) == 6 * 3 + 6 * 2 - 2 + 0               # D1_000003 lost both images
    # image_id is the adapter's, variants map to acquisition and tags
    r = next(r for r in rows if r.path == "D0/D0_000004/D0_000004_06.png")
    assert r.image_id == image_id_of((dataset / r.path).read_bytes())
    assert (r.acquisition, r.source, r.layout) == ("photo", "ptbxl", "standard")
    assert next(r for r in rows if r.variant == "02").acquisition == "other"
    assert next(r for r in rows if r.group == "D1" and r.variant == "05").artifact_tags == ["grayscale"]
    assert max(r.truth_limb_dev_mv for r in rows) < 0.002   # fixture truth obeys the limb relations


def test_index_skips_when_inputs_unchanged(dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "work" / "index.parquet"
    assert B1.run(str(dataset), str(out), workers=1) == 0
    mtime = out.stat().st_mtime_ns
    assert B1.run(str(dataset), str(out), workers=1) == 0
    assert out.stat().st_mtime_ns == mtime
    write_image(dataset / "D0/D0_000001/D0_000001_07.png", 4242)
    assert B1.run(str(dataset), str(out), workers=1) == 0
    assert out.stat().st_mtime_ns != mtime
    assert any(r.variant == "07" for r in load_index(out))


def test_split_assignment_properties() -> None:
    recs = {f"D0_{i:06d}": "ptbxl" for i in range(977)} | {f"D1_{i:06d}": "emory" for i in range(1000)}
    a = B2.assign(recs, 17)
    assert a == B2.assign(dict(reversed(list(recs.items()))), 17)          # order-independent
    assert a != B2.assign(recs, 18)
    for src, n in (("ptbxl", 977), ("emory", 1000)):
        c = Counter(s for r, s in a.items() if recs[r] == src)
        assert c["test"] == round(0.15 * n) and c["calib"] == round(0.15 * n)
        n_train = n - c["test"] - c["calib"]
        assert c["val"] == round(0.10 * n_train) and c["train"] == n_train - c["val"]
    forced = {"D0_000001", "D1_000002"}
    b = B2.assign(recs, 17, forced)
    assert all(b[r] == "train" for r in forced)


def test_split_cli_refuses_a_different_split(dataset: Path, tmp_path: Path) -> None:
    out_idx = tmp_path / "work" / "index.parquet"
    B1.run(str(dataset), str(out_idx), workers=1)
    out = tmp_path / "work" / "splits.json"
    assert B2.run(str(out_idx), str(out), seed=17) == 0
    first = load_splits(out)
    assert B2.run(str(out_idx), str(out), seed=17) == 0                    # same result: no-op
    assert B2.run(str(out_idx), str(out), seed=5) == 3                     # different: refused
    assert load_splits(out).hash == first.hash
    assert B2.run(str(out_idx), str(out), seed=5, force=True) == 0
    assert load_splits(out).hash != first.hash
    # every indexed record is assigned exactly once, and its images follow it
    rows = load_index(out_idx)
    assert {r.record_id for r in rows} == set(load_splits(out).records)
    with pytest.raises(ContractError):
        load_splits(out, expect_hash=first.hash)
