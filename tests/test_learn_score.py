"""C2 scorer guarantees, on CPU with the tiny trainer config (same code as on CUDA)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from learn_helpers import tiny_config

from ecgqg.contracts import load_predictions, read_provenance
from ecgqg.learn import score as C2
from ecgqg.learn.data import EvalDataset, ShardSplit
from ecgqg.learn.model import Inspector


@pytest.fixture(scope="module")
def members(tiny_ensemble) -> tuple[list[Path], Path]:
    """Two finished one-epoch members (seeds 0 and 1) and the machine file they share."""
    return tiny_ensemble


def _direct(run: Path, split: ShardSplit) -> tuple[np.ndarray, np.ndarray]:
    """One member's outputs computed by hand, sample by sample."""
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    cfg = type(tiny_config().model).model_validate(ck["config"])
    net = Inspector(cfg, pretrained=False)
    net.load_state_dict(ck["model"])
    net.eval()
    ds = EvalDataset(split, cfg.input)
    with torch.no_grad():
        outs = [net(ds[i][0][None]) for i in range(split.n)]
    return np.array([float(s) for s, _ in outs]), np.stack([m[0].numpy() for _, m in outs])


def test_ensemble_table_matches_the_members(members, learn_shards: Path, tmp_path: Path) -> None:
    runs, machine = members
    out = tmp_path / "pred" / "calib_ens_t.parquet"
    assert C2.run([str(r) for r in runs], "calib", out, str(learn_shards), str(machine), batch=5, workers=0) == 0
    rows = load_predictions(out)
    split = ShardSplit(learn_shards, "calib", False)
    assert len(rows) == split.n
    assert [(r.image_id, r.region_id) for r in rows] == list(zip(split.image_id, split.region_id, strict=True))
    assert {r.model_id for r in rows} == {"ens_t"} and {r.split for r in rows} == {"calib"}
    u0, m0 = _direct(runs[0], split)
    u1, m1 = _direct(runs[1], split)
    got = np.array([r.members for r in rows])
    np.testing.assert_allclose(got, np.stack([u0, u1], axis=1), atol=1e-5)
    np.testing.assert_allclose([r.u for r in rows], (u0 + u1) / 2, atol=1e-5)
    np.testing.assert_allclose([r.sigma for r in rows], np.abs(u0 - u1) / 2, atol=1e-5)
    np.testing.assert_allclose(np.array([r.error_map_pred for r in rows]), (m0 + m1) / 2, atol=1e-5)
    # provenance comes from the shards; the report checks the labels and records the device
    prov = read_provenance(out)
    assert prov.split_hash == split.manifest.provenance.split_hash
    assert prov.renderer_version == split.manifest.provenance.renderer_version
    rep = json.loads((out.parent / f"{out.name}.report.json").read_text())
    assert rep["n"] == rep["manifest_n_samples"] == split.n and rep["device"]["device_class"] == "cpu"
    assert len(rep["members"]) == 2 and "spearman" in rep["ensemble"]


def test_rerun_is_skipped_and_force_reproduces_exactly(members, learn_shards: Path, tmp_path: Path) -> None:
    runs, machine = members
    out = tmp_path / "calib.parquet"
    args = ([str(r) for r in runs], "calib", out, str(learn_shards), str(machine))
    assert C2.run(*args, batch=4, workers=0) == 0
    first = [r.u for r in load_predictions(out)]
    mtime = out.stat().st_mtime_ns
    assert C2.run(*args, batch=4, workers=0) == 0
    assert out.stat().st_mtime_ns == mtime                     # up to date: not rewritten
    assert C2.run(*args, batch=4, workers=0, force=True) == 0
    assert out.stat().st_mtime_ns != mtime
    assert [r.u for r in load_predictions(out)] == first       # deterministic


def test_a_single_member_is_an_ensemble_of_one(members, learn_shards: Path, tmp_path: Path) -> None:
    runs, machine = members
    out = tmp_path / "calib_abl.parquet"
    assert C2.run([str(runs[0])], "calib", out, str(learn_shards), str(machine), model_id="abl", workers=0) == 0
    rows = load_predictions(out)
    assert all(r.sigma == 0.0 and r.members == [r.u] and r.model_id == "abl" for r in rows)


def test_members_trained_on_other_shards_are_refused(members, learn_shards: Path, tmp_path: Path) -> None:
    runs, machine = members
    ck = torch.load(runs[1] / "model.pt", map_location="cpu", weights_only=True)
    ck["provenance"]["split_hash"] = "0" * 64
    bad = tmp_path / "bad" / "model.pt"
    bad.parent.mkdir()
    torch.save(ck, bad)
    out = tmp_path / "calib.parquet"
    assert C2.run([str(runs[0]), str(bad)], "calib", out, str(learn_shards), str(machine), workers=0) == 2
    assert not out.exists()


def test_members_with_different_inputs_are_refused(members, learn_shards: Path, tmp_path: Path) -> None:
    runs, machine = members
    ck = torch.load(runs[1] / "model.pt", map_location="cpu", weights_only=True)
    ck["config"]["input"]["channels"] = [0, 1, 2]
    bad = tmp_path / "bad" / "model.pt"
    bad.parent.mkdir()
    torch.save(ck, bad)
    assert C2.run([str(runs[0]), str(bad)], "calib", tmp_path / "x.parquet", str(learn_shards), str(machine),
                  workers=0) == 2


def test_cli_score(members, learn_shards: Path, tmp_path: Path) -> None:
    from ecgqg.cli import main

    runs, machine = members
    out = tmp_path / "test_ens.parquet"
    assert main(["score", "--runs", *map(str, runs), "--split", "calib", "--out", str(out), "--shards",
                 str(learn_shards), "--machine", str(machine), "--workers", "0"]) == 0
    assert len(load_predictions(out)) == ShardSplit(learn_shards, "calib", False).n


def test_shards_from_another_label_build_are_scored_and_recorded(members, learn_shards: Path, tmp_path: Path) -> None:
    """Calibrating another device class labels its own digitization of the same split (ADR-044):
    a different label table is accepted, and the report says so."""
    runs, machine = members
    out = tmp_path / "calib.parquet"
    assert C2.run([str(r) for r in runs], "calib", out, str(learn_shards), str(machine), workers=0) == 0
    rep = json.loads((out.parent / f"{out.name}.report.json").read_text())
    assert rep["labels"]["same_as_training"] is True
    for r in runs:
        ck = torch.load(r / "model.pt", map_location="cpu", weights_only=True)
        ck["provenance"]["labels_sha256"] = "f" * 64
        (tmp_path / r.name).mkdir()
        torch.save(ck, tmp_path / r.name / "model.pt")
    out2 = tmp_path / "other.parquet"
    assert C2.run([str(tmp_path / r.name) for r in runs], "calib", out2, str(learn_shards), str(machine),
                  workers=0) == 0
    rep = json.loads((out2.parent / f"{out2.name}.report.json").read_text())
    assert rep["labels"]["same_as_training"] is False
    assert [r.u for r in load_predictions(out2)] == [r.u for r in load_predictions(out)]
