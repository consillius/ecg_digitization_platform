import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))

PTBXL = ROOT / "data" / "ptbxl"


def ptbxl_records() -> list[Path]:
    return sorted(p.with_suffix("") for p in PTBXL.glob("*_hr.hea")) if PTBXL.exists() else []


def digitizer_available() -> bool:
    from ecgqg.core import adapter

    return (adapter.DIGITIZER_DIR / ".git").exists() and all(
        (adapter.WEIGHTS_DIR / n).exists() for n in adapter.DIGITIZER_WEIGHTS_SHA256)


@pytest.fixture(scope="session")
def fixture_result():
    from fixtures import make_result

    return make_result(0)


@pytest.fixture(autouse=True)
def _service_logs(tmp_path, monkeypatch):
    """Build-plane services log to logs/<service>/; keep test runs out of the repository."""
    monkeypatch.setenv("ECGQG_LOGS", str(tmp_path / "logs"))


@pytest.fixture(scope="session")
def learn_shards(tmp_path_factory):
    """Train and val shard splits for the C1 tests: B4 + B5 on the three-image case of the label
    tests (32 regions: an exact copy and one with injected errors), relabelled as train and val."""
    import shutil

    from test_build_labels import _write_case

    from ecgqg.build import labels as B4
    from ecgqg.build import shards as B5
    from ecgqg.contracts import load_shard_manifest, save_shard_manifest

    tmp = tmp_path_factory.mktemp("learn_shards")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ECGQG_LOGS", str(tmp / "logs"))
        idx, spl, cache, _ = _write_case(tmp)
        labels = tmp / "labels.parquet"
        B4.run(str(cache), str(idx), str(spl), str(labels), workers=1)
        out = tmp / "shards"
        assert B5.run("calib", str(labels), str(spl), str(cache), str(out), workers=1) == 0
    for split in ("train", "val"):
        shutil.copytree(out / "calib", out / split)
        man = load_shard_manifest(out / split / "manifest.json")
        save_shard_manifest(man.model_copy(update={"split": split}), out / split / "manifest.json")
    return out


@pytest.fixture(scope="session")
def tiny_ensemble(learn_shards, tmp_path_factory):
    """Two finished one-epoch members (seeds 0 and 1) on learn_shards, and the machine file they
    share (C2, C3 and C4 tests)."""
    import yaml
    from learn_helpers import tiny_config

    from ecgqg.learn import train as T

    root = tmp_path_factory.mktemp("ens")
    cfg = tiny_config(model={"schedule": {"max_epochs": 1}})
    runs = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ECGQG_LOGS", str(root / "logs"))
        for seed in (0, 1):
            out = root / "ens_t" / f"seed{seed}"
            assert T.Trainer(cfg, seed, out, learn_shards).run() == T.EXIT_OK
            runs.append(out)
    machine = root / "cpu.yaml"
    machine.write_text(yaml.safe_dump(cfg.machine.model_dump(mode="json")))
    return runs, machine


@pytest.fixture(scope="session")
def tiny_chain(tiny_ensemble, learn_shards, tmp_path_factory):
    """The tiny members' calibration scores (C2) and their calibration (C3). The fixture has 32
    regions, so the grid starts at 22 units: the fewest with which a set without bad regions passes
    at α = 0.1 (0.9^22 < δ). The headline point then has a threshold; the α = 0.05 points stay
    accept_none."""
    import yaml

    from ecgqg.learn import calibrate as C3
    from ecgqg.learn import score as C2

    runs, machine = tiny_ensemble
    root = tmp_path_factory.mktemp("chain")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ECGQG_LOGS", str(root / "logs"))
        pred = root / "pred" / "calib_ens_t.parquet"
        assert C2.run([str(r) for r in runs], "calib", pred, str(learn_shards), str(machine), workers=0) == 0
        grid = root / "grid.yaml"
        grid.write_text(yaml.safe_dump(C3.load_grid(C3.default_grid_file()).model_dump() | {"min_accept": 22}))
        cal = root / "cal" / "calibration.json"
        assert C3.run(str(pred), str(learn_shards.parent / "labels.parquet"),
                      str(learn_shards.parent / "splits.json"), str(cal), grid=str(grid)) == 0
    return {"runs": [str(r) for r in runs], "pred": pred, "cal": cal, "shards": learn_shards, "machine": machine}
