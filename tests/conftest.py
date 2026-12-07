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
