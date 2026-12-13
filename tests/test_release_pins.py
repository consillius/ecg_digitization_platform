"""The inference environment is pinned in one consistent way (ADR-002, ADR-034, ADR-046).

The digitizer is not a pip package in the lock: `make setup` runs scripts/fetch_digitizer.sh,
which checks out one commit and verifies its two weight files, and the adapter refuses any other
commit or weights at run time. These tests keep the two places that name that version in step,
and check that every package the inference path imports is pinned in both locks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCKS = [ROOT / "requirements" / "macos.txt", ROOT / "requirements" / "linux-cuda.txt"]


def _fetch_script_pins() -> tuple[str, dict[str, str]]:
    text = (ROOT / "scripts" / "fetch_digitizer.sh").read_text()
    commit = re.search(r'^COMMIT="([0-9a-f]{40})"', text, re.M)
    weights = dict(re.findall(r'^\s*"(\S+\.pt) ([0-9a-f]{64}) \d+"', text, re.M))
    assert commit and weights, "fetch_digitizer.sh no longer has the expected COMMIT/WEIGHTS layout"
    return commit.group(1), weights


def test_fetch_script_and_adapter_pin_the_same_digitizer() -> None:
    from ecgqg.core.adapter import DIGITIZER_COMMIT, DIGITIZER_WEIGHTS_SHA256

    commit, weights = _fetch_script_pins()
    assert commit == DIGITIZER_COMMIT
    assert weights == dict(DIGITIZER_WEIGHTS_SHA256)


@pytest.mark.parametrize("lock", LOCKS, ids=lambda p: p.name)
@pytest.mark.parametrize("package", [
    # the digitizer's imports on the inference path (pyproject: Open-ECG-Digitizer runtime dependencies)
    "torch", "torchvision", "yacs", "scikit-image", "matplotlib", "opencv-python-headless", "numpy", "scipy",
    # the inspector and the bundle format
    "timm", "safetensors",
])
def test_inference_packages_are_pinned_exactly(lock: Path, package: str) -> None:
    assert re.search(rf"^{re.escape(package)}==\S+", lock.read_text(), re.M | re.I), f"{package} not pinned in {lock}"
