"""A2 Digitizer adapter: runs the vendored Open-ECG-Digitizer and returns a DigitizerResult
that satisfies the contract, or an ImageFailure; never a partial result."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from checks import result_errors, trace_on_ink
from conftest import digitizer_available, ptbxl_records

from ecgqg.contracts import DigitizerResult, ImageFailure
from ecgqg.contracts.versions import SIGNAL_KEYS, STANDARD_REGION_IDS

pytestmark = pytest.mark.digitizer
requires = pytest.mark.skipif(not digitizer_available(), reason="run scripts/fetch_digitizer.sh first")
ROOT = Path(__file__).resolve().parents[1]


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def adapter():
    from ecgqg.core.adapter import DigitizerAdapter

    dev = _device()
    return DigitizerAdapter(device=dev, timeout_s=None if dev == "cpu" else 60)


@pytest.fixture(scope="module")
def scan_page(tmp_path_factory):
    from synth_pages import make_page, write_page

    recs = ptbxl_records()
    if not recs:
        pytest.skip("PTB-XL records not in data/ptbxl")
    page = make_page(recs[0], "scan", seed=7)
    p = tmp_path_factory.mktemp("pages") / "scan.jpg"
    write_page(page, p)
    return p, page.truth


def test_only_the_adapter_imports_the_digitizer():
    pattern = re.compile(r"^\s*(from src[\. ]|import src\b)", re.M)
    offenders = [p for p in (ROOT / "src" / "ecgqg").rglob("*.py")
                 if p.name != "adapter.py" and pattern.search(p.read_text())]
    assert not offenders


def test_unreadable_file(tmp_path):
    from ecgqg.core.adapter import image_id_of, load_image

    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"not an image")
    f = load_image(bad)
    assert isinstance(f, ImageFailure) and f.reason == "UNREADABLE"
    assert f.image_id == image_id_of(b"not an image")


@requires
def test_rejects_a_mismatched_vendor(monkeypatch):
    from ecgqg.core import adapter as A

    monkeypatch.setattr(A, "DIGITIZER_COMMIT", "f" * 40)
    with pytest.raises(RuntimeError, match="expected"):
        A.DigitizerAdapter._verify_vendor()
    monkeypatch.setattr(A, "DIGITIZER_WEIGHTS_SHA256", {"unet_weights_07072025.pt": "0" * 64})
    monkeypatch.setattr(A, "DIGITIZER_COMMIT", A._vendored_commit(A.DIGITIZER_DIR))
    with pytest.raises(RuntimeError, match="sha256"):
        A.DigitizerAdapter._verify_vendor()


@requires
def test_standard_page_returns_full_contract(adapter, scan_page):
    from ecgqg.core.adapter import DIGITIZER_COMMIT, load_image

    path, truth = scan_page
    img = load_image(path)
    res = adapter.digitize(img)
    assert isinstance(res, DigitizerResult), getattr(res, "message", "")
    assert res.layout_id == "standard_3x4_rhythmII"
    assert sorted(r.region_id for r in res.regions) == sorted(STANDARD_REGION_IDS)
    assert sorted(res.signals) == sorted(SIGNAL_KEYS)
    assert res.digitizer_commit == DIGITIZER_COMMIT and res.image_id == img.image_id
    assert res.trace_prob is not None and res.trace_prob.shape == res.straightened.shape[:2]
    assert set(res.derived_fields) == {"mm_per_s", "mm_per_mv", "regions.box", "regions.x_at_t0",
                                       "regions.baseline_row", "grid_origin"}
    # the digitizer's implied paper speed and gain agree with the printed 25 mm/s, 10 mm/mV
    assert res.mm_per_s == pytest.approx(25.0, abs=1.0)
    assert res.mm_per_mv == pytest.approx(10.0, abs=0.5)
    # signals are the right leads in the right windows: small error against the truth
    errs = result_errors(res, truth)
    assert np.median(list(errs.values())) < 0.05, errs
    # the result's geometry draws the signals back onto the ink
    from ecgqg.core.renderer import render_all

    on_ink = [trace_on_ink(li) for li in render_all(res)]
    assert np.median(on_ink) > 0.9


@requires
def test_deterministic(adapter, scan_page):
    from ecgqg.core.adapter import load_image

    a = adapter.digitize(load_image(scan_page[0]))
    b = adapter.digitize(load_image(scan_page[0]))
    assert np.array_equal(a.straightened, b.straightened)
    assert all(np.array_equal(a.signals[k], b.signals[k], equal_nan=True) for k in a.signals)
    assert a.regions == b.regions


@requires
def test_blank_page_fails_cleanly(adapter, tmp_path):
    from ecgqg.core.adapter import load_image

    p = tmp_path / "blank.png"
    cv2.imwrite(str(p), np.full((1700, 2200, 3), 250, np.uint8))
    f = adapter.digitize(load_image(p))
    assert isinstance(f, ImageFailure)
    assert f.reason in ("NO_GRID", "NO_LAYOUT", "DIGITIZER_ERROR")


@requires
def test_timeout(scan_page):
    from ecgqg.core.adapter import DigitizerAdapter, load_image

    slow = DigitizerAdapter(device=_device(), timeout_s=0.05)
    f = slow.digitize(load_image(scan_page[0]))
    assert isinstance(f, ImageFailure) and f.reason == "TIMEOUT"
