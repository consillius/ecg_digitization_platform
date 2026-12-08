"""A stand-in for DigitizerAdapter, loaded by the data engine's worker processes in tests
(`--adapter fake_adapter:FakeAdapter`). Its behaviour is chosen by the image file name:

    *hang*   sleeps for an hour without honouring the timeout (a native-code hang)
    *crash*  kills its own process (a segfault-like death)
    *fail*   returns ImageFailure(NO_GRID)
    *slow*   takes 0.4 s, then succeeds
    *upside* succeeds after a second pass turned 180 degrees (reported in last_info, ADR-032)
    *oom*    fails with CUDA out of memory while $FAKE_ADAPTER_OOM is set, else succeeds
    other    returns the hand-built fixture result with this image's id

Every call is appended to $FAKE_ADAPTER_LOG (one image id per line) so tests can count work.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from fixtures import make_result

from ecgqg.contracts import ImageFailure

_RESULT = None


class FakeAdapter:
    def __init__(self, device: str = "cpu", timeout_s: float | None = None, gpu_lock=None, **_kw) -> None:  # type: ignore[no-untyped-def]
        global _RESULT
        if _RESULT is None:
            _RESULT = make_result(0)[0]
        self.lock = gpu_lock
        self.delay = float(os.environ.get("FAKE_ADAPTER_DELAY", "0"))
        self.last_info: dict = {}

    def digitize(self, image):  # type: ignore[no-untyped-def]
        name = Path(image.source_path).stem
        self.last_info = {"orientation_deg": 180, "passes": 2} if "upside" in name else \
            {"orientation_deg": 0, "passes": 1}
        log = os.environ.get("FAKE_ADAPTER_LOG")
        if log:
            with open(log, "a") as fh:
                fh.write(f"{image.image_id}\n")
        if "hang" in name:
            time.sleep(3600)
        if "crash" in name:
            os._exit(7)
        if "oom" in name and os.environ.get("FAKE_ADAPTER_OOM"):
            return ImageFailure(image_id=image.image_id, reason="DIGITIZER_ERROR",
                                message="OutOfMemoryError: CUDA out of memory. Tried to allocate 2.09 GiB.")
        if "fail" in name:
            return ImageFailure(image_id=image.image_id, reason="NO_GRID", message="fake: no grid")
        if self.lock is not None:
            with self.lock:
                time.sleep(0.01)
        time.sleep(0.4 if "slow" in name else self.delay)
        res = _RESULT.model_copy()
        res.image_id = image.image_id
        return res
