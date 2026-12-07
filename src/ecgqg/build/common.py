"""Plumbing shared by the build-plane services: JSON-lines logs, input stamps and hashing.

Logs (section 10): each service writes JSON lines to logs/<service>/<UTC time>.jsonl and
echoes a short human line to stderr. The log root is $ECGQG_LOGS, default ./logs.

Stamps (section 5.1): a step is skipped when its output exists and was made from the same
inputs. A stamp is a small JSON file beside the output holding the hashes of the inputs.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from ecgqg.contracts import Provenance, current_code_commit
from ecgqg.contracts._base import read_json, write_json
from ecgqg.contracts.bundle import sha256_file

__all__ = ["ServiceLog", "sha256_file", "sha256_json", "stamp_path", "is_fresh", "write_stamp", "provenance"]


def _utc() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class ServiceLog:
    def __init__(self, service: str, root: str | Path | None = None, quiet: bool = False) -> None:
        root = Path(root or os.environ.get("ECGQG_LOGS", "logs"))
        self.dir = root / service
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%S")
        self.path = self.dir / f"{stamp}-{os.getpid()}.jsonl"
        self.service = service
        self.quiet = quiet
        self._t0 = time.monotonic()

    def event(self, event: str, echo: str | None = None, **fields: Any) -> None:
        rec = {"t": _utc(), "service": self.service, "event": event, **fields}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        if echo is not None and not self.quiet:
            print(f"[{self.service} {time.monotonic() - self._t0:7.1f}s] {echo}", file=sys.stderr, flush=True)

    def info(self, msg: str, **fields: Any) -> None:
        self.event("info", echo=msg, message=msg, **fields)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def stamp_path(output: str | Path) -> Path:
    output = Path(output)
    return output.parent / f"{output.name}.stamp.json"


def is_fresh(output: str | Path, inputs: dict[str, Any]) -> bool:
    """True when `output` exists and its stamp records exactly these inputs."""
    output, sp = Path(output), stamp_path(output)
    if not output.exists() or not sp.exists():
        return False
    try:
        return read_json(sp).get("inputs") == json.loads(json.dumps(inputs, default=str))
    except Exception:  # noqa: BLE001 - an unreadable stamp means "not fresh"
        return False


def write_stamp(output: str | Path, inputs: dict[str, Any]) -> None:
    write_json(stamp_path(output), {"inputs": json.loads(json.dumps(inputs, default=str)), "written_at": _utc(),
                                    "code_commit": current_code_commit()})


def provenance(split_hash: str | None = None, renderer_version: str | None = None,
               digitizer_commit: str | None = None) -> Provenance:
    return Provenance(digitizer_commit=digitizer_commit, renderer_version=renderer_version, split_hash=split_hash,
                      code_commit=current_code_commit())
