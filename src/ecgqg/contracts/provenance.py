"""Provenance carried by every artifact (section 10, "Versioning and provenance").

Schema version is checked per format by each loader. The other four values live here.
A loader passes the values it expects; any expected value that differs is refused.
A value left as None in `expect` is not checked (ADR-007: code_commit is recorded
on every artifact but only enforced where a caller asks for it).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ._base import ContractModel
from .errors import ContractError


class Provenance(ContractModel):
    digitizer_commit: str | None = None
    renderer_version: str | None = None
    split_hash: str | None = None
    code_commit: str | None = None


def check_provenance(found: Provenance, expect: Provenance, file: str | Path | None = None) -> None:
    for name in Provenance.model_fields:
        want = getattr(expect, name)
        if want is not None and getattr(found, name) != want:
            raise ContractError(name, f"expected '{want}', found '{getattr(found, name)}'", file)


def current_code_commit(repo: str | Path | None = None) -> str:
    """The git commit of this code, with '+dirty' when the tree has uncommitted changes."""
    repo = Path(repo) if repo else Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
