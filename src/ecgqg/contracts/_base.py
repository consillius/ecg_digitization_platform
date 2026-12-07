"""Shared pydantic plumbing: every contract model validates on construction, and
read/write helpers turn pydantic errors into ContractError naming file and field."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from .errors import ContractError

M = TypeVar("M", bound="ContractModel")


class ContractModel(BaseModel):
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        frozen=False,
        validate_assignment=True,
    )

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as exc:
            raise as_contract_error(exc) from None

    @classmethod
    def checked(cls: type[M], data: dict[str, Any], file: str | Path | None = None) -> M:
        """Validate `data` into this model, raising ContractError on the first bad field."""
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise as_contract_error(exc, file) from None

    def revalidate(self: M, file: str | Path | None = None) -> M:
        """Re-run every validator (used by save_* before anything touches disk)."""
        data = {name: getattr(self, name) for name in type(self).model_fields}
        return type(self).checked(data, file)


def as_contract_error(exc: ValidationError, file: str | Path | None = None) -> ContractError:
    err = exc.errors()[0]
    field = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
    msg = err.get("msg", str(exc))
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, "):]
    return ContractError(field, msg, file)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write via a temp file in the same directory, then rename: complete or absent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_json(path: str | Path, obj: Any) -> None:
    atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode())


def read_json(path: str | Path) -> Any:
    try:
        with open(path, "rb") as fh:
            return json.loads(fh.read())
    except FileNotFoundError:
        raise ContractError("<file>", "file not found", path) from None
    except json.JSONDecodeError as exc:
        raise ContractError("<file>", f"not valid JSON: {exc}", path) from None


def check_schema_version(found: Any, expected: str, file: str | Path | None = None) -> None:
    if found != expected:
        raise ContractError("schema_version", f"expected '{expected}', found '{found}'", file)
