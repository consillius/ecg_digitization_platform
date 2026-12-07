"""4.4 Split file: produced once by the split manager (B2); its hash is stored in every
downstream artifact. The hash is sha256 over the sorted "record_id:split" lines, so it
changes if and only if some record's assignment changes."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from ._base import ContractModel, check_schema_version, read_json, write_json
from .versions import SCHEMA_VERSIONS, SPLITS

SCHEMA = SCHEMA_VERSIONS["split_file"]


def split_hash(records: dict[str, str]) -> str:
    lines = "\n".join(f"{rid}:{records[rid]}" for rid in sorted(records))
    return hashlib.sha256(lines.encode()).hexdigest()


class SplitFile(ContractModel):
    schema_version: Literal["1.0"]
    seed: int
    hash: str
    records: dict[str, str]

    @model_validator(mode="after")
    def _check(self) -> SplitFile:
        bad = {r: s for r, s in self.records.items() if s not in SPLITS}
        if bad:
            raise ValueError(f"records: unknown split for {list(bad)[:5]}")
        if not self.records:
            raise ValueError("records: empty")
        if self.hash != split_hash(self.records):
            raise ValueError("hash: does not match the records")
        return self

    @classmethod
    def build(cls, records: dict[str, str], seed: int) -> SplitFile:
        return cls.checked({"schema_version": SCHEMA, "seed": seed, "hash": split_hash(records),
                            "records": dict(sorted(records.items()))})


def save_splits(split: SplitFile, path: str | Path) -> None:
    write_json(path, split.revalidate(path).model_dump())


def load_splits(path: str | Path, expect_hash: str | None = None) -> SplitFile:
    data = read_json(path)
    check_schema_version(data.get("schema_version"), SCHEMA, path)
    split = SplitFile.checked(data, path)
    if expect_hash is not None and split.hash != expect_hash:
        from .errors import ContractError
        raise ContractError("hash", f"expected '{expect_hash}', found '{split.hash}'", path)
    return split
