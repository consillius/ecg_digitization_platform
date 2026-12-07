"""The one exception every contract check raises."""

from __future__ import annotations

from pathlib import Path


class ContractError(ValueError):
    """An artifact failed validation. Names the file (when there is one) and the field."""

    def __init__(self, field: str, message: str, file: str | Path | None = None) -> None:
        self.field = field
        self.file = str(file) if file is not None else None
        self.message = message
        where = f"{self.file}: " if self.file else ""
        super().__init__(f"{where}field '{field}': {message}")

    def with_file(self, file: str | Path) -> ContractError:
        return ContractError(self.field, self.message, file)
