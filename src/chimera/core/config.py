from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class StorageConfig:
    root: Path

    @property
    def database_path(self) -> Path:
        return self.root / "vault.db"

    @property
    def raw_path(self) -> Path:
        return self.root / "raw"

    @property
    def normalized_path(self) -> Path:
        return self.root / "normalized"

    @property
    def assets_path(self) -> Path:
        return self.root / "assets"

    @property
    def derived_path(self) -> Path:
        return self.root / "derived"

    @property
    def exports_path(self) -> Path:
        return self.root / "exports"

    @property
    def indexes_path(self) -> Path:
        return self.root / "indexes"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for path in (
            self.raw_path,
            self.normalized_path,
            self.assets_path,
            self.derived_path,
            self.exports_path,
            self.indexes_path,
        ):
            path.mkdir(parents=True, exist_ok=True)
