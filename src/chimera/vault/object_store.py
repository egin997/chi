from __future__ import annotations

from pathlib import Path

from chimera.core.errors import IntegrityError
from chimera.vault.deduplication import sha256_bytes


class ObjectStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, checksum: str, suffix: str = "") -> Path:
        safe_suffix = suffix if suffix.startswith(".") or not suffix else f".{suffix}"
        return self.root / checksum[:2] / f"{checksum}{safe_suffix}"

    def put_bytes(self, data: bytes, checksum: str, suffix: str = "") -> Path:
        if sha256_bytes(data) != checksum:
            raise IntegrityError("Content checksum mismatch before persistence")
        target = self.path_for(checksum, suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha256_bytes(target.read_bytes()) != checksum:
                raise IntegrityError(f"Existing object is corrupted: {target}")
            return target
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
        return target
