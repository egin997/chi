from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from chimera.parsers.text import SUPPORTED_SUFFIXES


@dataclass(frozen=True, slots=True)
class FileCandidate:
    path: Path
    root: Path

    @property
    def relative_path(self) -> str:
        try:
            return self.path.relative_to(self.root).as_posix()
        except ValueError:
            return self.path.name


def iter_text_files(path: Path, recursive: bool = True) -> Iterator[FileCandidate]:
    resolved = path.expanduser().resolve()
    if resolved.is_file():
        if resolved.suffix.lower() in SUPPORTED_SUFFIXES:
            yield FileCandidate(path=resolved, root=resolved.parent)
        return
    if not resolved.is_dir():
        raise FileNotFoundError(f"Source path does not exist: {resolved}")
    iterator = resolved.rglob("*") if recursive else resolved.glob("*")
    for candidate in sorted(iterator):
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES:
            yield FileCandidate(path=candidate, root=resolved)
