from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from chimera.parsers.audio import AUDIO_SUFFIXES
from chimera.parsers.image import IMAGE_SUFFIXES
from chimera.parsers.video import VIDEO_SUFFIXES


@dataclass(frozen=True, slots=True)
class MediaCandidate:
    path: Path
    root: Path

    @property
    def relative_path(self) -> str:
        try:
            return self.path.relative_to(self.root).as_posix()
        except ValueError:
            return self.path.name


def _iter_media(path: Path, suffixes: set[str], recursive: bool) -> Iterator[MediaCandidate]:
    resolved = path.expanduser().resolve()
    if resolved.is_file():
        if resolved.suffix.lower() in suffixes:
            yield MediaCandidate(resolved, resolved.parent)
        return
    if not resolved.is_dir():
        raise FileNotFoundError(f"Source path does not exist: {resolved}")
    iterator = resolved.rglob("*") if recursive else resolved.glob("*")
    for candidate in sorted(iterator):
        if candidate.is_file() and candidate.suffix.lower() in suffixes:
            yield MediaCandidate(candidate, resolved)


def iter_image_files(path: Path, *, recursive: bool = True) -> Iterator[MediaCandidate]:
    yield from _iter_media(path, set(IMAGE_SUFFIXES), recursive)


def iter_audio_files(path: Path, *, recursive: bool = True) -> Iterator[MediaCandidate]:
    yield from _iter_media(path, set(AUDIO_SUFFIXES), recursive)


def iter_video_files(path: Path, *, recursive: bool = True) -> Iterator[MediaCandidate]:
    yield from _iter_media(path, set(VIDEO_SUFFIXES), recursive)
