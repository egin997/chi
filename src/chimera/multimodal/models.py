from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from chimera.core.models import OCRRegion, TemporalAnnotation, TranscriptSegment, VisionAnnotation


@dataclass(frozen=True, slots=True)
class OCRResult:
    text: str
    regions: tuple[OCRRegion, ...]
    language: str | None
    engine: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TranscriptResult:
    text: str
    segments: tuple[TranscriptSegment, ...]
    language: str | None
    engine: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VisionResult:
    text: str
    annotations: tuple[VisionAnnotation, ...]
    language: str | None
    engine: dict[str, Any]
    license: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TTSResult:
    audio: bytes
    suffix: str
    media_type: str
    voice: dict[str, Any]
    engine: dict[str, Any]
    license: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VideoResult:
    text: str
    segments: tuple[TranscriptSegment, ...]
    annotations: tuple[TemporalAnnotation, ...]
    frame_timestamps_ms: tuple[int, ...]
    language: str | None
    engine: dict[str, Any]
    license: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
