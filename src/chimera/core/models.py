from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class Asset:
    id: str
    kind: str
    path: str
    checksum: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OCRRegion:
    id: str
    ordinal: int
    text: str
    bbox: dict[str, float | str]
    confidence: float | None = None
    language: str | None = None
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    id: str
    ordinal: int
    start_ms: int
    end_ms: int
    text: str
    speaker: str | None = None
    confidence: float | None = None
    language: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VisionAnnotation:
    id: str
    task: str
    payload: dict[str, Any]
    fingerprint: str
    schema_version: str = "chimera.vision.v1"
    language: str | None = None
    license: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TemporalAnnotation:
    id: str
    task: str
    start_ms: int
    end_ms: int
    payload: dict[str, Any]
    fingerprint: str
    schema_version: str = "chimera.video.v1"
    language: str | None = None
    license: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VideoFrame:
    id: str
    ordinal: int
    timestamp_ms: int
    asset_id: str
    width: int
    height: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    kind: str
    locator: str
    metadata: dict[str, Any] = field(default_factory=dict)
    collected_at: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    source_id: str
    title: str
    content: str
    media_type: str
    language: str | None
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    license: dict[str, Any] = field(default_factory=dict)
    assets: tuple[Asset, ...] = ()
    raw_checksum: str = ""
    normalized_checksum: str = ""


@dataclass(frozen=True, slots=True)
class DatasetSample:
    id: str
    task: str
    input: dict[str, Any]
    output: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
