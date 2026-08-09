from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from chimera.core.models import TemporalAnnotation, TranscriptSegment
from chimera.multimodal.models import VideoResult
from chimera.multimodal.sidecar import (
    _confidence,
    _engine,
    _load_object,
    _non_empty_string,
    _validate_annotation_text,
    default_sidecar_path,
)
from chimera.vault.deduplication import sha256_text, stable_id

VIDEO_TASKS = {
    "frame_captioning",
    "temporal_question_answering",
    "action_event_description",
    "timestamped_transcript",
}


class VideoAnnotationEngine(Protocol):
    name: str

    def run(self, path: Path, *, duration_ms: int) -> VideoResult: ...


def _milliseconds(value: Any, field: str, *, allow_zero: bool = True) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be a {qualifier} integer")
    return value


def _language(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string or null")
    return value.strip()


def _metadata(value: Any, field: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return dict(value)


def load_video_sidecar(path: Path, *, duration_ms: int) -> VideoResult:
    payload = _load_object(path)
    schema = payload.get("schema_version", "chimera.video.v1")
    if schema != "chimera.video.v1":
        raise ValueError(f"Unsupported video sidecar schema: {schema}")
    language = _language(payload.get("language"), "language")
    top_license = payload.get("license", {})
    if not isinstance(top_license, dict):
        raise ValueError("license must be an object")

    raw_segments = payload.get("segments", [])
    if not isinstance(raw_segments, list):
        raise ValueError("segments must be an array")
    segments: list[TranscriptSegment] = []
    previous_start = -1
    for ordinal, item in enumerate(raw_segments):
        if not isinstance(item, dict):
            raise ValueError(f"segments[{ordinal}] must be an object")
        text = _non_empty_string(item.get("text"), f"segments[{ordinal}].text")
        start_ms = _milliseconds(item.get("start_ms"), f"segments[{ordinal}].start_ms")
        end_ms = _milliseconds(item.get("end_ms"), f"segments[{ordinal}].end_ms")
        if end_ms <= start_ms:
            raise ValueError(f"segments[{ordinal}] must have end_ms greater than start_ms")
        if start_ms < previous_start:
            raise ValueError("segments must be ordered by non-decreasing start_ms")
        if end_ms > duration_ms + 100:
            raise ValueError(f"segments[{ordinal}] exceeds video duration")
        previous_start = start_ms
        speaker = item.get("speaker")
        if speaker is not None and (not isinstance(speaker, str) or not speaker.strip()):
            raise ValueError(f"segments[{ordinal}].speaker must be a non-empty string or null")
        item_language = _language(item.get("language", language), f"segments[{ordinal}].language")
        metadata = _metadata(item.get("metadata"), f"segments[{ordinal}].metadata")
        fingerprint = sha256_text(
            json.dumps(
                {
                    "ordinal": ordinal,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": text,
                    "speaker": speaker,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        segments.append(
            TranscriptSegment(
                id=stable_id("segment", fingerprint),
                ordinal=ordinal,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
                speaker=speaker.strip() if isinstance(speaker, str) else None,
                confidence=_confidence(item.get("confidence"), f"segments[{ordinal}].confidence"),
                language=item_language,
                metadata=metadata,
            )
        )

    reconstructed = " ".join(segment.text for segment in segments).strip()
    provided_text = payload.get("text")
    text = _validate_annotation_text(
        provided=provided_text,
        reconstructed=reconstructed,
        label="Video transcript",
    ) if (provided_text is not None or reconstructed) else ""

    raw_frames = payload.get("frames", [])
    if not isinstance(raw_frames, list):
        raise ValueError("frames must be an array")
    frame_timestamps: list[int] = []
    for index, value in enumerate(raw_frames):
        timestamp = _milliseconds(value, f"frames[{index}]")
        if timestamp >= duration_ms:
            raise ValueError(f"frames[{index}] must be earlier than video duration")
        frame_timestamps.append(timestamp)

    raw_annotations = payload.get("annotations", [])
    if not isinstance(raw_annotations, list):
        raise ValueError("annotations must be an array")
    annotations: list[TemporalAnnotation] = []
    textual_parts: list[str] = []
    for ordinal, item in enumerate(raw_annotations):
        if not isinstance(item, dict):
            raise ValueError(f"annotations[{ordinal}] must be an object")
        task = item.get("task")
        if task not in VIDEO_TASKS:
            raise ValueError(
                f"annotations[{ordinal}].task must be one of {sorted(VIDEO_TASKS)}"
            )
        annotation_language = _language(
            item.get("language", language), f"annotations[{ordinal}].language"
        )
        annotation_license = item.get("license", top_license)
        if not isinstance(annotation_license, dict):
            raise ValueError(f"annotations[{ordinal}].license must be an object")
        metadata = _metadata(item.get("metadata"), f"annotations[{ordinal}].metadata")

        if task == "frame_captioning":
            timestamp_ms = _milliseconds(
                item.get("timestamp_ms"), f"annotations[{ordinal}].timestamp_ms"
            )
            start_ms = end_ms = timestamp_ms
            canonical = {
                "timestamp_ms": timestamp_ms,
                "caption": _non_empty_string(
                    item.get("caption"), f"annotations[{ordinal}].caption"
                ),
            }
            textual_parts.append(canonical["caption"])
            if timestamp_ms >= duration_ms:
                raise ValueError(f"annotations[{ordinal}].timestamp_ms must be earlier than video duration")
            frame_timestamps.append(timestamp_ms)
        else:
            start_ms = _milliseconds(
                item.get("start_ms"), f"annotations[{ordinal}].start_ms"
            )
            end_ms = _milliseconds(
                item.get("end_ms"), f"annotations[{ordinal}].end_ms"
            )
            if end_ms <= start_ms:
                raise ValueError(
                    f"annotations[{ordinal}] must have end_ms greater than start_ms"
                )
            if task == "temporal_question_answering":
                canonical = {
                    "question": _non_empty_string(
                        item.get("question"), f"annotations[{ordinal}].question"
                    ),
                    "answer": _non_empty_string(
                        item.get("answer"), f"annotations[{ordinal}].answer"
                    ),
                }
                textual_parts.extend((canonical["question"], canonical["answer"]))
            elif task == "action_event_description":
                canonical = {
                    "description": _non_empty_string(
                        item.get("description"), f"annotations[{ordinal}].description"
                    )
                }
                textual_parts.append(canonical["description"])
            else:
                canonical = {
                    "text": _non_empty_string(
                        item.get("text"), f"annotations[{ordinal}].text"
                    )
                }
                textual_parts.append(canonical["text"])
        if end_ms > duration_ms + 100:
            raise ValueError(f"annotations[{ordinal}] exceeds video duration")
        fingerprint = sha256_text(
            json.dumps(
                {
                    "task": task,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "payload": canonical,
                    "language": annotation_language,
                    "license": annotation_license,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        annotations.append(
            TemporalAnnotation(
                id=stable_id("tann", fingerprint),
                task=task,
                start_ms=start_ms,
                end_ms=end_ms,
                payload=canonical,
                fingerprint=fingerprint,
                schema_version=schema,
                language=annotation_language,
                license=dict(annotation_license),
                metadata=metadata,
            )
        )

    if not text:
        text = "\n".join(textual_parts).strip()
    if not text:
        raise ValueError("Video sidecar must contain transcript text or textual annotations")
    if not annotations:
        raise ValueError("Video sidecar must contain at least one temporal annotation")

    unique_frames = tuple(sorted(set(frame_timestamps)))
    metadata = _metadata(payload.get("metadata"), "metadata")
    return VideoResult(
        text=text,
        segments=tuple(segments),
        annotations=tuple(annotations),
        frame_timestamps_ms=unique_frames,
        language=language,
        engine=_engine(payload, "sidecar"),
        license=dict(top_license),
        metadata=metadata,
    )


class SidecarVideoEngine:
    name = "sidecar"

    def __init__(self, sidecar: Path | None = None) -> None:
        self.sidecar = sidecar

    def run(self, path: Path, *, duration_ms: int) -> VideoResult:
        sidecar = self.sidecar or default_sidecar_path(path, "video")
        return load_video_sidecar(sidecar, duration_ms=duration_ms)
