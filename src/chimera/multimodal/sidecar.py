from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from chimera.core.models import OCRRegion, TranscriptSegment
from chimera.multimodal.models import OCRResult, TranscriptResult
from chimera.vault.deduplication import sha256_text, stable_id


def default_sidecar_path(media_path: Path, task: str) -> Path:
    return media_path.with_name(f"{media_path.name}.{task}.json")


def _load_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Annotation sidecar not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON sidecar {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Sidecar root must be a JSON object: {path}")
    return payload


def _confidence(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number between 0 and 1")
    parsed = float(value)
    if not 0 <= parsed <= 1:
        raise ValueError(f"{field} must be between 0 and 1")
    return parsed


def _text_signature(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", value.casefold(), flags=re.UNICODE))


def _validate_annotation_text(
    *, provided: str | None, reconstructed: str, label: str
) -> str:
    if provided is None:
        return reconstructed
    if not isinstance(provided, str) or not provided.strip():
        raise ValueError(f"{label} text must be a non-empty string")
    if reconstructed and _text_signature(provided) != _text_signature(reconstructed):
        raise ValueError(f"{label} text conflicts with its structured annotations")
    return provided.strip()


def _engine(payload: dict[str, Any], fallback: str) -> dict[str, Any]:
    value = payload.get("engine", {"name": fallback})
    if isinstance(value, str):
        return {"name": value}
    if not isinstance(value, dict):
        raise ValueError("engine must be a string or object")
    name = value.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("engine.name must be a non-empty string")
    return dict(value)


def load_ocr_sidecar(
    path: Path,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> OCRResult:
    payload = _load_object(path)
    schema = payload.get("schema_version", "chimera.ocr.v1")
    if schema != "chimera.ocr.v1":
        raise ValueError(f"Unsupported OCR sidecar schema: {schema}")
    language = payload.get("language")
    if language is not None and not isinstance(language, str):
        raise ValueError("language must be a string or null")
    raw_regions = payload.get("regions", [])
    if not isinstance(raw_regions, list):
        raise ValueError("regions must be an array")
    if not raw_regions:
        raise ValueError("OCR sidecar must contain at least one region")
    regions: list[OCRRegion] = []
    for ordinal, item in enumerate(raw_regions):
        if not isinstance(item, dict):
            raise ValueError(f"regions[{ordinal}] must be an object")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"regions[{ordinal}].text must be non-empty")
        bbox = item.get("bbox")
        if not isinstance(bbox, dict):
            raise ValueError(f"regions[{ordinal}].bbox must be an object")
        unit = bbox.get("unit", "pixel")
        if unit not in {"pixel", "normalized"}:
            raise ValueError(f"regions[{ordinal}].bbox.unit must be pixel or normalized")
        parsed_bbox: dict[str, float | str] = {"unit": unit}
        for key in ("x", "y", "width", "height"):
            value = bbox.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"regions[{ordinal}].bbox.{key} must be numeric")
            number = float(value)
            if number < 0:
                raise ValueError(f"regions[{ordinal}].bbox.{key} cannot be negative")
            parsed_bbox[key] = number
        x = float(parsed_bbox["x"])
        y = float(parsed_bbox["y"])
        width = float(parsed_bbox["width"])
        height = float(parsed_bbox["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"regions[{ordinal}] bounding box must have positive size")
        if unit == "normalized":
            if x + width > 1.000001 or y + height > 1.000001:
                raise ValueError(f"regions[{ordinal}] normalized bounding box exceeds image")
        elif image_width is not None and image_height is not None:
            if x + width > image_width + 0.001 or y + height > image_height + 0.001:
                raise ValueError(f"regions[{ordinal}] pixel bounding box exceeds image")
        page = item.get("page_number", 1)
        if page is not None and (not isinstance(page, int) or isinstance(page, bool) or page < 1):
            raise ValueError(f"regions[{ordinal}].page_number must be a positive integer")
        item_language = item.get("language", language)
        if item_language is not None and not isinstance(item_language, str):
            raise ValueError(f"regions[{ordinal}].language must be a string or null")
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"regions[{ordinal}].metadata must be an object")
        fingerprint = sha256_text(
            json.dumps(
                {"ordinal": ordinal, "text": text.strip(), "bbox": parsed_bbox, "page": page},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        regions.append(
            OCRRegion(
                id=stable_id("region", fingerprint),
                ordinal=ordinal,
                text=text.strip(),
                bbox=parsed_bbox,
                confidence=_confidence(item.get("confidence"), f"regions[{ordinal}].confidence"),
                language=item_language,
                page_number=page,
                metadata=dict(metadata),
            )
        )
    reconstructed = "\n".join(region.text for region in regions)
    top_text = _validate_annotation_text(
        provided=payload.get("text"), reconstructed=reconstructed, label="OCR"
    )
    if not top_text:
        raise ValueError("OCR sidecar must contain non-empty text or regions")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    return OCRResult(
        text=top_text.strip(),
        regions=tuple(regions),
        language=language,
        engine=_engine(payload, "sidecar"),
        metadata=dict(metadata),
    )


def load_stt_sidecar(path: Path, *, duration_ms: int | None = None) -> TranscriptResult:
    payload = _load_object(path)
    schema = payload.get("schema_version", "chimera.stt.v1")
    if schema != "chimera.stt.v1":
        raise ValueError(f"Unsupported STT sidecar schema: {schema}")
    language = payload.get("language")
    if language is not None and not isinstance(language, str):
        raise ValueError("language must be a string or null")
    raw_segments = payload.get("segments", [])
    if not isinstance(raw_segments, list):
        raise ValueError("segments must be an array")
    if not raw_segments:
        raise ValueError("STT sidecar must contain at least one segment")
    segments: list[TranscriptSegment] = []
    previous_start = -1
    for ordinal, item in enumerate(raw_segments):
        if not isinstance(item, dict):
            raise ValueError(f"segments[{ordinal}] must be an object")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"segments[{ordinal}].text must be non-empty")
        start_ms = item.get("start_ms")
        end_ms = item.get("end_ms")
        for key, value in (("start_ms", start_ms), ("end_ms", end_ms)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"segments[{ordinal}].{key} must be a non-negative integer")
        assert isinstance(start_ms, int) and isinstance(end_ms, int)
        if end_ms <= start_ms:
            raise ValueError(f"segments[{ordinal}] must have end_ms greater than start_ms")
        if start_ms < previous_start:
            raise ValueError("segments must be ordered by non-decreasing start_ms")
        if duration_ms is not None and end_ms > duration_ms + 100:
            raise ValueError(f"segments[{ordinal}] exceeds audio duration")
        previous_start = start_ms
        speaker = item.get("speaker")
        if speaker is not None and not isinstance(speaker, str):
            raise ValueError(f"segments[{ordinal}].speaker must be a string or null")
        item_language = item.get("language", language)
        if item_language is not None and not isinstance(item_language, str):
            raise ValueError(f"segments[{ordinal}].language must be a string or null")
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"segments[{ordinal}].metadata must be an object")
        fingerprint = sha256_text(
            json.dumps(
                {
                    "ordinal": ordinal,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": text.strip(),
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
                text=text.strip(),
                speaker=speaker,
                confidence=_confidence(item.get("confidence"), f"segments[{ordinal}].confidence"),
                language=item_language,
                metadata=dict(metadata),
            )
        )
    reconstructed = " ".join(segment.text for segment in segments)
    top_text = _validate_annotation_text(
        provided=payload.get("text"), reconstructed=reconstructed, label="STT"
    )
    if not top_text:
        raise ValueError("STT sidecar must contain non-empty text or segments")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    return TranscriptResult(
        text=top_text.strip(),
        segments=tuple(segments),
        language=language,
        engine=_engine(payload, "sidecar"),
        metadata=dict(metadata),
    )


def _non_empty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _vision_bbox(
    value: Any,
    *,
    field: str,
    image_width: int | None,
    image_height: int | None,
) -> dict[str, float | str]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    unit = value.get("unit", "pixel")
    if unit not in {"pixel", "normalized"}:
        raise ValueError(f"{field}.unit must be pixel or normalized")
    result: dict[str, float | str] = {"unit": unit}
    for key in ("x", "y", "width", "height"):
        raw = value.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{field}.{key} must be numeric")
        number = float(raw)
        if number < 0:
            raise ValueError(f"{field}.{key} cannot be negative")
        result[key] = number
    x = float(result["x"])
    y = float(result["y"])
    width = float(result["width"])
    height = float(result["height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"{field} must have positive width and height")
    if unit == "normalized":
        if x + width > 1.000001 or y + height > 1.000001:
            raise ValueError(f"{field} exceeds normalized image bounds")
    elif image_width is not None and image_height is not None:
        if x + width > image_width + 0.001 or y + height > image_height + 0.001:
            raise ValueError(f"{field} exceeds image bounds")
    return result


def load_vision_sidecar(
    path: Path,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> VisionResult:
    from chimera.core.models import VisionAnnotation
    from chimera.multimodal.models import VisionResult

    payload = _load_object(path)
    schema = payload.get("schema_version", "chimera.vision.v1")
    if schema != "chimera.vision.v1":
        raise ValueError(f"Unsupported vision sidecar schema: {schema}")
    language = payload.get("language")
    if language is not None and not isinstance(language, str):
        raise ValueError("language must be a string or null")
    top_license = payload.get("license", {})
    if not isinstance(top_license, dict):
        raise ValueError("license must be an object")
    raw_annotations = payload.get("annotations")
    if not isinstance(raw_annotations, list) or not raw_annotations:
        raise ValueError("Vision sidecar must contain at least one annotation")

    annotations: list[VisionAnnotation] = []
    textual_parts: list[str] = []
    supported = {
        "image_captioning",
        "visual_question_answering",
        "image_text_matching",
        "region_description",
        "document_understanding",
    }
    for ordinal, item in enumerate(raw_annotations):
        if not isinstance(item, dict):
            raise ValueError(f"annotations[{ordinal}] must be an object")
        task = item.get("task")
        if task not in supported:
            raise ValueError(
                f"annotations[{ordinal}].task must be one of {sorted(supported)}"
            )
        annotation_language = item.get("language", language)
        if annotation_language is not None and not isinstance(annotation_language, str):
            raise ValueError(f"annotations[{ordinal}].language must be a string or null")
        annotation_license = item.get("license", top_license)
        if not isinstance(annotation_license, dict):
            raise ValueError(f"annotations[{ordinal}].license must be an object")
        metadata = item.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"annotations[{ordinal}].metadata must be an object")

        canonical: dict[str, Any]
        if task == "image_captioning":
            caption = _non_empty_string(item.get("caption"), f"annotations[{ordinal}].caption")
            canonical = {"caption": caption}
            textual_parts.append(caption)
        elif task == "visual_question_answering":
            question = _non_empty_string(item.get("question"), f"annotations[{ordinal}].question")
            answer = _non_empty_string(item.get("answer"), f"annotations[{ordinal}].answer")
            canonical = {"question": question, "answer": answer}
            textual_parts.extend((question, answer))
        elif task == "image_text_matching":
            text = _non_empty_string(item.get("text"), f"annotations[{ordinal}].text")
            match = item.get("match")
            if not isinstance(match, bool):
                raise ValueError(f"annotations[{ordinal}].match must be a boolean")
            canonical = {"text": text, "match": match}
            textual_parts.append(text)
        elif task == "region_description":
            description = _non_empty_string(
                item.get("description"), f"annotations[{ordinal}].description"
            )
            bbox = _vision_bbox(
                item.get("bbox"),
                field=f"annotations[{ordinal}].bbox",
                image_width=image_width,
                image_height=image_height,
            )
            canonical = {"description": description, "bbox": bbox}
            textual_parts.append(description)
        else:
            instruction = _non_empty_string(
                item.get("instruction"), f"annotations[{ordinal}].instruction"
            )
            response = _non_empty_string(
                item.get("response"), f"annotations[{ordinal}].response"
            )
            canonical = {"instruction": instruction, "response": response}
            textual_parts.extend((instruction, response))

        fingerprint = sha256_text(
            json.dumps(
                {
                    "task": task,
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
            VisionAnnotation(
                id=stable_id("ann", fingerprint),
                task=task,
                payload=canonical,
                fingerprint=fingerprint,
                schema_version=schema,
                language=annotation_language,
                license=dict(annotation_license),
                metadata=dict(metadata),
            )
        )

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    return VisionResult(
        text="\n".join(textual_parts).strip(),
        annotations=tuple(annotations),
        language=language,
        engine=_engine(payload, "sidecar"),
        license=dict(top_license),
        metadata=dict(metadata),
    )
