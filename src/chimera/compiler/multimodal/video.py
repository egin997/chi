from __future__ import annotations

import json
import re
from typing import Any

from chimera.compiler.multimodal.common import (
    finalize_dataset,
    license_errors,
    license_label,
    verify_asset,
)
from chimera.compiler.multimodal.recipes import (
    VideoRecipe,
    canonical_recipe,
    recipe_fingerprint,
)
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault


def _parse_annotation(row: Any) -> dict[str, Any]:
    payload = dict(row)
    payload["payload"] = json.loads(payload.pop("payload_json"))
    payload["license"] = json.loads(payload.pop("license_json"))
    payload["metadata"] = json.loads(payload.pop("metadata_json"))
    payload["asset_license"] = json.loads(payload.pop("asset_license_json"))
    payload["asset_metadata"] = json.loads(payload.pop("asset_metadata_json"))
    return payload


def _parse_frame(row: Any) -> dict[str, Any]:
    payload = dict(row)
    payload["generator"] = json.loads(payload.pop("generator_json"))
    payload["metadata"] = json.loads(payload.pop("metadata_json"))
    return payload


def _parse_segment(row: Any) -> dict[str, Any]:
    payload = dict(row)
    payload["metadata"] = json.loads(payload.pop("metadata_json"))
    return payload


def _selected(item: dict[str, Any], recipe: VideoRecipe) -> bool:
    spec = recipe.input
    if spec.document_ids and item["document_id"] not in set(spec.document_ids):
        return False
    if spec.asset_ids and item["video_asset_id"] not in set(spec.asset_ids):
        return False
    if spec.annotation_ids and item["id"] not in set(spec.annotation_ids):
        return False
    language = item.get("language") or item.get("document_language") or "und"
    if spec.languages and language not in set(spec.languages):
        return False
    if spec.source_kinds and item["source_kind"] not in set(spec.source_kinds):
        return False
    return True


def _text_values(task: str, payload: dict[str, Any]) -> list[str]:
    if task == "frame_captioning":
        return [str(payload["caption"])]
    if task == "temporal_question_answering":
        return [str(payload["question"]), str(payload["answer"])]
    if task == "action_event_description":
        return [str(payload["description"])]
    return [str(payload["text"])]


def _signature(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", value.casefold(), flags=re.UNICODE))


def _export(
    item: dict[str, Any],
    *,
    sample_id: str,
    frames: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": sample_id,
        "task": item["task"],
        "video": {
            "asset_id": item["video_asset_id"],
            "path": item["asset_path"],
            "media_type": item["asset_media_type"],
            "checksum": item["asset_checksum"],
            "duration_ms": item["asset_metadata"].get("duration_ms"),
            "width": item["asset_metadata"].get("width"),
            "height": item["asset_metadata"].get("height"),
            "frame_rate_fps": item["asset_metadata"].get("frame_rate_fps"),
        },
        "interval": {"start_ms": item["start_ms"], "end_ms": item["end_ms"]},
        "frames": [
            {
                "frame_id": frame["id"],
                "asset_id": frame["frame_asset_id"],
                "path": frame["frame_path"],
                "media_type": frame["frame_media_type"],
                "checksum": frame["frame_checksum"],
                "timestamp_ms": frame["timestamp_ms"],
                "width": frame["width"],
                "height": frame["height"],
                "distance_ms": frame["distance_ms"],
                "role": frame["role"],
            }
            for frame in frames
        ],
        "transcript_segments": [
            {
                "segment_id": segment["segment_id"],
                "start_ms": segment["start_ms"],
                "end_ms": segment["end_ms"],
                "text": segment["text"],
                "speaker": segment.get("speaker"),
                "language": segment.get("language"),
            }
            for segment in segments
        ],
        "metadata": metadata,
    }
    payload = item["payload"]
    if item["task"] == "frame_captioning":
        base["caption"] = payload["caption"]
    elif item["task"] == "temporal_question_answering":
        base["question"] = payload["question"]
        base["answer"] = payload["answer"]
    elif item["task"] == "action_event_description":
        base["description"] = payload["description"]
    else:
        base["text"] = payload["text"]
    return base


class VideoDatasetCompiler:
    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    def compile(self, recipe: VideoRecipe):
        recipe.validate()
        canonical = canonical_recipe(recipe)
        recipe_hash = recipe_fingerprint(recipe)
        with SQLiteVault(self.vault.config.database_path) as database:
            rows = database.temporal_annotations_for_compiler(
                task=recipe.task, latest_only=recipe.input.latest_only
            )
        annotations = [item for row in rows if _selected((item := _parse_annotation(row)), recipe)]
        if not annotations:
            raise ValueError("Video recipe input filters selected zero annotations")

        enriched: list[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
        snapshot_payload: list[dict[str, Any]] = []
        with SQLiteVault(self.vault.config.database_path) as database:
            for item in annotations:
                frames = [
                    _parse_frame(row)
                    for row in database.frames_for_temporal_annotation(str(item["id"]))
                ]
                segments = [
                    _parse_segment(row)
                    for row in database.transcript_segments_for_interval(
                        document_id=str(item["document_id"]),
                        asset_id=str(item["video_asset_id"]),
                        source_id=str(item["source_id"]),
                        start_ms=int(item["start_ms"]),
                        end_ms=int(item["end_ms"]),
                    )
                ]
                enriched.append((item, frames, segments))
                snapshot_payload.append(
                    {
                        "annotation_id": item["id"],
                        "fingerprint": item["fingerprint"],
                        "video_asset_id": item["video_asset_id"],
                        "video_checksum": item["asset_checksum"],
                        "source_id": item["source_id"],
                        "frames": [
                            {
                                "id": frame["id"],
                                "checksum": frame["frame_checksum"],
                                "timestamp_ms": frame["timestamp_ms"],
                                "distance_ms": frame["distance_ms"],
                            }
                            for frame in frames
                        ],
                        "segments": [
                            {
                                "id": segment["segment_id"],
                                "start_ms": segment["start_ms"],
                                "end_ms": segment["end_ms"],
                                "text": segment["text"],
                            }
                            for segment in segments
                        ],
                    }
                )
        snapshot = stable_id(
            "vault",
            sha256_text(
                json.dumps(
                    snapshot_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
        )

        samples: list[dict[str, Any]] = []
        exports: list[dict[str, Any]] = []
        rejection_reasons: dict[str, int] = {}
        licenses: set[str] = set()
        document_ids: set[str] = set()
        video_asset_ids: set[str] = set()
        frame_asset_ids: set[str] = set()
        languages: set[str] = set()

        for item, frames, segments in enriched:
            errors: list[str] = []
            video_asset = {
                "path": item["asset_path"],
                "checksum": item["asset_checksum"],
                "size_bytes": item["asset_size_bytes"],
            }
            if recipe.validation.require_video_integrity:
                errors.extend(verify_asset(self.vault, video_asset))
            if item["asset_origin"] != "raw":
                errors.append("video training input must reference a raw video asset")
            if not frames:
                errors.append("temporal annotation has no aligned frames")
            for frame in frames:
                if (
                    frame["role"] == "nearest"
                    and int(frame["distance_ms"]) > recipe.validation.max_frame_distance_ms
                ):
                    errors.append("nearest aligned frame exceeds validation.max_frame_distance_ms")
                if recipe.validation.require_frame_integrity:
                    errors.extend(
                        verify_asset(
                            self.vault,
                            {
                                "path": frame["frame_path"],
                                "checksum": frame["frame_checksum"],
                                "size_bytes": frame["frame_size_bytes"],
                            },
                        )
                    )
            annotation_license = item["license"] or item["asset_license"]
            errors.extend(license_errors(annotation_license, recipe.license_policy))
            licenses.add(license_label(annotation_license))
            for value in _text_values(item["task"], item["payload"]):
                if len(value) < recipe.validation.min_text_chars:
                    errors.append("annotation text is shorter than validation.min_text_chars")
                if len(value) > recipe.validation.max_text_chars:
                    errors.append("annotation text exceeds validation.max_text_chars")
            if recipe.validation.require_transcript_alignment and not segments:
                errors.append("temporal annotation has no overlapping transcript segment")
            if item["task"] == "timestamped_transcript":
                reconstructed = " ".join(str(segment["text"]) for segment in segments).strip()
                if not reconstructed:
                    errors.append("timestamped transcript has no overlapping transcript segment")
                elif _signature(str(item["payload"]["text"])) != _signature(reconstructed):
                    errors.append("timestamped transcript conflicts with overlapping segments")

            errors = list(dict.fromkeys(errors))
            for reason in errors:
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            fingerprint = sha256_text(
                json.dumps(
                    {
                        "recipe": recipe_hash,
                        "annotation": item["fingerprint"],
                        "video": item["asset_checksum"],
                        "frames": [frame["frame_checksum"] for frame in frames],
                        "segments": [segment["segment_id"] for segment in segments],
                        "errors": errors,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            sample_id = stable_id("sample", fingerprint)
            language = item.get("language") or item.get("document_language") or "und"
            metadata = {
                "temporal_annotation_id": item["id"],
                "document_id": item["document_id"],
                "source_id": item["source_id"],
                "source_kind": item["source_kind"],
                "source_locator": item["source_locator"],
                "language": language,
                "license": annotation_license,
                "schema_version": item["schema_version"],
                "aligned_frame_count": len(frames),
                "overlapping_segment_count": len(segments),
            }
            stored = {
                "id": sample_id,
                "task": item["task"],
                "chunk_id": None,
                "document_id": item["document_id"],
                "asset_id": item["video_asset_id"],
                "annotation_id": None,
                "temporal_annotation_id": item["id"],
                "input": {
                    "video_asset_id": item["video_asset_id"],
                    "interval": {"start_ms": item["start_ms"], "end_ms": item["end_ms"]},
                    "frame_asset_ids": [frame["frame_asset_id"] for frame in frames],
                    **(
                        {"question": item["payload"]["question"]}
                        if item["task"] == "temporal_question_answering"
                        else {}
                    ),
                },
                "output": item["payload"],
                "metadata": metadata,
                "fingerprint": fingerprint,
                "valid": not errors,
                "validation": {"errors": errors},
            }
            samples.append(stored)
            if stored["valid"]:
                exports.append(
                    _export(
                        item,
                        sample_id=sample_id,
                        frames=frames,
                        segments=segments,
                        metadata=metadata,
                    )
                )
            document_ids.add(str(item["document_id"]))
            video_asset_ids.add(str(item["video_asset_id"]))
            frame_asset_ids.update(str(frame["frame_asset_id"]) for frame in frames)
            languages.add(language)

        generated_count = len(enriched)
        valid_count = len(exports)
        validity_ratio = valid_count / generated_count if generated_count else 0.0
        traceability_ratio = (
            sum(
                1
                for item in samples
                if item["valid"]
                and item["asset_id"]
                and item["temporal_annotation_id"]
                and item["input"]["frame_asset_ids"]
            )
            / valid_count
            if valid_count
            else 0.0
        )
        quality_score = round(80 * validity_ratio + 20 * traceability_ratio, 2)
        return finalize_dataset(
            vault=self.vault,
            name=recipe.name,
            task=recipe.task,
            version=recipe.version,
            recipe=canonical,
            recipe_fingerprint=recipe_hash,
            source_snapshot=snapshot,
            output_format=recipe.output.format,
            generated_count=generated_count,
            samples=samples,
            exports=exports,
            quality_score=quality_score,
            manifest_extra={
                "document_count": len(document_ids),
                "chunk_count": 0,
                "temporal_annotation_count": generated_count,
                "video_asset_count": len(video_asset_ids),
                "frame_asset_count": len(frame_asset_ids),
                "asset_origin": {"video": "raw", "frames": "derived"},
                "languages": sorted(languages),
                "licenses": sorted(licenses),
                "quality_metrics": {
                    "validity_ratio": round(validity_ratio, 6),
                    "integrity_and_traceability_ratio": round(traceability_ratio, 6),
                    "rejection_reasons": rejection_reasons,
                    "warning": "Video quality and temporal semantics are not human-evaluated.",
                },
            },
        )
