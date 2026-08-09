from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from chimera.collector.media.files import iter_audio_files, iter_image_files
from chimera.core.models import Document, Source, utc_now_iso
from chimera.multimodal.models import OCRResult, TranscriptResult, VisionResult
from chimera.multimodal.ocr import OCREngine
from chimera.multimodal.stt import STTEngine
from chimera.multimodal.vision import VisionEngine
from chimera.multimodal.video import VideoAnnotationEngine
from chimera.multimodal.models import VideoResult
from chimera.parsers.video import ffmpeg_toolchain_descriptor
from chimera.parsers.audio import audio_media_type, probe_audio
from chimera.parsers.image import image_media_type, probe_image
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import IngestionReport, KnowledgeVault


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")






def _stable_source_locator(
    *,
    kind: str,
    physical_locator: str,
    relative_path: str,
    source_namespace: str | None,
) -> str:
    if source_namespace is None:
        return physical_locator
    identity = json.dumps(
        {"kind": kind, "namespace": source_namespace, "relative_path": relative_path},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return f"urn:chimera:media-source:{sha256_text(identity)}"

def _stable_source_id(
    *,
    kind: str,
    locator: str,
    relative_path: str,
    source_namespace: str | None,
) -> str:
    if source_namespace is None:
        identity = locator
    else:
        identity = json.dumps(
            {"kind": kind, "namespace": source_namespace, "relative_path": relative_path},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
    return stable_id("src", sha256_text(identity))

def _record_outcome(report: IngestionReport, *, created: bool, status: str) -> None:
    if created:
        report.created += 1
    else:
        report.duplicates += 1
    if status == "changed":
        report.changed_sources += 1


class OCRCollector:
    def __init__(
        self,
        vault: KnowledgeVault,
        engine: OCREngine,
        *,
        source_namespace: str | None = None,
        clock: Callable[[], str] = utc_now_iso,
    ) -> None:
        self.vault = vault
        self.engine = engine
        self.source_namespace = source_namespace
        self.clock = clock

    def collect(self, path: Path, *, recursive: bool = True) -> IngestionReport:
        report = IngestionReport()
        for candidate in iter_image_files(path, recursive=recursive):
            report.discovered += 1
            try:
                metadata = probe_image(candidate.path)
                result = self.engine.run(
                    candidate.path,
                    image_width=int(metadata["width"]),
                    image_height=int(metadata["height"]),
                )
                outcome = self._persist(candidate.path, candidate.relative_path, metadata, result)
            except Exception as exc:  # source-specific collection boundary
                report.failed += 1
                assert report.errors is not None
                report.errors.append({"path": str(candidate.path), "error": str(exc)})
            else:
                _record_outcome(
                    report,
                    created=outcome.document_created,
                    status=outcome.source_status,
                )
        return report

    def _persist(
        self,
        path: Path,
        relative_path: str,
        media_metadata: dict[str, Any],
        result: OCRResult,
    ):
        media_bytes = path.read_bytes()
        media_type = image_media_type(path)
        physical_locator = path.as_uri()
        locator = _stable_source_locator(
            kind="image_ocr", physical_locator=physical_locator, relative_path=relative_path,
            source_namespace=self.source_namespace,
        )
        source_id = _stable_source_id(
            kind="image_ocr", locator=locator, relative_path=relative_path,
            source_namespace=self.source_namespace,
        )
        collected_at = self.clock()
        annotation = {
            "schema_version": "chimera.ocr.v1",
            "engine": result.engine,
            "language": result.language,
            "text": result.text,
            "regions": [asdict(region) for region in result.regions],
            "metadata": result.metadata,
        }
        source = Source(
            id=source_id,
            kind="image_ocr",
            locator=locator,
            metadata={
                "relative_path": relative_path,
                "original_media_type": media_type,
                "engine": result.engine,
                **media_metadata,
            },
            collected_at=collected_at,
        )
        document = Document(
            id="",
            source_id=source_id,
            title=path.stem,
            content=result.text,
            media_type="text/plain",
            language=result.language,
            metadata={
                "derivation": "ocr",
                "original_name": path.name,
                "original_media_type": media_type,
                "region_count": len(result.regions),
                "engine": result.engine,
            },
            provenance={
                "collector": "ocr",
                "relative_path": relative_path,
                "original_media_type": media_type,
                "engine": result.engine,
            },
            license={},
        )
        return self.vault.ingest_media_document(
            source=source,
            document=document,
            media_bytes=media_bytes,
            media_suffix=path.suffix.lower(),
            asset_kind="image",
            asset_media_type=media_type,
            asset_metadata={
                "original_name": path.name,
                "relative_path": relative_path,
                **media_metadata,
            },
            annotation_kind="ocr",
            annotation_bytes=_canonical_bytes(annotation),
            annotation_metadata={
                "engine": result.engine,
                "region_count": len(result.regions),
                "language": result.language,
            },
            ocr_regions=result.regions,
        )


class STTCollector:
    def __init__(
        self,
        vault: KnowledgeVault,
        engine: STTEngine,
        *,
        source_namespace: str | None = None,
        clock: Callable[[], str] = utc_now_iso,
    ) -> None:
        self.vault = vault
        self.engine = engine
        self.source_namespace = source_namespace
        self.clock = clock

    def collect(self, path: Path, *, recursive: bool = True) -> IngestionReport:
        report = IngestionReport()
        for candidate in iter_audio_files(path, recursive=recursive):
            report.discovered += 1
            try:
                metadata = probe_audio(candidate.path)
                duration = metadata.get("duration_ms")
                result = self.engine.run(
                    candidate.path,
                    duration_ms=int(duration) if isinstance(duration, int) else None,
                )
                outcome = self._persist(candidate.path, candidate.relative_path, metadata, result)
            except Exception as exc:  # source-specific collection boundary
                report.failed += 1
                assert report.errors is not None
                report.errors.append({"path": str(candidate.path), "error": str(exc)})
            else:
                _record_outcome(
                    report,
                    created=outcome.document_created,
                    status=outcome.source_status,
                )
        return report

    def _persist(
        self,
        path: Path,
        relative_path: str,
        media_metadata: dict[str, Any],
        result: TranscriptResult,
    ):
        media_bytes = path.read_bytes()
        media_type = audio_media_type(path)
        physical_locator = path.as_uri()
        locator = _stable_source_locator(
            kind="audio_stt", physical_locator=physical_locator, relative_path=relative_path,
            source_namespace=self.source_namespace,
        )
        source_id = _stable_source_id(
            kind="audio_stt", locator=locator, relative_path=relative_path,
            source_namespace=self.source_namespace,
        )
        collected_at = self.clock()
        annotation = {
            "schema_version": "chimera.stt.v1",
            "engine": result.engine,
            "language": result.language,
            "text": result.text,
            "segments": [asdict(segment) for segment in result.segments],
            "metadata": result.metadata,
        }
        source = Source(
            id=source_id,
            kind="audio_stt",
            locator=locator,
            metadata={
                "relative_path": relative_path,
                "original_media_type": media_type,
                "engine": result.engine,
                **media_metadata,
            },
            collected_at=collected_at,
        )
        document = Document(
            id="",
            source_id=source_id,
            title=path.stem,
            content=result.text,
            media_type="text/plain",
            language=result.language,
            metadata={
                "derivation": "stt",
                "original_name": path.name,
                "original_media_type": media_type,
                "segment_count": len(result.segments),
                "engine": result.engine,
            },
            provenance={
                "collector": "stt",
                "relative_path": relative_path,
                "original_media_type": media_type,
                "engine": result.engine,
            },
            license={},
        )
        return self.vault.ingest_media_document(
            source=source,
            document=document,
            media_bytes=media_bytes,
            media_suffix=path.suffix.lower(),
            asset_kind="audio",
            asset_media_type=media_type,
            asset_metadata={
                "original_name": path.name,
                "relative_path": relative_path,
                **media_metadata,
            },
            annotation_kind="stt",
            annotation_bytes=_canonical_bytes(annotation),
            annotation_metadata={
                "engine": result.engine,
                "segment_count": len(result.segments),
                "language": result.language,
            },
            transcript_segments=result.segments,
        )


class VisionCollector:
    def __init__(
        self,
        vault: KnowledgeVault,
        engine: VisionEngine,
        *,
        source_namespace: str | None = None,
        clock: Callable[[], str] = utc_now_iso,
    ) -> None:
        self.vault = vault
        self.engine = engine
        self.source_namespace = source_namespace
        self.clock = clock

    def collect(self, path: Path, *, recursive: bool = True) -> IngestionReport:
        report = IngestionReport()
        for candidate in iter_image_files(path, recursive=recursive):
            report.discovered += 1
            try:
                metadata = probe_image(candidate.path)
                result = self.engine.run(
                    candidate.path,
                    image_width=int(metadata["width"]),
                    image_height=int(metadata["height"]),
                )
                outcome = self._persist(candidate.path, candidate.relative_path, metadata, result)
            except Exception as exc:
                report.failed += 1
                assert report.errors is not None
                report.errors.append({"path": str(candidate.path), "error": str(exc)})
            else:
                _record_outcome(
                    report, created=outcome.document_created, status=outcome.source_status
                )
        return report

    def _persist(
        self,
        path: Path,
        relative_path: str,
        media_metadata: dict[str, Any],
        result: VisionResult,
    ):
        media_bytes = path.read_bytes()
        media_type = image_media_type(path)
        physical_locator = path.as_uri()
        locator = _stable_source_locator(
            kind="image_vision", physical_locator=physical_locator, relative_path=relative_path,
            source_namespace=self.source_namespace,
        )
        source_id = _stable_source_id(
            kind="image_vision", locator=locator, relative_path=relative_path,
            source_namespace=self.source_namespace,
        )
        collected_at = self.clock()
        annotation = {
            "schema_version": "chimera.vision.v1",
            "engine": result.engine,
            "language": result.language,
            "license": result.license,
            "annotations": [asdict(item) for item in result.annotations],
            "metadata": result.metadata,
        }
        source = Source(
            id=source_id,
            kind="image_vision",
            locator=locator,
            metadata={
                "relative_path": relative_path,
                "original_media_type": media_type,
                "engine": result.engine,
                **media_metadata,
            },
            collected_at=collected_at,
        )
        document = Document(
            id="",
            source_id=source_id,
            title=path.stem,
            content=result.text,
            media_type="text/plain",
            language=result.language,
            metadata={
                "derivation": "vision_annotation",
                "original_name": path.name,
                "original_media_type": media_type,
                "annotation_count": len(result.annotations),
                "engine": result.engine,
            },
            provenance={
                "collector": "vision",
                "relative_path": relative_path,
                "original_media_type": media_type,
                "engine": result.engine,
            },
            license=result.license,
        )
        return self.vault.ingest_media_document(
            source=source,
            document=document,
            media_bytes=media_bytes,
            media_suffix=path.suffix.lower(),
            asset_kind="image",
            asset_media_type=media_type,
            asset_metadata={
                "original_name": path.name,
                "relative_path": relative_path,
                **media_metadata,
            },
            annotation_kind="vision",
            annotation_bytes=_canonical_bytes(annotation),
            annotation_metadata={
                "engine": result.engine,
                "annotation_count": len(result.annotations),
                "language": result.language,
            },
            vision_annotations=result.annotations,
            asset_license=result.license,
        )

class VideoCollector:
    def __init__(
        self,
        vault: KnowledgeVault,
        engine: "VideoAnnotationEngine",
        *,
        ffmpeg: str = "ffmpeg",
        ffprobe: str = "ffprobe",
        frame_interval_ms: int | None = 1000,
        max_frames: int = 1000,
        alignment_tolerance_ms: int = 750,
        source_namespace: str | None = None,
        clock: Callable[[], str] = utc_now_iso,
    ) -> None:
        if frame_interval_ms is not None and frame_interval_ms < 1:
            raise ValueError("frame_interval_ms must be positive or null")
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        if alignment_tolerance_ms < 0:
            raise ValueError("alignment_tolerance_ms cannot be negative")
        self.vault = vault
        self.engine = engine
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe
        self.frame_interval_ms = frame_interval_ms
        self.max_frames = max_frames
        self.alignment_tolerance_ms = alignment_tolerance_ms
        self.source_namespace = source_namespace
        self.clock = clock

    def collect(self, path: Path, *, recursive: bool = True) -> IngestionReport:
        from chimera.collector.media.files import iter_video_files
        from chimera.parsers.video import ffmpeg_toolchain_descriptor, probe_video

        report = IngestionReport()
        toolchain = ffmpeg_toolchain_descriptor(ffmpeg=self.ffmpeg, ffprobe=self.ffprobe)
        for candidate in iter_video_files(path, recursive=recursive):
            report.discovered += 1
            try:
                metadata = probe_video(candidate.path, ffprobe=str(toolchain["ffprobe_path"]))
                duration_ms = int(metadata["duration_ms"])
                result = self.engine.run(candidate.path, duration_ms=duration_ms)
                outcome = self._persist(
                    candidate.path,
                    candidate.relative_path,
                    metadata,
                    result,
                    toolchain,
                )
            except Exception as exc:
                report.failed += 1
                assert report.errors is not None
                report.errors.append({"path": str(candidate.path), "error": str(exc)})
            else:
                _record_outcome(
                    report,
                    created=outcome.document_created,
                    status=outcome.source_status,
                )
        return report

    def _timestamps(self, *, duration_ms: int, requested: tuple[int, ...]) -> tuple[int, ...]:
        if requested:
            values = list(requested)
        elif self.frame_interval_ms is not None:
            values = list(range(0, duration_ms, self.frame_interval_ms))
        else:
            values = []
        values = sorted(set(value for value in values if 0 <= value < duration_ms))
        if not values:
            raise ValueError("Video ingestion requires at least one extractable frame timestamp")
        if len(values) > self.max_frames:
            raise ValueError(
                f"Frame extraction would create {len(values)} frames, exceeding max_frames={self.max_frames}"
            )
        return tuple(values)

    def _persist(
        self,
        path: Path,
        relative_path: str,
        media_metadata: dict[str, Any],
        result: "VideoResult",
        toolchain: dict[str, Any],
    ):
        from io import BytesIO

        from PIL import Image

        from chimera.parsers.video import (
            extract_frame_png,
            ffmpeg_toolchain_descriptor,
            ffmpeg_toolchain_identity,
            video_media_type,
        )
        from chimera.vault.deduplication import sha256_bytes
        from chimera.vault.sqlite import SQLiteVault

        video_bytes = path.read_bytes()
        video_checksum = sha256_bytes(video_bytes)
        toolchain_identity = ffmpeg_toolchain_identity(toolchain)
        media_type = video_media_type(path)
        physical_locator = path.as_uri()
        locator = _stable_source_locator(
            kind="video", physical_locator=physical_locator, relative_path=relative_path,
            source_namespace=self.source_namespace,
        )
        source_id = _stable_source_id(
            kind="video", locator=locator, relative_path=relative_path,
            source_namespace=self.source_namespace,
        )
        collected_at = self.clock()
        duration_ms = int(media_metadata["duration_ms"])
        timestamps = self._timestamps(
            duration_ms=duration_ms,
            requested=result.frame_timestamps_ms,
        )

        # Extraction and alignment are validated before the vault source state is advanced.
        # This avoids publishing a "successful" video observation whose required frames
        # cannot actually be produced.
        prepared_frames: list[dict[str, Any]] = []
        toolchain_hash = sha256_text(
            json.dumps(toolchain_identity, sort_keys=True, separators=(",", ":"))
        )
        for ordinal, timestamp_ms in enumerate(timestamps):
            extraction_profile = {
                "schema_version": "chimera.frame.extraction.v1",
                "timestamp_ms": timestamp_ms,
                "format": "png",
            }
            recipe_hash = sha256_text(
                json.dumps(extraction_profile, sort_keys=True, separators=(",", ":"))
            )
            generator_hash = sha256_text(
                f"{toolchain_hash}\0{video_checksum}\0{timestamp_ms}"
            )
            frame_bytes = extract_frame_png(
                path,
                timestamp_ms=timestamp_ms,
                ffmpeg=str(toolchain["ffmpeg_path"]),
            )
            with Image.open(BytesIO(frame_bytes)) as image:
                image.verify()
            with Image.open(BytesIO(frame_bytes)) as image:
                width, height = image.size
            extraction_fingerprint = sha256_text(
                f"{video_checksum}\0{timestamp_ms}\0{recipe_hash}\0{generator_hash}"
            )
            prepared_frames.append(
                {
                    "bytes": frame_bytes,
                    "ordinal": ordinal,
                    "timestamp_ms": timestamp_ms,
                    "width": int(width),
                    "height": int(height),
                    "recipe_fingerprint": recipe_hash,
                    "generator_fingerprint": generator_hash,
                    "extraction_fingerprint": extraction_fingerprint,
                    "extraction_profile": extraction_profile,
                }
            )

        current_toolchain = ffmpeg_toolchain_descriptor(
            ffmpeg=str(toolchain["ffmpeg_path"]),
            ffprobe=str(toolchain["ffprobe_path"]),
        )
        if current_toolchain != toolchain:
            raise RuntimeError("FFmpeg toolchain changed during video ingestion")

        # Validate that every temporal annotation can be aligned before any DB mutation.
        prepared_links: list[list[dict[str, Any]]] = []
        for annotation in result.annotations:
            start_ms = int(annotation.start_ms)
            end_ms = int(annotation.end_ms)
            midpoint = start_ms if start_ms == end_ms else (start_ms + end_ms) // 2
            within = [
                item
                for item in prepared_frames
                if start_ms <= int(item["timestamp_ms"]) <= end_ms
            ]
            links: list[dict[str, Any]] = []
            if within:
                links.extend(
                    {
                        "frame_index": int(item["ordinal"]),
                        "distance_ms": abs(int(item["timestamp_ms"]) - midpoint),
                        "role": "within_interval",
                    }
                    for item in within
                )
            else:
                nearest = min(
                    prepared_frames,
                    key=lambda item: abs(int(item["timestamp_ms"]) - midpoint),
                )
                distance = abs(int(nearest["timestamp_ms"]) - midpoint)
                if distance <= self.alignment_tolerance_ms:
                    links.append(
                        {
                            "frame_index": int(nearest["ordinal"]),
                            "distance_ms": distance,
                            "role": "nearest",
                        }
                    )
            if not links:
                raise ValueError(
                    f"Temporal annotation {annotation.id} has no frame within "
                    f"alignment tolerance {self.alignment_tolerance_ms} ms"
                )
            prepared_links.append(links)

        annotation = {
            "schema_version": "chimera.video.v1",
            "engine": result.engine,
            "language": result.language,
            "license": result.license,
            "text": result.text,
            "segments": [asdict(segment) for segment in result.segments],
            "annotations": [asdict(item) for item in result.annotations],
            "frames": list(timestamps),
            "extraction": {
                "format": "png",
                "toolchain": toolchain_identity,
                "frame_interval_ms": self.frame_interval_ms,
                "alignment_tolerance_ms": self.alignment_tolerance_ms,
            },
            "metadata": result.metadata,
        }
        source = Source(
            id=source_id,
            kind="video_temporal",
            locator=locator,
            metadata={
                "relative_path": relative_path,
                "original_media_type": media_type,
                "engine": result.engine,
                "toolchain": toolchain_identity,
                "runtime_tool_paths": {
                    "ffmpeg": toolchain["ffmpeg_path"],
                    "ffprobe": toolchain["ffprobe_path"],
                },
                **media_metadata,
            },
            collected_at=collected_at,
        )
        document = Document(
            id="",
            source_id=source_id,
            title=path.stem,
            content=result.text,
            media_type="text/plain",
            language=result.language,
            metadata={
                "derivation": "video_temporal_annotation",
                "original_name": path.name,
                "original_media_type": media_type,
                "segment_count": len(result.segments),
                "temporal_annotation_count": len(result.annotations),
                "frame_count": len(timestamps),
                "engine": result.engine,
            },
            provenance={
                "collector": "video",
                "relative_path": relative_path,
                "original_media_type": media_type,
                "engine": result.engine,
                "toolchain": toolchain_identity,
                "runtime_tool_paths": {
                    "ffmpeg": toolchain["ffmpeg_path"],
                    "ffprobe": toolchain["ffprobe_path"],
                },
            },
            license=result.license,
        )
        outcome, video_asset_id, annotations = self.vault.ingest_video_document(
            source=source,
            document=document,
            video_bytes=video_bytes,
            video_suffix=path.suffix.lower(),
            video_media_type=media_type,
            video_metadata={
                "original_name": path.name,
                "relative_path": relative_path,
                **media_metadata,
            },
            annotation_bytes=_canonical_bytes(annotation),
            annotation_metadata={
                "engine": result.engine,
                "segment_count": len(result.segments),
                "temporal_annotation_count": len(result.annotations),
                "frame_count": len(timestamps),
                "toolchain": toolchain_identity,
            },
            transcript_segments=result.segments,
            temporal_annotations=result.annotations,
            asset_license=result.license,
        )

        frame_rows: list[dict[str, Any]] = []
        for prepared in prepared_frames:
            timestamp_ms = int(prepared["timestamp_ms"])
            frame_asset = self.vault.persist_derived_asset(
                data=prepared["bytes"],
                suffix=".png",
                kind="image",
                media_type="image/png",
                metadata={
                    "derivation": "video_frame",
                    "timestamp_ms": timestamp_ms,
                    "width": prepared["width"],
                    "height": prepared["height"],
                    "extraction_profile": prepared["extraction_profile"],
                },
                license_info=result.license,
                parent_document_id=outcome.document_id,
                parent_asset_id=video_asset_id,
                recipe_fingerprint=str(prepared["recipe_fingerprint"]),
                generator_fingerprint=str(prepared["generator_fingerprint"]),
                generator=toolchain,
            )
            extraction_fingerprint = sha256_text(
                f"{video_asset_id}\0{timestamp_ms}\0"
                f"{prepared['recipe_fingerprint']}\0{prepared['generator_fingerprint']}"
            )
            frame_rows.append(
                {
                    "id": stable_id(
                        "frame", sha256_text(f"{source_id}\0{extraction_fingerprint}")
                    ),
                    "asset_id": frame_asset["id"],
                    "ordinal": prepared["ordinal"],
                    "timestamp_ms": timestamp_ms,
                    "width": prepared["width"],
                    "height": prepared["height"],
                    "extraction_fingerprint": extraction_fingerprint,
                    "generator": toolchain,
                    "metadata": {"lineage_key": frame_asset["lineage_key"]},
                }
            )

        with SQLiteVault(self.vault.config.database_path) as database:
            database.replace_video_frames(
                document_id=outcome.document_id,
                video_asset_id=video_asset_id,
                source_id=source_id,
                frames=frame_rows,
            )
            frame_by_index = {int(item["ordinal"]): item for item in frame_rows}
            if len(annotations) != len(prepared_links):
                raise RuntimeError("Temporal annotation alignment count changed during persistence")
            for annotation_item, link_specs in zip(annotations, prepared_links, strict=True):
                database.link_temporal_annotation_frames(
                    annotation_id=str(annotation_item["id"]),
                    links=[
                        {
                            "frame_id": frame_by_index[int(link["frame_index"])]["id"],
                            "distance_ms": link["distance_ms"],
                            "role": link["role"],
                        }
                        for link in link_specs
                    ],
                )
            database.commit()
        return outcome

