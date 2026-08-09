from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from chimera.collector.filesystem import FileCandidate, iter_text_files
from chimera.core.config import StorageConfig
from chimera.core.errors import IntegrityError
from chimera.evaluation_vault.guard import assert_document_allowed
from chimera.core.models import (
    Document,
    OCRRegion,
    Source,
    TemporalAnnotation,
    TranscriptSegment,
    VisionAnnotation,
    utc_now_iso,
)
from chimera.parsers.text import decode_text, media_type_for, normalize_text
from chimera.vault.deduplication import sha256_bytes, sha256_text, stable_id
from chimera.vault.object_store import ObjectStore
from chimera.vault.sqlite import SQLiteVault


@dataclass(slots=True)
class IngestionReport:
    discovered: int = 0
    created: int = 0
    duplicates: int = 0
    changed_sources: int = 0
    failed: int = 0
    errors: list[dict[str, str]] | None = None

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = []

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class IngestionOutcome:
    document_id: str
    document_created: bool
    source_status: str


@dataclass(frozen=True, slots=True)
class DocumentIngestRequest:
    source: Source
    document: Document
    raw_bytes: bytes
    raw_suffix: str
    observation_metadata: dict[str, Any] = field(default_factory=dict)


class KnowledgeVault:
    def __init__(self, config: StorageConfig) -> None:
        config.ensure()
        self.config = config
        self.raw_store = ObjectStore(config.raw_path)
        self.normalized_store = ObjectStore(config.normalized_path)
        self.asset_store = ObjectStore(config.assets_path)
        self.derived_store = ObjectStore(config.derived_path)

    def _representation_path(
        self, *, asset_id: str, origin: str, checksum: str
    ) -> Path | None:
        with SQLiteVault(self.config.database_path) as database:
            row = database.get_asset(asset_id, origin=origin)
        if row is None:
            return None
        path = self.config.root / str(row["path"])
        if not path.is_file():
            raise IntegrityError(f"Persisted {origin} asset representation is missing: {path}")
        if sha256_bytes(path.read_bytes()) != checksum:
            raise IntegrityError(f"Persisted {origin} asset representation is corrupted: {path}")
        return path

    def ingest_path(self, path: Path, *, recursive: bool = True) -> IngestionReport:
        report = IngestionReport()
        with SQLiteVault(self.config.database_path) as database:
            for candidate in iter_text_files(path, recursive=recursive):
                report.discovered += 1
                try:
                    outcome = self._ingest_candidate(database, candidate)
                except Exception as exc:  # boundary: report source-specific failure
                    report.failed += 1
                    assert report.errors is not None
                    report.errors.append({"path": str(candidate.path), "error": str(exc)})
                else:
                    if outcome.document_created:
                        report.created += 1
                    else:
                        report.duplicates += 1
                    if outcome.source_status == "changed":
                        report.changed_sources += 1
            database.commit()
        return report

    def _ingest_candidate(
        self, database: SQLiteVault, candidate: FileCandidate
    ) -> IngestionOutcome:
        raw_bytes = candidate.path.read_bytes()
        decoded = decode_text(raw_bytes)
        normalized = normalize_text(decoded)
        source_locator = candidate.path.as_uri()
        source_id = stable_id("src", sha256_text(source_locator))
        collected_at = utc_now_iso()
        stat = candidate.path.stat()
        source = Source(
            id=source_id,
            kind="filesystem",
            locator=source_locator,
            metadata={
                "relative_path": candidate.relative_path,
                "size_bytes": stat.st_size,
                "modified_ns": stat.st_mtime_ns,
            },
            collected_at=collected_at,
        )
        document = Document(
            id="",
            source_id=source.id,
            title=candidate.path.stem,
            content=normalized,
            media_type=media_type_for(candidate.path),
            language=None,
            metadata={"original_name": candidate.path.name},
            provenance={"collector": "filesystem", "relative_path": candidate.relative_path},
            license={},
        )
        return self._persist_document(
            database=database,
            source=source,
            document=document,
            raw_bytes=raw_bytes,
            raw_suffix=candidate.path.suffix.lower(),
            observation_metadata={
                "relative_path": candidate.relative_path,
                "size_bytes": stat.st_size,
                "modified_ns": stat.st_mtime_ns,
            },
        )

    def ingest_document(
        self,
        *,
        source: Source,
        document: Document,
        raw_bytes: bytes,
        raw_suffix: str,
        observation_metadata: dict[str, Any] | None = None,
    ) -> IngestionOutcome:
        request = DocumentIngestRequest(
            source=source,
            document=document,
            raw_bytes=raw_bytes,
            raw_suffix=raw_suffix,
            observation_metadata=observation_metadata or {},
        )
        return self.ingest_documents_batch((request,))[0]

    def ingest_documents_batch(
        self, requests: tuple[DocumentIngestRequest, ...] | list[DocumentIngestRequest]
    ) -> list[IngestionOutcome]:
        """Persist multiple document observations under one SQLite transaction.

        This preserves the exact single-document ingestion semantics while avoiding
        repeated schema/migration initialization for large incremental imports.
        Object-store writes remain content-addressed and idempotent.
        """
        if not requests:
            return []
        outcomes: list[IngestionOutcome] = []
        with SQLiteVault(self.config.database_path) as database:
            try:
                for request in requests:
                    if not isinstance(request, DocumentIngestRequest):
                        raise TypeError("requests must contain DocumentIngestRequest values")
                    outcomes.append(self._persist_document(
                        database=database,
                        source=request.source,
                        document=request.document,
                        raw_bytes=request.raw_bytes,
                        raw_suffix=request.raw_suffix,
                        observation_metadata=request.observation_metadata,
                    ))
                database.commit()
            except Exception:
                database.connection.rollback()
                raise
        return outcomes

    def _persist_document(
        self,
        *,
        database: SQLiteVault,
        source: Source,
        document: Document,
        raw_bytes: bytes,
        raw_suffix: str,
        observation_metadata: dict[str, Any],
        raw_store: ObjectStore | None = None,
    ) -> IngestionOutcome:
        raw_checksum = sha256_bytes(raw_bytes)
        normalized = normalize_text(document.content)
        assert_document_allowed(
            self.config.root,
            normalized,
            metadata=document.metadata,
            provenance=document.provenance,
        )
        normalized_checksum = sha256_text(normalized)
        document_id = stable_id("doc", normalized_checksum)
        selected_raw_store = raw_store or self.raw_store
        raw_path = selected_raw_store.put_bytes(raw_bytes, raw_checksum, raw_suffix)
        normalized_path = self.normalized_store.put_bytes(
            normalized.encode("utf-8"), normalized_checksum, ".txt"
        )
        previous = database.get_source_state(source.id)
        database.upsert_source(
            source_id=source.id,
            kind=source.kind,
            locator=source.locator,
            metadata=source.metadata,
            collected_at=source.collected_at,
        )
        existing = database.find_document_by_normalized_checksum(normalized_checksum)
        document_created = existing is None
        if document_created:
            database.insert_document(
                document_id=document_id,
                title=document.title,
                content=normalized,
                media_type=document.media_type,
                language=document.language,
                metadata=document.metadata,
                license_info=document.license,
                raw_checksum=raw_checksum,
                normalized_checksum=normalized_checksum,
                raw_path=raw_path.relative_to(self.config.root).as_posix(),
                normalized_path=normalized_path.relative_to(self.config.root).as_posix(),
            )
        else:
            document_id = str(existing["id"])
        observation_payload = {
            "raw_checksum": raw_checksum,
            "normalized_checksum": normalized_checksum,
            "metadata": observation_metadata,
        }
        observation_fingerprint = sha256_text(
            json.dumps(
                observation_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        previous_fingerprint: str | None = None
        if previous is not None:
            try:
                previous_metadata = json.loads(str(previous["metadata_json"]))
            except (json.JSONDecodeError, TypeError):
                previous_metadata = {}
            if isinstance(previous_metadata, dict):
                candidate = previous_metadata.get("observation_fingerprint")
                if isinstance(candidate, str):
                    previous_fingerprint = candidate
        if previous is None:
            source_status = "new"
        elif previous_fingerprint == observation_fingerprint:
            source_status = "unchanged"
        elif (
            previous_fingerprint is None
            and str(previous["raw_checksum"]) == raw_checksum
            and str(previous["normalized_checksum"]) == normalized_checksum
            and previous_metadata == observation_metadata
        ):
            # Backward-compatible first observation after a pre-0.4 database migration.
            source_status = "unchanged"
        else:
            source_status = "changed"
        persisted_observation_metadata = {
            **observation_metadata,
            "observation_fingerprint": observation_fingerprint,
        }
        provenance = {
            **document.provenance,
            "source_title": document.title,
            "source_media_type": document.media_type,
            "source_language": document.language,
            "raw_checksum": raw_checksum,
            "normalized_checksum": normalized_checksum,
            "collected_at": source.collected_at,
            "source_status": source_status,
            "observation_fingerprint": observation_fingerprint,
        }
        database.attach_source(
            document_id=document_id,
            source_id=source.id,
            provenance=provenance,
            license_info=document.license,
        )
        database.record_source_version(
            source_id=source.id,
            document_id=document_id,
            raw_checksum=raw_checksum,
            normalized_checksum=normalized_checksum,
            metadata=persisted_observation_metadata,
            observed_at=source.collected_at,
        )
        database.record_source_observation(
            source_id=source.id,
            observation_fingerprint=observation_fingerprint,
            document_id=document_id,
            raw_checksum=raw_checksum,
            normalized_checksum=normalized_checksum,
            metadata=persisted_observation_metadata,
            observed_at=source.collected_at,
        )
        return IngestionOutcome(
            document_id=document_id,
            document_created=document_created,
            source_status=source_status,
        )

    def ingest_media_document(
        self,
        *,
        source: Source,
        document: Document,
        media_bytes: bytes,
        media_suffix: str,
        asset_kind: str,
        asset_media_type: str,
        asset_metadata: dict[str, Any],
        annotation_kind: str,
        annotation_bytes: bytes,
        annotation_metadata: dict[str, Any],
        ocr_regions: tuple[OCRRegion, ...] = (),
        transcript_segments: tuple[TranscriptSegment, ...] = (),
        vision_annotations: tuple[VisionAnnotation, ...] = (),
        asset_license: dict[str, Any] | None = None,
    ) -> IngestionOutcome:
        if annotation_kind not in {"ocr", "stt", "vision"}:
            raise ValueError(f"Unsupported media annotation kind: {annotation_kind}")
        annotation_sets = sum(bool(items) for items in (ocr_regions, transcript_segments, vision_annotations))
        if annotation_sets != 1:
            raise ValueError("A media observation must contain exactly one structured annotation type")
        media_checksum = sha256_bytes(media_bytes)
        asset_id = stable_id("asset", media_checksum)
        media_path = self._representation_path(
            asset_id=asset_id, origin="raw", checksum=media_checksum
        )
        if media_path is None:
            media_path = self.asset_store.put_bytes(media_bytes, media_checksum, media_suffix)
        annotation_checksum = sha256_bytes(annotation_bytes)
        annotation_path = self.derived_store.put_bytes(
            annotation_bytes, annotation_checksum, f".{annotation_kind}.json"
        )
        observation_metadata = {
            "asset_id": asset_id,
            "asset_checksum": media_checksum,
            "annotation_kind": annotation_kind,
            "annotation_checksum": annotation_checksum,
            "annotation_path": annotation_path.relative_to(self.config.root).as_posix(),
            **annotation_metadata,
        }
        with SQLiteVault(self.config.database_path) as database:
            outcome = self._persist_document(
                database=database,
                source=source,
                document=document,
                raw_bytes=media_bytes,
                raw_suffix=media_suffix,
                observation_metadata=observation_metadata,
                raw_store=self.asset_store,
            )
            database.upsert_asset(
                asset_id=asset_id,
                kind=asset_kind,
                media_type=asset_media_type,
                path=media_path.relative_to(self.config.root).as_posix(),
                checksum=media_checksum,
                size_bytes=len(media_bytes),
                metadata=asset_metadata,
                origin="raw",
                license_info=asset_license or document.license,
            )
            database.attach_asset(
                document_id=outcome.document_id,
                asset_id=asset_id,
                source_id=source.id,
                role="original",
                metadata={
                    "annotation_kind": annotation_kind,
                    "annotation_checksum": annotation_checksum,
                    "annotation_path": annotation_path.relative_to(self.config.root).as_posix(),
                },
            )
            if annotation_kind == "ocr":
                database.replace_ocr_regions(
                    document_id=outcome.document_id,
                    asset_id=asset_id,
                    source_id=source.id,
                    regions=[asdict(region) for region in ocr_regions],
                )
            elif annotation_kind == "stt":
                database.replace_transcript_segments(
                    document_id=outcome.document_id,
                    asset_id=asset_id,
                    source_id=source.id,
                    segments=[asdict(segment) for segment in transcript_segments],
                )
            else:
                scoped_annotations: list[dict[str, Any]] = []
                for annotation in vision_annotations:
                    item = asdict(annotation)
                    semantic_fingerprint = annotation.fingerprint
                    observation_fingerprint = sha256_text(
                        f"{asset_id}\0{source.id}\0{semantic_fingerprint}\0{annotation_checksum}"
                    )
                    item["id"] = stable_id("ann", observation_fingerprint)
                    item["fingerprint"] = observation_fingerprint
                    item["metadata"] = {
                        **item.get("metadata", {}),
                        "semantic_fingerprint": semantic_fingerprint,
                        "annotation_observation_checksum": annotation_checksum,
                    }
                    scoped_annotations.append(item)
                database.insert_vision_annotations(
                    document_id=outcome.document_id,
                    asset_id=asset_id,
                    source_id=source.id,
                    annotations=scoped_annotations,
                )
            database.commit()
        return outcome

    def ingest_video_document(
        self,
        *,
        source: Source,
        document: Document,
        video_bytes: bytes,
        video_suffix: str,
        video_media_type: str,
        video_metadata: dict[str, Any],
        annotation_bytes: bytes,
        annotation_metadata: dict[str, Any],
        transcript_segments: tuple[TranscriptSegment, ...],
        temporal_annotations: tuple[TemporalAnnotation, ...],
        asset_license: dict[str, Any] | None = None,
    ) -> tuple[IngestionOutcome, str, list[dict[str, Any]]]:
        if not temporal_annotations:
            raise ValueError("A video observation requires at least one temporal annotation")
        video_checksum = sha256_bytes(video_bytes)
        video_asset_id = stable_id("asset", video_checksum)
        video_path = self._representation_path(
            asset_id=video_asset_id, origin="raw", checksum=video_checksum
        )
        if video_path is None:
            video_path = self.asset_store.put_bytes(
                video_bytes, video_checksum, video_suffix
            )
        annotation_checksum = sha256_bytes(annotation_bytes)
        annotation_path = self.derived_store.put_bytes(
            annotation_bytes, annotation_checksum, ".video.json"
        )
        observation_metadata = {
            "asset_id": video_asset_id,
            "asset_checksum": video_checksum,
            "annotation_kind": "video",
            "annotation_checksum": annotation_checksum,
            "annotation_path": annotation_path.relative_to(self.config.root).as_posix(),
            **annotation_metadata,
        }
        scoped_annotations: list[dict[str, Any]] = []
        for annotation in temporal_annotations:
            item = asdict(annotation)
            semantic_fingerprint = annotation.fingerprint
            observation_fingerprint = sha256_text(
                f"{video_asset_id}\0{source.id}\0{semantic_fingerprint}\0{annotation_checksum}"
            )
            item["id"] = stable_id("tann", observation_fingerprint)
            item["fingerprint"] = observation_fingerprint
            item["metadata"] = {
                **item.get("metadata", {}),
                "semantic_fingerprint": semantic_fingerprint,
                "annotation_observation_checksum": annotation_checksum,
            }
            scoped_annotations.append(item)
        with SQLiteVault(self.config.database_path) as database:
            outcome = self._persist_document(
                database=database,
                source=source,
                document=document,
                raw_bytes=video_bytes,
                raw_suffix=video_suffix,
                observation_metadata=observation_metadata,
                raw_store=self.asset_store,
            )
            database.upsert_asset(
                asset_id=video_asset_id,
                kind="video",
                media_type=video_media_type,
                path=video_path.relative_to(self.config.root).as_posix(),
                checksum=video_checksum,
                size_bytes=len(video_bytes),
                metadata=video_metadata,
                origin="raw",
                license_info=asset_license or document.license,
            )
            database.attach_asset(
                document_id=outcome.document_id,
                asset_id=video_asset_id,
                source_id=source.id,
                role="original",
                metadata={
                    "annotation_kind": "video",
                    "annotation_checksum": annotation_checksum,
                    "annotation_path": annotation_path.relative_to(self.config.root).as_posix(),
                },
            )
            database.replace_transcript_segments(
                document_id=outcome.document_id,
                asset_id=video_asset_id,
                source_id=source.id,
                segments=[asdict(segment) for segment in transcript_segments],
            )
            database.replace_temporal_annotations(
                document_id=outcome.document_id,
                video_asset_id=video_asset_id,
                source_id=source.id,
                annotations=scoped_annotations,
            )
            database.commit()
        return outcome, video_asset_id, scoped_annotations

    @staticmethod
    def lineage_key(
        *,
        parent_document_id: str | None,
        parent_asset_id: str | None,
        parent_chunk_id: str | None,
        recipe_fingerprint: str,
        generator_fingerprint: str,
    ) -> str:
        if parent_chunk_id is not None:
            parent = f"chunk:{parent_chunk_id}"
        elif parent_asset_id is not None:
            parent = f"asset:{parent_asset_id}"
        elif parent_document_id is not None:
            parent = f"document:{parent_document_id}"
        else:
            raise ValueError("Derived asset lineage requires a parent document, asset, or chunk")
        return f"{parent}|{recipe_fingerprint}|{generator_fingerprint}"

    def persist_derived_asset(
        self,
        *,
        data: bytes,
        suffix: str,
        kind: str,
        media_type: str,
        metadata: dict[str, Any],
        license_info: dict[str, Any],
        parent_document_id: str | None,
        recipe_fingerprint: str,
        generator_fingerprint: str,
        generator: dict[str, Any],
        parent_chunk_id: str | None = None,
        parent_asset_id: str | None = None,
    ) -> dict[str, Any]:
        checksum = sha256_bytes(data)
        asset_id = stable_id("asset", checksum)
        lineage_key = self.lineage_key(
            parent_document_id=parent_document_id,
            parent_asset_id=parent_asset_id,
            parent_chunk_id=parent_chunk_id,
            recipe_fingerprint=recipe_fingerprint,
            generator_fingerprint=generator_fingerprint,
        )
        with SQLiteVault(self.config.database_path) as database:
            existing = database.find_derived_asset_by_lineage(lineage_key)
            if existing is not None and str(existing["checksum"]) != checksum:
                raise RuntimeError(
                    "Derived asset generation is non-deterministic for the same lineage fingerprint"
                )
        path = self._representation_path(
            asset_id=asset_id, origin="derived", checksum=checksum
        )
        if path is None:
            path = self.derived_store.put_bytes(data, checksum, suffix)
        with SQLiteVault(self.config.database_path) as database:
            database.upsert_asset(
                asset_id=asset_id,
                kind=kind,
                media_type=media_type,
                path=path.relative_to(self.config.root).as_posix(),
                checksum=checksum,
                size_bytes=len(data),
                metadata=metadata,
                origin="derived",
                license_info=license_info,
            )
            database.record_asset_lineage(
                lineage_key=lineage_key,
                asset_id=asset_id,
                parent_document_id=parent_document_id,
                parent_asset_id=parent_asset_id,
                parent_chunk_id=parent_chunk_id,
                recipe_fingerprint=recipe_fingerprint,
                generator_fingerprint=generator_fingerprint,
                generator=generator,
                metadata=metadata,
                license_info=license_info,
            )
            database.commit()
        return {
            "id": asset_id,
            "kind": kind,
            "media_type": media_type,
            "path": path.relative_to(self.config.root).as_posix(),
            "checksum": checksum,
            "size_bytes": len(data),
            "origin": "derived",
            "license": license_info,
            "metadata": metadata,
            "lineage_key": lineage_key,
        }

    def get_source_state(self, locator: str) -> dict[str, Any] | None:
        try:
            canonical_locator = locator
            if locator.startswith(("http://", "https://")):
                from chimera.collector.web.url import canonicalize_url

                canonical_locator = canonicalize_url(locator)
        except ValueError:
            canonical_locator = locator
        with SQLiteVault(self.config.database_path) as database:
            row = database.get_source_state_by_locator(canonical_locator)
        if row is None:
            return None
        payload = dict(row)
        payload["metadata"] = json.loads(payload.pop("metadata_json"))
        return payload

    def list_documents(self) -> list[dict[str, Any]]:
        with SQLiteVault(self.config.database_path) as database:
            return [dict(row) for row in database.list_documents()]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with SQLiteVault(self.config.database_path) as database:
            result = database.get_document(document_id)
            assets = database.assets_for_document(document_id)
            ocr_regions = database.ocr_regions_for_document(document_id)
            transcript_segments = database.transcript_segments_for_document(document_id)
            vision_annotations = database.vision_annotations_for_document(document_id)
            video_frames = database.video_frames_for_document(document_id)
            temporal_annotations = database.temporal_annotations_for_document(document_id)
            derived_assets = database.derived_assets_for_document(document_id)
        if result is None:
            return None
        document, sources = result
        payload = dict(document)
        payload["metadata"] = json.loads(payload.pop("metadata_json"))
        payload["license"] = json.loads(payload.pop("license_json"))
        payload["sources"] = []
        for source in sources:
            item = dict(source)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            item["provenance"] = json.loads(item.pop("provenance_json"))
            item["license"] = json.loads(item.pop("source_license_json"))
            payload["sources"].append(item)
        payload["assets"] = []
        for row in assets:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            item["license"] = json.loads(item.pop("license_json"))
            item["relation_metadata"] = json.loads(item.pop("relation_metadata_json"))
            payload["assets"].append(item)
        payload["ocr_regions"] = []
        for row in ocr_regions:
            item = dict(row)
            item["bbox"] = json.loads(item.pop("bbox_json"))
            item["metadata"] = json.loads(item.pop("metadata_json"))
            payload["ocr_regions"].append(item)
        payload["transcript_segments"] = []
        for row in transcript_segments:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            payload["transcript_segments"].append(item)
        payload["vision_annotations"] = []
        for row in vision_annotations:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            item["license"] = json.loads(item.pop("license_json"))
            item["metadata"] = json.loads(item.pop("metadata_json"))
            payload["vision_annotations"].append(item)
        payload["video_frames"] = []
        for row in video_frames:
            item = dict(row)
            item["generator"] = json.loads(item.pop("generator_json"))
            item["metadata"] = json.loads(item.pop("metadata_json"))
            payload["video_frames"].append(item)
        payload["temporal_annotations"] = []
        for row in temporal_annotations:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            item["license"] = json.loads(item.pop("license_json"))
            item["metadata"] = json.loads(item.pop("metadata_json"))
            payload["temporal_annotations"].append(item)
        payload["derived_assets"] = []
        for row in derived_assets:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            item["representation_metadata"] = json.loads(
                item.pop("representation_metadata_json")
            )
            item["license"] = json.loads(item.pop("license_json"))
            item["generator"] = json.loads(item.pop("generator_json"))
            item["lineage_license"] = json.loads(item.pop("lineage_license_json"))
            payload["derived_assets"].append(item)
        return payload

    def list_datasets(self) -> list[dict[str, Any]]:
        with SQLiteVault(self.config.database_path) as database:
            rows = database.list_datasets()
        return [dict(row) for row in rows]

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with SQLiteVault(self.config.database_path) as database:
            result = database.get_dataset(dataset_id)
        if result is None:
            return None
        dataset, samples = result
        payload = dict(dataset)
        payload["recipe"] = json.loads(payload.pop("recipe_json"))
        payload["samples"] = []
        for row in samples:
            item = dict(row)
            item["input"] = json.loads(item.pop("input_json"))
            item["output"] = json.loads(item.pop("output_json"))
            item["metadata"] = json.loads(item.pop("metadata_json"))
            item["validation"] = json.loads(item.pop("validation_json"))
            item["valid"] = bool(item["valid"])
            payload["samples"].append(item)
        return payload
