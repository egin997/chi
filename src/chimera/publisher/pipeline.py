from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from chimera import __version__
from chimera.compiler.materialization import materialize_chunks
from chimera.compiler.recipes.models import ChunkingSpec, InputSpec
from chimera.compiler.source import load_documents, source_snapshot
from chimera.core.config import StorageConfig
from chimera.publisher.manifest import build_manifest
from chimera.publisher.licensing import build_license_report, policy_mapping, render_license_notice
from chimera.publisher.models import PublicationChapter, PublicationDocument, PublicationRecipe, PublicationRun
from chimera.publisher.planner import OutlinePlanner
from chimera.publisher.products import build_product_zip, listing_copy, product_metadata
from chimera.publisher.provider import FakeProvider, RecordedProvider, StructuredGenerationProvider
from chimera.publisher.quality import evaluate_publication
from chimera.publisher.recipe import load_publication_recipe, recipe_file_checksum, recipe_fingerprint
from chimera.publisher.renderers import (
    render_cover,
    render_docx,
    render_epub,
    render_html,
    render_markdown,
    render_pdf,
)
from chimera.publisher.retrieval import RetrievedEvidence, evidence_catalog, filter_documents_for_publication, retrieve_for_section
from chimera.publisher.verification import build_verified_claims
from chimera.publisher.writer import PublicationWriter
from chimera.vault.deduplication import sha256_text, stable_id
from chimera.vault.repository import KnowledgeVault
from chimera.vault.sqlite import SQLiteVault

PUBLISHER_CONTRACT = "publisher-p4"


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_bytes(data)
    temporary.replace(path)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _jsonl_bytes(values: list[dict[str, Any]]) -> bytes:
    return (
        "\n".join(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for value in values)
        + "\n"
    ).encode("utf-8")


def _input_spec(recipe: PublicationRecipe) -> InputSpec:
    query = recipe.source_query
    return InputSpec(
        source="knowledge_vault",
        latest_only=bool(query.get("latest_only", True)),
        document_ids=tuple(query.get("document_ids", ())),
        languages=tuple(query.get("languages", ())),
        media_types=tuple(query.get("media_types", ())),
        source_kinds=tuple(query.get("source_kinds", ())),
        metadata=dict(query.get("metadata", {})),
    )


def _safe_output_base(storage: StorageConfig, relative: str) -> Path:
    candidate = (storage.root / relative).resolve()
    root = storage.root.resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("publication output.directory must remain inside storage")
    return candidate


def _public_locator(locator: str) -> str:
    parsed = urlparse(locator)
    if parsed.scheme in {"http", "https"}:
        return locator
    return ""


def _source_rows(document: PublicationDocument, *, public: bool) -> list[dict[str, Any]]:
    return [
        {
            "source_id": ref.source_id,
            "document_id": ref.document_id,
            "chunk_id": ref.chunk_id,
            "license_id": ref.license_id,
            "relevance_score": ref.relevance_score,
            "source_title": ref.source_title,
            "source_locator": _public_locator(ref.source_locator) if public else ref.source_locator,
        }
        for ref in document.references
    ]


def _provider_matches(requested: str, actual: object) -> bool:
    left = requested.strip().casefold().replace("_", "-")
    right = str(actual).strip().casefold().replace("_", "-")
    return left == right or (left == "production" and right == "openai-compatible")


class PublicationPipeline:
    def __init__(
        self,
        storage: StorageConfig,
        provider: StructuredGenerationProvider | None = None,
    ) -> None:
        self.storage = storage
        self.provider = provider or FakeProvider()

    def publish(self, recipe_path: Path) -> PublicationRun:
        recipe = load_publication_recipe(recipe_path)
        if not _provider_matches(recipe.provider, self.provider.descriptor["provider"]):
            raise ValueError(
                f"Recipe requests provider {recipe.provider!r}, but pipeline has "
                f"{self.provider.descriptor['provider']!r}"
            )

        KnowledgeVault(self.storage)
        input_spec = _input_spec(recipe)
        with SQLiteVault(self.storage.database_path) as database:
            documents = load_documents(database, input_spec)
            documents = filter_documents_for_publication(recipe, documents)
            if not documents:
                raise ValueError(
                    "Publication recipe selected zero vault documents after domain/quality filtering"
                )
            snapshot_id = source_snapshot(documents)
            chunking = ChunkingSpec(
                max_chars=recipe.chunk_max_chars,
                overlap_chars=recipe.chunk_overlap_chars,
                min_chars=recipe.chunk_min_chars,
                algorithm=recipe.chunk_algorithm,
            )
            _, chunks = materialize_chunks(database, documents, chunking)

        canonical_recipe_fingerprint = recipe_fingerprint(recipe)
        run_id = stable_id(
            "pubrun",
            sha256_text(
                f"{canonical_recipe_fingerprint}\0{snapshot_id}\0{self.provider.fingerprint}\0"
                f"{__version__}\0{PUBLISHER_CONTRACT}"
            ),
        )
        publication_id = stable_id("pub", sha256_text(f"{recipe.id}\0{run_id}"))

        outline = OutlinePlanner(self.provider).plan(recipe)
        catalog = evidence_catalog(recipe=recipe, documents=documents, chunks=chunks)
        writer = PublicationWriter(self.provider)
        chapters: list[PublicationChapter] = []
        evidence_by_section_id: dict[str, tuple[RetrievedEvidence, ...]] = {}
        for chapter in outline.chapters:
            evidence_by_section: list[tuple[RetrievedEvidence, ...]] = []
            for section_title in chapter.section_titles:
                evidence_by_section.append(
                    retrieve_for_section(
                        catalog,
                        recipe=recipe,
                        chapter=chapter,
                        section_title=section_title,
                        maximum_chunks=recipe.maximum_chunks_per_section,
                    )
                )
            written = writer.write_chapter(
                recipe=recipe,
                chapter=chapter,
                evidence_by_section=tuple(evidence_by_section),
            )
            chapters.append(written)
            for section, evidence in zip(written.sections, evidence_by_section, strict=True):
                evidence_by_section_id[section.id] = evidence

        references_by_key = {}
        for chapter in chapters:
            for section in chapter.sections:
                for reference in section.evidence:
                    references_by_key[(reference.source_id, reference.document_id, reference.chunk_id)] = reference
        references = tuple(references_by_key[key] for key in sorted(references_by_key))
        document = PublicationDocument(
            id=publication_id,
            title=recipe.title,
            subtitle=recipe.subtitle,
            author=recipe.author,
            language=recipe.language,
            chapters=tuple(chapters),
            references=references,
            metadata={
                **recipe.metadata,
                "contract": "chimera.publication.v1",
                "publication_type": recipe.publication_type,
                "audience": recipe.audience,
                "objective": recipe.objective,
                "vault_snapshot_id": snapshot_id,
                "recipe_fingerprint": canonical_recipe_fingerprint,
                "provider_fingerprint": self.provider.fingerprint,
                "run_id": run_id,
                "publisher_version": __version__,
                "publisher_contract": PUBLISHER_CONTRACT,
                "uncertainty_policy": "recover_before_abstain",
                "commercial_use": bool(policy_mapping(recipe).get("commercial_use", True)),
                "output_license": str(policy_mapping(recipe).get("output_license", "all-rights-reserved")),
            },
        )
        license_report = build_license_report(document.references, recipe)
        if license_report["status"] != "pass":
            raise ValueError(
                "Publication license gate failed: "
                + ", ".join(license_report["blocking_failures"])
            )
        claims = build_verified_claims(document, evidence_by_section_id)
        quality_report = evaluate_publication(document=document, claims=claims, recipe=recipe)

        output_root = _safe_output_base(self.storage, recipe.output_directory)
        run_directory = output_root / recipe.id / run_id
        run_directory.mkdir(parents=True, exist_ok=True)
        quality_path = run_directory / "quality-report.json"
        license_report_path = run_directory / "license-report-private.json"
        license_report_public_path = run_directory / "license-report-public.json"
        license_notice_path = run_directory / "LICENSE-NOTICE.md"
        _write_atomic(quality_path, _json_bytes(quality_report))
        public_license_report = {
            **license_report,
            "sources": [
                {
                    **row,
                    "source_locator": _public_locator(str(row.get("source_locator") or "")),
                }
                for row in license_report["sources"]
            ],
        }
        _write_atomic(license_report_path, _json_bytes(license_report))
        _write_atomic(license_report_public_path, _json_bytes(public_license_report))
        _write_atomic(license_notice_path, render_license_notice(public_license_report).encode("utf-8"))
        if quality_report["status"] != "pass":
            raise ValueError(
                "Publication quality gate failed: " + ", ".join(quality_report["blocking_failures"])
            )

        publication_path = run_directory / "publication.json"
        claims_path = run_directory / "claims.json"
        claims_jsonl_path = run_directory / "claims.jsonl"
        sources_private_path = run_directory / "sources-private.jsonl"
        sources_public_path = run_directory / "sources-public.jsonl"
        manifest_path = run_directory / "manifest.json"
        private_manifest_path = run_directory / "manifest-private.json"
        listing_path = run_directory / "listing-copy.md"
        product_metadata_path = run_directory / "product-metadata.json"
        cover_path = run_directory / "cover.png"
        thumbnail_path = run_directory / "thumbnail.png"

        _write_atomic(publication_path, _json_bytes(asdict(document)))
        claim_rows = [asdict(claim) for claim in claims]
        _write_atomic(claims_path, _json_bytes(claim_rows))
        _write_atomic(claims_jsonl_path, _jsonl_bytes(claim_rows))
        _write_atomic(sources_private_path, _jsonl_bytes(_source_rows(document, public=False)))
        _write_atomic(sources_public_path, _jsonl_bytes(_source_rows(document, public=True)))
        _write_atomic(listing_path, listing_copy(document).encode("utf-8"))
        _write_atomic(product_metadata_path, _json_bytes(product_metadata(document)))
        render_cover(document, cover_path, thumbnail_path=thumbnail_path)

        artifact_paths: dict[str, Path] = {
            "publication_json": publication_path,
            "claims_json": claims_path,
            "claims_jsonl": claims_jsonl_path,
            "sources_private_jsonl": sources_private_path,
            "sources_public_jsonl": sources_public_path,
            "quality_report": quality_path,
            "license_report_private": license_report_path,
            "license_report_public": license_report_public_path,
            "license_notice": license_notice_path,
            "listing_copy": listing_path,
            "product_metadata": product_metadata_path,
            "cover": cover_path,
            "thumbnail": thumbnail_path,
        }
        if isinstance(self.provider, RecordedProvider):
            recording_path = run_directory / "provider-recording.json"
            _write_atomic(recording_path, self.provider.path.read_bytes())
            artifact_paths["provider_recording"] = recording_path

        markdown_path = run_directory / "book.md"
        _write_atomic(markdown_path, render_markdown(document).encode("utf-8"))
        artifact_paths["markdown"] = markdown_path
        if "html" in recipe.output_formats:
            path = run_directory / "book.html"
            _write_atomic(path, render_html(document).encode("utf-8"))
            artifact_paths["html"] = path
        if "docx" in recipe.output_formats:
            path = run_directory / "book.docx"
            render_docx(document, path)
            artifact_paths["docx"] = path
        if "pdf" in recipe.output_formats:
            path = run_directory / "book.pdf"
            render_pdf(document, path)
            artifact_paths["pdf"] = path
        if "epub" in recipe.output_formats:
            path = run_directory / "book.epub"
            render_epub(document, path)
            artifact_paths["epub"] = path

        public_artifact_names = {
            "sources_public_jsonl",
            "quality_report",
            "license_report_public",
            "license_notice",
            "listing_copy",
            "product_metadata",
            "cover",
            "thumbnail",
            "markdown",
            "html",
            "docx",
            "pdf",
            "epub",
        }
        public_artifact_paths = {
            name: path for name, path in artifact_paths.items() if name in public_artifact_names
        }
        public_manifest = build_manifest(
            document=document,
            recipe=recipe,
            recipe_sha256=recipe_file_checksum(recipe_path),
            recipe_fingerprint=canonical_recipe_fingerprint,
            vault_snapshot_id=snapshot_id,
            provider_descriptor=self.provider.descriptor,
            provider_fingerprint=self.provider.fingerprint,
            output_root=run_directory,
            artifact_paths=public_artifact_paths,
            quality_report=quality_report,
            license_report=license_report,
            visibility="public",
        )
        private_manifest = build_manifest(
            document=document,
            recipe=recipe,
            recipe_sha256=recipe_file_checksum(recipe_path),
            recipe_fingerprint=canonical_recipe_fingerprint,
            vault_snapshot_id=snapshot_id,
            provider_descriptor=self.provider.descriptor,
            provider_fingerprint=self.provider.fingerprint,
            output_root=run_directory,
            artifact_paths=artifact_paths,
            quality_report=quality_report,
            license_report=license_report,
            visibility="private",
        )
        _write_atomic(manifest_path, _json_bytes(public_manifest))
        _write_atomic(private_manifest_path, _json_bytes(private_manifest))
        artifact_paths["manifest"] = manifest_path
        artifact_paths["manifest_private"] = private_manifest_path

        product_bundle_path = run_directory / f"{recipe.id}-PRODUCT.zip"
        product_files: dict[str, Path] = {
            "provenance/manifest.json": manifest_path,
            "provenance/sources.jsonl": sources_public_path,
            "provenance/license-report.json": license_report_public_path,
            "provenance/quality-report.json": quality_path,
            "legal/LICENSE-NOTICE.md": license_notice_path,
            "commercial/cover.png": cover_path,
            "commercial/thumbnail.png": thumbnail_path,
            "commercial/listing-copy.md": listing_path,
            "commercial/product-metadata.json": product_metadata_path,
            "ebook/book.md": markdown_path,
        }
        for name in ("html", "docx", "pdf", "epub"):
            if name in artifact_paths:
                product_files[f"ebook/book.{name}"] = artifact_paths[name]
        build_product_zip(product_bundle_path, product_files)
        artifact_paths["product_bundle"] = product_bundle_path

        audit_bundle_path = run_directory / f"{recipe.id}-AUDIT.zip"
        audit_files = {
            "manifest-public.json": manifest_path,
            "manifest-private.json": private_manifest_path,
            "publication.json": publication_path,
            "quality-report.json": quality_path,
            "license-report-private.json": license_report_path,
            "license-report-public.json": license_report_public_path,
            "LICENSE-NOTICE.md": license_notice_path,
            "claims.jsonl": claims_jsonl_path,
            "sources-private.jsonl": sources_private_path,
            "sources-public.jsonl": sources_public_path,
        }
        if "provider_recording" in artifact_paths:
            audit_files["provider-recording.json"] = artifact_paths["provider_recording"]
        build_product_zip(audit_bundle_path, audit_files)
        artifact_paths["audit_bundle"] = audit_bundle_path

        return PublicationRun(
            publication_id=publication_id,
            run_id=run_id,
            output_directory=str(run_directory),
            manifest_path=str(manifest_path),
            publication_path=str(publication_path),
            markdown_path=str(markdown_path),
            source_snapshot_id=snapshot_id,
            recipe_fingerprint=canonical_recipe_fingerprint,
            quality_report_path=str(quality_path),
            product_bundle_path=str(product_bundle_path),
            audit_bundle_path=str(audit_bundle_path),
            artifact_paths={name: str(path) for name, path in sorted(artifact_paths.items())},
        )
