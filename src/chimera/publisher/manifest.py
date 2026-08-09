from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from chimera import __version__
from chimera.publisher.models import PublicationDocument, PublicationRecipe
from chimera.vault.deduplication import sha256_bytes, sha256_text


def artifact_record(path: Path, root: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256_bytes(data),
        "size_bytes": len(data),
    }


def build_manifest(
    *,
    document: PublicationDocument,
    recipe: PublicationRecipe,
    recipe_sha256: str,
    recipe_fingerprint: str,
    vault_snapshot_id: str,
    provider_descriptor: dict[str, object],
    provider_fingerprint: str,
    output_root: Path,
    artifact_paths: dict[str, Path],
    quality_report: dict[str, Any],
    license_report: dict[str, Any],
    visibility: str = "private",
) -> dict[str, Any]:
    if visibility not in {"public", "private"}:
        raise ValueError("publication manifest visibility must be public or private")
    source_ids = sorted({item.source_id for item in document.references})
    chunk_ids = sorted({item.chunk_id for item in document.references})
    licenses = sorted({item.license_id for item in document.references})
    claim_count = sum(
        len(section.claims)
        for chapter in document.chapters
        for section in chapter.sections
    )
    section_count = sum(len(chapter.sections) for chapter in document.chapters)
    public_provider = {
        key: provider_descriptor[key]
        for key in (
            "provider",
            "prompt_contract",
            "deterministic",
            "external_endpoint_admitted",
        )
        if key in provider_descriptor
    }
    manifest = {
        "contract": "chimera.publication_manifest.v1",
        "visibility": visibility,
        "publication_id": document.id,
        "recipe_id": recipe.id,
        "recipe_version": recipe.version,
        "recipe_sha256": recipe_sha256,
        "recipe_fingerprint": recipe_fingerprint,
        "vault_snapshot_id": vault_snapshot_id,
        "provider": provider_descriptor if visibility == "private" else public_provider,
        "provider_fingerprint": provider_fingerprint,
        "prompt_version": "publisher-p4",
        "publisher_version": __version__,
        "source_count": len(source_ids),
        "chunk_count": len(chunk_ids),
        "chapter_count": len(document.chapters),
        "section_count": section_count,
        "claim_count": claim_count,
        "supported_claim_count": quality_report["metrics"]["supported_claim_count"],
        "support_status": "supported_by_retrieved_evidence",
        "licenses": licenses,
        "license_policy": json.loads(recipe.license_policy),
        "license_gate_status": "enforced",
        "license_report_status": license_report["status"],
        "license_obligations": {
            "commercial_use": license_report["commercial_use"],
            "output_license": license_report["output_license"],
            "attribution_required_count": license_report["attribution_required_count"],
            "manual_review_required_count": license_report["manual_review_required_count"],
            "share_alike_licenses": license_report["share_alike_licenses"],
        },
        "quality_gate_status": quality_report["status"],
        "quality_score": quality_report["score"],
        "artifacts": {
            name: artifact_record(path, output_root)
            for name, path in sorted(artifact_paths.items())
        },
    }
    manifest["fingerprint"] = sha256_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    return manifest
