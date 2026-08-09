from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import yaml

from chimera.publisher.models import PublicationRecipe
from chimera.vault.deduplication import sha256_bytes, sha256_text


_ALLOWED_OUTPUTS = {"markdown", "html", "docx", "pdf", "epub"}


def _mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"publication recipe.{field_name} must be a mapping")
    return value


def _reject_unknown(section: Mapping[str, Any], allowed: set[str], field_name: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown publication recipe.{field_name} fields: {', '.join(unknown)}"
        )


def _string(value: Any, field_name: str, *, default: str | None = None) -> str:
    if value is None:
        if default is None:
            raise ValueError(f"publication recipe.{field_name} is required")
        value = default
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"publication recipe.{field_name} must be a non-empty string")
    return value.strip()


def _integer(value: Any, field_name: str, *, default: int, minimum: int) -> int:
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"publication recipe.{field_name} must be an integer")
    if value < minimum:
        raise ValueError(
            f"publication recipe.{field_name} must be at least {minimum}"
        )
    return value


def _boolean(value: Any, field_name: str, *, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"publication recipe.{field_name} must be a boolean")
    return value


def _strings(value: Any, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"publication recipe.{field_name} must be a list of strings")
    result = tuple(item.strip() for item in value if item.strip())
    if len(result) != len(set(result)):
        raise ValueError(f"publication recipe.{field_name} must not contain duplicates")
    return result


def recipe_from_mapping(payload: Mapping[str, Any]) -> PublicationRecipe:
    _reject_unknown(
        payload,
        {
            "kind",
            "version",
            "id",
            "title",
            "subtitle",
            "author",
            "publication_type",
            "language",
            "audience",
            "objective",
            "sources",
            "structure",
            "policy",
            "generation",
            "output",
            "chunking",
            "metadata",
            "quality",
        },
        "root",
    )
    if payload.get("kind") != "publication":
        raise ValueError("publication recipe.kind must be 'publication'")

    sources = _mapping(payload.get("sources"), "sources")
    _reject_unknown(
        sources,
        {
            "latest_only",
            "document_ids",
            "languages",
            "media_types",
            "source_kinds",
            "metadata",
            "quality",
            "domains",
            "topics",
            "minimum_quality_score",
            "snapshot",
            "maximum_chunks_per_section",
            "minimum_relevance_score",
        },
        "sources",
    )
    source_metadata = sources.get("metadata", {})
    if not isinstance(source_metadata, Mapping):
        raise ValueError("publication recipe.sources.metadata must be a mapping")
    minimum_quality_score = sources.get("minimum_quality_score")
    if minimum_quality_score is not None and (
        isinstance(minimum_quality_score, bool)
        or not isinstance(minimum_quality_score, (int, float))
        or not 0 <= float(minimum_quality_score) <= 1
    ):
        raise ValueError(
            "publication recipe.sources.minimum_quality_score must be between 0 and 1"
        )
    minimum_relevance_score = sources.get("minimum_relevance_score", 0.05)
    if (
        isinstance(minimum_relevance_score, bool)
        or not isinstance(minimum_relevance_score, (int, float))
        or not 0 <= float(minimum_relevance_score) <= 1
    ):
        raise ValueError(
            "publication recipe.sources.minimum_relevance_score must be between 0 and 1"
        )
    snapshot = sources.get("snapshot", "latest")
    if snapshot != "latest":
        raise ValueError("Publisher currently supports sources.snapshot=latest only")

    structure = _mapping(payload.get("structure"), "structure")
    _reject_unknown(
        structure,
        {"chapter_count", "sections_per_chapter", "target_words_per_chapter"},
        "structure",
    )

    policy = _mapping(payload.get("policy"), "policy")
    _reject_unknown(policy, {"license"}, "policy")
    license_policy = _mapping(policy.get("license"), "policy.license")
    _reject_unknown(
        license_policy,
        {
            "allowed",
            "reject_unknown",
            "assume_local_unknown_internal",
            "commercial_use",
            "output_license",
        },
        "policy.license",
    )
    allowed_licenses = _strings(
        license_policy.get("allowed"), "policy.license.allowed"
    )
    reject_unknown = _boolean(
        license_policy.get("reject_unknown"),
        "policy.license.reject_unknown",
        default=True,
    )
    assume_local_unknown_internal = _boolean(
        license_policy.get("assume_local_unknown_internal"),
        "policy.license.assume_local_unknown_internal",
        default=False,
    )
    commercial_use = _boolean(
        license_policy.get("commercial_use"),
        "policy.license.commercial_use",
        default=True,
    )
    output_license = _string(
        license_policy.get("output_license"),
        "policy.license.output_license",
        default="all-rights-reserved",
    )

    generation = _mapping(payload.get("generation"), "generation")
    _reject_unknown(
        generation,
        {"provider", "temperature", "citation_style", "require_evidence", "max_retries"},
        "generation",
    )
    temperature = generation.get("temperature", 0.0)
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not 0 <= float(temperature) <= 2
    ):
        raise ValueError("publication recipe.generation.temperature must be between 0 and 2")
    if not _boolean(
        generation.get("require_evidence"),
        "generation.require_evidence",
        default=True,
    ):
        raise ValueError("Publisher requires generation.require_evidence=true")
    generation_max_retries = _integer(
        generation.get("max_retries"),
        "generation.max_retries",
        default=2,
        minimum=0,
    )
    if generation_max_retries > 8:
        raise ValueError("publication recipe.generation.max_retries cannot exceed 8")

    quality = _mapping(payload.get("quality"), "quality")
    _reject_unknown(quality, {"minimum_score", "minimum_claim_coverage_ratio"}, "quality")
    minimum_publication_quality_score = quality.get("minimum_score", 85.0)
    if (
        isinstance(minimum_publication_quality_score, bool)
        or not isinstance(minimum_publication_quality_score, (int, float))
        or not 0 <= float(minimum_publication_quality_score) <= 100
    ):
        raise ValueError("publication recipe.quality.minimum_score must be between 0 and 100")
    minimum_claim_coverage_ratio = quality.get("minimum_claim_coverage_ratio", 0.60)
    if (
        isinstance(minimum_claim_coverage_ratio, bool)
        or not isinstance(minimum_claim_coverage_ratio, (int, float))
        or not 0 <= float(minimum_claim_coverage_ratio) <= 1
    ):
        raise ValueError(
            "publication recipe.quality.minimum_claim_coverage_ratio must be between 0 and 1"
        )

    output = _mapping(payload.get("output"), "output")
    _reject_unknown(output, {"directory", "formats"}, "output")
    output_formats = _strings(output.get("formats", ["markdown"]), "output.formats")
    if not output_formats:
        raise ValueError("publication recipe.output.formats must not be empty")
    unsupported = sorted(set(output_formats) - _ALLOWED_OUTPUTS)
    if unsupported:
        raise ValueError(
            "Unsupported publication output formats: " + ", ".join(unsupported)
        )

    chunking = _mapping(payload.get("chunking"), "chunking")
    _reject_unknown(
        chunking,
        {"max_chars", "overlap_chars", "min_chars", "algorithm"},
        "chunking",
    )
    chunk_max = _integer(
        chunking.get("max_chars"), "chunking.max_chars", default=1200, minimum=200
    )
    chunk_min = _integer(
        chunking.get("min_chars"), "chunking.min_chars", default=80, minimum=1
    )
    chunk_overlap = _integer(
        chunking.get("overlap_chars"),
        "chunking.overlap_chars",
        default=100,
        minimum=0,
    )
    if chunk_min > chunk_max:
        raise ValueError("publication recipe.chunking.min_chars cannot exceed max_chars")
    if chunk_overlap >= chunk_max:
        raise ValueError(
            "publication recipe.chunking.overlap_chars must be smaller than max_chars"
        )
    algorithm = _string(
        chunking.get("algorithm"), "chunking.algorithm", default="paragraph-v1"
    )
    if algorithm != "paragraph-v1":
        raise ValueError("Publisher only supports chunking.algorithm=paragraph-v1")

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("publication recipe.metadata must be a mapping")
    if "epub" in output_formats:
        publication_modified = metadata.get("publication_modified")
        if not isinstance(publication_modified, str) or not publication_modified.strip():
            raise ValueError(
                "publication recipe.metadata.publication_modified is required when EPUB output is enabled"
            )
        try:
            parsed_modified = datetime.fromisoformat(
                publication_modified.strip().replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise ValueError(
                "publication recipe.metadata.publication_modified must be ISO-8601"
            ) from exc
        if parsed_modified.tzinfo is None:
            raise ValueError(
                "publication recipe.metadata.publication_modified must include a timezone"
            )

    domains = _strings(sources.get("domains"), "sources.domains")
    source_query: dict[str, object] = {
        "latest_only": _boolean(
            sources.get("latest_only"), "sources.latest_only", default=True
        ),
        "document_ids": _strings(
            sources.get("document_ids"), "sources.document_ids"
        ),
        "languages": _strings(sources.get("languages"), "sources.languages"),
        "media_types": _strings(
            sources.get("media_types"), "sources.media_types"
        ),
        "source_kinds": _strings(
            sources.get("source_kinds"), "sources.source_kinds"
        ),
        "metadata": dict(source_metadata),
        "domains": domains,
        "topics": _strings(sources.get("topics"), "sources.topics"),
        "minimum_quality_score": (
            None if minimum_quality_score is None else float(minimum_quality_score)
        ),
        "snapshot": "latest",
    }

    policy_value = json.dumps(
        {
            "allowed": allowed_licenses,
            "reject_unknown": reject_unknown,
            "assume_local_unknown_internal": assume_local_unknown_internal,
            "commercial_use": commercial_use,
            "output_license": output_license,
            "enforced": True,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    recipe = PublicationRecipe(
        id=_string(payload.get("id"), "id"),
        version=_string(payload.get("version"), "version", default="1"),
        title=_string(payload.get("title"), "title"),
        subtitle=(
            None
            if payload.get("subtitle") is None
            else _string(payload.get("subtitle"), "subtitle")
        ),
        author=_string(payload.get("author"), "author", default="Chimera Publisher"),
        publication_type=_string(
            payload.get("publication_type"), "publication_type", default="ebook"
        ),
        language=_string(payload.get("language"), "language"),
        audience=_string(payload.get("audience"), "audience"),
        objective=_string(payload.get("objective"), "objective"),
        source_query=source_query,
        chapter_count=_integer(
            structure.get("chapter_count"),
            "structure.chapter_count",
            default=3,
            minimum=1,
        ),
        sections_per_chapter=_integer(
            structure.get("sections_per_chapter"),
            "structure.sections_per_chapter",
            default=2,
            minimum=1,
        ),
        target_words_per_chapter=_integer(
            structure.get("target_words_per_chapter"),
            "structure.target_words_per_chapter",
            default=800,
            minimum=100,
        ),
        citation_style=_string(
            generation.get("citation_style"),
            "generation.citation_style",
            default="footnote",
        ),
        output_formats=output_formats,
        license_policy=policy_value,
        provider=_string(
            generation.get("provider"), "generation.provider", default="fake"
        ),
        maximum_chunks_per_section=_integer(
            sources.get("maximum_chunks_per_section"),
            "sources.maximum_chunks_per_section",
            default=4,
            minimum=1,
        ),
        minimum_relevance_score=float(minimum_relevance_score),
        output_directory=_string(
            output.get("directory"),
            "output.directory",
            default="exports/publications",
        ),
        chunk_max_chars=chunk_max,
        chunk_overlap_chars=chunk_overlap,
        chunk_min_chars=chunk_min,
        chunk_algorithm=algorithm,
        generation_temperature=float(temperature),
        generation_max_retries=generation_max_retries,
        minimum_publication_quality_score=float(minimum_publication_quality_score),
        minimum_claim_coverage_ratio=float(minimum_claim_coverage_ratio),
        metadata=dict(metadata),
    )
    if recipe.chapter_count * recipe.sections_per_chapter > 60:
        raise ValueError("Publisher limits a publication to 60 sections")
    if recipe.maximum_chunks_per_section > 20:
        raise ValueError("sources.maximum_chunks_per_section cannot exceed 20")
    return recipe


def load_publication_recipe(path: Path) -> PublicationRecipe:
    if not path.is_file():
        raise ValueError(f"Publication recipe file does not exist: {path}")
    raw = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(raw.decode("utf-8"))
    elif suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(raw.decode("utf-8"))
    else:
        raise ValueError("Publication recipe must use .yaml, .yml, or .json")
    if not isinstance(payload, Mapping):
        raise ValueError("Publication recipe root must be a mapping")
    return recipe_from_mapping(payload)


def canonical_recipe(recipe: PublicationRecipe) -> dict[str, Any]:
    return asdict(recipe)


def recipe_fingerprint(recipe: PublicationRecipe) -> str:
    encoded = json.dumps(
        canonical_recipe(recipe),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256_text(encoded)


def recipe_file_checksum(path: Path) -> str:
    return sha256_bytes(path.read_bytes())
