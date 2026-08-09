from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class PublicationRecipe:
    id: str
    title: str
    publication_type: str
    language: str
    audience: str
    objective: str
    source_query: dict[str, object]
    chapter_count: int
    citation_style: str
    output_formats: tuple[str, ...]
    license_policy: str
    provider: str
    version: str = "1"
    subtitle: str | None = None
    author: str = "Chimera Publisher"
    sections_per_chapter: int = 2
    target_words_per_chapter: int = 800
    maximum_chunks_per_section: int = 4
    minimum_relevance_score: float = 0.05
    output_directory: str = "exports/publications"
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 100
    chunk_min_chars: int = 80
    chunk_algorithm: str = "paragraph-v1"
    generation_temperature: float = 0.2
    generation_max_retries: int = 2
    minimum_publication_quality_score: float = 85.0
    minimum_claim_coverage_ratio: float = 0.60
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChapterSpec:
    id: str
    order: int
    title: str
    objective: str
    section_titles: tuple[str, ...]
    required_topics: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    source_id: str
    document_id: str
    chunk_id: str
    license_id: str
    relevance_score: float
    source_title: str = ""
    source_locator: str = ""


@dataclass(frozen=True, slots=True)
class PublicationClaim:
    id: str
    text: str
    section_id: str
    evidence_chunk_ids: tuple[str, ...]
    supported_by_retrieved_evidence: bool
    support_score: float = 0.0
    verification_status: str = "unverified"
    numeric_claim: bool = False
    numeric_values: tuple[str, ...] = ()
    numeric_evidence_match: bool = True
    content_support_score: float = 0.0
    claim_reflected_in_section: bool = False


@dataclass(frozen=True, slots=True)
class PublicationSection:
    id: str
    title: str
    content: str
    claims: tuple[str, ...]
    evidence: tuple[EvidenceReference, ...]


@dataclass(frozen=True, slots=True)
class PublicationChapter:
    id: str
    order: int
    title: str
    objective: str
    sections: tuple[PublicationSection, ...]


@dataclass(frozen=True, slots=True)
class PublicationDocument:
    id: str
    title: str
    subtitle: str | None
    author: str
    language: str
    chapters: tuple[PublicationChapter, ...]
    references: tuple[EvidenceReference, ...]
    metadata: dict[str, object]


@dataclass(frozen=True, slots=True)
class OutlinePlan:
    chapters: tuple[ChapterSpec, ...]


@dataclass(frozen=True, slots=True)
class GeneratedSection:
    content: str
    claims: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PublicationRun:
    publication_id: str
    run_id: str
    output_directory: str
    manifest_path: str
    publication_path: str
    markdown_path: str
    source_snapshot_id: str
    recipe_fingerprint: str
    quality_report_path: str = ""
    product_bundle_path: str = ""
    audit_bundle_path: str = ""
    artifact_paths: dict[str, str] = field(default_factory=dict)
