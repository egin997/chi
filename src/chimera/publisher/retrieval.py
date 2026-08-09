from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from chimera.compiler.source import license_label
from chimera.publisher.licensing import license_allowed_for_output, normalize_license_id
from chimera.publisher.models import ChapterSpec, EvidenceReference, PublicationRecipe

_TOKEN = re.compile(r"\w+", re.UNICODE)


class EvidenceInsufficientError(ValueError):
    """Raised only after deterministic retrieval recovery cannot find relevant evidence."""

    def __init__(self, section_title: str, recovery_attempts: tuple[str, ...]) -> None:
        self.section_title = section_title
        self.recovery_attempts = recovery_attempts
        super().__init__(
            f"Insufficient relevant evidence for section {section_title!r} after recovery attempts: "
            + ", ".join(recovery_attempts)
        )


@dataclass(frozen=True, slots=True)
class RetrievedEvidence:
    reference: EvidenceReference
    content: str


def _tokens(text: str) -> list[str]:
    return [item.casefold() for item in _TOKEN.findall(text) if len(item) > 2]


def _document_sources(document: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(document["source_observations"], key=lambda item: item["source_id"])


def _license_policy(recipe: PublicationRecipe) -> tuple[set[str], bool, bool]:
    policy = json.loads(recipe.license_policy)
    return (
        {normalize_license_id(str(item)) for item in policy.get("allowed", [])},
        bool(policy.get("reject_unknown", True)),
        bool(policy.get("assume_local_unknown_internal", False)),
    )


def _effective_license_label(
    observation: dict[str, Any], *, assume_local_unknown_internal: bool
) -> str:
    label = license_label(observation["license"])
    # File location is not evidence of ownership. Unknown local files are only
    # treated as internal when the publication recipe explicitly opts in.
    if (
        label == "unknown"
        and observation.get("kind") == "filesystem"
        and assume_local_unknown_internal
    ):
        return "internal"
    return normalize_license_id(label)


def _observation_allowed(
    observation: dict[str, Any],
    recipe: PublicationRecipe,
    assume_local_unknown_internal: bool,
) -> bool:
    label = _effective_license_label(
        observation, assume_local_unknown_internal=assume_local_unknown_internal
    )
    allowed_for_output, _ = license_allowed_for_output(label, recipe=recipe)
    return allowed_for_output


def document_matches_domains(document: dict[str, Any], domains: tuple[str, ...]) -> bool:
    if not domains:
        return True
    requested = {item.casefold().lstrip(".") for item in domains}
    metadata_domain = document.get("metadata", {}).get("domain")
    metadata_values: set[str] = set()
    if isinstance(metadata_domain, str):
        metadata_values.add(metadata_domain.casefold().lstrip("."))
    elif isinstance(metadata_domain, (list, tuple, set)):
        metadata_values.update(str(item).casefold().lstrip(".") for item in metadata_domain)
    if requested.intersection(metadata_values):
        return True
    for observation in _document_sources(document):
        host = (urlparse(str(observation.get("locator") or "")).hostname or "").casefold().lstrip(".")
        if any(host == domain or host.endswith("." + domain) for domain in requested):
            return True
    return False


def document_quality_score(document: dict[str, Any]) -> float | None:
    value = document.get("metadata", {}).get("quality_score")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    score = float(value)
    if 0 <= score <= 1:
        return score
    if 0 <= score <= 100:
        return score / 100
    return None


def filter_documents_for_publication(
    recipe: PublicationRecipe, documents: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    domains = tuple(recipe.source_query.get("domains", ()))
    minimum = recipe.source_query.get("minimum_quality_score")
    selected = []
    for document in documents:
        if not document_matches_domains(document, domains):
            continue
        if minimum is not None:
            score = document_quality_score(document)
            if score is None or score < float(minimum):
                continue
        selected.append(document)
    return selected


def evidence_catalog(
    *,
    recipe: PublicationRecipe,
    documents: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> list[RetrievedEvidence]:
    _, _, assume_local_unknown_internal = _license_policy(recipe)
    by_document = {document["id"]: document for document in documents}
    catalog: list[RetrievedEvidence] = []
    for chunk in sorted(chunks, key=lambda item: (item["document_id"], item["ordinal"])):
        document = by_document[chunk["document_id"]]
        observations = [
            item
            for item in _document_sources(document)
            if _observation_allowed(
                item,
                recipe,
                assume_local_unknown_internal,
            )
        ]
        if not observations:
            continue
        observation = observations[0]
        provenance = observation["provenance"]
        catalog.append(
            RetrievedEvidence(
                reference=EvidenceReference(
                    source_id=observation["source_id"],
                    document_id=document["id"],
                    chunk_id=chunk["id"],
                    license_id=_effective_license_label(
                        observation,
                        assume_local_unknown_internal=assume_local_unknown_internal,
                    ),
                    relevance_score=0.0,
                    source_title=str(provenance.get("source_title") or document["title"]),
                    source_locator=observation["locator"],
                ),
                content=chunk["content"],
            )
        )
    if not catalog:
        raise ValueError("Publication license/source policy rejected every evidence chunk")
    return catalog


def _score(content: str, query: str, source_title: str) -> float:
    query_terms = _tokens(query)
    if not query_terms:
        return 0.0
    content_terms = _tokens(content)
    title_terms = set(_tokens(source_title))
    if not content_terms:
        return 0.0
    content_set = set(content_terms)
    overlap = sum(1.0 for term in query_terms if term in content_set)
    title_overlap = sum(0.65 for term in query_terms if term in title_terms)
    phrase_bonus = 1.25 if query.casefold() in content.casefold() else 0.0
    length_norm = math.sqrt(max(1.0, len(content_terms) / 120.0))
    return (overlap + title_overlap + phrase_bonus) / length_norm


def _rank(
    catalog: list[RetrievedEvidence], query: str, *, title_hint: str = ""
) -> list[tuple[float, RetrievedEvidence]]:
    hint = " ".join(title_hint.casefold().split())
    hint_tokens = set(_tokens(title_hint))
    scored: list[tuple[float, RetrievedEvidence]] = []
    for item in catalog:
        score = _score(item.content, query, item.reference.source_title)
        source_title = " ".join(item.reference.source_title.casefold().split())
        if hint and source_title == hint:
            score += 4.0
        elif hint_tokens:
            source_title_tokens = set(_tokens(item.reference.source_title))
            score += 1.5 * (len(hint_tokens & source_title_tokens) / len(hint_tokens))
        scored.append((score, item))
    scored.sort(
        key=lambda pair: (
            -pair[0],
            hashlib.sha256((query + "\0" + pair[1].reference.chunk_id).encode("utf-8")).hexdigest(),
        )
    )
    return scored


def retrieve_for_section(
    catalog: list[RetrievedEvidence],
    *,
    recipe: PublicationRecipe,
    chapter: ChapterSpec,
    section_title: str,
    maximum_chunks: int,
) -> tuple[RetrievedEvidence, ...]:
    if maximum_chunks < 1:
        raise ValueError("maximum_chunks must be at least one")
    topics = " ".join(str(item) for item in recipe.source_query.get("topics", ()))
    focused_query = " ".join(
        item
        for item in (
            section_title,
            section_title,
            chapter.title,
            " ".join(chapter.required_topics),
        )
        if item
    )
    broad_query = " ".join(
        item for item in (section_title, chapter.objective, recipe.objective) if item
    )
    topic_query = " ".join(item for item in (section_title, topics) if item)
    attempts: list[str] = []
    ranked: list[tuple[float, RetrievedEvidence]] = []
    for label, query in (
        ("focused", focused_query),
        ("broadened", broad_query),
        ("topic_fallback", topic_query),
    ):
        if not query.strip():
            continue
        attempts.append(label)
        ranked = _rank(catalog, query, title_hint=section_title)
        if ranked and ranked[0][0] > 0:
            break
    if not ranked or ranked[0][0] <= 0:
        raise EvidenceInsufficientError(section_title, tuple(attempts or ["none"]))

    selected = ranked[: min(maximum_chunks, len(ranked))]
    maximum = max(score for score, _ in selected)
    normalized: list[RetrievedEvidence] = []
    for score, item in selected:
        relevance = score / maximum if maximum > 0 else 0.0
        if relevance < recipe.minimum_relevance_score:
            continue
        normalized.append(
            RetrievedEvidence(
                reference=EvidenceReference(
                    source_id=item.reference.source_id,
                    document_id=item.reference.document_id,
                    chunk_id=item.reference.chunk_id,
                    license_id=item.reference.license_id,
                    relevance_score=round(relevance, 6),
                    source_title=item.reference.source_title,
                    source_locator=item.reference.source_locator,
                ),
                content=item.content,
            )
        )
    if not normalized:
        raise EvidenceInsufficientError(section_title, tuple(attempts + ["minimum_relevance_filter"]))
    return tuple(normalized)
