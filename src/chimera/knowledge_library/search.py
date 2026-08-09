from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from chimera.intelligence.embeddings import EmbeddingProvider, cosine
from chimera.knowledge_library.language import normalize_language
from chimera.knowledge_library.models import SearchHit

_TOKEN = re.compile(r"[^\W_]+", flags=re.UNICODE)


def _tokens(text: str) -> list[str]:
    return [item.casefold() for item in _TOKEN.findall(text)]


def _lexical(query: str, text: str) -> float:
    q = Counter(_tokens(query))
    d = Counter(_tokens(text))
    if not q or not d:
        return 0.0
    overlap = sum(min(count, d[token]) for token, count in q.items())
    recall = overlap / sum(q.values())
    precision = overlap / sum(d.values())
    return (2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def search(
    snapshot: dict[str, Any],
    query: str,
    *,
    top_k: int = 10,
    language: str | None = None,
    subject: str | None = None,
    predicate: str | None = None,
    metadata: dict[str, Any] | None = None,
    semantic_provider: EmbeddingProvider | None = None,
    semantic_weight: float = 0.5,
) -> list[SearchHit]:
    if not 0.0 <= semantic_weight <= 1.0:
        raise ValueError("semantic_weight must be between 0 and 1")
    expected_language = normalize_language(language) if language else None
    documents = {item["id"]: item for item in snapshot["documents"]}
    query_vector = semantic_provider.embed(query) if semantic_provider else None
    hits: list[SearchHit] = []
    for assertion in snapshot["assertions"]:
        if expected_language and assertion["language"] != expected_language:
            continue
        if subject and assertion["subject"] != subject:
            continue
        if predicate and assertion["predicate"] != predicate:
            continue
        if metadata and any(assertion.get("metadata", {}).get(key) != value for key, value in metadata.items()):
            continue
        document_id = str(assertion["metadata"]["document_id"])
        haystack = f"{assertion['subject']} {assertion['predicate']} {assertion['value']} {documents[document_id]['title']}"
        lexical = _lexical(query, haystack)
        semantic: float | None = None
        score = lexical
        if semantic_provider and query_vector is not None:
            semantic = max(0.0, cosine(query_vector, semantic_provider.embed(haystack)))
            score = (1.0 - semantic_weight) * lexical + semantic_weight * semantic
        if score <= 0:
            continue
        hits.append(SearchHit(
            assertion_id=assertion["id"],
            document_id=document_id,
            score=round(score, 12),
            lexical_score=round(lexical, 12),
            semantic_score=None if semantic is None else round(semantic, 12),
            language=assertion["language"],
            subject=assertion["subject"],
            predicate=assertion["predicate"],
            value=assertion["value"],
        ))
    hits.sort(key=lambda item: (-item.score, item.assertion_id))
    return hits[:top_k]


def reciprocal_rank(hits: list[SearchHit], expected_ids: set[str]) -> float:
    for rank, hit in enumerate(hits, start=1):
        if hit.assertion_id in expected_ids:
            return 1.0 / rank
    return 0.0
