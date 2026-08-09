from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from chimera.intelligence.embeddings import EmbeddingProvider
from chimera.knowledge_library.search import search
from chimera.vault.deduplication import sha256_text, stable_id


@dataclass(frozen=True, slots=True)
class RetrievalBenchmarkCase:
    id: str
    query: str
    relevant_document_ids: tuple[str, ...]
    language: str | None = None
    subject: str | None = None
    predicate: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class RetrievalBenchmarkReport:
    benchmark_id: str
    mode: str
    provider_fingerprint: str | None
    top_k: int
    case_count: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    map_at_k: float
    hit_rate: float
    cases: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _round(value: float) -> float:
    return round(value, 12)


def _ndcg(relevance: list[int], relevant_count: int, top_k: int) -> float:
    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevance[:top_k], start=1))
    ideal_length = min(relevant_count, top_k)
    if ideal_length == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_length + 1))
    return dcg / idcg


def _average_precision(relevance: list[int], relevant_count: int, top_k: int) -> float:
    if relevant_count == 0:
        return 0.0
    found = 0
    total = 0.0
    for rank, rel in enumerate(relevance[:top_k], start=1):
        if rel:
            found += 1
            total += found / rank
    return total / min(relevant_count, top_k)


def run_retrieval_benchmark(
    snapshot: dict[str, Any],
    cases: Iterable[RetrievalBenchmarkCase],
    *,
    top_k: int = 5,
    semantic_provider: EmbeddingProvider | None = None,
    semantic_weight: float = 1.0,
) -> RetrievalBenchmarkReport:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    selected = tuple(cases)
    if not selected:
        raise ValueError("retrieval benchmark requires at least one case")
    document_ids = {str(item["id"]) for item in snapshot.get("documents", [])}
    details: list[dict[str, Any]] = []
    for case in selected:
        if not case.id.strip() or not case.query.strip():
            raise ValueError("benchmark case id/query must be non-empty")
        relevant = set(case.relevant_document_ids)
        if not relevant:
            raise ValueError(f"benchmark case {case.id} has no relevant documents")
        missing = sorted(relevant - document_ids)
        if missing:
            raise ValueError(f"benchmark case {case.id} references unknown documents: {missing}")
        hits = search(
            snapshot,
            case.query,
            top_k=top_k,
            language=case.language,
            subject=case.subject,
            predicate=case.predicate,
            metadata=case.metadata,
            semantic_provider=semantic_provider,
            semantic_weight=semantic_weight if semantic_provider else 0.0,
        )
        ranked_ids = [hit.document_id for hit in hits]
        relevance = [1 if document_id in relevant else 0 for document_id in ranked_ids]
        relevant_retrieved = sum(relevance)
        precision = relevant_retrieved / top_k
        recall = relevant_retrieved / len(relevant)
        first_rank = next((rank for rank, rel in enumerate(relevance, start=1) if rel), None)
        reciprocal_rank = 1.0 / first_rank if first_rank is not None else 0.0
        details.append({
            "id": case.id,
            "query": case.query,
            "language": case.language,
            "subject": case.subject,
            "predicate": case.predicate,
            "metadata": case.metadata,
            "relevant_document_ids": sorted(relevant),
            "ranked_document_ids": ranked_ids,
            "precision_at_k": _round(precision),
            "recall_at_k": _round(recall),
            "reciprocal_rank": _round(reciprocal_rank),
            "ndcg_at_k": _round(_ndcg(relevance, len(relevant), top_k)),
            "average_precision_at_k": _round(_average_precision(relevance, len(relevant), top_k)),
            "hit": bool(relevant_retrieved),
        })

    count = len(details)
    provider_fingerprint = semantic_provider.fingerprint if semantic_provider else None
    mode = "model_backed_semantic" if semantic_provider else "lexical"
    identity = {
        "mode": mode,
        "provider_fingerprint": provider_fingerprint,
        "top_k": top_k,
        "semantic_weight": semantic_weight if semantic_provider else 0.0,
        "cases": [asdict(case) for case in selected],
        "snapshot_fingerprint": snapshot.get("fingerprint"),
    }
    return RetrievalBenchmarkReport(
        benchmark_id=stable_id(
            "retrieval-benchmark",
            sha256_text(json.dumps(identity, sort_keys=True, separators=(",", ":"))),
        ),
        mode=mode,
        provider_fingerprint=provider_fingerprint,
        top_k=top_k,
        case_count=count,
        precision_at_k=_round(sum(item["precision_at_k"] for item in details) / count),
        recall_at_k=_round(sum(item["recall_at_k"] for item in details) / count),
        mrr=_round(sum(item["reciprocal_rank"] for item in details) / count),
        ndcg_at_k=_round(sum(item["ndcg_at_k"] for item in details) / count),
        map_at_k=_round(sum(item["average_precision_at_k"] for item in details) / count),
        hit_rate=_round(sum(1 for item in details if item["hit"]) / count),
        cases=tuple(details),
    )
