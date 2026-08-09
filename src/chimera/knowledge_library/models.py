from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class EvidenceSpan:
    document_id: str
    source_id: str
    start_char: int
    end_char: int
    checksum: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Assertion:
    id: str
    subject: str
    predicate: str
    value: Any
    language: str
    valid_from: str | None = None
    valid_to: str | None = None
    confidence: float = 1.0
    evidence: tuple[EvidenceSpan, ...] = ()
    supersedes: tuple[str, ...] = ()
    parallel: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["evidence"] = [item.to_dict() for item in self.evidence]
        return payload


@dataclass(frozen=True, slots=True)
class ConflictDecision:
    key: str
    status: str
    assertion_ids: tuple[str, ...]
    winner_id: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SearchHit:
    assertion_id: str
    document_id: str
    score: float
    lexical_score: float
    semantic_score: float | None
    language: str
    subject: str
    predicate: str
    value: Any

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
