from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ALLOWED_ENTITY_TYPES = {
    "document",
    "source",
    "asset",
    "chunk",
    "dataset",
    "vision_annotation",
    "temporal_annotation",
}

FUNCTIONAL_PREDICATES = {"duplicate_of"}


@dataclass(frozen=True, slots=True)
class RelationEvidenceInput:
    subject_type: str
    subject_id: str
    predicate: str
    object_type: str
    object_id: str
    confidence: float
    provenance: dict[str, Any] = field(default_factory=dict)
    license: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.subject_type not in ALLOWED_ENTITY_TYPES:
            raise ValueError(f"Unsupported subject entity type: {self.subject_type}")
        if self.object_type not in ALLOWED_ENTITY_TYPES:
            raise ValueError(f"Unsupported object entity type: {self.object_type}")
        if not self.subject_id or not self.object_id or not self.predicate:
            raise ValueError("Relation subject, predicate, and object are required")
        if self.subject_type == self.object_type and self.subject_id == self.object_id:
            raise ValueError("Self-relations are not allowed")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Relation confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class RelationBuildReport:
    run_id: str
    producer: str
    producer_version: str
    producer_fingerprint: str
    input_snapshot: str
    relation_count: int
    created_evidence_count: int
    reused: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
