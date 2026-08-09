from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class CollectionReport:
    collector: str
    discovered: int = 0
    attempted: int = 0
    created: int = 0
    duplicates: int = 0
    new_sources: int = 0
    changed_sources: int = 0
    unchanged_sources: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def record_outcome(self, outcome: Any) -> None:
        self.attempted += 1
        if outcome.document_created:
            self.created += 1
        else:
            self.duplicates += 1
        if outcome.source_status == "new":
            self.new_sources += 1
        elif outcome.source_status == "changed":
            self.changed_sources += 1
        elif outcome.source_status == "unchanged":
            self.unchanged_sources += 1

    def record_error(self, locator: str, exc: Exception) -> None:
        self.attempted += 1
        self.failed += 1
        self.errors.append({"locator": locator, "error": f"{type(exc).__name__}: {exc}"})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
